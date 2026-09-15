"""Logged OpenAI-compatible transport retaining reasoning in tool round trips."""

import time

from openai import APIConnectionError, APIStatusError, OpenAI
from smolagents import OpenAIModel
from smolagents.models import ChatMessage
from smolagents.monitoring import TokenUsage

from .store import load_credentials


class RequestLimit(RuntimeError):
    pass


class Transport:
    def __init__(self, config, store, directory, seed, limit=24):
        self.store, self.directory, self.seed, self.limit = store, directory, seed, limit
        base, self.model, key = load_credentials(config, store)
        self.settings = config.llm
        self.client = OpenAI(base_url=base, api_key=key, timeout=self.settings.timeout_seconds, max_retries=0)
        self.count = len(list((store.root / directory / "calls").glob("*.json")))
        self.reasoning = {}

    def complete(self, messages, **kwargs):
        for message in messages:
            ids = [t["id"] for t in message.get("tool_calls") or []]
            if ids and ids[0] in self.reasoning:
                message["reasoning_content"] = self.reasoning[ids[0]]
        request = {"model": self.model, "messages": messages, "seed": self.seed,
                   **self.settings.request_parameters(), **kwargs}
        if request.get("tools"):
            request["parallel_tool_calls"] = False
        for attempt in range(3):
            if self.count >= self.limit:
                raise RequestLimit(f"Reached the {self.limit}-request session limit.")
            self.count += 1
            record = {"request_number": self.count, "attempt": attempt + 1, "request": request, "status": "running", "started_unix": time.time()}
            ref = self.store.log(f"{self.directory}/calls", record)
            try:
                payload = self.client.chat.completions.create(**request).model_dump(mode="json")
                if not payload.get("choices"):
                    raise ValueError("Endpoint returned no choices.")
                message = payload["choices"][0]["message"]
                for call in message.get("tool_calls") or []:
                    self.reasoning[call["id"]] = message.get("reasoning_content", "")
                record.update(status="completed", response=payload)
                return payload
            except (APIConnectionError, APIStatusError) as error:
                status = getattr(error, "status_code", None)
                transient = isinstance(error, APIConnectionError) or status == 429 or (status is not None and status >= 500)
                record.update(status="api_error", error=str(error), http_status=status)
                if not transient or attempt == 2:
                    raise RuntimeError(self.store.redact(f"API failed ({status}): {error}")) from None
                time.sleep((5, 15)[attempt])
            except Exception as error:
                record.update(status="protocol_error", error=str(error))
                raise
            finally:
                record["seconds"] = time.time() - record["started_unix"]
                self.store.save(ref, record)


class ExperimentModel(OpenAIModel):
    def __init__(self, transport):
        self.transport = transport
        super().__init__(model_id=transport.model, api_base=str(transport.client.base_url), api_key="not-used")
        self.client.close()  # All requests use the logged Transport client.

    def generate(self, messages, **kwargs):
        request = self._prepare_completion_kwargs(messages=messages, model=self.model_id,
            custom_role_conversions=self.custom_role_conversions, convert_images_to_image_urls=True, **kwargs)
        request.pop("stop", None)
        request.pop("model", None)
        payload = self.transport.complete(**request)
        message, usage = payload["choices"][0]["message"], payload.get("usage") or {}
        return ChatMessage.from_dict(message, raw=payload,
            token_usage=TokenUsage(input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0)))


def preflight(config, store):
    from .protocol import BASELINE_P, BASELINE_D, BASELINE_BYTES
    import json
    transport = Transport(config, store, "preflight/api", seed=11, limit=6)
    messages = [{"role": "system", "content": "Use the supplied tool to read real baseline evidence. Respond in English. Never invent measurements."},
                {"role": "user", "content": "Read the baseline, then report its P_avg, EOpp1 and storage bytes. No compression has been performed."}]
    tool = {"type": "function", "function": {"name": "read_baseline", "description": "Read measured baseline summary.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
    first = transport.complete(messages, tools=[tool], tool_choice={"type": "function", "function": {"name": "read_baseline"}})
    msg = first["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "read_baseline" or json.loads(calls[0]["function"]["arguments"]) != {}:
        raise ValueError("Preflight did not produce the required single tool call.")
    messages.append({k: v for k, v in msg.items() if v is not None and k in {"role", "content", "tool_calls", "reasoning_content"}})
    messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"p_avg": BASELINE_P, "eopp1": BASELINE_D, "inference_bytes": BASELINE_BYTES, "samples": 3306, "kind": "measured_baseline"})})
    second = transport.complete(messages, tools=[tool], tool_choice="none")
    answer = second["choices"][0]["message"].get("content")
    if not answer:
        raise ValueError("Preflight tool round trip returned no final answer.")
    result = {"status": "passed", "actual_model": second.get("model"), "answer": answer,
              "reasoning_content_preserved": "reasoning_content" in messages[-2],
              "settings": {**config.llm.request_parameters(), "seed": 11, "parallel_tool_calls": False}}
    store.save("preflight/api-result.json", result)
    transport.client.close()
    return result


def preflight_sdk(config, store):
    import io
    from types import SimpleNamespace
    from pathlib import Path
    from pydantic import BaseModel
    from rich.console import Console
    from smolagents.monitoring import AgentLogger
    from ..agent import BoundedAgent, LocalTool
    from .protocol import BASELINE_P, BASELINE_D, BASELINE_BYTES
    class Empty(BaseModel):
        pass
    class Log:
        directory = store.root / "preflight/sdk"
        redact = staticmethod(store.redact)
        def write_record(self, kind, record):
            return str(Path(store.log(f"preflight/sdk/{kind}", record)).relative_to("preflight/sdk"))
    transport = Transport(config, store, "preflight/sdk", 11, limit=6)
    domain = SimpleNamespace(session=Log(), trace=lambda *args: None)
    tool = LocalTool("read_baseline", "Read the measured 3306-image baseline summary.", Empty,
        lambda _: {"p_avg": BASELINE_P, "eopp1": BASELINE_D, "inference_bytes": BASELINE_BYTES}, domain)
    agent = BoundedAgent(tools=[tool], model=ExperimentModel(transport), max_steps=4, max_tool_threads=1,
        instructions="Respond in English. Read the baseline using the tool before answering. Never invent any metrics.",
        add_base_tools=False, planning_interval=None, logger=AgentLogger(level=-1, console=Console(file=io.StringIO())))
    answer = str(agent.run("Read the real baseline, then report its P_avg, EOpp1 and storage bytes. Finish using final_answer."))
    records = list((store.root / "preflight/sdk/tools").glob("*.json"))
    if not records:
        raise ValueError("The SDK preflight did not actually execute the baseline tool.")
    result = {"status": "passed", "answer": answer, "api_requests": transport.count,
              "tool_calls": len(records), "sdk": "smolagents.ToolCallingAgent 1.26.0"}
    store.save("preflight/sdk-result.json", result)
    transport.client.close()
    return result
