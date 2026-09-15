import json
from types import SimpleNamespace
import httpx
from openai import OpenAI
import pytest

from faircompressagent.experiments.protocol import ExperimentConfig
from faircompressagent.experiments.store import RunStore
from faircompressagent.experiments.llm import Transport, RequestLimit


def setup_transport(tmp_path, monkeypatch, handler, limit=24, llm_settings=None):
    from faircompressagent.experiments import llm
    config = ExperimentConfig(dataset_dir=tmp_path, checkpoint=tmp_path/"base.pt", output_dir=tmp_path/"run", env_file=tmp_path/".env",
                              **({"llm": llm_settings} if llm_settings is not None else {}))
    store = RunStore(config)
    def credentials(*_):
        store.secrets.append("private-test-key")
        return "https://api.example.com/v1", "test-model", "private-test-key"
    monkeypatch.setattr(llm, "load_credentials", credentials)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    transport = Transport(config, store, "session", 11, limit)
    transport.client.close()
    transport.client = OpenAI(api_key="private-test-key", base_url="https://api.example.com/v1", max_retries=0,
                              http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return transport, store


def payload(message):
    return {"id": "unit-completion", "created": 1, "object": "chat.completion", "model": "returned-model-id",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}


def test_reasoning_roundtrip_and_metadata(tmp_path, monkeypatch):
    requests = []
    def handler(request):
        request_json = json.loads(request.content)
        requests.append(request_json)
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "reasoning_content": "reasoning to retain",
                       "tool_calls": [{"id": "tool-1", "type": "function", "function": {"name": "read_baseline", "arguments": "{}"}}]}
        else:
            assert request_json["messages"][1]["reasoning_content"] == "reasoning to retain"
            message = {"role": "assistant", "content": "done"}
        return httpx.Response(200, json=payload(message))
    transport, store = setup_transport(tmp_path, monkeypatch, handler)
    first = transport.complete([{"role": "user", "content": "baseline"}])
    message = first["choices"][0]["message"]
    message.pop("reasoning_content")
    transport.complete([{"role": "user", "content": "baseline"}, message,
                        {"role": "tool", "tool_call_id": "tool-1", "content": "evidence"}])
    assert requests[0]["seed"] == 11 and requests[0]["max_completion_tokens"] == 8192
    logs = "".join(p.read_text() for p in (store.root/"session/calls").glob("*.json"))
    assert "private-test-key" not in logs
    assert "returned-model-id" in logs and "prompt_tokens" in logs


def test_transient_retries_and_limit(tmp_path, monkeypatch):
    responses = [httpx.Response(429, json={"error": {"message": "busy"}}),
                 httpx.Response(503, json={"error": {"message": "busy"}}),
                 httpx.Response(200, json=payload({"role": "assistant", "content": "ok"}))]
    transport, store = setup_transport(tmp_path, monkeypatch, lambda _: responses.pop(0), limit=3)
    assert transport.complete([{"role": "user", "content": "test"}])["choices"]
    assert transport.count == 3
    with pytest.raises(RequestLimit):
        transport.complete([{"role": "user", "content": "again"}])


def test_authentication_failure_is_not_retried_and_redacted(tmp_path, monkeypatch):
    transport, store = setup_transport(tmp_path, monkeypatch, lambda _: httpx.Response(401,
        json={"error": {"message": "bad private-test-key"}}))
    with pytest.raises(RuntimeError) as error:
        transport.complete([{"role": "user", "content": "test"}])
    assert "private-test-key" not in str(error.value)
    assert transport.count == 1


def test_persistent_connection_failure_stops_after_three_attempts(tmp_path, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)
    transport, _ = setup_transport(tmp_path, monkeypatch, handler)
    with pytest.raises(RuntimeError):
        transport.complete([{"role": "user", "content": "test"}])
    assert transport.count == 3


@pytest.mark.parametrize("cap", [None, 65536])
def test_provider_output_policy_and_max_reasoning_reach_wire(tmp_path, monkeypatch, cap):
    requests = []
    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=payload({"role": "assistant", "content": "ok"}))
    transport, store = setup_transport(tmp_path, monkeypatch, handler, llm_settings={
        "reasoning_effort": "max", "max_completion_tokens": cap, "timeout_seconds": 1800})
    transport.complete([{"role": "user", "content": "test"}])
    assert requests[0]["reasoning_effort"] == "max"
    assert requests[0].get("max_completion_tokens") == cap
    assert ("max_completion_tokens" in requests[0]) is (cap is not None)
    assert "max_tokens" not in requests[0]
    assert transport.settings.timeout_seconds == 1800
    assert "private-test-key" not in "".join(p.read_text() for p in (store.root/"session/calls").glob("*.json"))
