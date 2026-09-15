"""Atomic experiment artifacts and a conservative, persistent model-work ledger."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import time
import uuid

from ..session import write_json
from ..schemas import APISettings


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class BudgetExhausted(RuntimeError):
    pass


class RunStore:
    def __init__(self, config):
        self.config = config
        self.root = config.output_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.secrets = []
        self.local_deadline = None

    def redact(self, value):
        if isinstance(value, str):
            for secret in self.secrets:
                if secret:
                    value = value.replace(secret, "[REDACTED]")
            return re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", value)
        if isinstance(value, list):
            return [self.redact(v) for v in value]
        if isinstance(value, dict):
            return {k: "[REDACTED]" if k.lower() in {"api_key", "authorization", "fca_api_key", "openai_api_key"} else self.redact(v) for k, v in value.items()}
        return value

    def save(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, self.redact(value))
        return path

    def load(self, relative):
        return read_json(self.root / relative)

    def log(self, directory, value):
        relative = f"{directory}/{time.time_ns()}-{uuid.uuid4().hex[:6]}.json"
        self.save(relative, value)
        return relative

    def ledger(self):
        return [read_json(p) for p in sorted((self.root / "ledger").glob("*.json"))]

    def used_seconds(self):
        now = time.time()
        return sum(r.get("seconds", max(0, now - r["started_unix"])) for r in self.ledger())

    def check_budget(self, reserve_seconds=0):
        if self.local_deadline is not None and time.time() >= self.local_deadline:
            raise BudgetExhausted("The online session's model-time budget has been exhausted.")
        if datetime.now(timezone.utc) >= datetime.fromisoformat(self.config.freeze_utc):
            raise BudgetExhausted("The model-experiment freeze deadline has been reached.")
        if self.used_seconds() + reserve_seconds >= self.config.model_budget_seconds:
            raise BudgetExhausted("The global model-work budget has been exhausted.")

    @contextmanager
    def model_job(self, label):
        self.check_budget()
        lock = self.root / "gpu.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError("A model job is already running, or left gpu.lock after interruption. Inspect status before recovery.") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        record = {"label": label, "status": "running", "started_unix": time.time(),
                  "scope": "conservative occupied model-job wall time, including CPU preparation/SVD; not deployment latency"}
        ref = self.log("ledger", record)
        try:
            yield record
            record["status"] = "completed"
        except BaseException as error:
            record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            raise
        finally:
            record["seconds"] = time.time() - record["started_unix"]
            record["ended_unix"] = time.time()
            self.save(ref, record)
            lock.unlink(missing_ok=True)


def load_credentials(config, store):
    from dotenv import dotenv_values
    # This path is explicit; never walk parent directories for credentials.
    values = dotenv_values(config.env_file) if config.env_file.is_file() else {}
    def get(name):
        return os.environ.get(name, values.get(name))
    key = get("FCA_API_KEY") or get("OPENAI_API_KEY")
    base, model = get("FCA_BASE_URL"), get("FCA_MODEL")
    if not key or not base or not model:
        raise ValueError("Set FCA_API_KEY, FCA_BASE_URL and FCA_MODEL in the explicitly configured .env or process environment.")
    try:
        settings = APISettings(base_url=base, model=model)
    except ValueError:
        raise ValueError("Set a valid http(s) base URL without credentials, query parameters or fragments, and a nonempty model ID.") from None
    store.secrets.append(key)
    return settings.base_url, settings.model, key
