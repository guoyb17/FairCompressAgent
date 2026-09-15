"""Small JSON/CSV session store, with no API credentials in persisted state."""

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .schemas import Evidence, Plan, PlanRecord, SessionState


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class Session:
    def __init__(self, directory: Path, state: SessionState):
        self.directory = directory
        self.state = state
        self._secrets: list[str] = []

    @classmethod
    def create(cls, output_root: Path, state: SessionState) -> "Session":
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        directory = output_root.expanduser().resolve() / name
        directory.mkdir(parents=True)
        (directory / "calls").mkdir()
        session = cls(directory, state)
        session.register_environment_secrets()
        session.save()
        return session

    @classmethod
    def load(cls, directory: Path) -> "Session":
        directory = directory.expanduser().resolve()
        state = SessionState.model_validate_json((directory / "session.json").read_text(encoding="utf-8"))
        session = cls(directory, state)
        session.register_environment_secrets()
        return session

    def register_environment_secrets(self):
        for name in ("FCA_API_KEY", "OPENAI_API_KEY"):
            self.add_secret(os.getenv(name, ""))

    def add_secret(self, secret: str) -> None:
        if secret and secret not in self._secrets:
            self._secrets.append(secret)

    def redact(self, value):
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[REDACTED]")
            value = re.sub(r"(?i)\bBearer\s+[^\s\"']+", "Bearer [REDACTED]", value)
            return value
        if isinstance(value, dict):
            return {self.redact(key): self.redact(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [self.redact(item) for item in value]
        return value

    def save(self):
        self.state.schema_version = 2
        write_json(self.directory / "session.json", self.redact(self.state.model_dump(mode="json")))

    def save_demo(self):
        from importlib.resources import files

        source = json.loads(files("faircompressagent.resources").joinpath("baseline.json").read_text(encoding="utf-8"))
        evidence = Evidence.model_validate(source["evidence"])
        self.state.mode = "demo"
        self.state.provenance = source["provenance"]
        write_json(self.directory / "profile.json", evidence.model_dump(mode="json", exclude={"metrics"}))
        write_json(self.directory / "metrics.json", evidence.metrics)
        self.state.baseline_ready = True
        self.save()

    def write_record(self, folder: str, record: dict) -> str:
        directory = self.directory / folder
        directory.mkdir(exist_ok=True)
        path = directory / f"{len(list(directory.glob('*.json'))) + 1:04d}.json"
        write_json(path, self.redact(record))
        return path.relative_to(self.directory).as_posix()

    def turns(self) -> list[dict]:
        return [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted((self.directory / "turns").glob("*.json"))]

    def save_baseline(self, evidence: Evidence):
        if len(evidence.predictions) != evidence.validation_samples:
            raise ValueError("Cannot save a baseline without all validation predictions.")
        write_json(self.directory / "profile.json", evidence.model_dump(mode="json", exclude={"metrics"}))
        write_json(self.directory / "metrics.json", evidence.metrics)
        with (self.directory / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "target", "prediction", "group"])
            writer.writeheader()
            writer.writerows(prediction.model_dump() for prediction in evidence.predictions)
        self.state.baseline_ready = True
        self.save()

    def evidence(self) -> Evidence:
        if not self.state.baseline_ready:
            raise ValueError("This session has no completed baseline; choose baseline evaluation first.")
        profile = json.loads((self.directory / "profile.json").read_text(encoding="utf-8"))
        profile["metrics"] = json.loads((self.directory / "metrics.json").read_text(encoding="utf-8"))
        return Evidence.model_validate(profile)

    def start_call(self, kind: str, request: dict) -> tuple[int, dict]:
        numbers = [int(path.stem) for path in (self.directory / "calls").glob("*.json")]
        call_id = max(numbers, default=0) + 1
        record = {
            "id": call_id, "kind": kind,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "base_url": self.state.api.base_url if self.state.api else None,
            "request": request,
            "status": "started",
        }
        self.finish_call(call_id, record)
        return call_id, record

    def finish_call(self, call_id: int, record: dict):
        write_json(self.directory / "calls" / f"{call_id:04d}.json", self.redact(record))

    def accept_plan(self, plan: Plan, call_id: int):
        self.state.plans.append(PlanRecord(
            plan=plan, preferences=self.state.preferences.model_copy(deep=True),
            feedback=self.state.feedback.copy(), call_id=call_id,
        ))
        self.state.current_plan_index = len(self.state.plans) - 1
        self.save()

    @property
    def current_plan(self) -> PlanRecord | None:
        index = self.state.current_plan_index
        return self.state.plans[index] if index is not None else None
