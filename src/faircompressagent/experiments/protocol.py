"""Frozen experiment definitions. This module does not import Torch."""

from pathlib import Path
from typing import Literal
import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field


PROTOCOL_VERSION = "fca-exact-hessian-short-budget-v1"
BASELINE_P = 0.5140952596701333
BASELINE_D = 0.22508121741617435
BASELINE_BYTES = 181389256


class LLMSettings(BaseModel):
    """Explicit transport settings; legacy experiments retain their original defaults."""
    model_config = ConfigDict(extra="forbid")
    temperature: float = 0.2
    reasoning_effort: Literal["low", "medium", "high", "max"] | None = None
    max_completion_tokens: int | None = Field(default=8192, gt=0)
    timeout_seconds: float = Field(default=180, gt=0)

    def request_parameters(self):
        return self.model_dump(exclude={"timeout_seconds"}, exclude_none=True)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_dir: Path
    checkpoint: Path
    output_dir: Path
    env_file: Path
    freeze_utc: str = "2026-09-13T22:00:00+00:00"
    model_budget_seconds: float = 24 * 3600
    scoring_per_group: int = 256
    scoring_batch: int = 4
    batch_size: int = 64
    workers: int = 0
    learning_rate: float = 0.001
    momentum: float = 0.9
    cpu_threads: int = 8
    device: Literal["auto", "cpu", "cuda"] = "auto"
    bank_seed: int = 4242
    search_seeds: list[int] = [11, 22, 33]
    replication_seeds: list[int] = [4243, 4244]
    test_manifest: str = "all_test.csv"
    session_candidates: int = 12
    session_model_seconds: float = 7200
    session_api_requests: int = 24
    online_candidates: int = 6
    llm: LLMSettings = Field(default_factory=LLMSettings)

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        config = cls.model_validate_json(path.read_text(encoding="utf-8-sig"))
        for name in ("dataset_dir", "checkpoint", "output_dir", "env_file"):
            value = getattr(config, name).expanduser()
            setattr(config, name, value.resolve() if value.is_absolute() else (path.parent / value).resolve())
        return config


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    method: Literal["P", "Q", "L", "PQ", "LQ"]
    layers: Literal["A", "B"]
    strength: Literal["mild", "strong"]
    beta: Literal[5 / 9, 1.0]

    @property
    def id(self):
        return f"{self.method}-{self.layers}-{self.strength}-b{'5of9' if self.beta == 5/9 else '1'}"

    @property
    def targets(self):
        return ["classifier.3"] if self.layers == "A" else ["classifier.0", "classifier.3"]

    @property
    def fraction(self):
        return 0.1 if self.strength == "mild" else 0.3

    @property
    def rank(self):
        return 1024 if self.strength == "mild" else 512

    def public(self):
        return {"id": self.id, **self.model_dump(), "target_layers": self.targets,
                "fraction": self.fraction, "rank": self.rank if "L" in self.method else None,
                "recovery_epochs": 2, "score": "exact diagonal Hessian, Light - beta * Dark"}


def grid(betas=(5/9, 1.0), methods=("P", "Q", "L", "PQ", "LQ")):
    return [Recipe(method=m, layers=l, strength=s, beta=b)
            for m in methods for l in ("A", "B") for s in ("mild", "strong") for b in betas]


def initial_ids():
    return [Recipe(method=m, layers="A", strength="mild", beta=5/9).id for m in ("P", "Q", "L")]


def requirements(profile):
    return {"profile": profile, "max_p_avg_drop": 0.01 if profile == "U" else 0.03,
            "max_eopp1": BASELINE_D if profile == "U" else 0.20,
            "max_storage_ratio": None if profile == "U" else 0.80}


def assessment(metrics, cost, bounds):
    loss = BASELINE_P - metrics["p_avg"]
    ratio = cost["inference_bytes"] / BASELINE_BYTES
    violations = {"utility": max(0., (loss - bounds["max_p_avg_drop"]) / bounds["max_p_avg_drop"]),
                  "fairness": max(0., (metrics["eopp1"] - bounds["max_eopp1"]) / bounds["max_eopp1"])}
    if bounds.get("max_storage_ratio") is not None:
        cap = bounds["max_storage_ratio"]
        violations["storage"] = max(0., (ratio - cap) / cap)
    return {"feasible": not any(violations.values()), "violation": sum(violations.values()),
            "violations": violations, "p_avg_drop": loss, "storage_ratio": ratio}


def choose(observations, bounds):
    measured = [r for r in observations if r.get("status") == "completed"]
    feasible = [r for r in measured if assessment(r["metrics"], r["cost"], bounds)["feasible"]]
    if feasible:
        result = min(feasible, key=lambda r: (r["cost"]["inference_bytes"], -r["metrics"]["p_avg"], r["metrics"]["eopp1"], r["candidate_id"]))
        return {"status": "feasible", "candidate_id": result["candidate_id"], **assessment(result["metrics"], result["cost"], bounds)}
    if measured:
        result = min(measured, key=lambda r: (assessment(r["metrics"], r["cost"], bounds)["violation"], r["candidate_id"]))
        return {"status": "no_feasible_candidate", "candidate_id": None, "least_violating_id": result["candidate_id"],
                **assessment(result["metrics"], result["cost"], bounds)}
    return {"status": "no_completed_candidate", "candidate_id": None}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()
