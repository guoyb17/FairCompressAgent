"""Small shared data contracts; importing these never loads PyTorch."""

from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TaskSpec(Record):
    dataset_dir: Path
    checkpoint: Path
    dataset: Literal["fitzpatrick17k"] = "fitzpatrick17k"
    backbone: Literal["vgg11_112"] = "vgg11_112"
    num_classes: Literal[114] = 114
    batch_size: int = Field(default=64, ge=1)
    workers: int = Field(default=0, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "auto"

    @field_validator("dataset_dir", "checkpoint")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        # Resolve only at evaluation time: saved external paths may belong to another OS.
        return value


class Preferences(Record):
    max_p_avg_drop: float | None = Field(default=None, ge=0, le=1)
    max_eopp1: float | None = Field(default=None, ge=0, le=1)
    max_parameter_bytes: int | None = Field(default=None, gt=0)
    efficiency_goal: str = ""


class APISettings(Record):
    base_url: str = "https://api.openai.com/v1"
    model: str = Field(min_length=1)
    timeout_seconds: float = Field(default=60, gt=0)

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("Use an http(s) API base URL, including its /v1 path if needed.")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Keep credentials and query parameters out of the base URL.")
        return value

    @field_validator("model")
    @classmethod
    def nonempty_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Enter the model ID served by your endpoint.")
        return value


class LayerProfile(Record):
    name: str
    kind: str
    weight_shape: list[int]
    parameter_count: int
    nonzero_count: int
    parameter_bytes: int


class Prediction(Record):
    sample_id: str
    target: int
    prediction: int
    group: int


class Evidence(Record):
    schema_version: Literal[1] = 1
    candidate_id: Literal["baseline"] = "baseline"
    dataset: Literal["fitzpatrick17k"] = "fitzpatrick17k"
    backbone: Literal["vgg11_112"] = "vgg11_112"
    split: Literal["validation"] = "validation"
    fidelity: Literal["full_validation"] = "full_validation"
    num_classes: Literal[114] = 114
    input_shape: list[int] = [3, 112, 112]
    preprocessing: str = "RGB; bilinear shorter-side resize 128; center crop 112; tensor [0,1]"
    train_samples: int
    validation_samples: int
    class_names: list[str]
    architecture: str = ""
    metrics: dict[str, Any]
    layers: list[LayerProfile]
    costs: dict[str, Any]
    evaluation: dict[str, Any]
    predictions: list[Prediction] = Field(default_factory=list, exclude=True, repr=False)

    def for_planner(self) -> dict[str, Any]:
        # Confusion matrices, per-sample records and local paths stay local.
        groups = {
            key: {k: v for k, v in group.items() if k != "confusion_matrix"}
            for key, group in self.metrics["groups"].items()
        }
        overall = {
            k: v for k, v in self.metrics["overall"].items()
            if k != "confusion_matrix"
        }
        return {
            "evidence_ids": ["baseline.metrics", "baseline.layers", "baseline.costs"],
            "candidate_id": self.candidate_id,
            "dataset": self.dataset,
            "backbone": self.backbone,
            "split": self.split,
            "fidelity": self.fidelity,
            "num_classes": self.num_classes,
            "input_shape": self.input_shape,
            "preprocessing": self.preprocessing,
            "train_samples": self.train_samples,
            "validation_samples": self.validation_samples,
            "metrics": {
                "p_avg": self.metrics["p_avg"],
                "eopp1": self.metrics["eopp1"],
                "eopp1_class_ids": self.metrics["eopp1_class_ids"],
                "unknown_group_samples": self.metrics["unknown_group_samples"],
                "groups": groups,
                "overall": overall,
                "protocol": self.metrics["protocol"],
            },
            "layers": [layer.model_dump() for layer in self.layers],
            "costs": self.costs,
            "evaluation": self.evaluation,
        }


class PruneParameters(Record):
    beta: float = Field(ge=0, description="Group-curvature coefficient, not a user objective weight.")
    target_fraction: float = Field(gt=0, le=1, description="Final fraction of eligible weights to prune or quantize.")
    stages: int = Field(ge=1, description="Number of progressive selection and recovery stages.")


class QuantizeParameters(PruneParameters):
    recovery_steps: int = Field(ge=1)


class LRFParameters(Record):
    beta: float = Field(ge=0)
    rank: int = Field(ge=1)
    sparsity_fraction: float = Field(ge=0, le=1)
    retain_fraction: float = Field(ge=0, le=1, description="Preserve floor(retain_fraction * rank) leading factor components.")
    score: Literal["quadratic"] = "quadratic"


class PruneStep(Record):
    method: Literal["fairprune"]
    layers: list[str] = Field(min_length=1)
    parameters: PruneParameters


class QuantizeStep(Record):
    method: Literal["fairquantize"]
    layers: list[str] = Field(min_length=1)
    parameters: QuantizeParameters


class LRFStep(Record):
    method: Literal["fairlrf"]
    layers: list[str] = Field(min_length=1)
    parameters: LRFParameters


Step = Annotated[PruneStep | QuantizeStep | LRFStep, Field(discriminator="method")]


class SuggestedBudget(Record):
    accelerator_seconds: float | None = Field(default=None, gt=0)
    rationale: str = Field(min_length=1)


class Plan(Record):
    schema_version: Literal[1] = 1
    action: Literal["propose", "request_evidence", "stop"]
    parent_candidate_id: Literal["baseline"] = "baseline"
    steps: list[Step] = Field(default_factory=list)
    suggested_budget: SuggestedBudget
    rationale: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    required_evidence: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_action(self) -> "Plan":
        if self.action == "propose" and not self.steps:
            raise ValueError("A proposed recipe needs at least one compression step.")
        if self.action != "propose" and self.steps:
            raise ValueError("Only a proposed recipe can contain compression steps.")
        if self.action == "request_evidence" and not self.required_evidence:
            raise ValueError("Specify which additional evidence is needed.")
        return self


class PlanRecord(Record):
    plan: Plan
    preferences: Preferences
    feedback: list[str]
    call_id: int


class PreviewRecord(Record):
    id: str
    status: Literal["execution_preview"] = "execution_preview"
    parent_candidate_id: str
    steps: list[Step]
    suggested_budget: SuggestedBudget
    rationale: str
    evidence_ids: list[str]
    required_evidence: list[str]
    prerequisites: list[str]
    estimates: dict[str, Any] = Field(default_factory=dict)
    preferences: Preferences


class SessionState(Record):
    schema_version: Literal[1, 2] = 2
    task: TaskSpec | None = None
    api: APISettings | None = None
    preferences: Preferences = Field(default_factory=Preferences)
    mode: Literal["standard", "demo"] = "standard"
    provenance: dict[str, Any] = Field(default_factory=dict)
    baseline_ready: bool = False
    feedback: list[str] = Field(default_factory=list)
    plans: list[PlanRecord] = Field(default_factory=list)
    current_plan_index: int | None = None
    previews: list[PreviewRecord] = Field(default_factory=list)
    current_preview_id: str | None = None
