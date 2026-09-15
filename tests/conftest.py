import numpy as np
import pytest

from faircompressagent.metrics import calculate_metrics
from faircompressagent.schemas import (
    APISettings, Evidence, LayerProfile, Prediction, Preferences, SessionState, TaskSpec,
)
from faircompressagent.session import Session


@pytest.fixture
def evidence():
    targets = np.array([0, 0, 1, 0, 1, 1, 2])
    predictions = np.array([0, 1, 1, 0, 0, 1, 2])
    groups = np.array([0, 0, 0, 1, 1, 1, -1])
    return Evidence(
        train_samples=114, validation_samples=len(targets),
        class_names=[f"class-{i}" for i in range(114)],
        metrics=calculate_metrics(targets, predictions, groups, 114),
        layers=[
            LayerProfile(name="features.0", kind="Conv2d", weight_shape=[64, 3, 3, 3],
                         parameter_count=1792, nonzero_count=1792, parameter_bytes=7168),
            LayerProfile(name="classifier.0", kind="Linear", weight_shape=[16, 8],
                         parameter_count=144, nonzero_count=144, parameter_bytes=576),
        ],
        costs={"parameter_count": 1936, "nonzero_count": 1936, "parameter_bytes": 7744,
               "hardware_latency_ms": None, "hardware_energy_mj": None},
        evaluation={"wall_seconds": 2.0, "inference_loop_seconds": 1.0,
                    "device": "cpu", "batch_size": 64, "workers": 0},
        predictions=[
            Prediction(sample_id=f"private-image-{i}", target=int(t), prediction=int(p), group=int(g))
            for i, (t, p, g) in enumerate(zip(targets, predictions, groups, strict=True))
        ],
    )


@pytest.fixture
def session(tmp_path, evidence):
    state = SessionState(
        task=TaskSpec(dataset_dir=tmp_path / "private-data", checkpoint=tmp_path / "private-checkpoint"),
        api=APISettings(base_url="http://localhost:8000/v1", model="test-model"),
        preferences=Preferences(max_p_avg_drop=0.02, max_eopp1=0.15),
    )
    result = Session.create(tmp_path / "runs", state)
    result.save_baseline(evidence)
    return result


@pytest.fixture
def plan_dict():
    return {
        "action": "propose", "parent_candidate_id": "baseline",
        "steps": [{"method": "fairprune", "layers": ["features.0"],
                   "parameters": {"beta": 0.5, "target_fraction": 0.2, "stages": 2}}],
        "suggested_budget": {"accelerator_seconds": 60, "rationale": "Pilot budget; no measured runtime."},
        "rationale": "Profile identifies a supported layer; obtain curvature before ranking weights.",
        "evidence_ids": ["baseline.metrics", "baseline.layers"],
        "required_evidence": ["Training subset group curvature and recovery validation."],
    }


def completion(content):
    return {
        "id": "offline-completion", "object": "chat.completion", "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
