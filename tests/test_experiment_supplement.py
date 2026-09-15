import json
from pathlib import Path

import pytest

from faircompressagent.experiments.protocol import ExperimentConfig, file_hash, grid
from faircompressagent.experiments.store import RunStore
from faircompressagent.experiments.supplement import SupplementConfig, SupplementStore, initialize, _immutable
from faircompressagent.experiments.supplement_report import token_rows, token_summary


def test_token_accounting_preserves_missing_usage_and_inconsistent_metadata(tmp_path):
    config = ExperimentConfig(dataset_dir=tmp_path, checkpoint=tmp_path/"base.pt", output_dir=tmp_path/"run", env_file=tmp_path/".env")
    store = RunStore(config)
    store.save("search/agent-U-11/calls/a.json", {"status": "completed", "seconds": 10,
        "request": {"reasoning_effort": "max", "max_completion_tokens": 65536},
        "response": {"model": "unit-only", "choices": [{"finish_reason": "length"}],
            "usage": {"completion_tokens": 65536, "completion_tokens_details": {"reasoning_tokens": 65537}}}})
    store.save("search/agent-U-11/calls/b.json", {"status": "api_error", "http_status": 503})
    rows = token_rows(store)
    summary = token_summary(rows)
    assert rows[1]["completion_tokens"] is None
    assert summary["maximum_completion_tokens"] == 65536
    assert summary["responses_with_usage"] == 1
    assert summary["completion_limit_hits"] == 1
    assert summary["api_or_protocol_errors"] == 1
    assert summary["reasoning_metadata_inconsistencies"] == 1
    assert token_summary([])["maximum_completion_tokens"] is None


def test_combined_budget_and_source_gpu_serialization(tmp_path):
    config = SupplementConfig(dataset_dir=tmp_path, checkpoint=tmp_path/"base.pt", output_dir=tmp_path/"new", env_file=tmp_path/".env",
        source_run=tmp_path/"old", freeze_utc="2099-01-01T00:00:00+00:00", model_budget_seconds=100)
    source_config = config.model_copy(update={"output_dir": config.source_run})
    source = RunStore(source_config)
    source.save("ledger/previous.json", {"started_unix": 0, "seconds": 70, "status": "completed"})
    store = SupplementStore(config)
    store.save("ledger/new.json", {"started_unix": 0, "seconds": 20, "status": "completed"})
    assert store.used_seconds() == 90
    store.check_budget()
    with pytest.raises(RuntimeError, match="budget"):
        store.check_budget(reserve_seconds=11)
    (source.root / "gpu.lock").write_text("test-fixture")
    with pytest.raises(RuntimeError, match="serial"):
        with store.model_job("fixture"):
            pass


@pytest.mark.parametrize("model_id", ["test-model", "another-test-model"])
def test_supplement_reuses_only_hashed_bank_and_reference_results(tmp_path, monkeypatch, model_id):
    from faircompressagent.experiments import runner
    source = tmp_path/"original"
    original = ExperimentConfig(dataset_dir=tmp_path, checkpoint=tmp_path/"base.pt", output_dir=source, env_file=tmp_path/".env")
    old_store = RunStore(original)
    old_protocol = {"config": original.model_dump(mode="json", exclude={"llm"}), "checkpoint_sha256": "fixture-checkpoint", "manifest_sha256": {}}
    old_store.save("protocol.json", old_protocol)
    old_store.save("frozen.json", {"status": "frozen", "recipes": [r.public() for r in grid()],
        "implementation_sha256": {"engine.py": file_hash(Path(runner.__file__).with_name("engine.py"))}})
    old_store.save("bank-index/P-fixture.json", {"kind": "unit-test-only", "hidden": "Never send this field to a controller."})
    for profile in ("U", "F"):
        for seed in original.search_seeds:
            for controller in ("random", "tpe"):
                old_store.save(f"search/{controller}-{profile}-{seed}/result.json", {"controller": controller, "profile": profile, "seed": seed, "status": "completed"})
    config = SupplementConfig(**original.model_dump(exclude={"output_dir", "llm"}), source_run=source, output_dir=tmp_path/"supplement",
        llm={"reasoning_effort": "max", "max_completion_tokens": 65536})
    store = SupplementStore(config)
    store.save("preflight/model-metadata.json", {"requested_model": model_id, "metadata": {
        "id": model_id, "max_output_length": 65536, "reasoning_parameters": {"efforts": ["low", "high", "max"]}}})
    def fake_initialize(cfg, target):
        target.save("protocol.json", {**old_protocol, "config": cfg.model_dump(mode="json")})
    monkeypatch.setattr(runner, "initialize", fake_initialize)
    before = {p.relative_to(source): file_hash(p) for p in source.rglob("*.json")}
    assert initialize(config, store)["reused_candidates"] == 1
    assert initialize(config, store)["reused_candidates"] == 1
    assert before == {p.relative_to(source): file_hash(p) for p in source.rglob("*.json")}
    assert not list((store.root/"search").glob("oneshot-*"))
    record = store.load("search/random-U-11/result.json")
    assert record["supplement_provenance"]["kind"] == "reused_reference"
    with pytest.raises(ValueError, match="Frozen"):
        _immutable(store, "bank-index/P-fixture.json", {"changed": True})
    metadata = store.load("preflight/model-metadata.json")
    metadata["metadata"]["id"] = "mismatched-model"
    store.save("preflight/model-metadata.json", metadata)
    with pytest.raises(ValueError, match="requested model"):
        initialize(config, store)
    metadata["metadata"]["id"] = model_id
    store.save("preflight/model-metadata.json", metadata)
    config.llm.max_completion_tokens = 8192
    with pytest.raises(ValueError, match="provider maximum"):
        initialize(config, store)


def test_legacy_initialization_keeps_protocol_bytes(tmp_path):
    from faircompressagent.experiments.runner import initialize as initialize_run
    checkpoint = tmp_path/"base.pt"
    checkpoint.write_bytes(b"unit-test-only")
    for name in ("train_score.csv", "all_val.csv"):
        (tmp_path/name).write_text("unit-test-only", encoding="utf-8")
    config = ExperimentConfig(dataset_dir=tmp_path, checkpoint=checkpoint, output_dir=tmp_path/"run", env_file=tmp_path/".env")
    store = RunStore(config)
    old = {"config": config.model_dump(mode="json", exclude={"llm"}), "checkpoint_sha256": file_hash(checkpoint),
        "manifest_sha256": {name: file_hash(tmp_path/name) for name in ("train_score.csv", "all_val.csv")}}
    store.save("protocol.json", old)
    before = (store.root/"protocol.json").read_bytes()
    assert initialize_run(config, store) == old
    assert before == (store.root/"protocol.json").read_bytes()
    config.llm.reasoning_effort = "max"
    with pytest.raises(ValueError, match="config changed"):
        initialize_run(config, store)
