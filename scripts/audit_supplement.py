"""Audit supplementary artifacts without revealing credentials or model reasoning."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from faircompressagent.experiments.protocol import file_hash, initial_ids
from faircompressagent.experiments.store import load_credentials, read_json
from faircompressagent.experiments.supplement import SupplementConfig, SupplementStore
from faircompressagent.experiments.supplement_report import token_rows, token_summary
from faircompressagent.metrics import calculate_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/supplement-max-provider.json")
    args = parser.parse_args()
    config = SupplementConfig.read(args.config)
    store = SupplementStore(config)
    frozen = store.load("supplement-frozen.json")
    for relative, expected in frozen["source_artifact_sha256"].items():
        assert file_hash(config.source_run / relative) == expected, relative
    root = Path(__file__).resolve().parents[1]
    source_hashes = store.load("source-snapshot.json")["sha256"]
    for relative, expected in source_hashes.items():
        assert file_hash(root / relative) == expected, relative
    with zipfile.ZipFile(store.root / "source-snapshot.zip") as archive:
        assert set(archive.namelist()) == set(source_hashes)
        for relative, expected in source_hashes.items():
            assert hashlib.sha256(archive.read(relative)).hexdigest() == expected, relative
    candidates = {p.stem: read_json(p) for p in (store.root / "bank-index").glob("*.json")}
    sessions = list((store.root / "search").glob("*/result.json"))
    assert len(sessions) == 24
    for path in sessions:
        state = read_json(path)
        ids = [r["candidate_id"] for r in state["observations"]]
        assert ids[:3] == initial_ids() and len(ids) == len(set(ids)) <= 12
        total = 0.
        for observation in state["observations"]:
            bank = candidates[observation["candidate_id"]]
            assert observation["metrics"] == bank["metrics"]
            assert observation["cost"] == bank["cost"]
            assert observation["model_seconds"] == bank["model_seconds"]
            total += observation["model_seconds"]
            assert abs(total - observation["cumulative_model_seconds"]) < 1e-8
        assert abs(total - state["charged_model_seconds"]) < 1e-8
        if state["controller"] == "oneshot" and state["status"] == "completed":
            order = read_json(path.parent / "order.json")["candidate_ids"]
            assert ids[3:] == order
        if state["controller"] in {"oneshot", "agent"}:
            calls = list((path.parent / "calls").glob("*.json"))
            assert len(calls) <= config.session_api_requests

    calls = token_rows(store)
    for row in calls:
        assert row["reasoning_effort"] == "max"
        assert row["max_completion_tokens"] == 65536
    # Only output a count; never print the loaded key or matching file contents.
    _, _, key = load_credentials(config, store)
    public = root / "docs/results" / store.root.name
    scanned = 0
    for directory in (store.root, public):
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".md", ".csv", ".tex"}:
                assert key not in path.read_text(encoding="utf-8"), f"Credential found in {path.relative_to(directory)}"
                scanned += 1
    key = None

    verified_models = 0
    for path in (store.root / "online").glob("*/executions/seed-*/*/result.json"):
        result = read_json(path)
        assert result["status"] == "completed"
        assert file_hash(path.parent / "model.pt") == result["checkpoint_sha256"]
        with (path.parent / "validation-predictions.csv").open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        assert len(predictions) == 3306
        metrics = calculate_metrics(np.array([int(r["target"]) for r in predictions]),
            np.array([int(r["prediction"]) for r in predictions]), np.array([int(r["group"]) for r in predictions]), 114)
        for name in ("p_avg", "eopp1"):
            assert abs(metrics[name] - result["metrics"][name]) < 1e-12
        verified_models += 1
    provenance_records = 0
    for directory in ("replication", "test"):
        for path in (store.root / directory).rglob("*.json"):
            value = read_json(path)
            if not isinstance(value, dict) or "supplement_provenance" not in value:
                continue
            provenance = value["supplement_provenance"]
            assert file_hash(config.source_run / provenance["relative_path"]) == provenance["sha256"]
            provenance_records += 1
    assert store.used_seconds() < config.model_budget_seconds
    assert not (store.root / "gpu.lock").exists()
    stats = token_summary(calls)
    assert read_json(public / "token-usage.json")["all_supplement_requests"] == stats
    with (public / "controller-sessions.csv").open(encoding="utf-8", newline="") as stream:
        published_sessions = list(csv.DictReader(stream))
    assert len(published_sessions) == len(sessions)
    for row in published_sessions:
        state = read_json(store.root / f"search/{row['controller']}-{row['profile']}-{row['search_seed']}/result.json")
        assert row["session_status"] == state["status"]
        assert int(row["distinct_evaluations"]) == len(state["observations"])
        candidate = next(r for r in state["observations"] if r["candidate_id"] == row["candidate_id"])
        for name in ("p_avg", "eopp1"):
            assert abs(float(row[name]) - candidate["metrics"][name]) < 1e-12
    online_acceptance = []
    for path in sorted((store.root / "online").glob("*/result.json")):
        state = read_json(path)
        assert state["status"] == "completed"
        assert len(state["observations"]) <= config.online_candidates
        assert len(list((path.parent / "calls").glob("*.json"))) <= config.session_api_requests
        records = [read_json(p) for p in (path.parent / "tools").glob("*.json")]
        required = {"update_requirements", "write_note", "read_note", "export_report"}
        assert required <= {r["tool"] for r in records if r["status"] == "completed"}
        expected = 0.02 if state["profile"] == "U" else 0.19
        field = "max_p_avg_drop" if state["profile"] == "U" else "max_eopp1"
        assert state["bounds"][field] == expected
        online_acceptance.append(state["profile"])
    assert online_acceptance == ["F", "U"]
    live_resume = store.load("verification/live-resume.json")
    assert live_resume["status"] == "passed" and live_resume["api_and_ledger_records_unchanged"]
    regressions = []
    for path in sorted((store.root / "verification").glob("pytest-*.xml")):
        suite = ET.parse(path).getroot().find("testsuite")
        regressions.append({"record": path.name, **{k: int(suite.attrib.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}})
    environment = {k: v for k, v in store.load("environment.json").items() if k != "executable"}
    (public / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    probe_path = next((store.root / "preflight/full-catalogue/oneshot-U-11/calls").glob("*.json"))
    formal_path = next((store.root / "search/oneshot-U-11/calls").glob("*.json"))
    probe, formal = read_json(probe_path), read_json(formal_path)
    repeat_diagnostic = {"identical_request_json": probe["request"] == formal["request"],
        "probe_completion_tokens": probe["response"]["usage"]["completion_tokens"],
        "formal_completion_tokens": formal["response"]["usage"]["completion_tokens"],
        "probe_actual_model": probe["response"]["model"], "formal_actual_model": formal["response"]["model"],
        "interpretation": "The session seed does not establish identical hosted responses; the probe order was never evaluated."}
    result = {"status": "passed", "source_files_unchanged": len(frozen["source_artifact_sha256"]),
        "source_archive_matches_current_implementation": True, "verified_replay_sessions": len(sessions),
        "verified_fresh_online_models": verified_models, "verified_reuse_provenance_records": provenance_records,
        "credential_scanned_text_files": scanned, "credential_leaks": 0,
        "token_summary_matches_raw_records": True, "published_session_metrics_match": True,
        "verified_online_feedback_and_file_tools": online_acceptance,
        "live_resume_preserves_api_and_model_records": True, "regressions": regressions,
        "regression_note": "pytest-no-torch.xml records the initial stale installed-wheel collection failure; pytest-no-torch-installed.xml verifies the updated wheel.",
        "other_operating_system_execution": "Not run in this supplement.",
        "identical_request_diagnostic": repeat_diagnostic, **stats}
    store.save("verification/supplement-audit.json", result)
    (public / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
