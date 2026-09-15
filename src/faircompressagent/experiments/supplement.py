"""Separate, resumable provider-maximum comparison using an immutable measured bank."""

from contextlib import contextmanager
from pathlib import Path
import json
import shutil
import time
import zipfile

from .protocol import ExperimentConfig, file_hash
from .store import RunStore, load_credentials, read_json


CONTROLLERS = ("oneshot", "agent")


class SupplementConfig(ExperimentConfig):
    source_run: Path

    @classmethod
    def read(cls, path):
        config = super().read(path)
        value = config.source_run.expanduser()
        config.source_run = value.resolve() if value.is_absolute() else (Path(path).resolve().parent / value).resolve()
        if config.source_run == config.output_dir:
            raise ValueError("A supplement must use a separate output directory.")
        return config


class SupplementStore(RunStore):
    """Charge new model work against the original global budget as well."""
    def source_seconds(self):
        return sum(r.get("seconds", max(0., time.time() - r["started_unix"]))
                   for r in (read_json(p) for p in (self.config.source_run / "ledger").glob("*.json")))

    def used_seconds(self):
        return super().used_seconds() + self.source_seconds()

    @contextmanager
    def model_job(self, label):
        if (self.config.source_run / "gpu.lock").exists():
            raise RuntimeError("The source experiment has an active model job; GPU jobs must remain serial.")
        with super().model_job(label) as record:
            yield record


def _immutable(store, relative, value):
    path = store.root / relative
    if path.exists():
        if read_json(path) != store.redact(value):
            raise ValueError(f"Frozen supplement artifact differs: {relative}.")
    else:
        store.save(relative, value)


def initialize(config, store):
    from .runner import initialize as initialize_run
    source = config.source_run
    original = read_json(source / "protocol.json")
    old = ExperimentConfig.model_validate(original["config"]).model_dump(mode="json")
    current = config.model_dump(mode="json", exclude={"source_run"})
    for key in old.keys() - {"llm", "output_dir", "env_file", "dataset_dir", "checkpoint"}:
        if old[key] != current[key]:
            raise ValueError(f"Supplement changed an unrelated scientific setting: {key}.")
    expected_engine = read_json(source / "frozen.json")["implementation_sha256"]["engine.py"]
    if file_hash(Path(__file__).with_name("engine.py")) != expected_engine:
        raise ValueError("The reused candidate bank and current model engine differ.")
    initialize_run(config, store)
    current_protocol = store.load("protocol.json")
    for key in ("checkpoint_sha256", "manifest_sha256"):
        if current_protocol[key] != original[key]:
            raise ValueError(f"Supplement input differs from the original: {key}.")

    metadata_path = store.root / "preflight/model-metadata.json"
    if not metadata_path.exists():
        from openai import OpenAI
        base, model, key = load_credentials(config, store)
        with OpenAI(base_url=base, api_key=key, timeout=60, max_retries=0) as client:
            items = client.models.list().model_dump(mode="json")["data"]
        store.save("preflight/model-metadata.json", {"retrieved_unix": time.time(), "endpoint": base,
            "requested_model": model, "metadata": next(item for item in items if item["id"] == model)})
    metadata = read_json(metadata_path)
    model_info = metadata["metadata"]
    if not metadata.get("requested_model") or model_info.get("id") != metadata["requested_model"]:
        raise ValueError("Model metadata does not match the requested model.")
    if config.llm.reasoning_effort != "max" or "max" not in model_info.get("reasoning_parameters", {}).get("efforts", []):
        raise ValueError("The provider must advertise the requested maximum reasoning effort.")
    if config.llm.max_completion_tokens != model_info["max_output_length"]:
        raise ValueError("Completion allowance must equal the recorded provider maximum.")

    hashes = {}
    for path in [source / "protocol.json", source / "frozen.json", *sorted((source / "bank-index").glob("*.json"))]:
        relative = path.relative_to(source).as_posix()
        hashes[relative] = file_hash(path)
        if relative != "protocol.json":
            _immutable(store, relative, read_json(path))
    for profile in ("U", "F"):
        for seed in config.search_seeds:
            for controller in ("random", "tpe"):
                relative = f"search/{controller}-{profile}-{seed}/result.json"
                path = source / relative
                state = read_json(path)
                if state["status"] != "completed":
                    raise ValueError("Only completed, unchanged random/TPE references can be reused.")
                hashes[relative] = file_hash(path)
                state["supplement_provenance"] = {"kind": "reused_reference", "source_run": source.name,
                    "relative_path": relative, "sha256": hashes[relative]}
                _immutable(store, relative, state)

    protocol = {"source_run": source.name, "source_artifact_sha256": hashes,
        "new_controllers": list(CONTROLLERS), "reused_controllers": ["random", "tpe"],
        "reasoning_effort": config.llm.reasoning_effort, "completion_tokens": config.llm.max_completion_tokens,
        "output_policy": "Explicitly equal to provider max_output_length; no additional lower client cap.",
        "provider_metadata_sha256": file_hash(metadata_path), "request_timeout_seconds": config.llm.timeout_seconds,
        "fixed_settings": {"temperature": config.llm.temperature, "search_seeds": config.search_seeds,
            "candidate_limit": config.session_candidates, "model_seconds_limit": config.session_model_seconds,
            "api_requests_per_session": config.session_api_requests, "sdk_steps_per_round": 12},
        "scope": "12 new LLM replay sessions, seed-11 finalist verification, two fresh online cases; original records retained.",
        "decision_basis": "User authorized maximum reasoning and provider-maximum output after the original truncation incident; not selected using controller quality.",
        "confounds": "Reasoning policy, output allowance and corrected one-shot instructions differ from the original; this is not an isolated output-cap ablation."}
    _immutable(store, "supplement-frozen.json", protocol)
    _immutable(store, "source-protocol.json", original)
    return {"status": "initialized", "provider_output_maximum": model_info["max_output_length"],
            "reasoning_effort": config.llm.reasoning_effort, "reused_candidates": len(list((store.root / "bank-index").glob("*.json")))}


def preflight(config, store):
    from .llm import preflight as direct, preflight_sdk
    from .search import SearchSession, oneshot_controller
    for name, function in (("api", direct), ("sdk", preflight_sdk)):
        path = store.root / f"preflight/{name}-result.json"
        if not path.exists():
            function(config, store)
        if read_json(path)["status"] != "passed":
            raise ValueError(f"Supplement {name} preflight did not pass.")
    ref = "preflight/full-catalogue-result.json"
    if (store.root / ref).exists():
        return store.load(ref)
    session = SearchSession(config, store, "oneshot", "U", 11, namespace="preflight/full-catalogue")
    session.initial()
    order = oneshot_controller(session, plan_only=True)
    if len(session.state["observations"]) != 3:
        raise ValueError("The format probe must not query any proposed candidate.")
    result = {"status": "passed", "proposed_order_count": len(order["candidate_ids"]),
        "observations": 3, "order_evaluated": False, "purpose": "Full-size planning format and transport acceptance only."}
    store.save(ref, result)
    return result


def freeze_source(store):
    root = Path(__file__).resolve().parents[3]
    files = [root / "pyproject.toml", *sorted((root / "src/faircompressagent").rglob("*.py"))]
    hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in files}
    _immutable(store, "source-snapshot.json", {"sha256": hashes, "archive": "source-snapshot.zip"})
    archive = store.root / "source-snapshot.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
            for path in files:
                target.write(path, path.relative_to(root).as_posix())


def finalists(config, store):
    from .search import selected_seed11
    refs = [f"search/{c}-{p}-11/result.json" for p in ("U", "F") for c in ("random", "tpe", *CONTROLLERS)]
    if any(not (store.root / ref).exists() for ref in refs):
        raise ValueError("All search-seed-11 sessions must finish before freezing finalists.")
    value = {"rule": "Search seed 11 only; least-violating recipe if infeasible; deduplicate identical recipes.",
        "finalists": selected_seed11(store), "source_result_sha256": {r: file_hash(store.root / r) for r in refs},
        "test_policy": "Selection uses validation only; existing test values are not supplied to controllers or used for selection."}
    _immutable(store, "replication/frozen-finalists.json", value)
    return value["finalists"]


def replicate(config, store):
    from .engine import Engine
    from .runner import frozen_recipes
    chosen = finalists(config, store)
    recipes = {r.id: r for r in frozen_recipes(store)}
    engine = None
    records = []
    for candidate_id in sorted(chosen):
        for seed in config.replication_seeds:
            relative = f"replication/seed-{seed}/{candidate_id}/result.json"
            target, original = store.root / relative, config.source_run / relative
            if target.exists() and read_json(target)["status"] == "completed":
                record = read_json(target)
            elif original.exists() and read_json(original)["status"] == "completed":
                record = read_json(original)
                checkpoint = original.parent / "model.pt"
                if file_hash(checkpoint) != record["checkpoint_sha256"]:
                    raise ValueError("Reused replication checkpoint hash mismatch.")
                record["supplement_provenance"] = {"kind": "reused_measurement", "source_run": config.source_run.name,
                    "relative_path": relative, "sha256": file_hash(original)}
                store.save(relative, record)
            else:
                engine = engine or Engine(config, store)
                record = engine.candidate(recipes[candidate_id], seed, "replication")
            records.append({"candidate_id": candidate_id, "seed": seed, "status": record["status"],
                "reused": "supplement_provenance" in record})
    store.save("replication/summary.json", records)
    return records


def test(config, store):
    from .engine import Engine, base_model, reload_model, seed_all
    chosen = finalists(config, store)
    manifest_hash = file_hash(config.dataset_dir / config.test_manifest)
    original_test = read_json(config.source_run / "test/frozen-evaluation.json")
    if original_test["test_manifest_sha256"] != manifest_hash:
        raise ValueError("Test manifest differs from the original fixed partition.")
    _immutable(store, "test/frozen-evaluation.json", {"finalists": chosen, "test_manifest_sha256": manifest_hash,
        "selection_record_sha256": file_hash(store.root / "replication/frozen-finalists.json"),
        "reuse_policy": "Identical existing model/seed/test-split measurements may be reused with explicit provenance."})
    targets = [("baseline", None, file_hash(config.checkpoint))]
    for candidate_id in sorted(chosen):
        for seed in (config.bank_seed, *config.replication_seeds):
            if seed == config.bank_seed:
                record = store.load(f"bank-index/{candidate_id}.json")
                checkpoint = config.source_run / record["directory"] / "model.pt"
            else:
                relative = f"replication/seed-{seed}/{candidate_id}"
                record = store.load(f"{relative}/result.json")
                parent = config.source_run if "supplement_provenance" in record else store.root
                checkpoint = parent / relative / "model.pt"
            if file_hash(checkpoint) != record["checkpoint_sha256"]:
                raise ValueError("Finalist checkpoint hash mismatch before test.")
            targets.append((f"{candidate_id}-{seed}", checkpoint, record["checkpoint_sha256"]))
    engine = None
    records = []
    for label, checkpoint, model_hash in targets:
        relative = f"test/{label}/test.json"
        target, original = store.root / relative, config.source_run / relative
        if target.exists():
            records.append({"model": label, "resumed": True})
            continue
        if original.exists():
            result = read_json(original)
            result["supplement_provenance"] = {"kind": "reused_measurement", "source_run": config.source_run.name,
                "relative_path": relative, "sha256": file_hash(original), "checkpoint_sha256": model_hash,
                "test_manifest_sha256": manifest_hash}
            store.save(relative, result)
            records.append({"model": label, "reused": True})
        else:
            engine = engine or Engine(config, store)
            with store.model_job(f"test/{label}"):
                seed_all(config.bank_seed)
                model, constraints = (base_model(config.checkpoint), {}) if checkpoint is None else reload_model(checkpoint, config.checkpoint)
                engine.evaluate(model, "test", f"test/{label}", constraints)
                del model, constraints
            records.append({"model": label, "reused": False})
    store.save("test/summary.json", records)
    return records


def main(config_path, stage):
    config = SupplementConfig.read(config_path)
    store = SupplementStore(config)
    from . import search
    from .supplement_report import report
    try:
        if stage not in {"status", "report"}:
            initialize(config, store)
        def run(phase):
            if phase == "init":
                return {"status": "initialized"}
            if phase == "preflight":
                return preflight(config, store)
            if phase == "search":
                if store.load("preflight/full-catalogue-result.json")["status"] != "passed":
                    raise ValueError("A full-catalogue format preflight is required.")
                freeze_source(store)
                return search.search(config, store, controllers=CONTROLLERS)
            if phase == "replicate":
                return replicate(config, store)
            if phase == "online":
                return search.online(config, store)
            if phase == "test":
                return test(config, store)
            if phase == "report":
                return report(config, store)
            return {"search_results": len(list((store.root / "search").glob("*/result.json"))),
                "new_model_seconds": RunStore.used_seconds(store), "combined_model_seconds": store.used_seconds()}
        phases = ("preflight", "search", "replicate", "online", "test", "report") if stage == "all" else (stage,)
        for phase in phases:
            print(f"Supplement stage: {phase}", flush=True)
            print(json.dumps(run(phase), ensure_ascii=True), flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        print(store.redact(f"Supplement stopped: {error}"), flush=True)
        return 1
    return 0
