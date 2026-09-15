"""Resumable experiment phases and resource-based scope freezing."""

import importlib.metadata
import platform
import sys
import time
from pathlib import Path

from .protocol import (BASELINE_P, BASELINE_D, BASELINE_BYTES, PROTOCOL_VERSION,
                       Recipe, grid, file_hash, digest)
from .store import read_json


def initialize(config, store):
    existing = store.root / "protocol.json"
    protocol = {"version": PROTOCOL_VERSION, "config": config.model_dump(mode="json"),
                "checkpoint_sha256": file_hash(config.checkpoint),
                "manifest_sha256": {name: file_hash(config.dataset_dir / name) for name in ("train_score.csv", "all_val.csv")},
                "training_provenance": "Author confirmed on 2026-09-12 that the initial checkpoint was trained only on the training set and test data were not used for model selection. Local manifest ID disjointness is additionally checked; historical training is not re-executed.",
                "recovery": "Uniform short-budget adaptation: two epochs per complete recipe, SGD 0.001 momentum 0.9 FP32; P/Q two increments; combinations one epoch after each operator.",
                "scoring": "Eval mode exact diagonal Hessian of mean cross entropy; per-group 256 training images; sample-weighted aggregation; Light - beta * Dark; quadratic score.",
                "storage": "Actual dense FP32 inference tensors. Sparsity and power-of-two values do not imply packed storage savings.",
                "arithmetic": "FP32 tensors and optimizer, no AMP; IEEE FP32 matrix multiplication; cuDNN TF32 enabled to match the accepted baseline; deterministic cuDNN selection.",
                "comparison": "Search replay on a real measured candidate bank; independent per-trajectory charged model costs."}
    if existing.is_file():
        old = read_json(existing)
        # Normalize omitted legacy defaults without rewriting the historical record.
        old_config = type(config).model_validate(old["config"]).model_dump(mode="json")
        if old["checkpoint_sha256"] != protocol["checkpoint_sha256"] or old["manifest_sha256"] != protocol["manifest_sha256"] or old_config != protocol["config"]:
            raise ValueError("Experiment inputs/config changed. Use a new output directory rather than silently resuming a different protocol.")
        return old
    store.save("protocol.json", protocol)
    packages = ("torch", "torchvision", "backpack-for-pytorch", "optuna", "smolagents", "openai", "numpy", "pydantic", "python-dotenv", "matplotlib")
    versions = {p: importlib.metadata.version(p) for p in packages}
    if platform.python_version() != "3.13.9" or versions["torch"].split("+")[0] != "2.9.0" or versions["torchvision"].split("+")[0] != "0.24.0" or versions["backpack-for-pytorch"] != "1.7.1" or versions["optuna"] != "4.9.0":
        raise ValueError("Runtime differs from the approved experiment versions.")
    import torch
    if torch.cuda.is_available() and torch.version.cuda != "13.0":
        raise ValueError("The approved CUDA runtime is 13.0.")
    store.save("environment.json", {"python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "executable": sys.executable})
    return protocol


def preflight_model(config, store):
    from .engine import Engine, base_model, seed_all, save_model, reload_model
    import torch
    saved = store.root / "preflight/model-result.json"
    if saved.is_file() and read_json(saved).get("status") == "passed":
        return read_json(saved)
    engine = Engine(config, store)
    for sample in engine.train:
        if not (engine.image_dir / f"{sample.sample_id}.jpg").is_file():
            raise FileNotFoundError(f"Missing training image: {sample.sample_id}")
    with store.model_job("preflight/baseline"):
        seed_all(config.bank_seed)
        model = base_model(config.checkpoint)
        attempt = len(list((store.root / "preflight").glob("baseline-attempt-*"))) + 1
        result = engine.evaluate(model, "validation", f"preflight/baseline-attempt-{attempt}")
        if abs(result["metrics"]["p_avg"] - BASELINE_P) > 1e-12 or abs(result["metrics"]["eopp1"] - BASELINE_D) > 1e-12 or result["cost"]["inference_bytes"] != BASELINE_BYTES:
            raise ValueError("Re-evaluated baseline differs from the accepted archive.")
        save_model(store.root / "preflight/roundtrip.pt", model, {}, Recipe(method="P", layers="A", strength="mild", beta=5/9), config.bank_seed)
        restored, _ = reload_model(store.root / "preflight/roundtrip.pt", config.checkpoint)
        x, _ = next(iter(engine.loader(engine.validation[:2])))
        with torch.no_grad():
            torch.testing.assert_close(model(x), restored(x), atol=0, rtol=0)
        # This temporary artifact is a verified copy; keep baseline identity and metrics.
        (store.root / "preflight/roundtrip.pt").unlink()
    summary = {"status": "passed", "p_avg": result["metrics"]["p_avg"], "eopp1": result["metrics"]["eopp1"],
               "samples": result["samples"], "inference_bytes": result["cost"]["inference_bytes"],
               "strict_checkpoint_roundtrip": True, "train_files_present": len(engine.train)}
    store.save("preflight/model-result.json", summary)
    return summary


def pilot(config, store):
    from .engine import Engine
    engine = Engine(config, store)
    recipes = [Recipe(method=m, layers="A" if m in ("P", "Q", "L") else "B",
                      strength="mild" if m in ("P", "Q", "L") else "strong", beta=5/9) for m in ("P", "Q", "L", "PQ", "LQ")]
    records = []
    for recipe in recipes:
        if sum(r.get("model_seconds", 0) for r in records) >= 7200:
            break
        print(f"Pilot {recipe.id}", flush=True)
        try:
            records.append(engine.candidate(recipe, config.bank_seed, "pilot"))
        except Exception as error:
            records.append({"candidate_id": recipe.id, "method": recipe.method, "status": "failed", "error": str(error)})
            print(f"Pilot failed: {error}", flush=True)
        store.save("pilot/results.json", records)
    verify_pilots(config, store)
    return records


def verify_pilots(config, store):
    """Verify actual saved representations; no predictions or masks are fabricated."""
    import torch
    from .engine import Engine, reload_model, representation, power_of_two
    saved = store.root / "preflight/pilot-artifacts.json"
    if saved.exists() and read_json(saved).get("status") == "passed":
        return read_json(saved)
    engine = Engine(config, store)
    records = []
    with store.model_job("preflight/pilot-artifact-verification"):
        inputs, _ = next(iter(engine.loader(engine.validation[:2])))
        for result in store.load("pilot/results.json"):
            if result["status"] != "completed":
                continue
            model, constraints = reload_model(store.root / result["directory"] / "model.pt", config.checkpoint)
            parameters = dict(model.named_parameters())
            for name, rule in constraints.items():
                if (rule["pruned"] & rule["quantized"]).any() or not torch.equal(parameters[name][rule["frozen"]], rule["values"][rule["frozen"]]):
                    raise ValueError("Saved model violates its pruning/quantization masks.")
                values = parameters[name][rule["quantized"]]
                if not torch.equal(values, power_of_two(values)):
                    raise ValueError("Saved quantized values are not power-of-two values.")
            if representation(model, constraints) != result["cost"]:
                raise ValueError("Reloaded representation cost differs from the measured record.")
            with torch.inference_mode():
                logits = model(inputs)
            if logits.shape != (2, 114) or not torch.isfinite(logits).all():
                raise ValueError("Reloaded model does not have a valid executable forward pass.")
            if "L" in result["recipe"]["method"]:
                for name in result["recipe"]["target_layers"]:
                    layer = model.get_submodule(name)
                    if list(layer._modules) != ["left", "right"]:
                        raise ValueError("Low-rank checkpoint must retain two actual Linear factors.")
                    x = torch.randn(2, layer.left.in_features)
                    with torch.inference_mode():
                        expected = torch.nn.functional.linear(x, layer.right.weight @ layer.left.weight, layer.right.bias)
                        torch.testing.assert_close(layer(x), expected, atol=2e-5, rtol=2e-4)
            records.append({"candidate_id": result["candidate_id"], "status": "passed"})
    result = {"status": "passed", "candidates": records}
    store.save("preflight/pilot-artifacts.json", result)
    return result


def freeze(config, store):
    if (store.root / "frozen.json").is_file():
        return store.load("frozen.json")
    for name in ("model-result.json", "api-result.json", "sdk-result.json", "pilot-artifacts.json"):
        if store.load(f"preflight/{name}").get("status") != "passed":
            raise ValueError(f"Cannot freeze before successful preflight: {name}.")
    results = store.load("pilot/results.json")
    successful = [r for r in results if r["status"] == "completed"]
    methods = [m for m in ("P", "Q", "L", "PQ", "LQ") if any(r["recipe"]["method"] == m for r in successful)]
    methods = [m for m in methods if all(single in methods for single in m)]
    if len([m for m in methods if len(m) == 1]) < 2 or not any(len(m) == 2 for m in methods):
        result = {"status": "system_case_only", "methods": methods, "reason": "Insufficient verified methods for a core controller comparison."}
        store.save("frozen.json", result)
        return result
    # Use costs only, never validation quality, to decide scope.
    cost_by_method = {m: max(r["model_seconds"] for r in successful if r["recipe"]["method"] == m) for m in methods}
    worst = max(cost_by_method.values()) * 1.7
    remaining = min(config.model_budget_seconds - store.used_seconds(),
                    __import__("datetime").datetime.fromisoformat(config.freeze_utc).timestamp() - time.time())
    reserved = (16 + 12) * worst + 2 * 3600
    full_estimate = 8 * sum(cost_by_method.values()) * 1.7
    betas = [5/9, 1.0] if remaining >= full_estimate + reserved else [5/9]
    recipes = grid(betas, methods)
    code = Path(__file__).parent
    result = {"status": "frozen", "frozen_unix": time.time(), "methods": methods, "betas": betas,
              "candidate_count": len(recipes), "recipes": [r.public() for r in recipes],
              "implementation_sha256": {p.name: file_hash(p) for p in code.glob("*.py")},
              "decision_basis": "Verified implementation and observed pilot costs only; no pilot quality metrics used.",
              "cost_by_method_seconds": cost_by_method, "conservative_multiplier": 1.7,
              "estimated_full_bank_seconds": full_estimate, "reserved_replication_online_final_seconds": reserved,
              "remaining_seconds_at_freeze": remaining}
    store.save("frozen.json", result)
    return result


def frozen_recipes(store):
    state = store.load("frozen.json")
    if state["status"] != "frozen":
        raise ValueError("Core comparison is not frozen and executable.")
    return [Recipe.model_validate({k: r[k] for k in ("method", "layers", "strength", "beta")}) for r in state["recipes"]]


def bank(config, store):
    from .engine import Engine
    engine = Engine(config, store)
    for recipe in frozen_recipes(store):
        pilot_path = store.root / f"pilot/seed-{config.bank_seed}/{recipe.id}/result.json"
        # Identical seed, input hashes and implementation: pilot evidence can enter the bank.
        result = read_json(pilot_path) if pilot_path.exists() else None
        if not result or result["status"] != "completed":
            try:
                result = engine.candidate(recipe, config.bank_seed)
            except Exception as error:
                print(f"Bank candidate failed: {recipe.id}: {error}", flush=True)
                result = store.load(f"bank/seed-{config.bank_seed}/{recipe.id}/result.json")
        store.save(f"bank-index/{recipe.id}.json", result)
    return {"indexed_candidates": len(list((store.root / "bank-index").glob("*.json")))}


def status(config, store):
    return {"model_hours_used": store.used_seconds() / 3600, "model_hours_limit": config.model_budget_seconds / 3600,
            "freeze_utc": config.freeze_utc, "gpu_lock": (store.root / "gpu.lock").exists(),
            "candidate_count": len(list((store.root / "bank-index").glob("*.json"))),
            "search_sessions": len(list((store.root / "search").glob("*/result.json"))),
            "ledger": [{k: r.get(k) for k in ("label", "status", "seconds")} for r in store.ledger()]}
