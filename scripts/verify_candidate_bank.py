"""Audit every measured bank entry against saved predictions and artifact hashes."""
import argparse
import csv
from pathlib import Path
import numpy as np

from faircompressagent.metrics import calculate_metrics
from faircompressagent.experiments.protocol import ExperimentConfig, BASELINE_BYTES, file_hash
from faircompressagent.experiments.runner import frozen_recipes
from faircompressagent.experiments.store import RunStore

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/experiment.json")
config = ExperimentConfig.read(parser.parse_args().config)
store = RunStore(config)
with (config.dataset_dir / "all_val.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
expected = [(r["md5hash"], int(r["low"]), -1 if int(r["fitzpatrick"]) == -1 else int(int(r["fitzpatrick"]) >= 4)) for r in rows]
verified = []
with store.model_job("verification/full-candidate-bank"):
    for recipe in frozen_recipes(store):
        record = store.load(f"bank-index/{recipe.id}.json")
        if record["status"] != "completed":
            raise ValueError(f"Incomplete candidate: {recipe.id}")
        directory = store.root / record["directory"]
        with (directory / "validation-predictions.csv").open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        actual = [(r["sample_id"], int(r["target"]), int(r["group"])) for r in predictions]
        if actual != expected:
            raise ValueError(f"Prediction rows disagree with the fixed validation manifest: {recipe.id}")
        metrics = calculate_metrics(np.array([x[1] for x in actual]), np.array([int(r["prediction"]) for r in predictions]),
                                    np.array([x[2] for x in actual]), 114)
        saved = store.load(f"{record['directory']}/validation.json")
        if metrics != saved["metrics"] or any(metrics[k] != record["metrics"][k] for k in ("p_avg", "eopp1", "unknown_group_samples")):
            raise ValueError(f"Metric records disagree: {recipe.id}")
        expected_bytes = BASELINE_BYTES
        if "L" in recipe.method:
            for name in recipe.targets:
                inputs, outputs = (4608, 4096) if name == "classifier.0" else (4096, 4096)
                expected_bytes += 4 * (recipe.rank * (inputs + outputs) - inputs * outputs)
        if record["cost"]["inference_bytes"] != expected_bytes:
            raise ValueError(f"Representation cost differs from the executable architecture: {recipe.id}")
        if sum(len(s["recovery_losses"]) for s in record["steps"]) != 2:
            raise ValueError(f"Incorrect recovery budget: {recipe.id}")
        if file_hash(directory / "model.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {recipe.id}")
        verified.append(recipe.id)
        if len(verified) % 10 == 0:
            print(f"Verified {len(verified)} candidates", flush=True)
result = {"status": "passed", "candidate_count": len(verified), "validation_rows_per_candidate": len(expected),
          "metrics_recomputed_from_predictions": True, "checkpoint_hashes_verified": True,
          "representation_bytes_verified": True, "two_recovery_epochs_each": True, "candidate_ids": verified}
store.save("verification/bank.json", result)
print({k: v for k, v in result.items() if k != "candidate_ids"})
