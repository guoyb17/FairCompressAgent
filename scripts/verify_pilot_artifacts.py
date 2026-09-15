"""Verify actual pilot checkpoints before candidate-bank construction."""
from faircompressagent.experiments.protocol import ExperimentConfig
from faircompressagent.experiments.store import RunStore
from faircompressagent.experiments.runner import verify_pilots

if __name__ == "__main__":
    config = ExperimentConfig.read("configs/experiment.json")
    print(verify_pilots(config, RunStore(config)))
