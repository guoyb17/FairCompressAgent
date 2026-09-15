"""Verify a completed supplement resumes without new API or model work."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from faircompressagent.experiments.supplement import SupplementConfig
from faircompressagent.experiments.store import read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/supplement-max-provider.json")
    args = parser.parse_args()
    config = SupplementConfig.read(args.config)
    run = config.output_dir
    if read_json(run / "summary.json")["status"] != "complete":
        raise ValueError("Run this verification only after the supplement is complete.")

    def fingerprint():
        paths = sorted([*run.rglob("calls/*.json"), *(run / "ledger").glob("*.json")])
        return {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    before = fingerprint()
    arguments = ["-m", "faircompressagent", "experiment", "supplement", "--config", args.config, "--stage", "all"]
    process = subprocess.run([sys.executable, *arguments], text=True, encoding="utf-8", capture_output=True, timeout=120)
    after = fingerprint()
    result = {"status": "passed" if process.returncode == 0 and before == after else "failed",
              "command": "python " + " ".join(arguments),
              "exit_code": process.returncode, "api_and_ledger_records_unchanged": before == after,
              "api_request_records": sum("/calls/" in path for path in before),
              "model_job_records": sum(path.startswith("ledger/") for path in before)}
    public = Path(__file__).resolve().parents[1] / "docs/results" / run.name
    for destination in (run / "verification/live-resume.json", public / "live-resume.json"):
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise RuntimeError("Resume verification failed; inspect the saved run records.")


if __name__ == "__main__":
    main()
