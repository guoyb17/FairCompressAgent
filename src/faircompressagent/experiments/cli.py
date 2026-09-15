"""Explicit, resumable experiment commands; normal CLI imports remain lightweight."""

import argparse
import json
from .protocol import ExperimentConfig
from .store import RunStore


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fca experiment", description="Run the approved, bounded FairCompressAgent experiments.")
    parser.add_argument("phase", choices=["init", "preflight-api", "preflight-model", "pilot", "freeze", "bank", "search", "replicate", "online", "test", "report", "all", "status", "supplement"])
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--stage", choices=["init", "preflight", "search", "replicate", "online", "test", "report", "all", "status"], default="all",
                        help="Stage of the separate provider-maximum supplementary experiment.")
    args = parser.parse_args(argv)
    if args.phase == "supplement":
        from .supplement import main as supplement_main
        return supplement_main(args.config, args.stage)
    config = ExperimentConfig.read(args.config)
    store = RunStore(config)
    from . import runner
    def run(phase):
        if phase == "init":
            runner.initialize(config, store)
            return {"status": "initialized", "output_dir": str(store.root)}
        if phase == "preflight-api":
            from .llm import preflight, preflight_sdk
            direct = store.load("preflight/api-result.json") if (store.root / "preflight/api-result.json").is_file() else preflight(config, store)
            sdk = store.load("preflight/sdk-result.json") if (store.root / "preflight/sdk-result.json").is_file() else preflight_sdk(config, store)
            return {"direct": direct, "sdk": sdk}
        if phase in {"search", "replicate", "online", "test"}:
            from . import search
            return getattr(search, phase)(config, store)
        if phase == "report":
            from .reporting import report
            return report(config, store)
        return getattr(runner, phase.replace("-", "_"))(config, store)
    try:
        if args.phase not in {"init", "all", "status", "report"}:
            runner.initialize(config, store)
        if args.phase == "all":
            for phase in ("init", "preflight-api", "preflight-model", "pilot", "freeze", "bank", "search", "replicate", "online", "test", "report"):
                print(f"Phase: {phase}", flush=True)
                result = run(phase)
                print(json.dumps(result if phase not in {"pilot", "freeze"} else {"phase": phase, "saved": True}, ensure_ascii=True), flush=True)
        else:
            result = run(args.phase)
            if args.phase in {"pilot", "freeze"}:
                result = {"phase": args.phase, "saved": True}
            print(json.dumps(result, ensure_ascii=True, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        print(store.redact(f"Experiment stopped: {error}"))
        return 1
    return 0
