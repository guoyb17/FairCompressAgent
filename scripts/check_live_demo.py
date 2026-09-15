"""Live compatibility check of the original no-evaluation demo's real SDK tools."""
from faircompressagent.agent import AgentController
from faircompressagent.schemas import APISettings, SessionState
from faircompressagent.session import Session
from faircompressagent.experiments.protocol import ExperimentConfig
from faircompressagent.experiments.store import RunStore, load_credentials, read_json

if __name__ == "__main__":
    config = ExperimentConfig.read("configs/experiment.json")
    store = RunStore(config)
    base, model, key = load_credentials(config, store)
    session = Session.create(store.root / "preflight/demo", SessionState(api=APISettings(base_url=base, model=model)))
    session.save_demo()
    controller = AgentController(session, key)
    try:
        answer = controller.run("Read the actual bundled baseline and method catalogue. Write its P_avg and EOpp1 into a note named live-check.md, read the note back, and export the report. Do not evaluate a model or execute any compression.")
        records = [read_json(p) for p in (session.directory / "tools").glob("*.json")]
        required = {"read_baseline", "method_catalogue", "write_workspace_text", "read_workspace_text", "export_report"}
        observed = {r["tool"] for r in records if r["status"] == "completed"}
        if not required <= observed:
            raise ValueError("Live demo did not complete all requested tool operations.")
        result = {"status": "passed", "session": session.directory.relative_to(store.root).as_posix(),
                  "tools": sorted(observed), "answer": answer,
                  "scope": "Real hosted LLM plus actual local baseline/notes/report tools; no new model evaluation."}
        store.save("preflight/live-demo-result.json", result)
        print({"status": result["status"], "tools": result["tools"]})
    finally:
        controller.close()
