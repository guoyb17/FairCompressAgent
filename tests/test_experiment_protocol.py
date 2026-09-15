import json
from pathlib import Path
import pytest

from faircompressagent.experiments.protocol import (
    ExperimentConfig, Recipe, BASELINE_P, BASELINE_D, BASELINE_BYTES, grid, requirements, assessment, choose, initial_ids,
)
from faircompressagent.experiments.store import RunStore, BudgetExhausted
from faircompressagent.experiments.search import SearchSession, CandidateRequest, WriteRequest, NoteRequest, UpdateRequest


@pytest.fixture
def experiment(tmp_path):
    config = ExperimentConfig(dataset_dir=tmp_path, checkpoint=tmp_path / "base.pt", output_dir=tmp_path / "run", env_file=tmp_path / ".env", freeze_utc="2099-01-01T00:00:00+00:00")
    store = RunStore(config)
    store.save("frozen.json", {"status": "frozen", "recipes": [r.public() for r in grid()]})
    for index, recipe in enumerate(grid()):
        store.save(f"bank-index/{recipe.id}.json", {"candidate_id": recipe.id, "status": "completed", "model_seconds": 120.,
            "metrics": {"p_avg": BASELINE_P - index * 0.0001, "eopp1": BASELINE_D - index * 0.001},
            "cost": {"inference_bytes": BASELINE_BYTES - index * 1000}, "secret_unqueried_detail": f"hidden-{index}"})
    return config, store


def test_grid_and_selection():
    assert len(grid()) == 40
    assert len(grid([5/9])) == 20
    assert len({r.id for r in grid()}) == 40
    assert all(i in {r.id for r in grid()} for i in initial_ids())
    assert assessment({"p_avg": BASELINE_P - 0.02, "eopp1": 0.1}, {"inference_bytes": BASELINE_BYTES}, requirements("U"))["violation"] > 0
    assert choose([], requirements("U"))["status"] == "no_completed_candidate"
    with pytest.raises(ValueError):
        Recipe(method="P", layers="A", strength="mild", beta=0.5)


def test_hidden_bank_independent_charges_and_resume(experiment):
    config, store = experiment
    a = SearchSession(config, store, "random", "U", 11)
    b = SearchSession(config, store, "random", "U", 22)
    context = json.dumps(a.context())
    assert "hidden-" not in context
    assert "model_seconds\": 120" not in context
    request = CandidateRequest(candidate_id=initial_ids()[0], rationale="test")
    a.evaluate(request)
    a.evaluate(request)
    b.evaluate(request)
    assert a.state["charged_model_seconds"] == b.state["charged_model_seconds"] == 120
    assert len(a.state["observations"]) == 1
    restored = SearchSession(config, store, "random", "U", 11)
    assert restored.state["observations"] == a.state["observations"]
    assert "hidden-" not in json.dumps(restored.context())


def test_budgets_hide_unfinished_metrics(experiment):
    config, store = experiment
    session = SearchSession(config, store, "random", "F", 33)
    session.state["model_seconds_limit"] = 60
    result = session.evaluate(CandidateRequest(candidate_id=initial_ids()[0], rationale="test"))
    assert result["status"] == "model_budget_exhausted"
    assert "metrics" not in result and "cost" not in result
    assert session.state["charged_model_seconds"] == 60
    assert not session.state["observations"]


@pytest.mark.parametrize("path", ["../state.json", "../../outside.md", "G:/secret.md", "C:\\secret.md", "/secret.md", "state.json", "a/../../../escape.md"])
def test_note_boundaries(experiment, path):
    config, store = experiment
    session = SearchSession(config, store, "agent", "U", 11)
    with pytest.raises(ValueError):
        session.note_path(path)


def test_preferences_notes_redaction_and_report(experiment):
    config, store = experiment
    store.secrets.append("unit-secret-key")
    session = SearchSession(config, store, "agent", "U", 11, online=True)
    quote = "Please change the maximum P_avg drop from 1 to 2 percentage points."
    request = UpdateRequest(max_p_avg_drop_pp=2, user_quote=quote)
    with pytest.raises(ValueError):
        session.update(request)
    session.current_feedback = quote
    assert session.update(request)["requirements"]["max_p_avg_drop"] == 0.02
    session.write_note(WriteRequest(path="notes \N{SNOWMAN}/discussion.md", content="API key unit-secret-key"))
    assert "unit-secret-key" not in session.read_note(NoteRequest(path="notes \N{SNOWMAN}/discussion.md"))["content"]
    session.export()
    text = (session.path / "report.md").read_text(encoding="utf-8")
    assert "2 percentage points" in text and f"{BASELINE_P:.10f}" in text
    store.save("redaction.json", {"api_key": "unit-secret-key", "nested": [{"text": "unit-secret-key"}]})
    assert "unit-secret-key" not in (store.root / "redaction.json").read_text()


def test_budget_ledger_includes_failure(experiment):
    config, store = experiment
    with pytest.raises(ValueError):
        with store.model_job("failed-small-job"):
            raise ValueError("intentional")
    assert store.ledger()[0]["status"] == "failed"
    assert store.used_seconds() >= 0
    assert not (store.root / "gpu.lock").exists()
    store.config.model_budget_seconds = 0
    with pytest.raises(BudgetExhausted):
        store.check_budget()


def test_failed_planner_is_not_successful_because_initialization_is_feasible(experiment):
    from faircompressagent.experiments.reporting import session_row
    config, store = experiment
    session = SearchSession(config, store, "oneshot", "U", 11)
    session.initial()
    session.finish("failed", ValueError("No valid plan within completion budget."))
    store.save(f"{session.directory}/calls/fixture.json", {"status": "completed", "seconds": 1.,
        "response": {"model": "fixture", "usage": {"completion_tokens": 8192},
                     "choices": [{"finish_reason": "length"}]}})
    row = session_row(session.state, session.path)
    assert row["feasible"] is True
    assert row["completed_with_feasible_selection"] is False
    assert row["completion_limit_hits"] == 1
    assert row["api_errors"] == 0


def test_tpe_and_random_complete_bounded_distinct_search(experiment):
    pytest.importorskip("optuna")
    from faircompressagent.experiments.search import tpe_controller, random_controller
    config, store = experiment
    for name, controller in [("random", random_controller), ("tpe", tpe_controller)]:
        session = SearchSession(config, store, name, "F", 11)
        session.initial()
        controller(session)
        ids = [r["candidate_id"] for r in session.state["observations"]]
        assert len(ids) == len(set(ids)) == 12
        assert ids[:3] == initial_ids()
        assert session.state["charged_model_seconds"] == 12 * 120


def test_actual_sdk_adapter_saves_tools_and_steps(experiment, monkeypatch):
    import httpx
    from openai import OpenAI
    from faircompressagent.experiments import llm
    from faircompressagent.experiments.search import agent_controller
    config, store = experiment
    monkeypatch.setattr(llm, "load_credentials", lambda *_: ("https://api.example.com/v1", "test-model", "test-only-key"))
    responses = iter([
        ("evaluate_candidate", {"candidate_id": initial_ids()[0], "rationale": "Offline fixture, not a scientific measurement."}),
        ("final_answer", {"answer": "Saved the fixture observation."}),
    ])
    def handler(request):
        name, args = next(responses)
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "reasoning_content": "fixture reason", "tool_calls": [{"id": "fixture-call", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    session = SearchSession(config, store, "agent", "U", 11)
    transport = llm.Transport(config, store, session.directory, 11)
    transport.client.close()
    transport.client = OpenAI(api_key="test-only-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert agent_controller(session, transport=transport) == "Saved the fixture observation."
    assert len(session.state["observations"]) == 1
    assert list((session.path / "steps").glob("*.json"))
    assert list((session.path / "tools").glob("*.json"))
    assert transport.count == 2


@pytest.mark.parametrize("correction_succeeds", [True, False])
def test_oneshot_json_correction_is_bounded_without_feedback(experiment, monkeypatch, correction_succeeds):
    from types import SimpleNamespace
    from faircompressagent.experiments import search as module
    config, store = experiment
    session = SearchSession(config, store, "oneshot", "U", 11)
    session.initial()
    ids = [i for i in session.recipes if i not in initial_ids()][:9]
    sent = []
    def complete(messages, **kwargs):
        sent.append(json.loads(json.dumps(messages)))
        args = json.dumps({"candidate_ids": ids, "rationale": "Offline fixed order."}) if correction_succeeds and len(sent) == 2 else "invalid-json"
        return {"choices": [{"message": {"tool_calls": [{"id": "order", "function": {"name": "submit_order", "arguments": args}}]}}]}
    monkeypatch.setattr(module, "Transport", lambda *args: SimpleNamespace(complete=complete, client=SimpleNamespace(close=lambda: None)))
    if correction_succeeds:
        module.oneshot_controller(session)
        assert len(session.state["observations"]) == 12
    else:
        with pytest.raises(ValueError):
            module.oneshot_controller(session)
        assert len(session.state["observations"]) == 3
    assert len(sent) == 2
    assert sent[0][1] == sent[1][1]  # Same initial evidence; no intermediate feedback.
    assert "submit_order" in sent[0][0]["content"]
    for unavailable in ("evaluate_candidate", "final_answer", "update_requirements", "export_report"):
        assert unavailable not in sent[0][0]["content"]


def test_finished_search_resume_does_not_call_api_or_rewrite_old_freeze(experiment, monkeypatch):
    from faircompressagent.experiments import search as module
    config, store = experiment
    for profile in ("U", "F"):
        for seed in config.search_seeds:
            for controller in ("random", "tpe", "oneshot", "agent"):
                session = SearchSession(config, store, controller, profile, seed)
                session.initial()
                session.finish()
    previous = {"legacy_fixture": "A different historical implementation."}
    store.save("controller-frozen.json", previous)
    def unavailable(*args):
        raise AssertionError("A completed replay must not call the API.")
    monkeypatch.setattr(module, "Transport", unavailable)
    assert module.search(config, store) == {"sessions": 24, "completed": 24, "resumed": True}
    assert store.load("controller-frozen.json") == previous


def test_online_accepts_quote_of_entire_actual_feedback_message(experiment, monkeypatch):
    from types import SimpleNamespace
    from faircompressagent.experiments import search as module
    config, store = experiment
    updates = []
    monkeypatch.setattr(module, "Transport", lambda *args: SimpleNamespace(client=SimpleNamespace(close=lambda: None)))
    def fake_agent(session, prompt, transport):
        if not session.state["observations"]:
            # Unit wiring fixture only: no model computation or endpoint call.
            session.online = False
            session.initial()
            session.online = True
            return "Fixture initialization."
        fields = {"max_p_avg_drop_pp": 2} if session.state["profile"] == "U" else {"max_eopp1": 0.19}
        updates.append(session.update(UpdateRequest(user_quote=prompt, **fields)))
        raise RuntimeError("The unit fixture intentionally stops after checking the update.")
    monkeypatch.setattr(module, "agent_controller", fake_agent)
    module.online(config, store)
    assert len(updates) == 2
    assert updates[0]["requirements"]["max_p_avg_drop"] == 0.02
    assert updates[1]["requirements"]["max_eopp1"] == 0.19
