"""Offline transport tests exercise the real SDK loop; they are not live API acceptance."""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

from faircompressagent.agent import AgentController
from faircompressagent.domain import (
    DomainTools, EvaluateBaseline, LowRankCost, LRFPreview, PrunePreview, QuantizePreview,
    TextPath, UpdatePreferences, WriteText,
)
from faircompressagent.report import render_report
from faircompressagent.schemas import SessionState
from faircompressagent.session import Session


def answer(name, arguments):
    return {"id": "offline-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "tool-1", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(arguments) if not isinstance(arguments, str) else arguments}}],
            }}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def params(method):
    request = {"layers": ["classifier.0"], "rationale": "Inspect the largest eligible layer first.",
               "suggested_budget": {"accelerator_seconds": 60, "rationale": "Pilot proposal only."}}
    request["parameters"] = {
        "fairlrf": {"beta": 0.5, "rank": 4, "sparsity_fraction": 0.2, "retain_fraction": 0.5},
        "fairprune": {"beta": 0.5, "target_fraction": 0.3, "stages": 2},
        "fairquantize": {"beta": 0.5, "target_fraction": 0.5, "stages": 2, "recovery_steps": 5},
    }[method]
    return request


def controller(session, handler):
    return AgentController(session, "offline-private-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_sdk_tools_preview_feedback_files_and_report(session):
    q = {**params("fairquantize"), "parent_candidate_id": "preview-0001"}
    responses = iter([
        answer("read_baseline", {}), answer("method_catalogue", {}),
        answer("analyze_layers", {}), answer("preview_fairlrf", params("fairlrf")),
        answer("preview_fairquantize", q),
        answer("write_workspace_text", {"path": "discussion.md", "content": "Discuss factor scoring."}),
        answer("read_workspace_text", {"path": "discussion.md"}),
        answer("export_report", {}), answer("final_answer", {"answer": "Saved two execution previews and a report."}),
        answer("update_preferences", {"changes": {"max_p_avg_drop_pp": 2.5, "max_eopp1": 0.12},
                                       "source_quote": "Set the utility loss limit to 2.5 percentage points and the EOpp1 limit to 0.12."}),
        answer("compare_previews", {}), answer("final_answer", {"answer": "Updated explicit bounds; candidates remain unmeasured."}),
    ])
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(200, json=next(responses))

    agent = controller(session, handler)
    try:
        agent.run("Analyze and preview L then Q, write a note and export a report.")
        agent.run("Set the utility loss limit to 2.5 percentage points and the EOpp1 limit to 0.12.")
    finally:
        agent.close()
    assert len(sent) == 12
    assert any("Calling tools" in json.dumps(body) for body in sent[1:])
    assert session.state.preferences.max_p_avg_drop == 0.025
    assert session.state.preferences.max_eopp1 == 0.12
    assert session.state.previews[1].parent_candidate_id == "preview-0001"
    assert len(session.state.previews[1].steps) == 2
    assert session.state.previews[0].estimates["layers"][0]["factor_parameters"] == 112
    report = render_report(session)
    assert "2.5 percentage points" in report
    assert "Candidate P_avg, EOpp1, latency and energy: unmeasured" in report
    assert "Requirements have changed" in report
    assert len(session.turns()) == 2
    assert (session.directory / "work/discussion.md").read_text() == "Discuss factor scoring."
    for private in ("offline-private-key", "private-image", "private-data", "private-checkpoint", "confusion_matrix"):
        assert private not in json.dumps(sent)
    assert len(list((session.directory / "calls").glob("*.json"))) == 12


def test_sdk_bad_arguments_get_corrected(session):
    responses = iter([answer("estimate_low_rank_cost", {"layers": ["classifier.0"], "rank": 100}),
                      answer("estimate_low_rank_cost", {"layers": ["classifier.0"], "rank": 4}),
                      answer("final_answer", {"answer": "Structural cost estimated."})])
    agent = controller(session, lambda request: httpx.Response(200, json=next(responses)))
    try:
        assert agent.run("Estimate rank four costs.") == "Structural cost estimated."
    finally:
        agent.close()
    logs = [json.loads(p.read_text()) for p in sorted((session.directory / "tools").glob("*.json"))]
    assert [item["status"] for item in logs] == ["error", "completed"]


def test_step_cap_does_not_request_extra_final_answer(session):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=answer("method_catalogue", {}))

    agent = controller(session, handler)
    try:
        with pytest.raises(RuntimeError, match="12-step limit"):
            agent.run("Inspect methods.")
    finally:
        agent.close()
    assert len(calls) == 12
    assert session.turns()[0]["status"] == "step_limit"


def test_connection_failure_logged_and_not_retried(session):
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("offline-private-key", request=request)

    agent = controller(session, handler)
    try:
        with pytest.raises(RuntimeError, match="API request failed"):
            agent.run("Read baseline.")
    finally:
        agent.close()
    assert len(calls) == 1
    assert session.turns()[0]["status"] == "error"
    for path in session.directory.rglob("*.json"):
        assert "offline-private-key" not in path.read_text(encoding="utf-8")


def test_malformed_tool_json_is_a_clear_failed_turn(session):
    agent = controller(session, lambda request: httpx.Response(200, json=answer("preview_fairlrf", "not-json")))
    try:
        with pytest.raises(RuntimeError):
            agent.run("Preview LRF.")
    finally:
        agent.close()
    assert not session.state.previews
    assert session.turns()[0]["status"] in {"error", "step_limit"}


def test_resume_restores_context_without_sdk_objects(session):
    response = answer("final_answer", {"answer": "Discuss factor scoring next."})
    agent = controller(session, lambda request: httpx.Response(200, json=response))
    try:
        agent.run("Remember to discuss factor scoring.")
    finally:
        agent.close()
    restored = Session.load(session.directory)
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=answer("final_answer", {"answer": "Continuing the saved discussion."}))

    agent = controller(restored, handler)
    try:
        agent.run("Continue.")
    finally:
        agent.close()
    assert "Discuss factor scoring next" in json.dumps(sent)
    assert "client_kwargs" not in json.dumps(restored.turns())


def test_echoed_credentials_never_reach_tools_or_logs(session):
    responses = iter([
        answer("write_workspace_text", {"path": "note.md", "content": "offline-private-key"}),
        answer("final_answer", {"answer": "offline-private-key"}),
    ])
    agent = controller(session, lambda request: httpx.Response(200, json=next(responses)))
    try:
        assert agent.run("Write a note.") == "[REDACTED]"
    finally:
        agent.close()
    for path in session.directory.rglob("*"):
        if path.is_file():
            assert "offline-private-key" not in path.read_text(encoding="utf-8")


def test_preview_types_and_composition(session):
    domain = DomainTools(session)
    p = domain.preview("fairprune", PrunePreview(**params("fairprune")))
    q = domain.preview("fairquantize", QuantizePreview(**params("fairquantize"), parent_candidate_id=p["id"]))
    assert any("mask" in text for text in q["prerequisites"])
    assert q["status"] == "execution_preview"
    assert "metrics" not in q and "checkpoint" not in q
    with pytest.raises(ValueError, match="Unsupported method order"):
        domain.preview("fairlrf", LRFPreview(**params("fairlrf"), parent_candidate_id=q["id"]))
    with pytest.raises(ValueError):
        LRFPreview(**{**params("fairlrf"), "predicted_p_avg": 0.9})
    with pytest.raises(ValueError):
        domain.low_rank_cost(LowRankCost(layers=["features.0"], rank=4))


def test_vague_feedback_cannot_change_hard_bounds(session):
    domain = DomainTools(session, "Please prioritize fairness.")
    with pytest.raises(ValueError, match="numeric value"):
        domain.update_preferences(UpdatePreferences(changes={"max_eopp1": 0.1}, source_quote=domain.user_message))
    with pytest.raises(ValueError, match="explicit request"):
        domain.update_preferences(UpdatePreferences(changes={"max_eopp1": None}, source_quote=domain.user_message))
    assert session.state.preferences.max_eopp1 == 0.15
    domain.user_message = "Clear the EOpp1 bound."
    domain.update_preferences(UpdatePreferences(changes={"max_eopp1": None}, source_quote=domain.user_message))
    assert session.state.preferences.max_eopp1 is None


@pytest.mark.parametrize("path", ["../metrics.json", "..\\metrics.json", "/tmp/leak.md", "C:\\leak.md", ".env", "a.md:secret", "script.py"])
def test_text_boundary(session, path):
    with pytest.raises(ValueError):
        DomainTools(session).write_text(WriteText(path=path, content="forbidden"))


def test_unicode_paths_and_symlink_escape(session, tmp_path):
    domain = DomainTools(session)
    domain.write_text(WriteText(path="notes/review \N{SNOWMAN}.md", content="Hello\n\N{SNOWMAN}"))
    assert domain.read_text(TextPath(path="notes\\review \N{SNOWMAN}.md"))["content"] == "Hello\n\N{SNOWMAN}"
    outside = tmp_path / "outside.md"
    outside.write_text("outside")
    link = session.directory / "work/link.md"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This host does not permit unprivileged symlinks.")
    with pytest.raises(ValueError):
        domain.read_text(TextPath(path="link.md"))


def test_demo_archive_and_movable_resume(tmp_path):
    session = Session.create(tmp_path / "original", SessionState())
    session.save_demo()
    metrics = session.evidence().metrics
    assert session.evidence().validation_samples == 3306
    assert metrics["p_avg"] == 0.5140952596701333
    assert metrics["eopp1"] == 0.22508121741617435
    assert len(metrics["eopp1_class_ids"]) == 111
    assert not (session.directory / "predictions.csv").exists()
    assert "no new inference" in render_report(session)
    moved = tmp_path / "moved \N{SNOWMAN}"
    shutil.copytree(session.directory, moved)
    restored = Session.load(moved)
    assert restored.state.task is None
    assert restored.evidence().metrics == metrics
    assert restored.state.provenance["source_sha256"]["profile.json"].startswith("1368e0aa")


def test_help_demo_and_sdk_do_not_import_torch(tmp_path):
    command = '''
import builtins, sys
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchvision'}:
        raise RuntimeError('Unexpected import: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from faircompressagent.agent import AgentController
from faircompressagent.cli import main
main(['--demo', '--output-dir', sys.argv[1]])
'''
    result = subprocess.run([sys.executable, "-c", command, str(tmp_path)],
                            input="/status\n/report\n/quit\n", text=True, encoding="utf-8", capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "3,306" in result.stdout


def test_old_session_external_paths_stay_unresolved(session):
    path = session.directory / "session.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["schema_version"] = 1
    value["task"]["dataset_dir"] = "Z:/original-machine/data"
    value["task"]["checkpoint"] = "Z:/original-machine/weights.pth"
    path.write_text(json.dumps(value), encoding="utf-8")
    restored = Session.load(session.directory)
    assert "original-machine" in str(restored.state.task.dataset_dir)
    assert restored.evidence().metrics == session.evidence().metrics


def test_evaluation_errors_with_private_paths_stay_local(session, monkeypatch):
    def fail(task):
        raise ValueError("Missing private-image at /private-data/secret.jpg")
    monkeypatch.setitem(sys.modules, "faircompressagent.evaluation", SimpleNamespace(evaluate_baseline=fail))
    session.state.baseline_ready = False
    domain = DomainTools(session, "Run validation now.")
    with pytest.raises(ValueError, match="diagnostics/") as result:
        domain.evaluate(EvaluateBaseline(source_quote=domain.user_message))
    assert "private-image" not in str(result.value)
    diagnostic = next((session.directory / "diagnostics").glob("*.json"))
    assert "private-image" in diagnostic.read_text(encoding="utf-8")
