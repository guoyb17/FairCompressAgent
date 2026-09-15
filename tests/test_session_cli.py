import csv
import getpass
import io
import subprocess
import sys

import pytest
from rich.console import Console

from faircompressagent import cli
from faircompressagent.report import export_report, render_report
from faircompressagent.schemas import APISettings, Plan
from faircompressagent.session import Session


def test_saved_baseline_report_and_resume_are_consistent(session, evidence, plan_dict):
    session.accept_plan(Plan.model_validate(plan_dict), 1)
    path = export_report(session)
    reloaded = Session.load(session.directory)
    assert reloaded.evidence().metrics == evidence.metrics
    assert reloaded.evidence().layers == evidence.layers
    assert reloaded.current_plan.plan == session.current_plan.plan
    assert reloaded.evidence().predictions == []  # No need to reload per-sample records for planning.
    with (session.directory / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == evidence.validation_samples
    assert rows[0]["sample_id"] == evidence.predictions[0].sample_id
    report = path.read_text(encoding="utf-8")
    for name in ("p_avg", "eopp1"):
        assert f"{evidence.metrics[name]:.6f}" in report
    assert "2/114 classes" in report
    assert "Hardware latency: unmeasured" in report
    assert plan_dict["rationale"] in report
    assert render_report(reloaded) == report


def test_requirements_edit_converts_percentage_points_and_disables(monkeypatch):
    answers = iter(["2.5", "0.12", "10", "Reduce parameter storage"])
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    console = Console(file=io.StringIO())
    prefs = cli.ask_preferences(console)
    assert prefs.max_p_avg_drop == 0.025
    assert prefs.max_eopp1 == 0.12
    assert prefs.max_parameter_bytes == 10 * 2**20
    answers = iter(["-", "-", "-", "-"])
    prefs = cli.ask_preferences(console, prefs)
    assert prefs.max_p_avg_drop is None
    assert prefs.max_eopp1 is None
    assert prefs.max_parameter_bytes is None
    assert prefs.efficiency_goal == ""


def test_invalid_bounds_reprompt(monkeypatch):
    answers = iter(["nan", "101", "-3", "2", "inf", "2", "0.1", "", ""])
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    prefs = cli.ask_preferences(Console(file=io.StringIO()))
    assert prefs.max_p_avg_drop == 0.02
    assert prefs.max_eopp1 == 0.1


def test_blank_numeric_edit_preserves_exact_value(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda: "")
    value = 0.123456789012345
    assert cli.optional_number(Console(file=io.StringIO()), "Bound", 0, 1, value) == value


def test_resume_does_not_evaluate_or_call_api(session, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Resume unexpectedly started work.")
    monkeypatch.setattr(cli, "read_key", forbidden)
    monkeypatch.setattr("builtins.input", lambda: "/quit")
    assert cli.main(["--resume", str(session.directory)]) == 0


def test_feedback_invalidates_active_plan_but_keeps_history(session, plan_dict, monkeypatch):
    session.accept_plan(Plan.model_validate(plan_dict), 1)
    session.state.api = None
    answers = iter(["Consider the fully connected layers first.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    cli.session_menu(session, Console(file=io.StringIO()))
    reloaded = Session.load(session.directory)
    assert reloaded.current_plan is None
    assert len(reloaded.state.plans) == 1
    assert reloaded.state.preferences.max_eopp1 == 0.15
    assert reloaded.state.feedback == ["Consider the fully connected layers first."]
    report = render_report(reloaded)
    assert "No active validated plan" in report
    assert "Consider the fully connected layers first." in report
    assert plan_dict["rationale"] not in report


def test_scripted_resume_keeps_unicode_feedback_in_utf8(session):
    feedback = "Prioritize fully connected layers — keep the current bounds."
    session.state.api = None
    session.save()
    result = subprocess.run(
        [sys.executable, "-m", "faircompressagent", "--resume", str(session.directory)],
        input=f"{feedback}\n/quit\n", capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert Session.load(session.directory).state.feedback == [feedback]
    assert feedback in (session.directory / "report.md").read_text(encoding="utf-8")


def test_missing_saved_metrics_has_clear_error(session, monkeypatch, capsys):
    (session.directory / "metrics.json").unlink()
    assert cli.main(["--resume", str(session.directory)]) == 1
    assert "Error:" in capsys.readouterr().out


def test_planner_can_remain_unconfigured(session, monkeypatch):
    for name in ("FCA_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("builtins.input", lambda: "")
    assert cli.ask_api(Console(file=io.StringIO())) is None
    session.state.api = None
    session.save()
    assert Session.load(session.directory).state.api is None
    assert "Configure an API endpoint" in render_report(session)


def test_key_from_environment_is_runtime_only(monkeypatch):
    monkeypatch.setenv("FCA_API_KEY", "a-runtime-key")
    def forbidden(*args, **kwargs):
        pytest.fail("Environment key should not trigger another prompt.")
    monkeypatch.setattr("getpass.getpass", forbidden)
    output = io.StringIO()
    assert cli.read_key(Console(file=output)) == "a-runtime-key"
    assert "a-runtime-key" not in output.getvalue()


def test_hidden_key_prompt_cannot_fall_back_to_echo(monkeypatch):
    import warnings
    for name in ("FCA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    def fallback(*args, **kwargs):
        warnings.warn("No hidden input available.", getpass.GetPassWarning)
        pytest.fail("The echoing fallback must not run.")
    monkeypatch.setattr(getpass, "getpass", fallback)
    with pytest.raises(ValueError, match="Hidden key input is unavailable"):
        cli.read_key(Console(file=io.StringIO()))


@pytest.mark.parametrize("url", ["https://name:secret@example.com/v1", "https://example.com/v1?key=secret", "file:///data"])
def test_api_url_cannot_persist_credentials(url):
    with pytest.raises(ValueError):
        APISettings(base_url=url, model="model")


def test_help_does_not_import_runtime_dependencies():
    command = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchvision', 'openai', 'rich', 'pydantic'}:
        raise RuntimeError('Unexpected runtime import: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from faircompressagent.cli import main
main(['--help'])
"""
    result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--resume" in result.stdout
