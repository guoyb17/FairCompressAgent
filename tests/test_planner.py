import json

import httpx
from openai import OpenAI
import pytest
from pydantic import ValidationError

from faircompressagent.methods import METHODS, validate_plan
from faircompressagent.planner import Planner, PlannerError
from faircompressagent.schemas import Plan
from conftest import completion


def mock_planner(session, handler, key="offline-secret"):
    client = OpenAI(
        base_url=session.state.api.base_url, api_key=key, max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return Planner(session.state.api, key, session, client=client)


def call_records(session):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((session.directory / "calls").glob("*.json"))]


def test_plan_then_refine_keeps_constraints_and_local_data(session, evidence, plan_dict):
    sent = []

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["model"] == "test-model"
        sent.append(json.loads(body["messages"][1]["content"]))
        return httpx.Response(200, json=completion(json.dumps(plan_dict)))

    planner = mock_planner(session, respond)
    try:
        assert planner.decide(evidence, session.state.preferences).action == "propose"
        session.state.feedback.append("Prioritize fully connected layers without changing the fairness bound.")
        planner.decide(evidence, session.state.preferences, session.state.feedback)
    finally:
        planner.close()
    assert [item["kind"] for item in sent] == ["plan", "refine"]
    assert sent[1]["feedback"] == session.state.feedback
    assert sent[1]["preferences"]["max_p_avg_drop"] == 0.02
    assert sent[1]["preferences"]["max_eopp1"] == 0.15
    assert len(sent[1]["previous_plans"]) == 1
    assert session.current_plan.feedback == session.state.feedback
    assert [item["status"] for item in call_records(session)] == ["valid_plan", "valid_plan"]
    outgoing = json.dumps(sent)
    for local in ("private-image", "private-data", "private-checkpoint", "confusion_matrix", "offline-secret"):
        assert local not in outgoing


def test_invalid_json_gets_exactly_one_correction(session, evidence, plan_dict):
    responses = iter(["not JSON", json.dumps(plan_dict)])
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion(next(responses)))

    planner = mock_planner(session, respond)
    try:
        planner.decide(evidence, session.state.preferences)
    finally:
        planner.close()
    assert len(requests) == 2
    assert len(requests[0]["messages"]) == 2
    assert len(requests[1]["messages"]) == 4
    assert [r["status"] for r in call_records(session)] == ["invalid_plan", "valid_plan"]
    assert session.current_plan.call_id == 2


def test_correction_failure_does_not_create_plan(session, evidence):
    planner = mock_planner(session, lambda request: httpx.Response(200, json=completion("{}")))
    try:
        with pytest.raises(PlannerError, match="after one correction"):
            planner.decide(evidence, session.state.preferences)
    finally:
        planner.close()
    assert session.current_plan is None
    assert len(call_records(session)) == 2


def test_api_connection_failure_is_not_retried(session, evidence):
    attempts = []

    def fail(request):
        attempts.append(request)
        raise httpx.ConnectError("Offline endpoint", request=request)

    planner = mock_planner(session, fail)
    try:
        with pytest.raises(PlannerError, match="API request failed"):
            planner.decide(evidence, session.state.preferences)
    finally:
        planner.close()
    assert len(attempts) == 1
    assert call_records(session)[0]["status"] == "api_error"


def test_credentials_are_redacted_from_api_errors(session, evidence):
    key = "secret-never-persist"
    planner = mock_planner(
        session, lambda request: httpx.Response(401, json={"error": {"message": f"Bad key: {key}"}}), key,
    )
    try:
        with pytest.raises(PlannerError) as raised:
            planner.decide(evidence, session.state.preferences)
    finally:
        planner.close()
    assert key not in str(raised.value)
    for path in session.directory.rglob("*.json"):
        assert key not in path.read_text(encoding="utf-8")
    assert "[REDACTED]" in (session.directory / "calls" / "0001.json").read_text(encoding="utf-8")


def test_credentials_echoed_in_valid_response_are_redacted(session, evidence, plan_dict):
    key = "secret-never-persist"
    plan_dict["rationale"] = f"An endpoint echoed {key}."
    planner = mock_planner(session, lambda request: httpx.Response(200, json=completion(json.dumps(plan_dict))), key)
    try:
        plan = planner.decide(evidence, session.state.preferences)
    finally:
        planner.close()
    assert key not in plan.rationale
    for path in session.directory.rglob("*.json"):
        assert key not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("field", ["predicted_metrics", "achieved_p_avg", "compressed_checkpoint"])
def test_plan_rejects_invented_result_fields(plan_dict, field):
    plan_dict[field] = 0.95
    with pytest.raises(ValidationError, match="Extra inputs"):
        Plan.model_validate(plan_dict)


def test_plan_checks_layers_and_evidence(evidence, plan_dict):
    plan_dict["steps"][0]["layers"] = ["invented.layer"]
    with pytest.raises(ValueError, match="Unknown target layer"):
        validate_plan(Plan.model_validate(plan_dict), evidence)
    plan_dict["steps"] = []
    plan_dict["action"] = "stop"
    plan_dict["evidence_ids"] = ["candidate2.metrics"]
    with pytest.raises(ValueError, match="evidence ID"):
        validate_plan(Plan.model_validate(plan_dict), evidence)


def test_lrf_is_quadratic_and_rank_is_feasible(evidence, plan_dict):
    plan_dict["steps"] = [{
        "method": "fairlrf", "layers": ["classifier.0"],
        "parameters": {"beta": 0.5, "rank": 4, "sparsity_fraction": 0.2, "retain_fraction": 0.5},
    }]
    plan = validate_plan(Plan.model_validate(plan_dict), evidence)
    assert plan.steps[0].parameters.score == "quadratic"
    plan.steps[0].parameters.rank = 9
    with pytest.raises(ValueError, match="Rank exceeds"):
        validate_plan(plan, evidence)
    plan_dict["steps"][0]["parameters"]["score"] = "log"
    with pytest.raises(ValidationError):
        Plan.model_validate(plan_dict)


def test_compositions_are_limited_to_catalogue(evidence, plan_dict):
    quantize = {
        "method": "fairquantize", "layers": ["features.0"],
        "parameters": {"beta": 0.5, "target_fraction": 1, "stages": 4, "recovery_steps": 20},
    }
    plan_dict["steps"].append(quantize)
    validate_plan(Plan.model_validate(plan_dict), evidence)
    plan_dict["steps"].reverse()
    with pytest.raises(ValueError, match="Unsupported method order"):
        validate_plan(Plan.model_validate(plan_dict), evidence)


@pytest.mark.parametrize("method", list(METHODS))
def test_methods_never_fake_execution(method):
    assert not METHODS[method].execution_available
    with pytest.raises(NotImplementedError, match="planning only"):
        METHODS[method].apply(None, None, {})
