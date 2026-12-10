"""Likelihood and score through the authenticated route and registered chat tool."""

from fastapi.testclient import TestClient
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_knowledge import KnowledgeBase

CALL = {
    "design": [[1], [2]],
    "outcomes": [1, 0],
    "coefficients": ["b"],
    "independent_observations": True,
}


def test_logistic_regression_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/logistic-regression", json=CALL)
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert response.json()["score_text"] == ["1/(exp(b) + 1) - 2/(1 + exp(-2*b))"]


def test_logistic_regression_tool_exposes_checked_score() -> None:
    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load())
    out = execute("logistic_regression", CALL, ctx)
    assert out.status == "ok" and out.card.type == "field_tool"
    assert out.evidence and out.evidence.check == "numeric"
    assert out.card.data["score_latex"][0] in out.known_latex
    assert out.card.data["score_latex"][0] in out.for_model
