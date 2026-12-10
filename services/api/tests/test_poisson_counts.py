"""The chat card and compute endpoint preserve the conditional check and refusal."""

from fastapi.testclient import TestClient
from minerva_api.agent.evidence import evidence_for
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

URL = "/v1/compute/poisson-counts"
TERMS = [{"rate": "a", "weight": 2}, {"rate": "b", "weight": 3}]


def test_chat_exposes_exact_algebra_as_given_only() -> None:
    ctx = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    out = execute(
        "poisson_counts",
        {"terms": TERMS, "dependence": "independent", "coefficients": [6]},
        ctx,
    )
    assert out.status == "ok" and out.card.type == "statistics"
    report = out.card.data["result"]
    assert report["evidence"] == "conditional"
    assert report["premises"] == ["the supplied counts are mutually independent"]
    assert out.quoted_latex and not out.known_latex
    assert (
        "HOLDS GIVEN" in out.for_model and "does not establish mutual independence" in out.for_model
    )
    assert evidence_for("poisson_counts", out.status, out.card.data).check == "symbolic_zero"

    refused = execute("poisson_counts", {"terms": TERMS}, ctx)
    assert refused.status == "conditions_not_satisfied"
    assert refused.card.data["result"]["expressions"] == {}
    assert not refused.known_latex and not refused.quoted_latex


def test_compute_endpoint_uses_strict_input_and_returns_status(authed: TestClient) -> None:
    payload = {"terms": TERMS, "coefficients": [6]}
    refused = authed.post(URL, json=payload)
    assert refused.status_code == 200 and refused.json()["reason"] == "independence_not_declared"
    checked = authed.post(URL, json={**payload, "dependence": "independent"})
    assert checked.status_code == 200 and checked.json()["status"] == "ok"
    assert set(checked.json()["expressions"]) == {"PGF", "P(total=6)"}
    malformed = authed.post(URL, json={"terms": [{"rate": "a", "weight": 2.5}]})
    assert malformed.status_code == 422
