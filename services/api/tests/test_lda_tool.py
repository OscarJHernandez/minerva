"""Exercise LDA through the same validated agent-tool entry point as chat."""

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

CORPUS: dict[str, Any] = {
    "words": [[0, 0], [1]],
    "topics": [[0, 1], [1]],
    "alpha": [2, 1],
    "beta": [1, 2],
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_lda_is_discoverable_and_resampling_is_optional() -> None:
    assert "lda_collapsed" in GROUP_TOOLS["statistics"]
    for query in ("latent dirichlet allocation", "collapsed gibbs", "topic modelling", "lda"):
        assert re.search(GROUP_KEYWORDS["statistics"], query)
    schema = TOOLS["lda_collapsed"].schema()["function"]["parameters"]
    assert set(schema["required"]) == {"words", "topics", "alpha", "beta"}
    assert schema["properties"]["document"]["default"] is None
    assert schema["properties"]["token"]["default"] is None
    assert schema["properties"]["predict_document"]["default"] is None


def test_chat_tool_reports_checked_posteriors_and_held_out_conditional(ctx: ToolContext) -> None:
    out = execute("lda_collapsed", CORPUS | {"document": 0, "token": 0}, ctx)
    assert out.status == "ok"
    assert (
        out.evidence is not None and out.evidence.accepted and out.evidence.check == "symbolic_zero"
    )
    result = out.card.data["result"]
    assert result["document_topic_parameters"] == [["3", "2"], ["2", "2"]]
    assert result["topic_word_means"] == [["1/2", "1/2"], ["2/5", "3/5"]]
    assert result["held_out_topic_weights"] == ["2/3", "4/5"]
    assert result["held_out_topic_probabilities"] == ["5/11", "6/11"]
    assert "condition on all supplied assignments" in out.for_model
    assert "conditions on the other assignments and the held-out word" in out.for_model
    assert out.card.type == "field_tool"
    assert out.card.data["rows"][0] == {
        "label": "Held-out topic probabilities",
        "latex": r"\left(\frac{5}{11},\;\frac{6}{11}\right)",
        "condition": None,
    }
    assert [row["label"] for row in out.card.data["rows"][2:]] == [
        "Document 0 posterior",
        "Document 1 posterior",
        "Topic 0 posterior",
        "Topic 1 posterior",
        "Supplied prior concentrations",
    ]
    assert r"\text{Parameters}&=\left(3,\;2\right)" in out.card.data["rows"][2]["latex"]
    assert "Exact collapsed joint integrals for every topic" in out.card.data["checks"]
    assert any("document 0, token 0" in item for item in out.card.data["conditions"])


def test_chat_tool_rejects_marginal_tables_in_place_of_assignments(ctx: ToolContext) -> None:
    out = execute(
        "lda_collapsed",
        {
            "document_topic": [[1, 1], [0, 1]],
            "topic_word": [[1, 0], [1, 1]],
            "alpha": [2, 1],
            "beta": [1, 2],
        },
        ctx,
    )
    assert not out.arguments_valid
    assert {"words", "topics"} <= set(out.invalid_fields)
    assert not out.known_latex
    assert "result" not in out.card.data


def test_lda_compute_api_returns_posteriors_without_a_held_out_token(authed: TestClient) -> None:
    response = authed.post("/v1/compute/lda-collapsed", json=CORPUS)
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok"
    assert result["document_topic_means"] == [["3/5", "2/5"], ["1/2", "1/2"]]
    assert result["held_out_topic_probabilities"] == []


def test_lda_compute_api_refuses_an_invalid_position(authed: TestClient) -> None:
    response = authed.post("/v1/compute/lda-collapsed", json=CORPUS | {"document": 1, "token": 1})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "parse_error" and result["reason"] == "index_invalid"
    assert result["diagnostic"]["code"] == "lda_index_invalid"
    assert result["document_topic_means"] == []


def test_lda_chat_and_compute_api_report_the_same_next_word_distribution(
    ctx: ToolContext, authed: TestClient
) -> None:
    request = {
        "words": [[0, 1], [0]],
        "topics": [[0, 1], [1]],
        "alpha": [1, 2],
        "beta": [2, 1],
        "predict_document": 0,
    }
    response = authed.post("/v1/compute/lda-collapsed", json=request)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["predicted_document"] == 0
    assert body["next_word_probabilities"] == ["33/50", "17/50"]
    assert body["held_out_topic_probabilities"] == []
    out = execute("lda_collapsed", request, ctx)
    assert out.status == "ok" and out.card.data["result"]["next_word_probabilities"] == [
        "33/50",
        "17/50",
    ]
    assert out.card.data["rows"][0]["label"] == "Next-word probabilities for document 0"
    assert out.card.data["rows"][0]["latex"] == r"\left(\frac{33}{50},\;\frac{17}{50}\right)"


def test_lda_api_refuses_an_invalid_prediction_document(authed: TestClient) -> None:
    response = authed.post("/v1/compute/lda-collapsed", json=CORPUS | {"predict_document": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "parse_error"
    assert body["diagnostic"]["code"] == "lda_index_invalid"
    assert body["diagnostic"]["field"] == "predict_document"
    assert body["next_word_probabilities"] == []


def test_lda_refusal_preserves_the_typed_diagnostic_in_chat(ctx: ToolContext) -> None:
    out = execute("lda_collapsed", CORPUS | {"topics": [[0], [1]]}, ctx)
    assert out.status == "parse_error"
    assert out.reason_code == "lda_shape_mismatch"
    assert "diagnostic:" in out.for_model
    assert not out.card.data["result"]["held_out_topic_probabilities"]


def test_maximum_dimensions_use_individual_scrollable_field_rows(ctx: ToolContext) -> None:
    out = execute(
        "lda_collapsed",
        {
            "words": [[index] for index in range(12)],
            "topics": [[index] for index in range(12)],
            "alpha": [1] * 12,
            "beta": [2] * 12,
            "document": 11,
            "token": 0,
            "predict_document": 11,
        },
        ctx,
    )
    assert out.status == "ok" and out.card.type == "field_tool"
    rows = out.card.data["rows"]
    assert len(rows) == 28 and len({row["label"] for row in rows}) == 28
    assert any(row["label"] == "Next-word probabilities for document 11" for row in rows)
    assert rows[-2]["label"] == "Topic 11 posterior"
    assert rows[-2]["latex"].count(r",\;") == 22
