"""All named tests reach a cited general derivation and a checked finite compute result."""

from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.hypothesis_names import TEST_TITLES
from minerva_api.agent.routing import plan_route
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.hypothesis.common import TestName
from minerva_knowledge import KnowledgeBase, SearchQuery

SAMPLES = [[1, 3, 4, 8, 7], [2, 5, 9, 10, 7]]
GROUPS = [*SAMPLES, [3, 8, 4, 10, 9]]
BINARY = {"successes": 11, "trials": 20, "null_value": 0.4}
CASES: dict[str, dict[str, Any]] = {
    "z_test": {"samples": [SAMPLES[0]], "null_value": 3, "known_sd": 2},
    "student_t": {"samples": [SAMPLES[0]], "null_value": 3},
    "welch_t": {"samples": SAMPLES},
    "paired_t": {"samples": SAMPLES},
    "f_test": {"samples": SAMPLES},
    "chi_squared": {"table": [[20, 10], [14, 26]]},
    "anova": {"samples": GROUPS},
    "ancova": {"samples": GROUPS, "covariates": [[0, 1, 2, 3, 4]] * 3},
    "mann_whitney": {"samples": SAMPLES},
    "wilcoxon": {"samples": SAMPLES},
    "kruskal_wallis": {"samples": GROUPS},
    "friedman": {"samples": [[1, 2, 4], [4, 2, 3], [2, 1, 4], [3, 4, 1]]},
    "fisher_exact": {"table": [[2, 5], [6, 2]]},
    "mcnemar": {"table": [[12, 3], [9, 17]]},
    "binomial": BINARY,
    "shapiro_wilk": {"samples": [[0.2, 0.5, 1.3]]},
    "kolmogorov_smirnov": {"samples": [[0.12, 0.22, 0.6, 0.88]], "null_distribution": "uniform"},
    "anderson_darling": {"samples": [[0.12, 0.22, 0.6, 0.88]], "null_distribution": "uniform"},
    "levene": {"samples": GROUPS},
    "bartlett": {"samples": GROUPS},
    "pearson": {"samples": SAMPLES},
    "spearman": {"samples": SAMPLES},
    "likelihood_ratio": BINARY,
    "wald": BINARY,
    "permutation": {"samples": SAMPLES},
    "breusch_pagan": {
        "samples": [[-2, 1, 1, -1, 3, -2]],
        "covariates": [[0], [1], [2], [3], [4], [5]],
    },
    "ljung_box": {
        "samples": [[1, 3, -2, 4, -3, 1, 0, 2, 1, -1]],
        "lags": 2,
        "fitted_parameters": 0,
    },
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(), kb=KnowledgeBase.load())


def test_all_declared_tests_have_both_paths() -> None:
    assert set(CASES) == set(TEST_TITLES) == set(get_args(TestName))


@pytest.mark.parametrize("name", CASES)
def test_first_principles_request_reaches_cited_derivation(name: str, ctx: ToolContext) -> None:
    hits = ctx.kb.search(SearchQuery(text=TEST_TITLES[name], limit=1))
    assert hits and hits[0].id == f"test.{name}"
    route = plan_route(f"Derive the {TEST_TITLES[name]} from first principles.")
    assert route is not None and route.tool == "get_entry"
    assert route.arguments == {"id": f"test.{name}"}
    result = execute(route.tool, route.arguments, ctx)
    assert result.card.type == "entry" and result.card.data["verification"] == "stated"
    assert result.card.data["reference"]["locator"] and result.card.data["validity"]
    assert result.card.data["notes"] in result.for_model
    assert "This lookup performed no mathematical check." in result.for_model
    assert result.card.data["reference"]["source"] in result.for_model


@pytest.mark.parametrize("name", CASES)
def test_compute_api_and_chat_show_checked_case(
    name: str, authed: TestClient, ctx: ToolContext
) -> None:
    body = {"test": name, "assumptions_confirmed": True, **CASES[name]}
    response = authed.post("/v1/compute/hypothesis-test", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "ok", result["message"]
    assert result["conditions"] and result["law"] and result["checks"][0]["passed"]
    assert len(result["rows"]) >= 2 and result["statistic"] is not None
    if result["calibration"] != "statistic_only":
        assert 0 <= result["p_value"] <= 1
    out = execute("hypothesis_test", body, ctx)
    assert out.status == "ok" and out.card.type == "field_tool"
    assert out.card.data["statistic"] == result["statistic"]
    assert result["law"] in out.for_model


@pytest.mark.parametrize(
    "question",
    [
        "Welch's t-test",
        "Derive the paired t-test using my sample of [1,2,3]",
        "Compare the Z-test and the t-test from first principles.",
    ],
)
def test_derivation_lookup_does_not_invent_test_choice_or_discard_data(question: str) -> None:
    assert plan_route(question) is None


def test_missing_assumptions_and_unrelated_input_withhold_results(authed: TestClient) -> None:
    base = {"test": "binomial", **BINARY}
    for additions in ({}, {"assumptions_confirmed": True, "samples": [[1, 2, 3]]}):
        result = authed.post("/v1/compute/hypothesis-test", json=base | additions).json()
        assert result["status"] == "conditions_not_satisfied" and result["diagnostic"]["code"]
        assert result["statistic"] is None and result["p_value"] is None and not result["rows"]
