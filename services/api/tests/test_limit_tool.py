"""The `limit` tool: schema, results as the model is shown them, refusals, wiring into groups, cards and numbering.

The engine proposes and checks (`packages/engine/tests/test_limit.py` holds the wrong twins); here: what the model
is told (numerically checked, never proved; a claimed value is never the limit), that a value which was not
verified never reaches `known_latex`, and that the card is never numbered or referenceable.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.card_equations import EXCLUDED_WITH_REASON, result_formula
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_RULES, GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_it_has_its_own_group_and_is_neither_core_nor_referenceable_nor_numbered() -> None:
    # not the core: the prompt budget (`test_the_smallest_request_stays_far_below_a_small_window`) has no room;
    # not an existing group: no group holds calculus (differentiate, series, integrate are core tools)
    assert GROUP_TOOLS["limit"] == ("limit",)
    assert "limit" not in CORE_TOOLS and group_of("limit") == "limit"
    assert "limit" in GROUP_RULES and "limit" in GROUP_KEYWORDS
    assert "limit" not in REFERENCEABLE_TOOLS
    assert "limit" in EXCLUDED_WITH_REASON


@pytest.mark.parametrize(
    "text",
    [
        r"What is $\lim_{x\to 0} \frac{\sin x}{x}$?",
        "Find the limit of (1 + 1/n)^n as n goes to infinity.",
        "Show that as s -> 0 this term vanishes.",
        r"As $n \to \infty$ does the sum converge?",
        "What does this Riemann sum tend to?",
        "Evaluate lim x->0 of (1 - cos x)/x^2",
    ],
)
def test_the_keywords_load_the_group_for_a_limit_question(text: str) -> None:
    assert "limit" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Differentiate $x^2$ with respect to x",
        "State the central limit theorem",
        "What is the time limit of the request?",
        "Find the rate limit of the API",
        "Give the Taylor series of $\\sin x$",
    ],
)
def test_ordinary_requests_do_not_load_it(text: str) -> None:
    assert "limit" not in groups_in_text(text)


def test_the_schema_has_the_point_the_direction_and_a_claim_and_no_numeric_choice() -> None:
    parameters = TOOLS["limit"].schema()["function"]["parameters"]
    properties = parameters["properties"]
    assert set(properties) == {
        "latex",
        "assumptions",
        "variable",
        "point",
        "direction",
        "claimed",
    }  # `format` is hidden, like the other formula tools
    assert properties["direction"]["enum"] == ["both", "+", "-"]
    assert (
        "LaTeX" in properties["latex"]["description"]
        and "\\lim" in properties["latex"]["description"]
    )
    assert "USER" in properties["claimed"]["description"]
    assert parameters["required"] == ["latex", "variable"]


def test_a_two_sided_limit_is_shown_as_numerically_checked_never_proved(ctx: ToolContext) -> None:
    out = execute("limit", {"latex": r"\frac{1-\cos x}{x^2}", "variable": "x", "point": "0"}, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.type == "limit" and out.card.tool == "limit"
    assert out.card.data["limit_latex"] == r"\frac{1}{2}"
    assert out.card.data["result_text"] == "1/2"
    assert "checked numerically" in out.for_model and "not a proof" in out.for_model
    assert "proved" not in out.for_model.replace("never proved", "")
    assert r"\frac{1}{2}" in out.known_latex
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.symbolic_zero is False
    assert out.evidence.points_checked and out.evidence.points_checked == out.evidence.points_agreed
    # a limit is a statement about a variable and a point: no number, no `@rN`
    assert out.card.number is None and result_formula("limit", out.card.data) is None


def test_a_riemann_sum_reports_its_partial_sums(ctx: ToolContext) -> None:
    out = execute(
        "limit",
        {"latex": r"\frac{1}{N}\sum_{k=1}^{N}\frac{k^2}{N^2}", "variable": "N", "point": r"\infty"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.card.data["method"] == "partial_sums"
    assert "partial sums" in out.for_model
    assert "positive integer" in out.for_model  # the reading of N is stated


def test_two_verified_one_sided_limits_that_differ_are_reported_not_hidden(
    ctx: ToolContext,
) -> None:
    out = execute("limit", {"latex": r"\frac{|x|}{x}", "variable": "x", "point": "0"}, ctx)
    assert out.status == "unsupported"
    assert "does NOT exist" in out.for_model
    assert "from the right" in out.for_model and "from the left" in out.for_model
    assert out.evidence is not None and not out.evidence.accepted
    assert out.card.data["limit_latex"] is None


def test_an_oscillating_expression_gives_no_value_and_the_model_is_told_not_to_make_one(
    ctx: ToolContext,
) -> None:
    out = execute(
        "limit", {"latex": r"\sin\left(\frac{1}{x}\right)", "variable": "x", "point": "0"}, ctx
    )
    assert out.status == "not_verified"
    assert "result=none" in out.for_model and "do not state a limit yourself" in out.for_model
    assert out.card.data["limit_latex"] is None
    assert not any("sin" in k for k in out.known_latex if k not in (out.card.data["input_latex"],))
    assert out.evidence is not None and not out.evidence.accepted


def test_a_claimed_value_that_differs_is_not_the_limit(ctx: ToolContext) -> None:
    out = execute(
        "limit",
        {
            "latex": r"\frac{1-\cos x}{x^2}",
            "variable": "x",
            "point": "0",
            "claimed": r"\frac{1}{2}+\frac{1}{1000000}",
        },
        ctx,
    )
    assert out.card.data["claim_verdict"] == "differs"
    assert "DOES NOT MATCH" in out.for_model and "not the limit" in out.for_model
    claimed = out.card.data["claimed_latex"]
    assert claimed and claimed not in out.known_latex  # the claim is quoted, never verified


def test_a_declared_matrix_is_refused_by_the_scalar_guard(ctx: ToolContext) -> None:
    guarded = ToolContext(
        engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}), matrix_sources={"A": "test"}
    )
    out = execute("limit", {"latex": r"\frac{A x}{x}", "variable": "x", "point": "0"}, guarded)
    assert out.status != "ok" and out.card.data.get("limit_latex") is None


def test_a_lim_in_the_expression_is_a_typed_refusal_with_its_diagnostic(ctx: ToolContext) -> None:
    out = execute(
        "limit", {"latex": r"\lim_{x\to 0}\frac{\sin x}{x}", "variable": "x", "point": "0"}, ctx
    )
    assert out.status == "parse_error"
    assert "limit_in_expression" in out.for_model


def test_an_equation_reference_is_refused_not_split(ctx: ToolContext) -> None:
    from minerva_api.agent.reference_types import policy_of

    assert policy_of("limit", "latex") == "expression_only"


# --- the direct route
BODY = {
    "expression": {"input": r"\frac{\sin x}{x}", "format": "latex", "assumptions": {}},
    "variable": "x",
    "point": "0",
}


def test_the_direct_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/limit", json=BODY)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok" and data["limit_latex"] == "1"
    assert data["verification"]["symbolic_zero"] is False
    refused = authed.post("/v1/compute/limit", json={**BODY, "point": "x+1"})
    assert refused.status_code == 200 and refused.json()["limit_latex"] is None


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/limit", json=BODY).status_code == 401


def test_worst_sequence_error_is_not_a_pointwise_measurement(ctx):
    out = execute("limit", {"latex": r"\frac{\sin(3x)}{x}", "variable": "x", "point": "0"}, ctx)
    assert out.status == "ok"
    assert "worst sampled error" in out.for_model
    assert "distance in [1e-24, 1e-23)" in out.for_model
    assert "4.329e-46 at 1e-24" not in out.for_model
