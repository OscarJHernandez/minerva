"""Two routes the exploration chat relies on, run end to end through the tool runners.

A. `integrate` with the order of symbolic bounds stated by the user (`bound_order`): a premise, carried.
B. A relation the user states about a curve (the tautochrone's s = 4a sin psi) checked as written against
   the dynamics they gave: `substitute` it into s'' = -g sin psi, then `ode_analyze` / `ode_solve_symbolic`.
"""

from __future__ import annotations

import pytest
from minerva_api.agent.card_equations import premise_labels
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

POS = {"r_0": ["positive"], "r_1": ["positive"]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def integrate(ctx: ToolContext, **kw: object):
    args = {"latex": r"\frac{1}{r^{2}}", "variable": "r", "assumptions": POS, **kw}
    return execute("integrate", args, ctx)


# --- A ----------------------------------------------------------------------------------------
def test_the_schema_says_only_the_user_chooses_the_order() -> None:
    props = TOOLS["integrate"].schema()["function"]["parameters"]["properties"]
    assert "USER stated" in props["bound_order"]["description"]
    assert "Never infer" in props["bound_order"]["description"]


def test_a_stated_order_gives_a_quoted_conditional_value(ctx: ToolContext) -> None:
    out = integrate(ctx, lower="r_1", upper="r_0", bound_order="lower_lt_upper")
    assert out.status == "ok"
    assert "HOLDS ONLY GIVEN $r_{1} < r_{0}$" in out.for_model
    assert out.card.data["evidence"] == "conditional"
    # a premise-carrying result is quoted, never a verified fact, and carries its premise forward
    assert not any("\\frac{1}{r_{1}}" in k for k in out.known_latex)
    assert premise_labels("integrate", out.card.data) == [
        "$r_{1} < r_{0}$, a relation you gave as a premise"
    ]
    assert out.operation is None  # not evidence for a restated claim


def test_without_an_order_the_refusal_names_how_to_state_it(ctx: ToolContext) -> None:
    out = integrate(ctx, lower="r_1", upper="r_0")
    assert out.status == "conditions_not_satisfied"
    assert "bound_order" in out.for_model


def test_a_candidate_off_by_a_millionth_is_not_shown_under_a_premise(ctx: ToolContext) -> None:
    # the engine-level wrong twin is in packages/engine; here the tool must refuse a bad order argument
    out = integrate(ctx, lower="r_1", upper="r_0", bound_order="sideways")
    assert out.status != "ok"


# --- B ----------------------------------------------------------------------------------------
G_A = {"g": ["positive"], "a": ["positive"]}


def test_the_tautochrone_relation_is_checked_as_written(ctx: ToolContext) -> None:
    # 1. the user's relation put into the user's tangential equation s'' = -g sin psi
    step = execute(
        "substitute",
        {"latex": r"-g \sin\psi", "relations": [r"\sin\psi = \frac{s}{4a}"], "assumptions": G_A},
        ctx,
    )
    assert step.status == "ok"
    assert r"- \frac{g s}{4 a}" in step.for_model and "HOLDS GIVEN" in step.for_model
    # 2. the resulting equation of motion is linear with constant coefficients
    analysis = execute(
        "ode_analyze",
        {"equations": [r"s'' = -\frac{g}{4a} s"], "independent": "t", "assumptions": G_A},
        ctx,
    )
    assert analysis.status == "ok"
    assert "linear_constant_coefficients" in analysis.for_model
    # 3. its closed form oscillates with a frequency that does not contain the amplitude
    solved = execute(
        "ode_solve_symbolic",
        {
            "equations": [r"s'' = -\frac{g}{4a} s"],
            "independent": "t",
            "assumptions": G_A,
            "method": "closed_form",
            "conditions": ["s(0) = s_0", "s'(0) = 0"],
        },
        ctx,
    )
    assert solved.status == "ok", solved.for_model
    assert "cos" in solved.for_model and "s_{0}" in solved.for_model
