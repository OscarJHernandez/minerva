"""`variation` through the chat tool: the `first_integrals` action and the user's constraints."""

from __future__ import annotations

import pytest
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


BRACH = {
    "action": "first_integrals",
    "integrand": r"\frac{\sqrt{1+\dot{y}^2}}{\sqrt{y}}",
    "functions": ["y"],
    "lower": "0",
    "upper": "1",
}


def test_the_schema_offers_the_action_and_the_user_owned_constraint_fields() -> None:
    props = TOOLS["variation"].schema()["function"]["parameters"]["properties"]
    assert "first_integrals" in props["action"]["enum"]
    assert "USER" in props["integral_constraints"]["description"]
    assert "USER" in props["pointwise_constraints"]["description"]
    assert "never solves for a multiplier" in props["integral_constraints"]["description"]


def test_first_integrals_are_constant_along_solutions_only_and_checked_numerically(
    ctx: ToolContext,
) -> None:
    out = execute("variation", BRACH, ctx)
    assert out.status == "ok", out.for_model
    assert "first integral (beltrami)" in out.for_model
    assert (
        "along every solution of the Euler-Lagrange equations (not along arbitrary paths)"
        in out.for_model
    )
    assert "evidence, not a proof" in out.for_model
    found = out.card.data["report"]["first_integrals"]
    assert len(found) == 1 and found[0]["latex"] in out.known_latex


def test_no_first_integral_of_the_searched_kinds_is_not_a_claim_that_none_exists(
    ctx: ToolContext,
) -> None:
    out = execute(
        "variation",
        {**BRACH, "integrand": r"t \dot{y}^2 + y^2"},  # depends on t and on y: neither kind applies
        ctx,
    )
    assert "this does not say none exists" in out.for_model


def test_constraints_are_echoed_and_no_multiplier_is_solved(ctx: ToolContext) -> None:
    out = execute(
        "variation",
        {
            "action": "first",
            "integrand": r"\sqrt{1+\dot{y}^2}",
            "functions": ["y"],
            "lower": "0",
            "upper": "1",
            "integral_constraints": [{"integrand": "y", "multiplier": "lambda", "value": "1"}],
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "constraints (the user's, with Lagrange multipliers)" in out.for_model
    assert "never solves for a multiplier" in out.for_model and "normal" in out.for_model
    constraints = out.card.data["report"]["constraints"]
    assert constraints["normality_checked"] is False
