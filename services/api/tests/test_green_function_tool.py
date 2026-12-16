"""The `green_function` tool: nothing defaulted, results worded as checked numerically, refusals say nothing is shown."""

from __future__ import annotations

import pytest
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


DIRICHLET = {"kind": "dirichlet"}
BASE = {
    "kind": "boundary_value",
    "a2": "-1",
    "a1": "0",
    "a0": "0",
    "lower": "0",
    "upper": "L",
    "left": DIRICHLET,
    "right": DIRICHLET,
    "assumptions": {"L": ["positive"]},
}


def test_it_lives_in_its_own_group_and_not_in_the_core() -> None:
    # its own group, so the ODE group sends the model the same tools and rules as before
    assert (
        GROUP_TOOLS["green"] == ("green_function", "pde") and group_of("green_function") == "green"
    )
    assert "green_function" not in GROUP_TOOLS["ode"] and "green_function" not in CORE_TOOLS
    assert "green" in groups_in_text("Find the Green's function of -y'' on [0, L]")


def test_the_schema_leaves_every_choice_to_the_user() -> None:
    parameters = TOOLS["green_function"].schema()["function"]["parameters"]
    assert {"kind", "a2", "a1", "a0", "lower"} <= set(parameters["required"])
    assert "format" not in parameters["properties"]
    assert "left" not in parameters["required"] and "upper" not in parameters["required"]
    assert "USER" in TOOLS["green_function"].description


def test_a_result_is_checked_numerically_and_never_proved(ctx: ToolContext) -> None:
    out = execute("green_function", BASE, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.type == "field_tool" and out.card.tool == "green_function"
    assert "x < s" in out.for_model and "never proved" in out.for_model
    assert "Check: " in out.for_model or "Check passed" in out.for_model
    assert out.evidence is not None and out.evidence.symbolic_zero is not True


def test_a_missing_boundary_condition_is_asked_for(ctx: ToolContext) -> None:
    out = execute("green_function", {**BASE, "right": None}, ctx)
    assert out.status == "conditions_not_satisfied"
    assert "reason=boundary_condition_missing" in out.for_model
    assert "do not state a Green's function yourself" in out.for_model


def test_a_zero_mode_is_refused_with_its_reason(ctx: ToolContext) -> None:
    out = execute(
        "green_function",
        {
            **BASE,
            "upper": "1",
            "left": {"kind": "neumann"},
            "right": {"kind": "neumann"},
            "assumptions": {},
        },
        ctx,
    )
    assert out.status == "conditions_not_satisfied" and "reason=zero_mode" in out.for_model


def test_the_causal_function_through_the_tool(ctx: ToolContext) -> None:
    out = execute(
        "green_function",
        {
            "kind": "initial_value",
            "a2": "1",
            "a1": "0",
            "a0": r"\omega^2",
            "lower": "0",
            "assumptions": {"omega": ["positive"]},
        },
        ctx,
    )
    assert out.status == "ok", out.for_model


# ---------------------------------------------------------------------------------- eigen_expansion
EIGEN = {
    "kind": "eigen_expansion",
    "a2": "-1",
    "a1": "0",
    "a0": "0",
    "weight": "1",
    "lower": "0",
    "upper": "1",
    "left": DIRICHLET,
    "right": DIRICHLET,
    "terms": 6,
    "forcing": "x",
}


def test_eigen_expansion_card(ctx: ToolContext) -> None:
    out = execute("green_function", EIGEN, ctx)
    assert out.status == "ok"
    assert "checked numerically" in out.for_model
    assert "\\pi^{2} n^{2}" in out.for_model or "pi^{2} n^{2}" in out.for_model


def test_eigen_expansion_needs_the_users_weight_and_terms(ctx: ToolContext) -> None:
    assert "weight_missing" in execute("green_function", {**EIGEN, "weight": None}, ctx).for_model
    assert "terms_missing" in execute("green_function", {**EIGEN, "terms": None}, ctx).for_model


def test_eigen_expansion_zero_mode_has_no_series(ctx: ToolContext) -> None:
    neumann = {"kind": "neumann"}
    out = execute("green_function", {**EIGEN, "left": neumann, "right": neumann}, ctx)
    assert out.status == "conditions_not_satisfied" and "zero_mode" in out.for_model
