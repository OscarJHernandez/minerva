"""The `spin_multiplets`, `finite_probability` and `solve_conditions` tools: wiring and what the model is shown.
Mathematics is in packages/engine/tests/test_{spin_multiplets,finite_probability,solve_conditions}.py."""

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


@pytest.mark.parametrize(
    ("tool", "group"),
    [
        ("spin_multiplets", "groups"),
        ("finite_probability", "statistics"),
        ("solve_conditions", "algebraic"),
    ],
)
def test_each_tool_is_in_one_group(tool: str, group: str) -> None:
    assert tool in TOOLS and tool in GROUP_TOOLS[group]
    assert group_of(tool) == group and tool not in CORE_TOOLS


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("How many total spin multiplets do six spin-1/2 give?", "groups"),
        ("20 women and 80 men are paired at random", "statistics"),
        ("I roll two dice; what is the chance of a sum of 7?", "statistics"),
        ("Solve these simultaneous equations for a and b", "algebraic"),
        ("Find the constants so that the density is continuous", "algebraic"),
    ],
)
def test_keywords_load_the_group(text: str, group: str) -> None:
    assert group in groups_in_text(text)


def test_spin_multiplets_card(ctx: ToolContext) -> None:
    out = execute("spin_multiplets", {"sites": [{"spins": [{"spin": "1/2"}], "copies": 4}]}, ctx)
    assert out.card.type == "field_tool" and out.status == "ok"
    assert "n_{0} = 2" in out.for_model and out.known_latex


def test_finite_probability_card(ctx: ToolContext) -> None:
    out = execute("finite_probability", {"action": "random_pairing", "people": 4, "type_a": 2}, ctx)
    assert out.card.type == "field_tool" and out.status == "ok"
    assert "\\frac{2}{3}" in out.for_model and out.known_latex


def test_solve_conditions_lists_only_accepted_solutions_as_known(ctx: ToolContext) -> None:
    out = execute(
        "solve_conditions",
        {"equations": ["x^2 = 4"], "unknowns": ["x"], "side_conditions": ["x > 0"]},
        ctx,
    )
    assert out.status == "ok" and out.known_latex == ["x = 2"]
    assert "x = -2" in out.for_model


def test_refusals_establish_nothing(ctx: ToolContext) -> None:
    out = execute("solve_conditions", {"equations": ["\\sin x = 1"], "unknowns": ["x"]}, ctx)
    assert out.status == "unsupported" and not out.known_latex


def test_a_declared_matrix_is_not_solved_as_a_number(ctx: ToolContext) -> None:
    matrices = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    out = execute("solve_conditions", {"equations": ["A x = 1"], "unknowns": ["x"]}, matrices)
    assert out.status != "ok" and not out.known_latex
