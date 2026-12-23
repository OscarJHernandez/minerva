"""The `minimal_polynomial` tool: schema, results, refusals and how it is wired into groups, cards and numbering.

The engine proposes and checks (`packages/engine/tests/test_algebraic.py` holds the wrong twins); here: what the
model is shown, that a number it cannot read is a reasoned refusal and never a guess, and that the four-cosines
claim that motivated the tool comes out as it is (no rational quartic).
"""

from __future__ import annotations

import pytest
from minerva_api.agent.card_equations import SINGLE_RESULT, result_formula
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


def test_it_has_its_own_group_and_is_neither_core_nor_referenceable() -> None:
    assert GROUP_TOOLS["algebraic"] == ("minimal_polynomial", "galois_group", "solve_conditions")
    assert "minimal_polynomial" not in CORE_TOOLS and group_of("minimal_polynomial") == "algebraic"
    assert "minimal_polynomial" not in REFERENCEABLE_TOOLS
    assert "algebraic" in GROUP_RULES and "algebraic" in GROUP_KEYWORDS
    assert "algebraic" in SINGLE_RESULT  # the card type


def test_the_keywords_load_the_group_for_the_students_question() -> None:
    text = (
        "I need the polynomial with integer coefficients whose roots are these algebraic numbers: "
        r"$\cos(\pi/20)$ ..."
    )
    assert "algebraic" in groups_in_text(text)
    assert "algebraic" not in groups_in_text("Differentiate $x^2$ with respect to x")


def test_the_schema_names_the_actions_and_the_syntax() -> None:
    parameters = TOOLS["minimal_polynomial"].schema()["function"]["parameters"]
    assert parameters["properties"]["action"]["enum"] == ["minimal_polynomial", "product"]
    assert "LaTeX" in parameters["properties"]["latex"]["description"]
    assert parameters["properties"]["roots"]["maxItems"] == 12
    assert not parameters.get("required")


def test_a_minimal_polynomial_is_shown_with_its_checks_and_is_numbered(ctx: ToolContext) -> None:
    out = execute("minimal_polynomial", {"latex": r"\cos(\pi/5)"}, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.type == "algebraic" and out.card.tool == "minimal_polynomial"
    assert out.card.data["polynomial_latex"] == "4 x^{2} - 2 x - 1 = 0"
    assert result_formula(out.card.type, out.card.data) == "4 x^{2} - 2 x - 1 = 0"
    assert "4 x^{2} - 2 x - 1 = 0" in out.known_latex
    assert "not a proof" in out.for_model
    assert out.evidence is not None and out.evidence.accepted


def test_a_product_with_irrational_coefficients_says_so_and_gets_no_number(
    ctx: ToolContext,
) -> None:
    roots = [rf"\cos({k}\pi/20)" for k in (1, 3, 7, 9)]
    out = execute("minimal_polynomial", {"action": "product", "roots": roots}, ctx)
    assert out.status == "ok", out.for_model
    data = out.card.data
    assert data["all_rational"] is False and data["distinct"] is True
    assert (
        result_formula(out.card.type, data) is None
    )  # nothing is numbered: it is not a rational polynomial
    assert "irrational" in out.for_model and "no polynomial of degree 4" in out.for_model
    rational = {c["power"]: c["rational"] for c in data["product_coefficients"]}
    assert rational == {4: True, 3: False, 2: False, 1: False, 0: True}


def test_a_product_with_integer_coefficients_is_numbered(ctx: ToolContext) -> None:
    out = execute(
        "minimal_polynomial",
        {"action": "product", "roots": [r"\sqrt{2}", r"-\sqrt{2}", r"\sqrt{3}", r"-\sqrt{3}"]},
        ctx,
    )
    assert out.status == "ok" and out.card.data["all_integer"] is True
    assert result_formula(out.card.type, out.card.data) == "x^{4} - 5 x^{2} + 6"


@pytest.mark.parametrize("number", [r"\pi", r"\cos(1)", r"x + 1", r"\log 2", r"\cos(\pi/7) + \pi"])
def test_a_number_that_is_not_covered_is_refused_with_a_reason(
    number: str, ctx: ToolContext
) -> None:
    out = execute("minimal_polynomial", {"latex": number}, ctx)
    assert out.status in ("unsupported", "parse_error"), out.for_model
    assert out.card.data.get("polynomial_latex") is None
    assert "Not an exact algebraic number" in out.for_model or out.status == "parse_error"
    assert not out.known_latex


def test_a_number_that_is_too_large_is_a_resource_limit(ctx: ToolContext) -> None:
    out = execute("minimal_polynomial", {"latex": r"\cos(\pi/1000)"}, ctx)
    assert out.status == "resource_limit" and not out.known_latex


def test_an_equation_is_a_parse_error_not_a_number(ctx: ToolContext) -> None:
    out = execute("minimal_polynomial", {"latex": r"x = \sqrt{2}"}, ctx)
    assert out.status == "parse_error"


def test_a_declared_matrix_name_is_not_a_number(ctx: ToolContext) -> None:
    matrix_ctx = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices={"A"})
    out = execute("minimal_polynomial", {"latex": "A + 1"}, matrix_ctx)
    assert out.status != "ok" and not out.known_latex
