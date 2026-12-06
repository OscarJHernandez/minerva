"""The `solve_recurrence` tool: schema, card, tool text, group, numbering, handle and the direct route.

The conditions and relations are the user's: the schema has no default for any condition and says never to invent
one; without conditions the tool text says the result is the general family. The closed form is the card's single
result (one number, a result id that carries its restrictions and the user's relations as premises).
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.card_equations import (
    EXCLUDED_WITH_REASON,
    LIST_READERS,
    SINGLE_RESULT,
    result_formula,
)
from minerva_api.agent.refs import REFERENCEABLE_TOOLS, ResultStore
from minerva_api.agent.tools import SCALAR_TOOLS, TOOLS, ToolContext, ToolOutput, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

GAMBLER: dict[str, Any] = {
    "equation": "P_{m} = p P_{m+1} + q P_{m-1} + r P_{m}",
    "sequence": "P",
    "index": "m",
    "conditions": ["P_{0} = 0", "P_{N} = 1"],
    "given": ["r = 1 - p - q"],
    "assumptions": {
        "p": ["positive"],
        "q": ["positive"],
        "r": ["nonnegative"],
        "N": ["integer", "positive"],
    },
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


@pytest.fixture(scope="module")
def gambler(ctx: ToolContext) -> ToolOutput:
    out = execute("solve_recurrence", GAMBLER, ctx)
    assert out.status == "ok", out.for_model
    return out


def test_the_schema_has_no_default_condition_and_says_never_to_invent_one() -> None:
    schema = TOOLS["solve_recurrence"].schema()["function"]["parameters"]
    assert set(schema["required"]) == {"equation", "sequence", "index"}
    conditions = schema["properties"]["conditions"]
    assert "Never invent" in conditions["description"]
    assert "LaTeX" in schema["properties"]["equation"]["description"]
    assert "solve_recurrence" in SCALAR_TOOLS


def test_gamblers_ruin_card_text_and_evidence(gambler: ToolOutput) -> None:
    data = gambler.card.data
    assert gambler.card.type == "recurrence"
    assert data["result_latex"].startswith("P_{m} = ")
    assert r"p \neq q" in data["restrictions_latex"]
    assert r"valid only where $p \neq q$" in gambler.for_model
    assert r"special case $p = q$" in gambler.for_model and r"\frac{m}{N}" in gambler.for_model
    assert "premises, not checked" in gambler.for_model
    assert gambler.evidence is not None and gambler.evidence.accepted
    assert (
        gambler.evidence.check == "symbolic_zero"
    )  # the symbolic leg passed; reported, it never decided
    assert data["result_latex"] in gambler.known_latex


def test_the_result_is_one_numbered_formula_with_an_id_that_carries_restrictions_and_premises(
    gambler: ToolOutput,
) -> None:
    assert "recurrence" in SINGLE_RESULT
    assert "recurrence" not in LIST_READERS and "recurrence" not in EXCLUDED_WITH_REASON
    assert result_formula("recurrence", gambler.card.data) == gambler.card.data["result_latex"]
    assert "solve_recurrence" in REFERENCEABLE_TOOLS
    store = ResultStore()
    rid = store.register("solve_recurrence", gambler)
    assert rid is not None
    assert r"p \neq q" in store.restrictions[rid]
    assert any("r = - p - q + 1" in label for label in store.unverified[rid])


def test_without_conditions_the_text_says_it_is_the_general_family(ctx: ToolContext) -> None:
    out = execute(
        "solve_recurrence",
        {"equation": "F_{n+2} = F_{n+1} + F_{n}", "sequence": "F", "index": "n"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "GENERAL solution, a family" in out.for_model
    assert "Never choose values for them" in out.for_model
    assert out.card.data["kind"] == "family"


def test_a_nonlinear_recurrence_is_refused_with_its_reason(ctx: ToolContext) -> None:
    out = execute(
        "solve_recurrence",
        {"equation": "y_{k+1} = y_{k}^2", "sequence": "y", "index": "k"},
        ctx,
    )
    assert out.status == "unsupported"
    assert "reason: nonlinear" in out.for_model
    assert out.known_latex == []
    assert out.evidence is not None and not out.evidence.accepted


BENCHMARK: dict[str, Any] = {
    "equation": r"(n+1)(n+2) x_{n} = 4(n+1)(n+3) x_{n-1} - 4(n+2)(n+3) x_{n-2}",
    "sequence": "x",
    "index": "n",
    "conditions": ["x_{0} = 3", "x_{1} = 4"],
}


def test_polynomial_coefficients_give_a_verified_closed_form_that_says_where_it_starts(
    ctx: ToolContext,
) -> None:
    out = execute("solve_recurrence", BENCHMARK, ctx)
    assert out.status == "ok", out.for_model
    assert out.known_latex and out.known_latex[0].startswith("x_{n} = ")
    assert "the formula holds from index 0 on" in out.for_model
    assert r"n \geq 0" in out.for_model
    assert out.card.data["valid_from"] == 0
    assert out.evidence is not None and out.evidence.accepted


def test_a_recurrence_with_no_closed_form_found_is_not_shown_and_never_says_none_exists(
    ctx: ToolContext,
) -> None:
    out = execute(
        "solve_recurrence",
        {
            "equation": "y_{n} = n y_{n-1} + 1",
            "sequence": "y",
            "index": "n",
            "conditions": ["y_{0} = 1"],
        },
        ctx,
    )
    assert out.status == "unsupported"
    assert "reason: no_closed_form" in out.for_model
    assert "does not mean none exists" in out.for_model
    assert out.known_latex == []


def test_a_vanishing_leading_coefficient_is_refused_with_its_typed_reason(ctx: ToolContext) -> None:
    out = execute(
        "solve_recurrence",
        {
            "equation": r"(n-1) y_{n+2} = (n^2+3n-2) y_{n+1} - 2n(n+1) y_{n}",
            "sequence": "y",
            "index": "n",
            "conditions": ["y_{0} = 2", "y_{1} = 3"],
        },
        ctx,
    )
    assert out.status == "unsupported"
    assert "reason: singular_index" in out.for_model
    assert out.known_latex == []


def test_an_unreadable_condition_carries_its_typed_code(ctx: ToolContext) -> None:
    out = execute("solve_recurrence", {**GAMBLER, "conditions": ["P_{m} = 1"]}, ctx)
    assert out.status == "parse_error"
    assert out.reason_code == "condition_unreadable"
    assert '"code":"condition_unreadable"' in out.for_model


def test_the_tool_is_alone_in_the_recurrence_group_and_a_keyword_loads_it() -> None:
    from minerva_api.agent.prompts import GROUP_TOOLS
    from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text

    assert group_of("solve_recurrence") == "recurrence"
    assert GROUP_TOOLS["recurrence"] == ("solve_recurrence",)
    assert "solve_recurrence" not in CORE_TOOLS
    for text in (
        "Solve the recurrence P_m = p P_{m+1} + q P_{m-1} for the gambler's ruin.",
        "Find a closed form for this difference equation.",
        "Fibonacci numbers in closed form?",
    ):
        assert "recurrence" in groups_in_text(text)
    assert "recurrence" not in groups_in_text("Differentiate x^2 with respect to x.")


def test_the_direct_route(authed: TestClient) -> None:
    body = {**GAMBLER}
    response = authed.post("/v1/compute/recurrence", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok"
    assert data["special_cases"][0]["result_latex"] == r"P_{m} = \frac{m}{N}"


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/recurrence", json=GAMBLER).status_code == 401
