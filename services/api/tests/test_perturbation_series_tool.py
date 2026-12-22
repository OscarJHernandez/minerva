"""The `perturbation_series` tool: wiring, what the model is shown, refusals. The mathematics is in
packages/engine/tests/test_perturbation_series.py."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.mathinput import prepare_arguments
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.tools import MATRIX_ONLY_TOOLS, TOOLS, ToolContext, ToolOutput, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .conftest import register

DUFFING: dict[str, Any] = {
    "equations": [r"\ddot{x} + x + \lambda x^3 = 0"],
    "small_parameter": r"\lambda",
    "conditions": ["$x(0) = A$", r"\dot{x}(0) = 0"],
    "assumptions": {"A": ["positive"]},
}
RIGHT = r"\frac{A^3}{32}(\cos(3t) - \cos(t)) - \frac{3 A^3}{8} t \sin(t)"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def call(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
    """As the loop does: the model's notation is cleaned before the tool runs."""
    cleaned, _ = prepare_arguments("perturbation_series", arguments)
    return execute("perturbation_series", cleaned, ctx)


def test_it_sits_in_a_group_of_its_own() -> None:
    assert (
        group_of("perturbation_series") == "motion_series"
        and "perturbation_series" not in CORE_TOOLS
    )
    # the mechanics group sends the model what it did before (test_turn_context_pin.py)
    assert "perturbation_series" not in GROUP_TOOLS["mechanics"]
    assert "perturbation_series" in MATRIX_ONLY_TOOLS
    assert TOOLS["perturbation_series"].schema()["function"]["parameters"]["required"] == ["action"]


@pytest.mark.parametrize(
    "text",
    [
        "Use perturbation theory for a pendulum with a weak spring.",
        r"I want x(t) = x_0(t) + \lambda x_1(t) + \dots",
        "Find the limit cycle of the van der Pol oscillator.",
        "Remove the secular terms with Lindstedt's method.",
    ],
)
def test_the_words_of_perturbation_theory_load_the_group(text: str) -> None:
    assert "motion_series" in groups_in_text(text)


def test_the_solution_is_known_and_the_users_equation_is_not(ctx: ToolContext) -> None:
    out = call({**DUFFING, "action": "solve", "order": 1}, ctx)
    assert out.status == "ok" and out.card.type == "field_tool"
    assert any(e.startswith("x_{1}(t) =") for e in out.known_latex)
    assert out.quoted_latex and not {q for q, _ in out.quoted_latex} & set(out.known_latex)
    assert "Secular" in out.for_model and "proved" not in out.for_model


def test_a_check_never_gives_the_right_term_or_a_formula_to_repeat(ctx: ToolContext) -> None:
    terms = [r"A \cos(t)", RIGHT.replace("- \\frac{3", "+ \\frac{3")]
    out = call({**DUFFING, "action": "check", "proposed": terms}, ctx)
    assert "first order that fails is 1" in out.for_model
    assert "Do not state the correct term" in out.for_model and not out.known_latex
    good = call(
        {**DUFFING, "action": "check", "proposed": [r"A \cos(t)", RIGHT]},
        ctx,
    )
    assert good.status == "ok" and "Check did not pass" not in good.for_model


def test_the_small_parameter_is_asked_for(ctx: ToolContext) -> None:
    out = call(
        {"action": "solve", "equations": DUFFING["equations"], "order": 1},
        ctx,
    )
    assert out.status == "parse_error" and "Which parameter is small?" in out.for_model
    assert not out.known_latex


def test_a_declared_matrix_is_refused() -> None:
    matrix = ToolContext(
        engine=Engine(budget_limits()), kb=KnowledgeBase.load(), matrices=frozenset({"A"})
    )
    request = {**DUFFING, "action": "check", "conditions": [], "proposed": [r"A \cos(t)"]}
    out = call(request, matrix)
    assert out.card.type == "error" and "declared as a matrix" in out.for_model


def test_the_route(client: TestClient) -> None:
    register(client)
    body = {**DUFFING, "action": "equations", "order": 1, "small_parameter": "lambda"}
    body["conditions"] = ["x(0) = A", r"\dot{x}(0) = 0"]
    response = client.post("/v1/compute/perturbation-series", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "ok"
    assert "Order 1 equation" in [r["label"] for r in response.json()["rows"]]
    assert client.post("/v1/compute/perturbation-series", json={"order": 1}).status_code == 422
