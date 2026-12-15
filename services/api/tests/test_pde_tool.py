"""The `pde` tool: in the `green` group only, nothing defaulted, results worded as checked numerically, refusals say
nothing is shown, keywords load the group without disturbing the others."""

from __future__ import annotations

import pytest
from minerva_api.agent.prompts import GROUP_SUMMARY, GROUP_TOOLS
from minerva_api.agent.tools import SCALAR_TOOLS, TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


LAPLACE3 = {
    "action": "green",
    "equation": "laplace",
    "dimension": 3,
    "domain": "free",
    "sign": "delta",
}


def test_it_lives_in_the_green_group_only() -> None:
    assert group_of("pde") == "green" and "pde" in GROUP_TOOLS["green"]
    assert "pde" not in CORE_TOOLS
    assert sum("pde" in tools for tools in GROUP_TOOLS.values()) == 1
    assert GROUP_SUMMARY["green"] == "Green's functions, PDEs"
    assert "pde" in SCALAR_TOOLS


@pytest.mark.parametrize(
    "text",
    [
        "Solve the heat equation on [0, pi] with u(x, 0) = x(pi - x)",
        "What is the retarded Green's function of the wave equation in 3D?",
        "Fundamental solution of Laplace's equation in two dimensions",
        "Use separation of variables for this PDE",
        "Solve u_t + 2 u_x = 0 by the method of characteristics",
        "Use the method of images for a grounded plane",
        "Poisson's equation in a ball",
    ],
)
def test_keywords_load_the_group(text: str) -> None:
    assert "green" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Poisson distribution with mean 3",
        "Compute the Poisson bracket {q, p}",
        "the characteristics of this dataset",
    ],
)
def test_other_words_do_not(text: str) -> None:
    assert "green" not in groups_in_text(text)


def test_heat_kernel_words_also_keep_the_stochastic_group() -> None:
    groups = groups_in_text("the heat kernel in one dimension")
    assert "green" in groups and "stochastic" in groups


def test_the_schema_leaves_every_choice_to_the_user() -> None:
    parameters = TOOLS["pde"].schema()["function"]["parameters"]
    assert parameters["required"] == ["action"]
    assert "format" not in parameters["properties"]
    for name in (
        "sign",
        "wave_operator",
        "dimension",
        "domain",
        "boundary",
        "terms",
        "diffusivity",
    ):
        assert parameters["properties"][name].get("default") is None
    assert "USER" in TOOLS["pde"].description
    for name in ("diffusivity", "initial", "speed", "boundary_data"):
        assert "LaTeX" in parameters["properties"][name]["description"]


def test_a_result_is_checked_numerically_and_carries_its_convention(ctx: ToolContext) -> None:
    out = execute("pde", LAPLACE3, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.type == "field_tool" and out.card.tool == "pde"
    assert "Convention:" in out.for_model and "never proved" in out.for_model
    assert "\\frac{1}{4 \\pi r}" in out.for_model
    assert out.evidence is not None and out.evidence.symbolic_zero is not True


def test_a_series_reports_its_measured_error(ctx: ToolContext) -> None:
    out = execute(
        "pde",
        {
            "action": "separate",
            "equation": "heat",
            "left": "dirichlet",
            "right": "dirichlet",
            "length": "1",
            "diffusivity": "1",
            "initial": "x(1 - x)",
            "terms": 6,
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "Measured (not a bound)" in out.for_model


def test_a_missing_convention_is_asked_for(ctx: ToolContext) -> None:
    out = execute("pde", {**LAPLACE3, "sign": None}, ctx)
    assert out.status == "conditions_not_satisfied"
    assert "reason=convention_missing" in out.for_model
    assert "do not state a Green's function or a solution yourself" in out.for_model


def test_a_damaged_coefficient_is_a_typed_refusal(ctx: ToolContext) -> None:
    out = execute(
        "pde",
        {
            "action": "green",
            "equation": "heat",
            "dimension": 1,
            "domain": "free",
            "sign": "delta",
            "diffusivity": "\\frac{1}{",
        },
        ctx,
    )
    assert out.status == "parse_error" and "reason=coefficient_unreadable" in out.for_model


def test_a_nonlinear_equation_is_refused(ctx: ToolContext) -> None:
    out = execute("pde", {"action": "characteristics", "speed": "u", "initial": "x"}, ctx)
    assert out.status == "unsupported" and "reason=nonlinear" in out.for_model


def test_a_declared_matrix_is_refused(ctx: ToolContext) -> None:
    from minerva_api.agent.tools import ToolContext as Ctx

    matrix_ctx = Ctx(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    out = execute("pde", {"action": "characteristics", "speed": "A", "initial": "x"}, matrix_ctx)
    assert out.status != "ok"


# --- the direct route
def test_the_direct_route(authed) -> None:  # type: ignore[no-untyped-def]
    response = authed.post("/v1/compute/pde", json=LAPLACE3)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok" and data["action"] == "green" and data["convention"]
    refused = authed.post("/v1/compute/pde", json={**LAPLACE3, "dimension": None}).json()
    assert refused["reason"] == "dimension_missing" and refused["result_latex"] is None


def test_the_direct_route_requires_authentication(client) -> None:  # type: ignore[no-untyped-def]
    assert client.post("/v1/compute/pde", json=LAPLACE3).status_code == 401
