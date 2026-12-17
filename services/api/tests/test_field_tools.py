"""Public compute routes and the chat loop share the real bounded engine operations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.evaluation.cases import load_suite
from minerva_api.agent.evaluation.reference import card_meets
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.llm import Chunk, ToolCall
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FIELDS = {
    "ito-constant-coefficients": "stochastic_process",
    "quadratic-field-single-mode": "field_quantization",
    "finite-gaussian-fourth-moment": "gaussian_functional",
    "free-field-retarded-rest-mode": "free_field_kernel",
    "collinear-clock-event-inverse": "spacetime_kinematics",
}


@pytest.fixture(scope="module")
def tool_context() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


class RequestTool:
    name = "field-tool-fixture"
    provider = "scripted"

    def __init__(self, tool: str, arguments: dict[str, Any]) -> None:
        self.tool = tool
        self.arguments = arguments
        self.sent_tools: set[str] = set()

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        if any(message["role"] == "tool" for message in messages):
            yield Chunk(text="The result and its conditions are in the calculation card.")
        else:
            self.sent_tools = {schema["function"]["name"] for schema in tools}
            if self.tool in self.sent_tools:
                yield Chunk(tool_calls=[ToolCall(self.tool, self.arguments)])


def assert_rows(tool: str, result: dict[str, Any]) -> None:
    assert result["status"] == "ok", result["message"]
    assert result["checks"] and result["conditions"]
    formulas = [row["latex"] for row in result["rows"]]
    if tool == "stochastic_process":
        rows = {row["label"]: row for row in result["rows"]}
        assert rows["mean"]["latex"] == "3 t + 1"
        assert rows["variance"]["latex"] == "4 t"
        assert rows["transition_density"]["condition"] == "V(s,t) > 0"
    elif tool == "spacetime_kinematics":
        assert result["target_events"]["end"] == {"time_latex": "4", "position_latex": "0"}
        assert result["comparisons"][0]["inertial_clock_latex"] == "4"
    elif tool == "gaussian_functional":
        assert r"\frac{3}{4}" in formulas
    else:
        latex = " ".join(formulas)
        if tool == "field_quantization":
            assert "4" in latex and "2" in latex
        else:
            assert r"\sin" in latex and "2" in latex


@pytest.mark.parametrize("case_id", FIELDS)
def test_chat_discovers_tool_and_keeps_engine_result_in_card_and_trace(
    case_id: str, tool_context: ToolContext
) -> None:
    case = next(case for case in load_suite("fields") if case.id == case_id)
    assert case.reference is not None and case.expect_card is not None
    model = RequestTool(FIELDS[case_id], case.reference.arguments)
    observed = asyncio.run(observe(model, case, tool_context, AgentLimits(), routing=False))
    assert model.tool in model.sent_tools
    assert observed.final is not None, observed.error
    card = next(block["card"] for block in observed.final["blocks"] if block["kind"] == "card")
    assert card["type"] == "field_tool"
    assert_rows(model.tool, card["data"])
    assert card_meets(case.expect_card, card) == []
    step = observed.final["trace"][0]
    assert step["name"] == model.tool and step["status"] == "ok"
    assert step["evidence"]["check"] == (
        "symbolic_zero" if model.tool == "spacetime_kinematics" else "none"
    )
    assert step["verified_latex"] == []


@pytest.mark.parametrize("case_id", FIELDS)
def test_compute_route_returns_same_scoped_rows(case_id: str, authed: TestClient) -> None:
    case = next(case for case in load_suite("fields") if case.id == case_id)
    assert case.reference is not None and case.expect_card is not None
    tool = FIELDS[case_id]
    response = authed.post(f"/v1/compute/{tool.replace('_', '-')}", json=case.reference.arguments)
    assert response.status_code == 200
    assert_rows(tool, response.json())
    assert card_meets(case.expect_card, {"data": response.json()}) == []


def test_error_and_matrix_refusal_do_not_supply_formulas(tool_context: ToolContext) -> None:
    out = execute("gaussian_functional", {"kernel": [["x"]]}, tool_context)
    assert out.status == "parse_error"
    assert out.card.data["rows"] == [] and out.known_latex == []
    matrix_context = ToolContext(
        engine=tool_context.engine, kb=tool_context.kb, matrices=frozenset({"A"})
    )
    out = execute(
        "stochastic_process",
        {"diffusion": "A", "parameters": {"A": "positive"}},
        matrix_context,
    )
    assert out.status == "error" and out.error_category == "unsupported"
    assert out.known_latex == []


def test_singleton_parameter_domains_preserve_stochastic_assumptions():
    from minerva_api.agent.arguments import repair_arguments
    from minerva_engine.stochastic_process import StochasticProcessInput

    args = {"diffusion": "eps", "initial_value": "x0", "parameters": {"eps": ["positive"]}}
    fixed, notes = repair_arguments(StochasticProcessInput, args)
    assert fixed == {**args, "parameters": {"eps": "positive"}}
    assert len(notes) == 1
    assert args["parameters"]["eps"] == ["positive"]
    ambiguous = {**args, "parameters": {"eps": ["positive", "unknown"]}}
    assert repair_arguments(StochasticProcessInput, ambiguous) == (ambiguous, ())


def test_chat_schema_and_sandbox_support_relative_photon_commutator(
    tool_context: ToolContext,
) -> None:
    from minerva_api.agent.tools import TOOLS

    tool = TOOLS["free_field_kernel"]
    enum = tool.args_model.model_json_schema()["properties"]["representation"]["enum"]
    assert "relative_to_scalar" in enum
    assert "matched scalar normalization" in tool.description

    output = execute(
        "free_field_kernel",
        {
            "field": "photon",
            "observable": "commutator",
            "mass": "0",
            "representation": "relative_to_scalar",
            "gauge_parameter": "1",
        },
        tool_context,
    )
    assert output.status == "ok"
    assert len(output.card.data["rows"]) == 1
    assert "-\\eta^{\\mu\\nu}" in output.card.data["rows"][0]["latex"]


def test_repeated_mode_and_state_declarations_only_collapse_on_exact_agreement():
    from minerva_api.agent.arguments import repair_arguments
    from minerva_engine.field_quantization import FieldQuantizationInput
    from minerva_engine.stochastic_process import StochasticProcessInput

    args = {
        "lagrangian": "v^2-4*q^2",
        "coordinates": ["q"],
        "velocities": ["v"],
        "assumptions": {"q": ["real"], "v": ["real"], "c": ["positive"]},
    }
    fixed, notes = repair_arguments(FieldQuantizationInput, args)
    assert fixed["assumptions"] == {"c": ["positive"]}
    assert len(notes) == 2
    assert FieldQuantizationInput.model_validate(fixed).lagrangian == args["lagrangian"]
    bad = {**args, "assumptions": {"q": ["positive"]}}
    assert repair_arguments(FieldQuantizationInput, bad) == (bad, ())
    sde = {
        "action": "generator",
        "drift": "3*x",
        "diffusion": "2*x",
        "calculus": "ito",
        "state": "x",
        "state_domain": "positive",
        "parameters": {"x": ["positive"]},
    }
    fixed, notes = repair_arguments(StochasticProcessInput, sde)
    assert fixed["parameters"] == {} and fixed["state_domain"] == "positive"
    assert len(notes) == 2
    bad = {**sde, "parameters": {"x": "real"}}
    assert repair_arguments(StochasticProcessInput, bad) == (bad, ())


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("My SDE has state-dependent noise.", "stochastic"),
        (
            "For three-dimensional Brownian-motion, how does a localized particle spread?",
            "stochastic",
        ),
        ("Can we check the free-space heat kernel?", "stochastic"),
        ("Can we check a Euclidean vacuum oscillator?", "quantum_fields"),
        ("I want a path-integral derivation of the covariance.", "quantum_fields"),
        ("I am exploring a regulated Gaussian field.", "quantum_fields"),
        ("What changes for paired Grassmann fields?", "quantum_fields"),
    ],
)
def test_research_questions_load_the_relevant_tools(question, expected):
    from minerva_api.agent.toolsets import groups_in_text

    assert expected in groups_in_text(question)


def test_chat_isotropic_diffusion_checks_symbolic_diffusivity_and_rejects_matrix(
    tool_context: ToolContext,
) -> None:
    arguments = {
        "action": "isotropic_diffusion",
        "isotropic": {"dimension": 3, "diffusivity": "D", "parameters": {"D": "positive"}},
    }
    output = execute("stochastic_process", arguments, tool_context)
    assert output.status == "ok"
    assert "heat_kernel_displaced_radial_density" in output.for_model
    assert "6 D t" in output.for_model
    assert all(check["passed"] for check in output.card.data["checks"])

    matrix_context = ToolContext(
        engine=tool_context.engine, kb=tool_context.kb, matrices=frozenset({"D"})
    )
    refused = execute("stochastic_process", arguments, matrix_context)
    assert refused.card.type == "error"
    assert "declared as a matrix" in refused.for_model


def test_compute_route_returns_isotropic_heat_kernel(authed: TestClient) -> None:
    response = authed.post(
        "/v1/compute/stochastic-process",
        json={
            "action": "isotropic_diffusion",
            "isotropic": {"dimension": 3, "diffusivity": "D", "parameters": {"D": "positive"}},
        },
    )
    assert response.status_code == 200
    report = response.json()
    assert report["status"] == "ok"
    assert all(check["passed"] for check in report["checks"])
    assert any(row["label"] == "heat_kernel_displaced_radial_density" for row in report["rows"])


@pytest.mark.parametrize("action", ["canonical", "all", "euclidean_kernel"])
def test_mode_guidance_distinguishes_mass_normalization_from_frequency(action, tool_context):
    out = execute(
        "field_quantization",
        dict(coordinates=["q"], mass_matrix=[["3"]], stiffness_matrix=[["12"]], action=action),
        tool_context,
    )
    assert out.status == "ok"
    assert ("stop at those rows" in out.for_model) == (action != "euclidean_kernel")
    if action != "euclidean_kernel":
        assert "does not imply unit frequency" in out.for_model
        assert "original mass matrix to normalized velocities" in out.for_model
        assert "stop at those rows" not in str(out.card.data)
