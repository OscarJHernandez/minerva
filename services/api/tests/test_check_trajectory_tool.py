"""The `check_trajectory` tool: wiring, what the model is shown, refusals. The mathematics is in
packages/engine/tests/test_check_trajectory.py."""

from __future__ import annotations

from dataclasses import replace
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

OSCILLATOR: dict[str, Any] = {
    "lagrangian": r"L = \frac{1}{2} m \dot{x}^2 - \frac{1}{2} k x^2",
    "coordinates": ["x"],
}
TRIAL = {"q": {"x(t)": r"$A \cos(\omega t)$"}}
HAMILTONIAN: dict[str, Any] = {
    "hamiltonian": r"H = \frac{p^2}{2m} + \frac{1}{2} k q^2",
    "coordinates": ["q"],
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def call(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
    """As the loop does: the model's notation is cleaned before the tool runs."""
    cleaned, _ = prepare_arguments("check_trajectory", arguments)
    return execute("check_trajectory", cleaned, ctx)


def test_it_sits_in_a_group_of_its_own() -> None:
    assert group_of("check_trajectory") == "trajectory" and "check_trajectory" not in CORE_TOOLS
    # the mechanics group sends the model what it did before (test_turn_context_pin.py)
    assert "check_trajectory" not in GROUP_TOOLS["mechanics"]
    assert "check_trajectory" in MATRIX_ONLY_TOOLS
    assert "paths" in TOOLS["check_trajectory"].schema()["function"]["parameters"]["required"]


@pytest.mark.parametrize(
    "text",
    [
        "I try x(t) = A cos(wt) in this Lagrangian",
        r"Take the Lagrangian $L = \frac12 m \dot x^2 - \frac12 k x^2$. My guess is $x(t) = A\cos(\omega t)$.",
        "does q(t), p(t) satisfy Hamilton's equations?",
        "Compare the action of these paths",
        "Here is a trial trajectory; is it a solution of the equations of motion?",
        "I have q(t) = a sin t and p(t) = m a cos t",
        "Check that x(t)=A cos(wt) is a solution for L = 1/2 m xdot^2 - 1/2 k x^2",
        "What is the action S along x(t)=vt for a free particle, L=m xdot^2/2, from t=0 to T?",
        "Is r=R, phi=Omega t an allowed motion for the Kepler Lagrangian?",
        r"Substitute $x(t)=e^{-bt/2}\cos(\omega t)$ into $L=e^{bt}(\frac12\dot x^2-\frac12x^2)$. Does it work?",
        "Evaluate the phase-space action of q=cos t, p=-sin t with H=(p^2+q^2)/2",
        r"$H=\frac{p^2}{2m}$. I claim $x(t)=x_0+p_0t/m$. Correct?",
        "Does θ(t)=θ0 cos(√(g/l) t) satisfy the full pendulum equation?",
        "x(t) = v t with L = ½mẋ²: right?",
    ],
)
def test_a_proposed_path_loads_the_group(text: str) -> None:
    assert "trajectory" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Derive the equations of motion of a double pendulum from its Lagrangian.",
        "Use action-angle variables for the pendulum.",
        "Evaluate the path integral of a free particle.",
        "Let p(t) = 0.05 be the prevalence.",
        "Try to factor x^2 - 1.",
        "Solve the equations of motion of the harmonic oscillator numerically.",
        "Find the stationary path of this action numerically.",
        "Simulate L = m xdot^2/2 - k x^2/2 from x(0) = 1 for 10 s.",
        "Derive the equations of motion for L = m xdot^2/2 - m g x. What is x(t) = ?",
        "L = m xdot^2/2 + x f(t) with the drive f(t) = F cos(w t): derive the equation of motion.",
        "A rod of length L = 2 m swings with x(t) = 0.1 cos(3t); how fast is its tip?",
        "h = 10 and y(t) = h - g t^2/2: when does it land?",
        "Does y(t) = e^{-t} satisfy the differential equation y' = -y?",
        "Solve the pendulum equation numerically with theta(0) = 0.1.",
        "Find the general solution of the harmonic oscillator.",
    ],
)
def test_other_questions_do_not(text: str) -> None:
    assert "trajectory" not in groups_in_text(text)


def test_a_wrong_path_names_the_equation_and_not_the_right_path(ctx: ToolContext) -> None:
    out = call({**OSCILLATOR, "paths": [TRIAL]}, ctx)
    assert out.status == "ok" and out.card.type == "field_tool"
    assert "does not solve the equations of motion" in out.for_model
    assert "Do not write the right path" in out.for_model
    assert any(e.startswith(r"\frac{d}{dt}") for e in out.known_latex)
    # the user's path and the condition on it are quoted, never verified results
    quoted = {q for q, _ in out.quoted_latex}
    assert quoted and not quoted & set(out.known_latex)
    assert not any("k - m" in e and e.endswith("= 0") for e in out.known_latex)
    assert "minimum" not in out.for_model and "proved" not in out.for_model


def test_a_right_path_is_said_to_solve_them(ctx: ToolContext) -> None:
    path = {"q": {"x": r"A \cos(\sqrt{k/m} t)"}}
    signs = {"k": ["positive"], "m": ["positive"], "A": ["real"]}
    out = call({**OSCILLATOR, "paths": [path], "assumptions": signs}, ctx)
    assert "solves the equations of motion" in out.for_model
    assert "Do not write the right path" not in out.for_model


def test_the_users_actions_are_compared(ctx: ToolContext) -> None:
    paths = [
        {"label": "line", "q": {"x": "t"}},
        {"label": "bent", "q": {"x": "t^2"}},
    ]
    request = {**OSCILLATOR, "paths": paths, "lower": "$0$", "upper": 1, "values": {"m": 1, "k": 1}}
    out = call(request, ctx)
    # by hand: 1/2 - 1/6 and 2/3 - 1/10
    assert r"\approx 0.333333333" in out.for_model and r"\approx 0.566666666" in out.for_model
    assert "need not be its smallest value" in out.for_model


def test_what_the_user_did_not_write_is_labelled(ctx: ToolContext) -> None:
    said = replace(ctx, user_messages=[r"I try $x(t) = A\cos(\omega t)$ in this Lagrangian"])
    own = call({**OSCILLATOR, "paths": [TRIAL]}, said)
    assert "Assumed by the assistant" not in own.for_model
    other = call({**OSCILLATOR, "paths": [{"q": {"x": r"B \sin(\omega t)"}}]}, said)
    assert "Assumed by the assistant" in other.for_model
    assert any("Assumed by the assistant" in c for c in other.card.data["conditions"])


def test_the_momenta_are_asked_for(ctx: ToolContext) -> None:
    path = {"q": {"q": r"A \cos(\omega t)"}}
    out = call({**HAMILTONIAN, "paths": [path]}, ctx)
    assert out.status == "parse_error" and "missing_argument" in out.for_model
    assert not out.known_latex
    named = call({**HAMILTONIAN, "momenta": ["p"], "paths": [path]}, ctx)
    assert named.status == "ok" and "does not solve" in named.for_model


@pytest.mark.parametrize("name", ["m", "A"])
def test_a_declared_matrix_is_refused_in_the_system_and_in_a_path(
    name: str, ctx: ToolContext
) -> None:
    out = call({**OSCILLATOR, "paths": [TRIAL]}, replace(ctx, matrices=frozenset({name})))
    assert out.card.type == "error" and "declared as a matrix" in out.for_model


def test_the_route(client: TestClient) -> None:
    register(client)
    body = {
        "lagrangian": r"\frac{1}{2} \dot{x}^2",
        "coordinates": ["x"],
        "paths": [{"q": {"x": "a t + b"}}],
    }
    response = client.post("/v1/compute/trajectory", json=body)
    assert response.status_code == 200, response.text
    assert "solves the equations of motion" in response.json()["message"]
    assert client.post("/v1/compute/trajectory", json={"paths": []}).status_code == 422
