r"""`\Phi(x)` is the normal distribution function only when the user's own messages say so (QA 2026-12-22)."""

from __future__ import annotations

from typing import Any

import mpmath
import pytest
from minerva_api.agent.normal_cdf import HINT, phi_hint, read_normal_cdf
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

NORMAL = [
    "Take a normal sample of size $n$. The power is $1 - \\Phi(c - \\theta) + \\Phi(-c - \\theta)$."
]
POWER = r"1 - \Phi\left(c - \theta\right) + \Phi(-c - \theta)"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def read(latex: str, messages: list[str] | None, tool: str = "simplify", **more: Any) -> str:
    arguments, notes = read_normal_cdf(tool, {"latex": latex, **more}, messages)
    assert bool(notes) == (arguments["latex"] != latex)
    assert all(n.kind == "normal_cdf" and n.source == latex for n in notes)
    return arguments["latex"]


@pytest.mark.parametrize(
    "message",
    [
        "Here $\\Phi$ is the standard normal cdf.",
        "X is normally distributed with mean 0.",
        "Use the Gaussian distribution.",
        "Let $X \\sim N(0,1)$.",
        "Define $\\Phi(x) = P(Z \\le x)$, the standard normal distribution function.",
    ],
)
def test_the_user_says_normal(message: str) -> None:
    assert "erf" in read(r"\Phi(x)", [message])


@pytest.mark.parametrize(
    "message",
    [
        "The potential $\\Phi(r)$ outside the sphere, along the normal to the surface.",
        "Find the normal modes for the potential $\\Phi(x)$.",
        "The flux is $\\Phi(t) = B A t$, with Gaussian noise added.",  # defined as something else
        "Simplify this.",
    ],
)
def test_another_phi_is_left_alone(message: str) -> None:
    assert read(r"\Phi(x)", [message]) == r"\Phi(x)"


def test_without_the_users_messages_nothing_is_read() -> None:
    assert read(r"\Phi(x)", None) == r"\Phi(x)"


@pytest.mark.parametrize(
    "latex",
    [r"\Phi x + \Phi(x)", r"\Phi^{-1}(x)", r"\Phi(x)^2", r"\Phi(x, y)", r"\Phi(x", r"\Phi()"],
)
def test_a_phi_not_applied_to_one_bracket_is_left_alone(latex: str) -> None:
    assert read(latex, NORMAL) == latex


def test_a_declared_or_valued_phi_and_other_tools_are_left_alone() -> None:
    assert read(r"\Phi(x)", NORMAL, "evaluate_numeric", values={"Phi": "2"}) == r"\Phi(x)"
    assert read(r"\Phi(x)", NORMAL, assumptions={"Phi": ["real"]}) == r"\Phi(x)"
    assert read(r"\Phi(x)", NORMAL, "vector_calculus") == r"\Phi(x)"


def test_the_hint_says_how_phi_was_read() -> None:
    assert phi_hint("simplify", {"latex": r"\Phi(x)"}) == HINT
    assert phi_hint("simplify", {"latex": r"\Phi + x"}) is None
    assert phi_hint("evaluate_numeric", {"latex": r"\Phi(x)", "values": {"Phi": "2"}}) is None


def test_the_power_of_a_two_sided_test_has_its_value(ctx: ToolContext) -> None:
    values = {"c": "1.96", "theta": "1"}
    arguments, _ = read_normal_cdf(
        "evaluate_numeric", {"action": "evaluate", "latex": POWER, "values": values}, NORMAL
    )
    out = execute("evaluate_numeric", arguments, ctx)
    # by mpmath's own normal distribution function, not erf
    expected = 1 - mpmath.ncdf(mpmath.mpf("0.96")) + mpmath.ncdf(mpmath.mpf("-2.96"))
    assert out.status == "ok"
    assert mpmath.nstr(expected, 10)[:9] in out.for_model
    # the wrong twin: read as letters, the call has no value for Phi and the text says why
    letters = execute(
        "evaluate_numeric", {"action": "evaluate", "latex": POWER, "values": values}, ctx
    )
    assert letters.status != "ok" and HINT in letters.for_model


def test_the_letter_reading_is_never_silent(ctx: ToolContext) -> None:
    out = execute("integrate", {"latex": r"\Phi(x)", "variable": "x"}, ctx)
    assert HINT in out.for_model
