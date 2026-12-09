"""`integrate` of an integrable endpoint singularity with no closed form: the model is told the verdict is exact and
the number is a labelled estimate, never a formula; an undeclared exponent names the parameter to declare."""

import mpmath
import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

DESCENT = r"\frac{\sqrt{1+\frac{1}{4x}}}{\sqrt{2\cdot 9.81\cdot\sqrt{x}}}"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_the_descent_time_is_an_estimate_with_an_exact_verdict(ctx: ToolContext) -> None:
    out = execute("integrate", {"latex": DESCENT, "variable": "x", "lower": "0", "upper": "1"}, ctx)
    assert out.status == "ok", out.for_model
    assert "converges_absolutely" in out.for_model
    assert "NUMERICAL ESTIMATE ONLY: 0.58409756560" in out.for_model
    assert "no closed-form value is shown" in out.for_model
    assert "state the verdict only" not in out.for_model
    assert out.known_latex == []  # an estimate is never a verified formula
    with mpmath.workdps(30):
        x = mpmath.mpf
        want = mpmath.quad(
            lambda t: (
                4 * t**3 * mpmath.sqrt(1 + 1 / (4 * t**4)) / mpmath.sqrt(2 * x("9.81") * t**2)
            ),
            [0, 1],
        )
    assert abs(float(want) - 0.5840975656005) < 1e-12


def test_a_divergent_integrand_gets_no_estimate(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {"latex": r"\frac{1}{x\sqrt{1+x}}", "variable": "x", "lower": "0", "upper": "1"},
        ctx,
    )
    assert "NUMERICAL ESTIMATE" not in out.for_model
    assert "VERIFIED DIVERGENCE" in out.for_model


def test_an_undeclared_exponent_names_what_to_declare(ctx: ToolContext) -> None:
    args = {"latex": "x^{n}", "variable": "x", "lower": "0", "upper": "1"}
    refused = execute("integrate", args, ctx)
    assert "Declare n real" in refused.for_model
    accepted = execute("integrate", {**args, "assumptions": {"n": ["positive"]}}, ctx)
    assert accepted.status == "ok" and r"\frac{1}{n + 1}" in accepted.for_model


def test_a_symbolic_exponent_that_is_not_decided_says_why(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {
            "latex": r"\frac{\sqrt{1+n^2 x^{2n-2}}}{\sqrt{2 g x^{n}}}",
            "variable": "x",
            "lower": "0",
            "upper": "1",
            "assumptions": {"n": ["positive"], "g": ["positive"]},
        },
        ctx,
    )
    assert out.status != "ok"
    assert "why convergence is not decided" in out.for_model
    assert "numeric value for the parameter" in out.for_model
