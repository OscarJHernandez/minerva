"""Differentiation under the integral sign: `integrate(..., parameter=t)`.

The Leibniz form is shown only if a central difference in t of quadrature of the ORIGINAL integral
agrees with it at sampled parameter values. Its conditions (a real parameter, real ordered bounds,
continuity of f and df/dt, differentiable bounds, convergence for an infinite bound) are decided
from the declared assumptions or reported as `conditions_not_satisfied`.
"""

import time

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.leibniz import check_leibniz, continuity_condition


def leibniz(
    engine: Engine,
    source: str,
    lower: str,
    upper: str,
    parameter: str = "t",
    var: str = "x",
    **assumptions: list[str],
):
    return engine.integrate(
        ExpressionInput(input=source, format="latex", assumptions=assumptions),
        var,
        lower=lower,
        upper=upper,
        parameter=parameter,
    )


T = sp.Symbol("t", positive=True)
X = sp.Symbol("x")


def value(result, **symbols: sp.Symbol) -> sp.Expr:
    return sp.sympify(result.result_text, locals={"t": T, **symbols})


@pytest.mark.parametrize(
    ("source", "lower", "upper", "expected"),
    [
        # both bounds fixed: only the integral of df/dt
        (r"\sin(t x)", "0", "1", (T * sp.sin(T) + sp.cos(T) - 1) / T**2),
        (r"\frac{1}{x + t}", "0", "1", -1 / (T * (T + 1))),
        # a moving upper bound: f(b) b' + integral of df/dt = 2 t^4 + t^4 / 2
        ("x t", "0", "t^2", sp.Rational(5, 2) * T**4),
        # both bounds move: f(t + 1) - f(t) + integral of x = d/dt (t^2 + t/2)
        ("x t", "t", "t + 1", 2 * T + sp.Rational(1, 2)),
        # an infinite bound with convergence established
        (r"\exponentialE^{-t x}", "0", r"\infty", -1 / T**2),
        (r"\frac{\exponentialE^{-t x}}{x}", "1", r"\infty", -sp.exp(-T) / T),
    ],
)
def test_leibniz_gives_exact_values(engine: Engine, source, lower, upper, expected) -> None:
    result = leibniz(engine, source, lower, upper, t=["positive"])
    assert result.status is Status.OK, result.message
    assert result.result_kind == "closed_form"
    assert result.parameter == "t"
    assert sp.simplify(value(result) - expected) == 0
    assert result.leibniz is not None
    assert result.leibniz.integral_evaluated
    assert result.leibniz.verification.passed
    assert result.leibniz.verification.points_checked >= 4
    assert result.notation_latex is not None and result.notation_latex.startswith(r"\frac{d}{d t}")


def test_the_rotating_rod_by_its_length(engine: Engine) -> None:
    result = leibniz(
        engine,
        r"B \omega r",
        "0",
        "L",
        parameter="L",
        var="r",
        B=["positive"],
        L=["positive"],
        omega=["positive"],
    )
    assert result.status is Status.OK, result.message
    assert result.result_latex == r"B L \omega"
    assert result.leibniz is not None
    assert result.leibniz.upper_term_latex == r"B L \omega"
    assert result.leibniz.lower_term_latex == "0"


def test_the_boundary_terms_are_reported(engine: Engine) -> None:
    result = leibniz(engine, "x t", "0", "t^2", t=["positive"])
    assert result.leibniz is not None
    assert result.leibniz.upper_term_latex == "2 t^{4}"
    assert result.leibniz.lower_term_latex == "0"
    assert result.leibniz.integral_value_latex == r"\frac{t^{4}}{2}"


def test_an_unevaluated_integral_is_a_representation(engine: Engine) -> None:
    result = leibniz(engine, r"\exponentialE^{-x^2} \cos(t x)", "0", "1", t=["real"])
    assert result.status is Status.OK, result.message
    assert result.result_kind == "representation"
    assert result.result_latex is None  # never a closed form
    assert result.representation_latex is not None
    assert r"\int" in result.representation_latex
    assert result.leibniz is not None
    assert not result.leibniz.integral_evaluated
    assert result.leibniz.verification.passed
    assert any("REPRESENTATION" in n for n in result.notes)


def test_a_representation_with_a_moving_bound(engine: Engine) -> None:
    result = leibniz(engine, r"\exponentialE^{-x^2} \cos(t x)", "0", "t", t=["positive"])
    assert result.status is Status.OK, result.message
    assert result.result_kind == "representation"
    assert result.representation_latex is not None
    assert r"\mathrm{e}^{- t^{2}}" in result.representation_latex  # f(b, t) b'
    assert r"\int" in result.representation_latex


# --- honesty -------------------------------------------------------------------------------
def test_a_complex_parameter_is_refused(engine: Engine) -> None:
    result = leibniz(engine, "x t", "0", "1")
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.conditions_latex == [r"t \in \mathbb{R}"]


def test_undecidable_bound_order_is_refused(engine: Engine) -> None:
    result = leibniz(engine, "x t", "a", "t", t=["real"], a=["real"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.conditions_latex == [r"a \le t"]
    assert result.result_latex is None


def test_continuity_is_not_assumed(engine: Engine) -> None:
    # t real: x + t may vanish on [0, 1]; t positive: it cannot.
    real = leibniz(engine, r"\frac{1}{x + t}", "0", "1", t=["real"])
    assert real.status is Status.CONDITIONS_NOT_SATISFIED
    assert real.conditions_latex == [r"t + x \neq 0"]
    assert leibniz(engine, r"\frac{1}{x + t}", "0", "1", t=["positive"]).status is Status.OK


def test_a_non_differentiable_integrand_is_refused(engine: Engine) -> None:
    result = leibniz(engine, r"\left|x - t\right|", "0", "1", t=["real"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED  # d|x - t|/dt is a sign


def test_a_divergent_integral_is_not_a_value(engine: Engine) -> None:
    # d/dt of the integral of t/x from 1 to infinity: the integral of 1/x diverges.
    result = leibniz(engine, r"\frac{t}{x}", "1", r"\infty", t=["positive"])
    assert result.status in (Status.UNSUPPORTED, Status.CONDITIONS_NOT_SATISFIED)
    assert result.result_latex is None
    assert result.representation_latex is None


def test_convergence_for_an_infinite_bound_is_not_assumed(engine: Engine) -> None:
    result = leibniz(engine, r"\exponentialE^{-t x}", "0", r"\infty", t=["real"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


def test_bounds_are_required(engine: Engine) -> None:
    result = engine.integrate(
        ExpressionInput(input="x t", assumptions={"t": ["real"]}), "x", parameter="t"
    )
    assert result.status is Status.PARSE_ERROR


def test_parameter_equal_to_variable_is_refused(engine: Engine) -> None:
    assert leibniz(engine, "x", "0", "1", parameter="x").status is Status.PARSE_ERROR


# --- the verifier: wrong twins --------------------------------------------------------------
def _check(candidate: sp.Expr, remaining: sp.Expr | None = None):
    # I(t) = integral of x t from 0 to t^2 = t^5 / 2, so I'(t) = 5 t^4 / 2.
    return check_leibniz(
        X * T,
        X,
        T,
        sp.Integer(0),
        T**2,
        candidate,
        remaining,
        deadline=time.monotonic() + 30,
    )


def test_the_right_leibniz_form_passes() -> None:
    assert _check(sp.Rational(5, 2) * T**4).passed
    # boundary term in closed form, the integral of df/dt = x left to quadrature
    assert _check(2 * T**4, X).passed


@pytest.mark.parametrize(
    "wrong",
    [
        -2 * T**4 + T**4 / 2,  # sign error in the boundary term
        T**4 / 2,  # f(b) b' dropped
        sp.Rational(5, 2) * T**4 + sp.Float("1e-6"),  # off by 1e-6
        sp.Rational(5, 2) * T**4 * (1 + sp.Float("1e-6")),  # relative 1e-6
    ],
)
def test_wrong_twins_are_rejected(wrong: sp.Expr) -> None:
    check = _check(wrong)
    assert not check.passed
    assert check.points_agreed < check.points_checked


def test_a_wrong_representation_is_rejected() -> None:
    assert not _check(-2 * T**4, X).passed  # sign of the boundary term
    assert not _check(sp.Integer(0), X).passed  # boundary term dropped


def test_continuity_condition_ladder() -> None:
    t_real = sp.Symbol("t", real=True)
    assert continuity_condition(1 / (X + T), X, sp.Integer(0), sp.Integer(1)) is None
    assert continuity_condition(1 / (X + t_real), X, sp.Integer(0), sp.Integer(1)) is not None
    assert continuity_condition(sp.sqrt(X + T), X, sp.Integer(0), sp.Integer(1)) is None
    assert continuity_condition(sp.sqrt(X), X, sp.Integer(0), sp.Integer(1)) == "x > 0"
    assert continuity_condition(sp.log(X), X, sp.Integer(1), sp.Integer(2)) is None
    assert continuity_condition(sp.tan(X), X, sp.Integer(0), sp.Integer(1)) is not None


def test_a_candidate_that_is_not_verified_shows_nothing(engine: Engine) -> None:
    # e^{t x^3} up to t: at the larger sampled t the integrand exceeds the quadrature's range, which
    # counts as no agreement. Neither the derivative nor any part of the Leibniz form is returned.
    result = leibniz(engine, r"\exponentialE^{t x^3}", "0", "t", t=["positive"])
    assert result.status is Status.NOT_VERIFIED
    assert result.result_latex is None and result.representation_latex is None
    assert result.leibniz is None
    assert "not reliable" in result.message
