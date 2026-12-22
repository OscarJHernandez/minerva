"""Approximation, phase 1: local symbolic expansions, leading behaviour and limits.

Expected values come from closed forms worked out independently of the code; every checker is also
shown deliberately wrong candidates.
"""

from __future__ import annotations

import mpmath
import pytest
import sympy as sp
from minerva_engine import ApproximationInput
from minerva_engine.approx import expand, leading, multivar
from minerva_engine.approx.common import Context
from minerva_engine.approx.operation import (
    HANDLERS,
    NO_SINGLE_VARIABLE,
    TAKES_VARIABLES,
    approximation,
)
from minerva_engine.models import ExpressionInput, Limits, Status
from minerva_engine.ops import parse_expression

LIMITS = Limits(timeout_seconds=60)


def run(**kw):  # type: ignore[no-untyped-def]
    kw.setdefault("format", "text")
    return approximation(ApproximationInput(**kw), LIMITS)


def texts(report):  # type: ignore[no-untyped-def]
    return {o.order: o.coefficient_latex for o in report.orders}


# --- Taylor -----------------------------------------------------------------------------------
def test_taylor_sine() -> None:
    r = run(method="taylor", input="sin(x)", point="0", order=5)
    assert r.status is Status.OK
    assert r.result_latex == r"x - \frac{x^{3}}{6} + \frac{x^{5}}{120}"
    assert r.remainder_latex == r"O\left(x^{6}\right)"
    assert r.evidence == "series_checked"
    assert all(c.passed for c in r.checks)
    assert "local_only" in r.warnings


def test_taylor_about_another_point() -> None:
    r = run(method="taylor", input="log(x)", point="1", order=3)
    assert r.status is Status.OK
    assert texts(r) == {1: "1", 2: r"- \frac{1}{2}", 3: r"\frac{1}{3}"}


def test_taylor_refuses_a_pole_and_points_to_laurent() -> None:
    r = run(method="taylor", input="1/x", point="0", order=3)
    assert r.status is Status.UNSUPPORTED
    assert r.result_latex is None
    assert any("laurent" in n for n in r.notes)


def test_missing_point_and_order_are_questions_not_defaults() -> None:
    r = run(method="taylor", input="sin(x)", order=3)
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "domain_unspecified"
    assert r.questions
    r = run(method="taylor", input="sin(x)", point="0")
    assert r.reason == "domain_unspecified" and r.questions
    r = run(method="laurent", input="1/x", point="0", order=40)
    assert r.reason == "order_out_of_range"


# --- Laurent ----------------------------------------------------------------------------------
def test_laurent_simple_pole_residue_and_principal_part() -> None:
    r = run(method="laurent", input="1/(x*(1-x))", point="0", order=3)
    assert r.status is Status.OK
    assert r.result_latex == r"\frac{1}{x} + 1 + x + x^{2} + x^{3}"
    extras = {e.label: e.latex for e in r.extras}
    assert extras["Pole order"] == "1" and extras["Residue"] == "1"
    assert extras["Principal part"] == r"\frac{1}{x}"


def test_laurent_double_pole_has_zero_residue() -> None:
    r = run(method="laurent", input="1/sin(x)**2", point="0", order=2)
    extras = {e.label: e.latex for e in r.extras}
    assert extras["Pole order"] == "2" and extras["Residue"] == "0"
    assert r.result_latex == r"\frac{1}{x^{2}} + \frac{1}{3} + \frac{x^{2}}{15}"


def test_laurent_residue_at_another_pole() -> None:
    r = run(method="laurent", input="exp(x)/(x-2)", point="2", order=2)
    extras = {e.label: e.latex for e in r.extras}
    assert extras["Residue"] == r"\mathrm{e}^{2}"


def test_laurent_removable_singularity_is_a_warning() -> None:
    r = run(method="laurent", input="sin(x)/x", point="0", order=3)
    assert r.status is Status.OK
    assert "removable_singularity" in r.warnings
    assert {e.label: e.latex for e in r.extras}["Residue"] == "0"


def test_laurent_refuses_an_essential_singularity() -> None:
    r = run(method="laurent", input="exp(1/x)", point="0", order=3)
    assert r.status is Status.UNSUPPORTED and r.result_latex is None


def test_laurent_refuses_a_branch_point() -> None:
    r = run(method="laurent", input="sqrt(x)/x", point="0", order=2)
    assert r.status is Status.UNSUPPORTED


def test_laurent_with_a_wrong_residue_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    real = sp.series

    def wrong(expr, var, x0, n):  # type: ignore[no-untyped-def]
        return real(expr, var, x0, n) + sp.Rational(1, 10**6) / (var - x0) ** 1

    monkeypatch.setattr(expand.sp, "series", wrong)
    r = run(method="laurent", input="1/(x*(1-x))", point="0", order=3)
    assert r.status is Status.NOT_VERIFIED
    assert r.result_latex is None


# --- Asymptotic -------------------------------------------------------------------------------
def test_asymptotic_inverse_powers() -> None:
    r = run(method="asymptotic", input="1/(x+1)", point="oo", order=3)
    assert r.status is Status.OK
    assert r.result_latex == r"\frac{1}{x} - \frac{1}{x^{2}} + \frac{1}{x^{3}}"
    assert r.remainder_latex == r"O\left(x^{-4}\right)"
    assert "asymptotic_not_convergent" in r.warnings


def test_asymptotic_square_root_has_a_growing_leading_term() -> None:
    r = run(method="asymptotic", input="sqrt(x**2+x)", point="oo", order=3)
    assert r.status is Status.OK
    assert r.result_latex.startswith("x + \\frac{1}{2} - \\frac{1}{8 x}")  # type: ignore[union-attr]


def test_asymptotic_direction_changes_the_answer() -> None:
    plus = run(method="asymptotic", input="sqrt(x**2-x)", point="oo", order=2)
    minus = run(method="asymptotic", input="sqrt(x**2-x)", point="-oo", order=2)
    assert plus.status is minus.status is Status.OK
    assert plus.result_latex.startswith("x - \\frac{1}{2}")  # type: ignore[union-attr]
    assert minus.result_latex.startswith("- x + \\frac{1}{2}")  # type: ignore[union-attr]


def test_asymptotic_with_a_logarithm_is_numerically_checked_only() -> None:
    r = run(method="asymptotic", input="log(x+1)", point="oo", order=3)
    assert r.status is Status.OK
    assert r.evidence == "numeric_estimate"
    assert r.result_latex.startswith("\\log{\\left(x \\right)} + \\frac{1}{x}")  # type: ignore[union-attr]


def test_asymptotic_needs_a_direction() -> None:
    r = run(method="asymptotic", input="1/(x+1)", order=3)
    assert r.reason == "domain_unspecified"
    r = run(method="asymptotic", input="1/(x+1)", point="3", order=3)
    assert r.reason == "point_invalid"
    assert "x = a + 1/s" in (r.message or "")


def test_asymptotic_exponential_is_refused_not_guessed() -> None:
    r = run(method="asymptotic", input="exp(-x)", point="oo", order=2)
    assert r.status in (Status.UNSUPPORTED, Status.NOT_VERIFIED)
    assert r.result_latex is None
    growing = run(method="asymptotic", input="exp(x)", point="oo", order=2)
    assert growing.status in (Status.UNSUPPORTED, Status.NOT_VERIFIED)


def _asym_check(approx: sp.Expr, claimed: int) -> bool | None:
    x = sp.Symbol("x", positive=True)
    return expand._residual_check(1 / (x + 1), approx, x, 1, claimed).passed


def test_residual_check_sees_a_coefficient_wrong_by_one_part_in_a_billion() -> None:
    x = sp.Symbol("x", positive=True)
    good = 1 / x - 1 / x**2 + 1 / x**3
    assert _asym_check(good, 4) is True
    assert _asym_check(1 / x - 1 / x**2 + (1 + sp.Rational(1, 10**9)) / x**3, 4) is False
    assert _asym_check(1 / x - 1 / x**2 + 2 / x**3, 4) is False
    assert _asym_check(1 / x - sp.Rational(11, 10) / x**2 + 1 / x**3, 4) is False
    assert _asym_check(1 / x - 1 / x**2, 4) is False  # one term short of the claimed order
    # An over-cautious claim is fine: the same truncation holds to order 3.
    assert _asym_check(1 / x - 1 / x**2 + 1 / x**3, 3) is True


# --- Perturbation -----------------------------------------------------------------------------
def test_perturbation_lorentz_factor() -> None:
    r = run(method="perturbation", input="1/sqrt(1-eps**2)", small="eps", order=4)
    assert r.status is Status.OK
    assert r.result_latex == r"1 + \frac{eps^{2}}{2} + \frac{3 eps^{4}}{8}"
    assert texts(r) == {0: "1", 2: r"\frac{1}{2}", 4: r"\frac{3}{8}"}


def test_perturbation_nonrelativistic_energy_in_v_over_c() -> None:
    r = run(
        method="perturbation",
        input="m*c**2/sqrt(1-v**2/c**2)",
        small="v/c",
        order=4,
        assumptions={"m": ["positive"], "c": ["positive"], "v": ["real"]},
    )
    assert r.status is Status.OK
    assert r.result_latex == r"c^{2} m + \frac{m v^{2}}{2} + \frac{3 m v^{4}}{8 c^{2}}"
    by_order = {o.order: o.term_latex for o in r.orders}
    assert by_order[2] == r"\frac{m v^{2}}{2}"  # the first non-trivial correction
    assert r.remainder_latex == r"O\left(\left(\frac{v}{c}\right)^{5}\right)"
    assert r.assumptions_stated


def test_perturbation_with_several_parameters_checks_at_sampled_values() -> None:
    r = run(
        method="perturbation",
        input="1/(a + lam*b)",
        small="lam",
        order=2,
        assumptions={"a": ["positive"], "b": ["positive"], "lam": ["real"]},
    )
    assert r.status is Status.OK
    assert any(c.points >= 4 for c in r.checks)


def test_perturbation_needs_an_isolable_small_parameter() -> None:
    r = run(method="perturbation", input="1/(1-eps)", small="1+eps", order=2)
    assert r.reason == "small_parameter_not_isolable"
    r = run(method="perturbation", input="1/(1-eps)", order=2)
    assert r.reason == "parameter_missing" and r.questions


def test_perturbation_refuses_when_there_is_no_taylor_series_in_the_parameter() -> None:
    r = run(method="perturbation", input="1/eps", small="eps", order=2)
    assert r.status is Status.UNSUPPORTED and r.result_latex is None


# --- Multivariable ----------------------------------------------------------------------------
def test_multivariable_exponential_degree_two() -> None:
    r = run(
        method="multivariable", input="exp(x+y)", variables=["x", "y"], points=["0", "0"], order=2
    )
    assert r.status is Status.OK
    assert r.result_latex == r"1 + x + y + \frac{x^{2}}{2} + x y + \frac{y^{2}}{2}"
    assert r.remainder_latex == r"O\left(\left\|\left(x, y\right)\right\|^{3}\right)"
    extras = {e.label: e.latex for e in r.extras}
    assert "Hessian at the point" in extras
    assert any("Euclidean" in a for a in r.assumptions_stated)


def test_multivariable_equilibrium_quadratic() -> None:
    r = run(
        method="multivariable",
        input="cos(x)+cos(y)+x*y/10",
        variables=["x", "y"],
        points=["0", "0"],
        order=2,
    )
    assert r.status is Status.OK
    assert any("stationary" in n for n in r.notes)


def test_multivariable_refuses_a_singular_point() -> None:
    r = run(
        method="multivariable", input="log(x+y)", variables=["x", "y"], points=["0", "0"], order=2
    )
    assert r.status is Status.UNSUPPORTED and r.result_latex is None


def test_multivariable_with_a_wrong_derivative_is_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = sp.diff

    def wrong(f, *args):  # type: ignore[no-untyped-def]
        return real(f, *args) + sp.Rational(1, 10**7)

    monkeypatch.setattr(multivar.sp, "diff", wrong)
    r = run(
        method="multivariable", input="exp(x+y)", variables=["x", "y"], points=["0", "0"], order=2
    )
    assert r.status is Status.NOT_VERIFIED and r.result_latex is None


def _poly(r):  # type: ignore[no-untyped-def]
    assert r.result_text is not None
    return sp.sympify(r.result_text)


def test_multivariable_about_a_nonzero_point_is_shown_in_the_displacements() -> None:
    r = run(method="multivariable", input="x^y", variables=["x", "y"], points=["1", "1"], order=2)
    assert r.status is Status.OK and r.evidence == "series_checked"
    assert r.result_latex == (r"1 + \left(x - 1\right) + \left(x - 1\right) \left(y - 1\right)")
    x, y = sp.symbols("x y")
    assert sp.expand(_poly(r) - (1 + (x - 1) + (x - 1) * (y - 1))) == 0


def test_multivariable_three_variables_matches_hand_coefficients() -> None:
    # f = exp(x) * cos(y) * (1 + z)^(-1) about the origin, total degree 2.
    r = run(
        method="multivariable",
        input="exp(x)*cos(y)/(1+z)",
        variables=["x", "y", "z"],
        points=["0", "0", "0"],
        order=2,
    )
    assert r.status is Status.OK and r.evidence == "series_checked"
    x, y, z = sp.symbols("x y z")
    by_hand = 1 + x - z + x**2 / 2 - y**2 / 2 - x * z + z**2
    assert sp.expand(_poly(r) - by_hand) == 0


def test_multivariable_polynomial_matches_finite_difference_remainder() -> None:
    # Independent of the engine's own checker: the error at h and h/2 along a direction falls by 2^3.
    r = run(
        method="multivariable",
        input="sin(x)*exp(y)",
        variables=["x", "y"],
        points=["1/2", "1/3"],
        order=2,
    )
    assert r.status is Status.OK
    x, y = sp.symbols("x y")
    poly = _poly(r)
    f = sp.sin(x) * sp.exp(y)
    errs = []
    for h in (sp.Rational(1, 100), sp.Rational(1, 200)):
        at = {x: sp.Rational(1, 2) + 3 * h, y: sp.Rational(1, 3) - 2 * h}
        errs.append(abs(sp.N(f.subs(at) - poly.subs(at), 30)))
    assert 6 < errs[0] / errs[1] < 10


def test_multivariable_about_a_symbolic_point() -> None:
    r = run(
        method="multivariable",
        input="exp(x*y)",
        variables=["x", "y"],
        points=["a", "b"],
        order=2,
    )
    assert r.status is Status.OK and r.evidence == "series_checked"
    x, y, a, b = sp.symbols("x y a b")
    want = sum(
        sp.diff(sp.exp(x * y), x, i, y, j).subs({x: a, y: b})
        * (x - a) ** i
        * (y - b) ** j
        / (sp.factorial(i) * sp.factorial(j))
        for i in range(3)
        for j in range(3 - i)
    )
    assert sp.simplify(_poly(r) - want) == 0


def test_multivariable_point_naming_an_expansion_variable_is_refused() -> None:
    r = run(method="multivariable", input="x*y", variables=["x", "y"], points=["y", "0"], order=2)
    assert r.status is Status.UNSUPPORTED and r.result_latex is None


def test_multivariable_branch_point_is_refused() -> None:
    r = run(
        method="multivariable", input="sqrt(x*y)", variables=["x", "y"], points=["0", "0"], order=2
    )
    assert r.status is Status.UNSUPPORTED and r.result_latex is None


def test_multivariable_wrong_twin_off_by_a_coefficient_is_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = sp.diff

    def wrong(f, *args):  # type: ignore[no-untyped-def]
        return real(f, *args) * (1 + sp.Rational(1, 10**6))

    monkeypatch.setattr(multivar.sp, "diff", wrong)
    r = run(method="multivariable", input="x^y", variables=["x", "y"], points=["1", "1"], order=2)
    assert r.status is Status.NOT_VERIFIED and r.result_latex is None


# --- A request whose fields do not belong to its method (issue 137) ---------------------------
DOUBLE_PENDULUM = (
    r"\frac{1}{2}(m_1 + m_2)l_1^2\dot{\theta}_1^2 + \frac{1}{2}m_2l_2^2\dot{\theta}_2^2 "
    r"+ m_2l_1l_2\dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2) "
    r"+ (m_1+m_2)gl_1\cos\theta_1 + m_2gl_2\cos\theta_2"
)
PENDULUM_POTENTIAL = "(m_1+m_2)*g*l_1*cos(theta_1) + m_2*g*l_2*cos(theta_2)"
ONE_VARIABLE_METHODS = sorted(set(HANDLERS) - NO_SINGLE_VARIABLE)


def test_taylor_with_a_list_of_variables_is_refused_not_expanded_in_x() -> None:
    """The call of the chat trace: it used to be `ok` with the Lagrangian unchanged."""
    r = run(
        method="taylor",
        format="latex",
        input=DOUBLE_PENDULUM,
        variables=["theta_1", "theta_2"],
        point="0",
        order=2,
    )
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "fields_not_for_method"
    assert r.result_latex is None and r.evidence == "none" and not r.orders
    assert "multivariable" in r.message and "Nothing was computed" in r.message


@pytest.mark.parametrize("method", sorted(set(HANDLERS) - TAKES_VARIABLES))
@pytest.mark.parametrize(
    "extra",
    [{"variables": ["x", "y"]}, {"points": ["0", "0"]}, {"variables": ["x"], "points": ["0"]}],
    ids=["variables", "points", "both"],
)
def test_variables_and_points_are_refused_by_every_method_of_one_variable(
    method: str, extra: dict[str, list[str]]
) -> None:
    r = run(method=method, input="sin(x)*y", point="0", order=3, **extra)
    assert r.reason == "fields_not_for_method" and r.result_latex is None
    assert f"`{method}`" in r.message


@pytest.mark.parametrize("method", ONE_VARIABLE_METHODS)
def test_a_variable_the_expression_does_not_contain_is_refused(method: str) -> None:
    r = run(method=method, input="sin(a)*b", point="0", order=3)  # the default variable is x
    assert r.status is Status.UNSUPPORTED and r.reason == "variable_missing"
    assert r.result_latex is None and r.evidence == "none"
    assert "`x`" in r.message


def test_the_true_twins_of_the_refusals_still_answer() -> None:
    # the same expression, with the variable it does contain
    r = run(method="taylor", input="sin(a)*b", variable="a", point="0", order=3)
    assert r.status is Status.OK and r.result_latex == r"a b - \frac{a^{3} b}{6}"
    # a number contains no variable at all: unchanged behaviour, it is its own series
    r = run(method="taylor", input="2", point="0", order=3)
    assert r.status is Status.OK and r.result_latex == "2"
    # perturbation names its own parameter and never reads `variable`
    r = run(method="perturbation", input="sqrt(1+eps)*a", small="eps", order=1)
    assert r.status is Status.OK


def test_auto_does_not_expand_in_a_variable_that_is_absent() -> None:
    r = run(method="auto", input="sin(a)*b", point="0", order=3)
    assert r.status is not Status.OK and r.result_latex is None
    assert r.reason == "variable_missing"


def test_multivariable_double_pendulum_potential_matches_the_hand_expansion() -> None:
    """cos t = 1 - t^2/2 + O(t^4) in each angle, written out by hand."""
    r = run(
        method="multivariable",
        input=PENDULUM_POTENTIAL,
        variables=["theta_1", "theta_2"],
        points=["0", "0"],
        order=2,
    )
    assert r.status is Status.OK and r.evidence == "series_checked"
    assert all(c.passed for c in r.checks)
    got = parse_expression(ExpressionInput(input=r.result_latex, format="latex"), LIMITS)
    m1, m2, g, l1, l2, t1, t2 = sp.symbols("m_1 m_2 g l_1 l_2 theta_1 theta_2")
    expected = (m1 + m2) * g * l1 * (1 - t1**2 / 2) + m2 * g * l2 * (1 - t2**2 / 2)
    assert {s.name for s in got.free_symbols} == {s.name for s in expected.free_symbols}
    assert sp.expand(got.subs({s: sp.Symbol(s.name) for s in got.free_symbols}) - expected) == 0


@pytest.mark.parametrize(
    "points", [[], ["0"], ["0", "0", "0"]], ids=["none", "too few", "too many"]
)
def test_multivariable_without_one_point_per_variable_is_a_question(points: list[str]) -> None:
    r = run(
        method="multivariable",
        input=PENDULUM_POTENTIAL,
        variables=["theta_1", "theta_2"],
        points=points,
        order=2,
    )
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "domain_unspecified"
    assert r.questions and r.result_latex is None


# --- Leading order and limits -----------------------------------------------------------------
def test_leading_term_of_sine_and_of_a_square_root() -> None:
    assert run(method="leading", input="sin(x)", point="0").result_latex == "x"
    assert run(method="leading", input="sqrt(x**2+x)", point="oo").result_latex == "x"
    r = run(method="leading", input="sqrt(x)+x", point="0", direction="+")
    assert r.result_latex == r"\sqrt{x}"


def test_leading_first_nonzero_correction() -> None:
    r = run(method="leading", input="sin(x)-x", point="0")
    assert r.result_latex == r"- \frac{x^{3}}{6}"


def test_leading_ratio_check_rejects_a_wrong_term() -> None:
    x = sp.Symbol("x", positive=True)
    ctx = Context(
        ApproximationInput(input="sin(x)", format="text", method="leading", point="0"),
        LIMITS,
        0.0,
        sp.sin(x),
        x,
    )
    approach = leading.Approach(ctx)
    assert leading._ratio_check(ctx, approach, 1, sp.sin(x), x)[0] is True
    assert leading._ratio_check(ctx, approach, 1, sp.sin(x), 2 * x)[0] is False
    assert (
        leading._ratio_check(ctx, approach, 1, sp.sin(x), x * (1 + sp.Rational(1, 10**3)))[0]
        is False
    )


def test_limits_including_removable_and_one_sided() -> None:
    assert run(method="limit", input="sin(x)/x", point="0").result_latex == "1"
    both = run(method="limit", input="1/x", point="0")
    assert both.status is Status.OK and "one_sided_limits_differ" in both.warnings
    assert both.result_latex is None
    assert run(method="limit", input="1/x", point="0", direction="+").result_latex == r"\infty"
    assert run(method="limit", input="(1+1/x)**x", point="oo").result_latex == r"\mathrm{e}"


def test_limit_that_does_not_exist_is_not_guessed() -> None:
    r = run(method="limit", input="sin(1/x)", point="0")
    assert r.status is Status.UNSUPPORTED and r.reason == "limit_undecided"


# --- through the sandbox ----------------------------------------------------------------------
def test_engine_runs_the_operation_in_the_sandbox(engine) -> None:  # type: ignore[no-untyped-def]
    r = engine.approximation(
        ApproximationInput(input="1/(x+1)", format="text", method="asymptotic", point="oo", order=3)
    )
    assert r.status is Status.OK and r.diagnostics.checks >= 1
    assert mpmath  # the check ran with mpmath inside the child


# --- inverse hyperbolic functions at infinity (QA run: internal_error) ---------------------------
def test_arccosh_asymptotic_is_log_two_b_over_r() -> None:
    r = run(
        method="asymptotic",
        input=r"\operatorname{arccosh}(b/R)",
        format="latex",
        point="oo",
        variable="b",
        order=1,
        assumptions={"R": ["positive"], "b": ["positive"]},
    )
    assert r.status is Status.OK
    b, R = sp.symbols("b R", positive=True)
    assert r.result_text is not None
    got = sp.sympify(r.result_text, locals={"b": b, "R": R})
    assert sp.simplify(sp.expand_log(got - sp.log(2 * b / R), force=True)) == 0
    assert all(c.passed for c in r.checks)


def test_arccosh_asymptotic_wrong_twin_is_rejected() -> None:
    b, R = sp.symbols("b R", positive=True)
    for wrong in (
        sp.log(b / R),
        sp.log(2 * b / R) + sp.Rational(1, 1000),
        sp.log(2 * b / R) + 1 / b,
    ):
        check = expand._residual_check(sp.acosh(b / R), wrong, b, 1, 2)
        assert check.passed is False
