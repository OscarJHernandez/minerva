"""Improper integrals: convergence verdicts from an exact argument, Cauchy principal values, claimed values.

Every reference below is derived by hand (the derivation is next to it), never produced by running the code under
test. Quadrature returns a finite number for the integral of 1/x over (0, 1], so each divergent case here is a case a
numerical shortcut would get wrong, and each has a convergent twin on the other side of the comparison-test boundary.
"""

import math

import mpmath
import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Limits, Status, improper
from minerva_engine.integrate import integrate as integrate_in_process
from minerva_engine.notation.models import InputCode

pytestmark = pytest.mark.filterwarnings("ignore")


def run(engine: Engine, src: str, lo: str, hi: str, kind=None, target=None, only=False, **a):
    return engine.integrate(
        ExpressionInput(input=src, format="text", assumptions=a),
        "x",
        lo,
        hi,
        kind=kind,
        target=target,
        verdict_only=only,
    )


def verdict(engine: Engine, src: str, lo: str, hi: str, kind=None, **a) -> str | None:
    r = run(engine, src, lo, hi, kind, **a)
    return r.improper.verdict if r.improper else None


# --- the comparison test at a finite end point -------------------------------------------------------------
# int_0^1 x^p dx converges iff p > -1; the pair p = -1 and p = -0.9999 straddles the boundary.
@pytest.mark.parametrize(
    ("src", "lo", "hi", "expected"),
    [
        ("1/x", "0", "1", "diverges"),  # ln x -> -inf
        ("x**(-10001/10000)", "0", "1", "diverges"),  # exponent below -1
        ("x**(-9999/10000)", "0", "1", "converges_absolutely"),  # = 10000
        ("1/(x*log(x))", "0", "1/2", "diverges"),  # antiderivative ln|ln x| -> -inf at 0 (log-log)
        ("1/(x*log(x)**2)", "0", "1/2", "converges_absolutely"),  # antiderivative -1/ln x
        ("1/(x*log(x)**3)", "0", "1/2", "converges_absolutely"),  # -1/(2 ln^2 x)
        ("log(x)", "0", "1", "converges_absolutely"),  # = -1
        ("1/sqrt(1-x**2)", "-1", "1", "converges_absolutely"),  # arcsin: pi
        ("1/(1-x)", "0", "1", "diverges"),
        ("sin(x)/x", "0", "1", "converges_absolutely"),  # removable singularity
    ],
)
def test_finite_end_verdicts(engine: Engine, src, lo, hi, expected) -> None:
    assert verdict(engine, src, lo, hi) == expected


def test_a_divergent_integral_shows_no_value(engine: Engine) -> None:
    r = run(engine, "1/x", "0", "1")
    assert r.status in (Status.UNSUPPORTED, Status.NOT_VERIFIED)
    assert r.result_latex is None and r.numeric is None
    assert r.improper is not None and r.improper.points[0].role == "lower_end"


def test_the_log_squared_integral_equals_one_over_ln_two(engine: Engine) -> None:
    # F(x) = -1/ln x; F(1/2) = 1/ln 2, F(0+) = 0.
    r = run(engine, "1/(x*log(x)**2)", "0", "1/2")
    assert r.status is Status.OK and r.integral_kind == "improper"
    assert r.result_text is not None
    assert abs(float(sp.N(sp.sympify(r.result_text))) - 1 / math.log(2)) < 1e-14
    assert r.quadrature is not None and r.quadrature.passed


# --- infinite ranges ----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("src", "lo", "hi", "expected"),
    [
        ("1/x**2", "1", "oo", "converges_absolutely"),  # = 1
        ("1/x", "1", "oo", "diverges"),
        ("1/sqrt(x)", "1", "oo", "diverges"),
        ("1/(x*log(x)**2)", "2", "oo", "converges_absolutely"),  # -1/ln x: 1/ln 2
        ("1/(x*log(x))", "2", "oo", "diverges"),
        ("exp(-x**2)", "0", "oo", "converges_absolutely"),  # sqrt(pi)/2
        ("exp(x)", "0", "oo", "diverges"),
        ("x", "0", "oo", "diverges"),
        ("exp(-x)*sin(x)", "0", "oo", "converges_absolutely"),  # = 1/2
        ("1/(1+x**2)", "-oo", "oo", "converges_absolutely"),  # pi
    ],
)
def test_infinite_end_verdicts(engine: Engine, src, lo, hi, expected) -> None:
    assert verdict(engine, src, lo, hi) == expected


def test_known_values_of_convergent_integrals(engine: Engine) -> None:
    r = run(engine, "1/x**2", "1", "oo")
    assert r.result_text == "1"
    r = run(engine, "exp(-x**2)", "0", "oo")
    assert sp.simplify(sp.sympify(r.result_text) - sp.sqrt(sp.pi) / 2) == 0


# --- oscillating tails: Dirichlet's test ---------------------------------------------------------------------
@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("sin(x)/x", "converges_conditionally"),  # pi/2 - Si(1); |sin x|/x diverges
        ("cos(2*x)/sqrt(x)", "converges_conditionally"),
        ("sin(x)/x**2", "converges_absolutely"),  # |sin x|/x^2 <= 1/x^2
        ("Abs(sin(x))/x", "diverges"),  # |sin| >= sin^2 = (1 - cos 2x)/2
        ("sin(x)", "diverges"),  # the antiderivative oscillates
        ("x*sin(x)", "diverges"),  # amplitude grows
        ("sin(x)/log(x)", "converges_conditionally"),  # 1/log x decreases to 0, not integrable
    ],
)
def test_oscillating_tails(engine: Engine, src, expected) -> None:
    assert verdict(engine, src, "2", "oo") == expected


def test_the_conditional_value_is_pi_over_two_minus_si_one(engine: Engine) -> None:
    r = run(engine, "sin(x)/x", "1", "oo")
    assert r.improper is not None and r.improper.verdict == "converges_conditionally"
    assert r.result_text is not None
    reference = mpmath.pi / 2 - mpmath.si(1)  # int_0^oo sin x/x = pi/2, minus int_0^1
    assert abs(float(sp.N(sp.sympify(r.result_text))) - float(reference)) < 1e-12


# --- the pendulum: a turning point is a simple root unless it is the separatrix ------------------------------
@pytest.mark.parametrize(
    ("theta0", "expected"),
    [
        (
            "pi/3",
            "converges_absolutely",
        ),  # cos t - cos t0 ~ sin(t0)(t0 - t): simple root, (t0 - t)^(-1/2)
        ("pi/2", "converges_absolutely"),
        ("2*pi/3", "converges_absolutely"),
        ("pi", "diverges"),  # cos t + 1 ~ (pi - t)^2 / 2: double root, 1/(pi - t) (logarithmic)
    ],
)
def test_pendulum_turning_points(engine: Engine, theta0, expected) -> None:
    assert verdict(engine, f"1/sqrt(cos(x)-cos({theta0}))", "0", theta0) == expected


# --- principal values ------------------------------------------------------------------------------------------
def test_principal_value_of_one_over_x_is_ln_two_and_the_ordinary_integral_diverges(
    engine: Engine,
) -> None:
    # PV = ln(2/1): the symmetric part (-1, 1) cancels and int_1^2 dx/x = ln 2.
    r = run(engine, "1/x", "-1", "2", "principal_value")
    assert r.status is Status.OK and r.integral_kind == "principal_value"
    assert r.improper is not None and r.improper.verdict == "pv_only"
    assert r.improper.ordinary_verdict == "diverges"
    assert sp.simplify(sp.sympify(r.result_text) - sp.log(2)) == 0
    assert "principal" in r.message.lower()


def test_an_interior_pole_without_a_stated_kind_is_a_question_never_a_silent_pv(
    engine: Engine,
) -> None:
    for kind in (None, "ordinary"):
        r = run(engine, "1/x", "-1", "2", kind)
        assert r.status is Status.NOT_VERIFIED and r.result_latex is None and r.numeric is None
        assert r.diagnostic is not None and r.diagnostic.code is InputCode.IMPROPER_KIND_MISSING
        assert "principal value" in r.message


def test_the_improper_kind_says_diverges_where_the_default_asks(engine: Engine) -> None:
    r = run(engine, "1/x", "-1", "2", "improper")
    assert r.improper is not None and r.improper.verdict == "diverges"
    assert r.result_latex is None


@pytest.mark.parametrize("kind", [None, "ordinary", "improper", "principal_value"])
def test_newton_leibniz_across_a_pole_is_never_minus_two(engine: Engine, kind) -> None:
    # F(x) = -1/x gives F(1) - F(-1) = -2, but 1/x^2 > 0 so no integral of it can be negative.
    r = run(engine, "1/x**2", "-1", "1", kind)
    assert r.result_latex is None and r.result_text is None and r.numeric is None
    assert r.status in (Status.UNSUPPORTED, Status.NOT_VERIFIED)
    assert r.improper is not None and r.improper.verdict == "diverges"


def test_a_double_pole_has_no_principal_value(engine: Engine) -> None:
    r = run(engine, "1/x**2", "-1", "1", "principal_value")
    assert r.status is Status.UNSUPPORTED
    assert r.diagnostic is not None
    assert r.diagnostic.code is InputCode.PV_NOT_DEFINED_HIGHER_ORDER_POLE
    assert r.result_latex is None


def test_a_pole_at_an_irrational_point(engine: Engine) -> None:
    # R = 1, c = sqrt(2): PV = ln((2 - sqrt 2)/(sqrt 2 - 0)) = ln(sqrt 2 - 1).
    r = run(engine, "1/(x-sqrt(2))", "0", "2", "principal_value")
    assert r.improper is not None and r.improper.verdict == "pv_only"
    assert r.result_text is not None
    got = float(sp.N(sp.sympify(r.result_text)))
    assert abs(got - math.log((2 - math.sqrt(2)) / math.sqrt(2))) < 1e-14


def test_two_poles_cancel_for_an_odd_integrand(engine: Engine) -> None:
    # 1/(x-1) + 1/(x+1) is odd and the interval is symmetric: PV = 0. By the formula: ln(1/3) + ln(3) = 0.
    r = run(engine, "1/(x-1)+1/(x+1)", "-2", "2", "principal_value")
    assert r.improper is not None and r.improper.verdict == "pv_only"
    assert r.result_text == "0"


def test_principal_value_of_tan_over_a_period_is_zero(engine: Engine) -> None:
    # tan(pi - x) = -tan x: odd about the pole at pi/2.
    r = run(engine, "tan(x)", "0", "pi", "principal_value")
    assert r.improper is not None and r.improper.verdict == "pv_only"
    assert r.result_text == "0"


def test_one_over_abs_x_has_no_principal_value(engine: Engine) -> None:
    # The two sides add instead of cancelling: not a simple pole.
    r = run(engine, "1/abs(x)", "-1", "1", "principal_value")
    assert r.status is Status.UNSUPPORTED and r.result_latex is None
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.PV_NOT_SIMPLE_POLE


def test_a_pole_at_an_end_point_is_not_repaired_by_a_principal_value(engine: Engine) -> None:
    r = run(engine, "1/x", "0", "1", "principal_value")
    assert r.improper is not None and r.improper.verdict == "diverges" and r.result_latex is None


def test_a_principal_value_at_infinity_is_refused(engine: Engine) -> None:
    r = run(engine, "x/(1+x**2)", "-oo", "oo", "principal_value")
    assert r.status is Status.UNSUPPORTED and r.result_latex is None
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.PV_AT_INFINITY_UNSUPPORTED
    # x dx over the line is divergent as an improper integral: the symmetric limit is a different object.
    assert verdict(engine, "x/(1+x**2)", "-oo", "oo") == "diverges"


def test_a_convergent_integral_with_kind_principal_value_is_the_ordinary_one(
    engine: Engine,
) -> None:
    r = run(engine, "1/sqrt(1-x**2)", "-1", "1", "principal_value")
    assert r.improper is not None and r.improper.verdict == "converges_absolutely"
    assert r.integral_kind == "improper"


# --- a parameter in the exponent ----------------------------------------------------------------------------------
def test_symbolic_exponent_is_conditional_only_for_a_declared_real(engine: Engine) -> None:
    r = run(engine, "x**a", "0", "1", a=["real"])
    assert r.improper is not None and r.improper.verdict == "conditional"
    assert r.improper.condition_latex == "a > -1"  # int_0^1 x^a dx = 1/(a+1) for a > -1
    assert r.result_latex is None
    r = run(engine, "x**a", "1", "oo", a=["real"])
    assert r.improper is not None and r.improper.condition_latex == "a < -1"
    undeclared = run(engine, "x**a", "0", "1")
    assert undeclared.improper is None or undeclared.improper.verdict != "conditional"
    assert undeclared.result_latex is None


# --- the cases that cannot be decided -------------------------------------------------------------------------------
def test_a_transcendental_denominator_is_not_verified(engine: Engine) -> None:
    r = run(engine, "1/(x-cos(x))", "0", "1")  # a pole near 0.739, not locatable in closed form
    assert r.status is Status.NOT_VERIFIED and r.result_latex is None
    assert r.improper is not None and r.improper.verdict == "not_verified"


def test_a_root_of_a_negative_number_is_not_verified(engine: Engine) -> None:
    r = run(engine, "1/sqrt(x)", "-1", "1")
    assert r.status is Status.NOT_VERIFIED and r.result_latex is None


def test_a_forced_clock_cut_is_not_verified_never_a_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(improper, "CLASSIFY_SECONDS", -1.0)
    r = integrate_in_process(
        ExpressionInput(input="1/x", format="text"),
        "x",
        Limits(timeout_seconds=60),
        lower="0",
        upper="1",
    )
    assert r.status is Status.NOT_VERIFIED
    assert r.improper is not None and r.improper.verdict == "not_verified"
    assert r.result_latex is None


# --- the user's own value ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("log(2)", "confirmed"),
        ("-log(2)", "differs"),  # wrong sign
        ("0.6931481805599453", "differs"),  # off by 1e-6
        ("0.6931471805599453", "confirmed"),  # ln 2 to 16 places
        ("0.5", "not_confirmed"),  # too few digits to say anything
    ],
)
def test_claimed_principal_value(engine: Engine, target, expected) -> None:
    r = run(engine, "1/x", "-1", "2", "principal_value", target=target)
    assert r.claim_verdict == expected
    if expected != "confirmed":
        assert r.result_latex is None  # the value is not revealed to someone who got it wrong


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("1/log(2)", "confirmed"),  # F(1/2) - F(0+) = 1/ln 2
        ("-1/log(2)", "differs"),
        ("1.4426960408889634", "differs"),  # 1/ln 2 = 1.4426950408889634: off by 1e-6
        ("1.4426950408889634", "confirmed"),
    ],
)
def test_claimed_improper_value(engine: Engine, target, expected) -> None:
    r = run(engine, "1/(x*log(x)**2)", "0", "1/2", target=target)
    assert r.claim_verdict == expected
    assert r.result_latex is None  # never the verified value, only agreement or not


def test_a_claimed_value_of_a_divergent_integral_is_not_accepted(engine: Engine) -> None:
    r = run(engine, "1/x", "0", "1", target="1")
    assert r.claim_verdict is None and r.improper is not None and r.improper.verdict == "diverges"
    assert r.result_latex is None


def test_a_convergence_question_returns_the_verdict_and_no_value(engine: Engine) -> None:
    r = run(engine, "exp(-x**2)", "0", "oo", only=True)
    assert r.improper is not None and r.improper.verdict == "converges_absolutely"
    assert r.result_latex is None and r.numeric is None and r.result_text is None
    r = run(engine, "1/x", "-1", "2", "principal_value", only=True)
    assert r.improper is not None and r.improper.verdict == "pv_only"
    assert r.result_latex is None


def test_a_kind_or_target_needs_both_bounds(engine: Engine) -> None:
    r = engine.integrate(ExpressionInput(input="x", format="text"), "x", kind="improper")
    assert r.status is Status.PARSE_ERROR


# --- what stays as it was ------------------------------------------------------------------------------------------
def test_proper_integrals_are_untouched(engine: Engine) -> None:
    r = run(engine, "x**2", "0", "3")
    assert r.status is Status.OK and r.result_text == "9" and r.improper is None
    assert r.integral_kind is None


# --- reversed bounds: convergence is a property of the interval, the value carries the orientation sign ------------
# Hand-derived: int_1^oo x^-2 = 1; int_0^1 x^-1/2 = 2; int_-oo^oo 1/(1+x^2) = pi; PV int_-1^2 dx/x = ln 2.
# Swapping the bounds negates each value.
@pytest.mark.parametrize(
    ("src", "lo", "hi", "kind", "expected", "right", "wrong"),
    [
        ("1/x**2", "oo", "1", None, -1, "-1", "1"),
        ("1/sqrt(x)", "1", "0", None, -2, "-2", "2"),
        ("1/(1+x**2)", "oo", "-oo", None, -sp.pi, "-pi", "pi"),
        ("1/x", "2", "-1", "principal_value", -sp.log(2), "-log(2)", "log(2)"),
    ],
)
def test_reversed_bounds_negate_the_value_and_the_target(
    engine: Engine, src, lo, hi, kind, expected, right, wrong
) -> None:
    shown = run(engine, src, lo, hi, kind)
    assert shown.status is Status.OK and shown.result_text is not None
    assert sp.simplify(sp.sympify(shown.result_text) - expected) == 0
    assert abs(float(shown.numeric) - float(expected)) < 1e-9
    assert run(engine, src, lo, hi, kind, target=right).claim_verdict == "confirmed"
    assert run(engine, src, lo, hi, kind, target=wrong).claim_verdict == "differs"


def test_forward_twins_of_the_reversed_bounds_keep_their_sign(engine: Engine) -> None:
    assert run(engine, "1/x**2", "1", "oo", target="1").claim_verdict == "confirmed"
    assert run(engine, "1/x**2", "1", "oo", target="-1").claim_verdict == "differs"
    assert (
        run(engine, "1/x", "-1", "2", "principal_value", target="log(2)").claim_verdict
        == "confirmed"
    )


def test_reversed_bounds_do_not_change_the_convergence_verdict(engine: Engine) -> None:
    assert verdict(engine, "1/x**2", "oo", "1") == "converges_absolutely"
    assert verdict(engine, "1/x", "1", "0") == "diverges"
    assert verdict(engine, "1/x", "oo", "1") == "diverges"


def test_equal_bounds_are_zero(engine: Engine) -> None:
    # int_a^a f = 0 for any f; no singular point is crossed.
    r = run(engine, "1/x**2", "1", "1")
    assert r.status is Status.OK and sp.sympify(r.result_text) == 0


# --- messages -------------------------------------------------------------------------------------------------------
def test_an_undeclared_exponent_is_named_as_the_reason(engine: Engine) -> None:
    r = run(engine, "x**a", "0", "1")
    assert "quadrature" not in r.message.lower()
    assert "declare" in r.message.lower() and "real" in r.message.lower()


def test_plain_messages_carry_no_latex(engine: Engine) -> None:
    r = run(engine, "x**p", "1", "oo", p=["real"])
    assert "$" not in r.message and "p < -1" in r.message


def test_the_principal_value_message_points_to_a_value_only_when_one_is_shown(
    engine: Engine,
) -> None:
    assert "value below" in run(engine, "1/x", "-1", "2", "principal_value").message
    assert (
        "value below"
        not in run(engine, "1/x", "-1", "2", "principal_value", target="log(2)").message
    )
    assert "value below" not in run(engine, "1/x", "-1", "2", "principal_value", only=True).message


# --- a zero-width interval ---------------------------------------------------------------------------------------
# The integral over [a, a] is 0 by definition (the measure of {a} is 0), whatever the integrand does at a. The
# non-degenerate twins on the same integrand must still be refused (1/x diverges at 0; PV of 1/(x-1) over [0, 2] is 0
# but over [0, 1] diverges).
@pytest.mark.parametrize(
    ("src", "lo", "hi", "kind"),
    [
        ("1/x", "0", "0", None),
        ("1/x", "0", "0", "ordinary"),
        ("1/(x-1)", "1", "1", "ordinary"),
        ("1/(x-1)", "1", "1", "principal_value"),
        ("log(x)", "0", "0", None),
        ("1/x", "-1", "-1", None),
    ],
)
def test_zero_width_interval_is_zero(engine: Engine, src, lo, hi, kind) -> None:
    r = run(engine, src, lo, hi, kind)
    assert r.status is Status.OK
    assert r.result_text is not None
    assert sp.sympify(r.result_text) == 0


@pytest.mark.parametrize(("src", "lo", "hi"), [("1/x", "0", "1"), ("1/(x-1)", "0", "1")])
def test_non_degenerate_twin_of_the_zero_width_cases_still_diverges(
    engine: Engine, src, lo, hi
) -> None:
    r = run(engine, src, lo, hi, "ordinary")
    assert r.improper is not None
    assert r.improper.verdict == "diverges"
    assert r.status is not Status.OK


# --- a tail with a parameter: the declared sign decides (QA 2026-12-22) ---------------------------------------
# int_0^oo L^2 x e^(-L x) dx = Gamma(2) = 1 for L > 0 (substitute u = L x); it diverges for L <= 0.
GAMMA_DENSITY = "L**2*x*exp(-L*x)"


def test_an_exponential_tail_converges_for_a_positive_rate(engine: Engine) -> None:
    result = run(engine, GAMMA_DENSITY, "0", "oo", L=["positive"])
    assert result.status is Status.OK and result.result_latex == "1"
    assert verdict(engine, "x**3*exp(-L*x) + 5*exp(-2*L*x)", "0", "oo", L=["positive"]) == (
        "converges_absolutely"
    )


@pytest.mark.parametrize("assumptions", [{}, {"L": ["real"]}, {"L": ["negative"]}])
def test_the_same_tail_is_not_decided_without_a_positive_rate(engine: Engine, assumptions) -> None:
    result = run(engine, GAMMA_DENSITY, "0", "oo", **assumptions)
    assert result.status is not Status.OK and result.result_latex is None


def test_one_growing_term_is_enough_to_stop_the_rule(engine: Engine) -> None:
    for source in ("exp(-L*x) + exp(L*x)", "exp(-L*x) + a", "exp(-L*x + x)"):
        result = run(engine, source, "0", "oo", L=["positive"], a=["positive"])
        assert result.status is not Status.OK, source


@pytest.mark.parametrize(("target", "expected"), [("1", "confirmed"), ("2", "differs")])
def test_the_users_value_of_such_an_integral_is_compared(
    engine: Engine, target: str, expected: str
) -> None:
    result = run(engine, GAMMA_DENSITY, "0", "oo", target=target, L=["positive"])
    assert result.claim_verdict == expected


# --- Bose and Fermi integrals over (0, oo) ------------------------------------------------------------------
# int_0^oo x^(s-1)/(e^x - 1) dx = Gamma(s) zeta(s) (expand in powers of e^-x and integrate term by term); with a plus
# sign each term alternates, which gives the factor 1 - 2^(1-s), and log 2 at s = 1. One integration by parts takes
# x^s e^x/(e^x -+ 1)^2 to s x^(s-1)/(e^x -+ 1). A rate a scales x^p dx by a^-(p+1).
@pytest.mark.parametrize(
    ("src", "value"),
    [
        ("x^3/(exp(x) - 1)", math.pi**4 / 15),
        ("sqrt(x)/(exp(x) - 1)", math.sqrt(math.pi) / 2 * 2.612375348685488),
        ("x^4*exp(x)/(exp(x) - 1)^2", 4 * math.pi**4 / 15),
        ("x^2*exp(-x)/(1 - exp(-x))", 2 * 1.2020569031595942),
        ("x/(exp(x) + 1)", math.pi**2 / 12),
        ("1/(exp(x) + 1)", math.log(2)),
        ("x^2*exp(x)/(exp(x) + 1)^2", math.pi**2 / 6),
        ("5*x/(exp(2*x) - 1)", 5 * math.pi**2 / 24),
    ],
)
def test_thermal_integrals_have_their_zeta_value(engine: Engine, src: str, value: float) -> None:
    r = run(engine, src, "0", "oo")
    assert r.status is Status.OK and r.improper.verdict == "converges_absolutely"
    assert float(r.numeric) == pytest.approx(value, rel=1e-13)


def test_a_thermal_integral_with_a_temperature(engine: Engine) -> None:
    hot = run(engine, "x/(exp(x/T) - 1)", "0", "oo", T=["positive"])
    assert hot.status is Status.OK and hot.improper.verdict == "converges_absolutely"
    assert hot.result_text == "pi**2*T**2/6" and hot.quadrature.passed
    # near 0 the factor is T/x: the number of bosons with a constant density of states diverges, for every T > 0
    number = run(engine, "1/(exp(x/T) - 1)", "0", "oo", T=["positive"])
    assert number.improper.verdict == "diverges" and number.result_latex is None
    assert run(engine, "1/(exp(x/T) + 1)", "0", "oo", T=["positive"]).result_text == "T*log(2)"


@pytest.mark.parametrize("sign", [[], ["real"], ["negative"]])
def test_a_temperature_of_undecided_sign_is_not_assumed_positive(
    engine: Engine, sign: list[str]
) -> None:
    r = (
        run(engine, "x/(exp(x/T) - 1)", "0", "oo", T=sign)
        if sign
        else run(engine, "x/(exp(x/T) - 1)", "0", "oo")
    )
    assert r.result_latex is None
    assert r.improper is None or r.improper.verdict != "converges_absolutely"


@pytest.mark.parametrize(
    "src",
    [
        "x^3/(exp(x) + 2)",  # a fugacity: not a zeta value
        "x^3*exp(x)/(exp(x) - 1)",  # grows
        "x^3/(exp(x) - 1)^2",  # order 2 without its exponential
        "x^3/(exp(x^2) - 1)",
        "x^3*exp(2*x)/(exp(x) + 1)^2",
    ],
)
def test_what_is_not_a_thermal_factor_is_not_read_as_one(src: str) -> None:
    x = sp.Symbol("x", real=True)
    assert improper.thermal(sp.sympify(src, locals={"x": x}), x) is None


def test_a_wrong_zeta_value_is_not_shown(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    honest = improper.Thermal.value
    monkeypatch.setattr(
        improper.Thermal, "value", lambda self: honest(self) * (1 + sp.Rational(1, 10**6))
    )
    limits = Limits(timeout_seconds=60)
    for src, a in (("x^3/(exp(x) - 1)", {}), ("x/(exp(x/T) - 1)", {"T": ["positive"]})):
        data = ExpressionInput(input=src, format="text", assumptions=a)
        assert integrate_in_process(data, "x", limits, lower="0", upper="oo").result_latex is None
