"""A convergent improper integral with no closed form still gets a labelled numerical estimate.

The brachistochrone descent time for the path y = sqrt(x) from (0, 0) to (1, 1), g = 9.81, is
T = int_0^1 sqrt(1 + 1/(4x)) / sqrt(2 g sqrt(x)) dx. The integrand is ~ x^(-3/4) at 0: integrable, no elementary
antiderivative. The reference is worked outside the code under test: the substitution x = t^4 removes the
singularity (4 t^3 f(t^4) is smooth and bounded on [0, 1]) and Gauss-Legendre at 40 digits integrates it.
tanh-sinh at a fixed 30 digits stops short of the end point and is off by 1e-9 here, which is why the second
rule of the estimate must not be a rerun of the first.
"""

import mpmath
import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.integration_strategy import numeric as strategy_numeric
from minerva_engine.testing import budget_limits

pytestmark = pytest.mark.filterwarnings("ignore")

DESCENT = r"\frac{\sqrt{1+\frac{1}{4x}}}{\sqrt{2\cdot 9.81\cdot\sqrt{x}}}"


def reference() -> mpmath.mpf:
    with mpmath.workdps(40):
        g = mpmath.mpf("9.81")

        def smooth(t: mpmath.mpf) -> mpmath.mpf:
            x = t**4
            return 4 * t**3 * mpmath.sqrt(1 + 1 / (4 * x)) / mpmath.sqrt(2 * g * mpmath.sqrt(x))

        return mpmath.quad(smooth, [0, 1], method="gauss-legendre")


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def integrate(engine: Engine, src: str, fmt: str = "latex", **assumptions):
    return engine.integrate(
        ExpressionInput(input=src, format=fmt, assumptions=assumptions), "x", "0", "1"
    )


def test_the_reference_is_the_known_descent_time() -> None:
    assert (
        abs(float(reference()) - 0.5840975656) < 1e-9
    )  # the line is 0.6386 s, the cycloid 0.583 s


def test_the_descent_time_of_y_equals_sqrt_x_is_a_numerical_estimate(engine: Engine) -> None:
    r = integrate(engine, DESCENT)
    assert r.status is Status.OK
    assert r.improper is not None and r.improper.verdict == "converges_absolutely"
    assert r.result_latex is None  # not a formula
    assert r.result_kind == "numeric"
    assert r.numeric is not None and r.numeric_error is not None
    assert abs(mpmath.mpf(r.numeric) - reference()) < 1e-12
    assert float(r.numeric_error) < 1e-9
    assert any("numerical estimate" in n for n in r.notes)


def test_a_divergent_twin_shows_no_number(engine: Engine) -> None:
    # x^(-3/4) is integrable at 0, x^(-1) is not: the same call must give a verdict and no number
    r = integrate(
        engine, r"\frac{\sqrt{1+\frac{1}{4x}}}{\sqrt{x^{2}}}"
    )  # ~ 1/(2x^{3/2})... diverges
    assert r.improper is not None and r.improper.verdict == "diverges"
    assert r.numeric is None and r.result_latex is None
    r = integrate(engine, "1/x", fmt="text")
    assert r.improper is not None and r.improper.verdict == "diverges"
    assert r.numeric is None


def test_the_estimate_rule_on_endpoint_singularities() -> None:
    x = sp.Symbol("x", positive=True)
    est = strategy_numeric.estimate(x ** sp.Rational(-3, 4), x, sp.S(0), sp.S(1))
    assert not isinstance(est, str)
    assert abs(float(est.value) - 4.0) < 1e-12  # int_0^1 x^(-3/4) = 4
    est = strategy_numeric.estimate(sp.log(x) / sp.sqrt(x), x, sp.S(0), sp.S(1))
    assert not isinstance(est, str)
    assert abs(float(est.value) + 4.0) < 1e-12  # int_0^1 ln x / sqrt x = -4
    for src in (1 / x, x ** sp.Rational(-5, 4), 1 / x**2):
        assert strategy_numeric.estimate(src, x, sp.S(0), sp.S(1)) == "divergent_or_unreliable"


def test_a_wrong_value_is_not_accepted_by_the_second_rule() -> None:
    """A first rule that is off by 1e-9 (tanh-sinh stopping short of the end point) must not be shown as agreed."""
    x = sp.Symbol("x", positive=True)
    f = sp.sqrt(1 + 1 / (4 * x)) / sp.sqrt(2 * sp.Rational(981, 100) * sp.sqrt(x))
    est = strategy_numeric.estimate(f, x, sp.S(0), sp.S(1))
    assert not isinstance(est, str)
    assert abs(mpmath.mpf(est.value) - 0.58409756439972) > 5e-10  # not the stalled tanh-sinh value
    assert abs(mpmath.mpf(est.value) - reference()) < 1e-12


def test_an_undeclared_exponent_is_named(engine: Engine) -> None:
    r = integrate(engine, "x**n", fmt="text")
    assert r.status is Status.NOT_VERIFIED
    assert "Declare n real" in r.message
    declared = integrate(engine, "x**n", fmt="text", n=["positive"])
    assert declared.status is Status.OK
    assert declared.result_text == "1/(n + 1)"


def test_a_symbolic_exponent_in_the_descent_integrand_says_why(engine: Engine) -> None:
    r = integrate(
        engine,
        r"\frac{\sqrt{1+n^2 x^{2n-2}}}{\sqrt{2 g x^{n}}}",
        n=["positive"],
        g=["positive"],
    )
    assert r.status is not Status.OK
    assert r.improper is not None and r.improper.verdict == "not_verified"
    assert "numeric value for the parameter" in r.improper.reason
    assert r.numeric is None
