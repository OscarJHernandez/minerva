"""Green's functions of linear second-order operators: closed forms written by hand, wrong twins, refusals.

Every expected form is a textbook one (-y'' on [0, L] with Dirichlet ends, y'' + w^2 y causal, y'' - k^2 y with a
Dirichlet and a Neumann end). The wrong twins are the mistakes the independent checks exist for: a missing 1/W
(a wrong normalisation), swapped branches, a wrong sign of the jump, an error of 1e-6."""

from __future__ import annotations

import mpmath
import pytest
import sympy as sp
from minerva_engine import Engine, GreenFunctionInput, Status
from minerva_engine.integral_transform import _Budget
from minerva_engine.ode.green import Branches, check_green_function, green_function
from minerva_engine.testing import budget_limits

L = budget_limits()
DIR = {"kind": "dirichlet"}
NEU = {"kind": "neumann"}
POS = {"L": ["positive"], "k": ["positive"], "omega": ["positive"], "w": ["positive"]}


def run(**kw):  # type: ignore[no-untyped-def]
    return green_function(GreenFunctionInput(**kw), L)


def _branches(
    below: str, above: str, a2: str, a1: str, a0: str, causal: bool = False, w: float | None = None
) -> Branches:
    x, s, om = sp.symbols("x s omega", real=True)
    ns = {"x": x, "s": s, "omega": om}
    names = ["omega"] if w is not None else []

    def f(text: str):  # type: ignore[no-untyped-def]
        return sp.lambdify(
            [x, s, *[om for _ in names]], sp.sympify(text, locals=ns), modules="mpmath"
        )

    return Branches(f(below), f(above), f(a2), f(a1), f(a0), names, causal)


def _check(br: Branches, a, b, conditions, self_adjoint, vals=None):  # type: ignore[no-untyped-def]
    with mpmath.workdps(30):
        budget = _Budget(float("inf"))
        return check_green_function(
            br,
            vals or {},
            mpmath.mpf(a),
            None if b is None else mpmath.mpf(b),
            conditions,
            budget,
            self_adjoint,
        )


ONE, ZERO = mpmath.mpf(1), mpmath.mpf(0)
DD = ((ONE, ZERO), (ONE, ZERO))  # Dirichlet at both ends


# --- engine results ---------------------------------------------------------------------------------------
def test_dirichlet_laplacian_on_zero_to_L() -> None:
    r = run(
        kind="boundary_value",
        a2="-1",
        a1="0",
        a0="0",
        lower="0",
        upper="L",
        left=DIR,
        right=DIR,
        assumptions=POS,
    )
    assert r.status is Status.OK and r.self_adjoint is True
    # G = x_< (L - x_>) / L for L G = -G'' = delta
    assert r.below_latex == r"\frac{x \left(L - s\right)}{L}"
    assert r.above_latex == r"\frac{s \left(L - x\right)}{L}"
    assert all(getattr(c, "passed", True) for c in r.checks) and len(r.checks) == 5
    assert any("1/a2(s)" in getattr(c, "name", "") for c in r.checks)


def test_an_interval_ending_at_an_undeclared_l_says_to_declare_it_positive() -> None:
    """QA 2026-12-16: [0, L] with L undeclared was refused as not ordered with no word on why."""
    r = run(
        kind="boundary_value", a2="-1", a1="0", a0="0", lower="0", upper="L", left=DIR, right=DIR
    )
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "interval_not_ordered"
    assert "{'L': ['positive']}" in r.message


def test_causal_green_function_of_the_oscillator() -> None:
    r = run(
        kind="initial_value",
        a2="1",
        a1="0",
        a0=r"\omega^2",
        lower="0",
        assumptions={"omega": ["positive"]},
    )
    assert r.status is Status.OK and r.below_latex == "0"
    assert r.above_latex == r"- \frac{\sin{\left(\omega \left(s - x\right) \right)}}{\omega}"


def test_dirichlet_neumann_with_a_parameter() -> None:
    r = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0="-k^2",
        lower="0",
        upper="1",
        left=DIR,
        right=NEU,
        assumptions=POS,
    )
    assert r.status is Status.OK
    assert r.above_latex is not None and "\\cosh" in r.above_latex


def test_robin_end_and_non_self_adjoint_operator() -> None:
    r = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0="0",
        lower="0",
        upper="1",
        left=DIR,
        right={"kind": "robin", "alpha": "1", "beta": "1"},
    )
    assert (
        r.status is Status.OK
    )  # u(0) = 0, u(1) + u'(1) = 0: G = x_< (2 - x_>) / (-2)... checked below
    s = run(
        kind="boundary_value",
        a2="1",
        a1="2",
        a0="0",
        lower="0",
        upper="1",
        left=DIR,
        right=DIR,
    )
    assert s.status is Status.OK and s.self_adjoint is False
    assert not any("G(s, x)" in getattr(c, "name", "") for c in s.checks)  # no symmetry claim


def test_euler_cauchy_operator() -> None:
    # x^2 y'' + x y' = x (x y')' on [1, 2], Dirichlet: a1 = a2'/2 only; not self-adjoint in this form
    r = run(
        kind="boundary_value",
        a2="x^2",
        a1="x",
        a0="0",
        lower="1",
        upper="2",
        left=DIR,
        right=DIR,
    )
    assert r.status is Status.OK


# --- refusals ----------------------------------------------------------------------------------------------
def test_a_zero_mode_has_no_green_function() -> None:
    r = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0="0",
        lower="0",
        upper="1",
        left=NEU,
        right=NEU,
    )
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "zero_mode"
    assert r.below_latex is None and "no Green's function" in r.message
    resonant = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0=r"\pi^2",
        lower="0",
        upper="1",
        left=DIR,
        right=DIR,
    )
    assert resonant.status is Status.CONDITIONS_NOT_SATISFIED and resonant.reason == "zero_mode"


def test_a_parameter_that_can_resonate_is_a_stated_condition() -> None:
    r = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0="k^2",
        lower="0",
        upper="1",
        left=DIR,
        right=DIR,
        assumptions=POS,
    )
    assert r.status is Status.OK
    assert any("neq 0" in c for c in r.conditions)  # sin(k) != 0


def test_conditions_and_ends_are_the_users_never_defaulted() -> None:
    base = dict(kind="boundary_value", a2="1", a1="0", a0="0", lower="0", upper="1")
    assert run(**base).reason == "boundary_condition_missing"
    assert run(**{**base, "upper": None}, left=DIR, right=DIR).reason == "interval_missing"
    robin = {"kind": "robin", "alpha": "1"}
    assert run(**base, left=DIR, right=robin).reason == "boundary_condition_unreadable"
    assert run(**{**base, "a2": "0"}, left=DIR, right=DIR).reason == "leading_coefficient_vanishes"
    assert run(**{**base, "a2": "x"}, left=DIR, right=DIR).reason == "leading_coefficient_vanishes"


def test_the_operator_through_the_engine_service() -> None:
    engine = Engine(budget_limits(max_concurrency=2))
    r = engine.green_function(
        GreenFunctionInput(
            kind="boundary_value",
            a2="-1",
            a1="0",
            a0="0",
            lower="0",
            upper="2",
            left=DIR,
            right=DIR,
        )
    )
    assert r.status is Status.OK and r.kind == "boundary_value"


# --- the independent checks and their wrong twins ----------------------------------------------------------
# L = -d^2/dx^2 on [0, 2] with Dirichlet ends: G = x_< (2 - x_>) / 2.
GOOD = ("x*(2-s)/2", "s*(2-x)/2")


def _dirichlet(below: str, above: str):  # type: ignore[no-untyped-def]
    return _check(_branches(below, above, "-1", "0", "0"), 0, 2, DD, True)


def test_the_true_green_function_passes_every_check() -> None:
    out = _dirichlet(*GOOD)
    assert out.passed and len(out.checks) == 5


@pytest.mark.parametrize(
    ("name", "below", "above"),
    [
        ("missing 1/W (W = 2)", "x*(2-s)", "s*(2-x)"),
        ("swapped branches", GOOD[1], GOOD[0]),
        ("wrong jump sign", "-x*(2-s)/2", "-s*(2-x)/2"),
        ("1e-6 error", "x*(2-s)/2*(1+10**-6)", "s*(2-x)/2*(1+10**-6)"),
        ("a wrong boundary behaviour", "x*(2-s)/2 + 1/10", "s*(2-x)/2 + 1/10"),
        ("a branch that is not symmetric", "x*(2-s)/2", "s*(2-x)/2 + (x-s)**2/50"),
    ],
)
def test_wrong_twins_are_rejected(name: str, below: str, above: str) -> None:
    assert not _dirichlet(below, above).passed, name


def test_the_causal_checks_and_their_wrong_twins() -> None:
    w = 1.7
    vals = {"omega": mpmath.mpf(w)}

    def causal(above: str):  # type: ignore[no-untyped-def]
        br = _branches("0", above, "1", "0", "omega**2", causal=True, w=w)
        return _check(br, 0, None, None, False, vals)

    assert causal("sin(omega*(x-s))/omega").passed
    for bad in (
        "sin(omega*(x-s))",  # missing 1/omega: wrong jump and L u != f
        "-sin(omega*(x-s))/omega",  # the wrong sign of the jump
        "sin(omega*(x-s))/omega*(1+10**-6)",
        "cos(omega*(x-s))",  # the derivative: G(s, s) is not 0
    ):
        assert not causal(bad).passed, bad


def test_helmholtz_operator_with_symbolic_k_and_L_finishes_and_names_its_restriction() -> None:
    # L = d^2/dx^2 + k^2 on [0, L], Dirichlet ends, L G = delta: G = -sin(k x_<) sin(k (L - x_>)) / (k sin(k L))
    r = run(
        kind="boundary_value",
        a2="1",
        a1="0",
        a0="k^2",
        lower="0",
        upper="L",
        left=DIR,
        right=DIR,
        assumptions=POS,
    )
    assert r.status is Status.OK
    assert any("\\sin{\\left(L k \\right)} \\neq 0" in c for c in r.conditions)
    # the hand-written closed form (sign per the convention L G = delta) passes the same independent checks
    br = _branches(
        "-sin(omega*x)*sin(omega*(2-s))/(omega*sin(2*omega))",
        "-sin(omega*s)*sin(omega*(2-x))/(omega*sin(2*omega))",
        "1",
        "0",
        "omega**2",
        w=1.3,
    )
    assert _check(br, 0, 2, DD, True, {"omega": mpmath.mpf("1.3")}).passed
    assert r.below_latex is not None and "\\sin{\\left(k x \\right)}" in r.below_latex
    assert r.below_latex.lstrip().startswith("- ")


def test_the_negative_operator_has_the_opposite_sign() -> None:
    r = run(
        kind="boundary_value",
        a2="-1",
        a1="0",
        a0="-k^2",
        lower="0",
        upper="L",
        left=DIR,
        right=DIR,
        assumptions=POS,
    )
    assert r.status is Status.OK
    assert r.below_latex is not None and not r.below_latex.lstrip().startswith("-")


def test_wrong_twin_of_the_helmholtz_green_function_is_rejected() -> None:
    # sign flipped: +sin sin / (k sin kL) does not have the jump 1/a2 = 1
    br = _branches(
        "sin(omega*x)*sin(omega*(2-s))/(omega*sin(2*omega))",
        "sin(omega*s)*sin(omega*(2-x))/(omega*sin(2*omega))",
        "1",
        "0",
        "omega**2",
        w=1.3,
    )
    out = _check(br, 0, 2, DD, True, {"omega": mpmath.mpf("1.3")})
    assert not out.passed
