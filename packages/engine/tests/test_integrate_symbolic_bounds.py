"""Definite integrals whose bounds are expressions in declared parameters.

The value is verified by quadrature at sampled parameter values with the bounds evaluated there;
a point where the quadrature is unreliable counts as no agreement. Undecidable realness or order
of the bounds is `conditions_not_satisfied`, never assumed.
"""

import time

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.integrate import bound_conditions, check_definite


def definite(
    engine: Engine,
    source: str,
    lower: str,
    upper: str,
    var: str = "x",
    fmt: str = "latex",
    **assumptions: list[str],
):
    return engine.integrate(
        ExpressionInput(input=source, format=fmt, assumptions=assumptions),
        var,
        lower=lower,
        upper=upper,
    )


POSITIVE = {"B": ["positive"], "L": ["positive"], "omega": ["positive"]}


def test_the_benchmark_example_rotating_rod(engine: Engine) -> None:
    result = definite(engine, r"B \omega r", "0", "L", var="r", **POSITIVE)
    assert result.status is Status.OK, result.message
    assert result.result_latex == r"\frac{B L^{2} \omega}{2}"
    assert result.upper_latex == "L"
    assert result.quadrature is not None and result.quadrature.passed
    assert result.quadrature.points_checked >= 4
    assert result.numeric is None


@pytest.mark.parametrize(
    ("source", "lower", "upper", "assumptions", "expected"),
    [
        ("x^2", "a", "b", {"a": ["real"], "b": ["positive"]}, None),  # order undecided
        ("x^2", "0", "L", {"L": ["positive"]}, "L**3/3"),
        (r"\exponentialE^{-x}", "a", r"\infty", {"a": ["real"]}, "exp(-a)"),
        (r"\exponentialE^{-t x}", "0", r"\infty", {"t": ["positive"]}, "1/t"),
        (r"\cos x", "0", r"\frac{\pi}{2} + L", {"L": ["positive"]}, "cos(L)"),
        (r"\frac{1}{\sqrt{x}}", "0", "L", {"L": ["positive"]}, "2*sqrt(L)"),
    ],
)
def test_symbolic_bounds_give_exact_values(engine, source, lower, upper, assumptions, expected):
    result = definite(engine, source, lower, upper, **assumptions)
    if expected is None:
        assert result.status is Status.CONDITIONS_NOT_SATISFIED
        assert result.conditions_latex == [r"a \le b"]
        return
    assert result.status is Status.OK, result.message
    symbols = {name: sp.Symbol(name, **{k: True for k in v}) for name, v in assumptions.items()}
    got = sp.sympify(result.result_text, locals=symbols)
    assert sp.simplify(got - sp.sympify(expected, locals=symbols)) == 0


def test_assumption_ladder_for_a_symbolic_bound(engine: Engine) -> None:
    # complex (undeclared) -> real (order undecided) -> positive or negative (decided).
    complex_ = definite(engine, "x", "0", "L")
    assert complex_.status is Status.CONDITIONS_NOT_SATISFIED
    assert complex_.conditions_latex == [r"L \in \mathbb{R}"]
    real = definite(engine, "x", "0", "L", L=["real"])
    assert real.status is Status.CONDITIONS_NOT_SATISFIED
    assert real.conditions_latex == [r"0 \le L"]
    for sign in ("positive", "negative", "nonnegative"):
        decided = definite(engine, "x", "0", "L", L=[sign])
        assert decided.status is Status.OK, (sign, decided.message)
        assert decided.result_latex == r"\frac{L^{2}}{2}"


def test_bounds_that_depend_on_each_other(engine: Engine) -> None:
    result = definite(engine, "x", "a", "a + L", a=["real"], L=["positive"])
    assert result.status is Status.OK, result.message
    a, length = sp.Symbol("a", real=True), sp.Symbol("L", positive=True)
    got = sp.sympify(result.result_text, locals={"a": a, "L": length})
    assert sp.simplify(got - (length**2 / 2 + a * length)) == 0


def test_a_pole_that_enters_the_interval_is_not_a_value(engine: Engine) -> None:
    # SymPy answers log(L - 1) - i pi, which is right for L < 1 only; L > 1 puts the pole inside.
    result = definite(engine, r"\frac{1}{x - 1}", "0", "L", L=["positive"])
    assert result.status in (Status.NOT_VERIFIED, Status.UNSUPPORTED)
    assert result.result_latex is None


def test_divergent_with_a_symbolic_bound_is_not_a_value(engine: Engine) -> None:
    result = definite(engine, r"\frac{1}{x}", "0", "L", L=["positive"])
    assert result.status in (Status.UNSUPPORTED, Status.NOT_VERIFIED)
    assert result.result_latex is None


def test_convergence_with_a_symbolic_bound_is_never_assumed(engine: Engine) -> None:
    result = definite(engine, r"\exponentialE^{-t x}", "a", r"\infty", a=["real"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


def test_the_undecided_order_names_the_condition_the_user_can_declare(engine: Engine) -> None:
    # The integral of x from r to R: the refusal says which order is needed and how to state it.
    result = definite(engine, "x", "r", "R", r=["real"], R=["real"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None
    text = " ".join([result.message or "", *result.conditions_latex])
    assert "r \\le R" in text and "positive" in text


def test_the_variable_in_a_bound_is_a_parse_error(engine: Engine) -> None:
    assert definite(engine, "x", "0", "2 x").status is Status.PARSE_ERROR


def test_numeric_bounds_are_unchanged(engine: Engine) -> None:
    assert definite(engine, "x", "2", "0", fmt="text").result_text == "-2"
    assert definite(engine, r"\sin x", "0", r"\pi").result_text == "2"
    assert bound_conditions(sp.Integer(0), sp.oo, sp.Symbol("x")) is None


# --- the verifier itself: wrong twins ---------------------------------------------------------
X = sp.Symbol("x")
LEN = sp.Symbol("L", positive=True)


@pytest.mark.parametrize(
    "value",
    [
        LEN**2 / 2,  # right
        LEN**2 / 2 + sp.Float("1e-6"),  # off by 1e-6
        -(LEN**2) / 2,  # sign
        LEN**2,  # factor
    ],
)
def test_the_quadrature_check_with_symbolic_bounds(value: sp.Expr) -> None:
    check = check_definite(X, X, sp.Integer(0), LEN, value, deadline=time.monotonic() + 30)
    assert check.passed is (value == LEN**2 / 2)


def test_an_unreliable_point_is_no_agreement() -> None:
    # log(1 - L) is right for L < 1 only; the sampler draws L on both sides of the pole.
    value = sp.log(LEN - 1) - sp.I * sp.pi
    check = check_definite(
        1 / (X - 1), X, sp.Integer(0), LEN, value, deadline=time.monotonic() + 30
    )
    assert not check.passed
    assert "not reliable" in check.note


# --- the user's stated order of the bounds (`bound_order`) -------------------------------------
def ordered(engine: Engine, source: str, lower: str, upper: str, order: str | None, **a: list[str]):
    return engine.integrate(
        ExpressionInput(input=source, format="latex", assumptions=a),
        "r",
        lower=lower,
        upper=upper,
        bound_order=order,
    )


R01 = {"r_0": ["positive"], "r_1": ["positive"]}


def test_a_stated_order_makes_the_value_conditional_not_proved(engine: Engine) -> None:
    result = ordered(engine, r"\frac{1}{r^{2}}", "r_1", "r_0", "lower_lt_upper", **R01)
    assert result.status is Status.OK, result.message
    assert result.result_latex == r"\frac{1}{r_{1}} - \frac{1}{r_{0}}"
    assert result.evidence == "conditional"
    assert [g.latex for g in result.given] == ["r_{1} < r_{0}"]
    assert result.quadrature is not None and result.quadrature.passed


def test_the_reversed_statement_is_the_same_premise_read_the_other_way(engine: Engine) -> None:
    result = ordered(engine, r"\frac{1}{r^{2}}", "r_0", "r_1", "upper_lt_lower", **R01)
    assert result.status is Status.OK, result.message
    assert [g.latex for g in result.given] == ["r_{1} < r_{0}"]


def test_the_premise_is_what_lets_quadrature_sample_a_one_sided_integrand(engine: Engine) -> None:
    # sqrt(r - a) is real only for r >= a: at a sampled b < a quadrature is not a point of the claim
    result = ordered(engine, r"\sqrt{r - a}", "a", "b", "lower_lt_upper", a=["real"], b=["real"])
    assert result.status is Status.OK, result.message
    assert result.evidence == "conditional"


def test_without_a_stated_order_the_old_refusal_stands(engine: Engine) -> None:
    result = ordered(engine, r"\frac{1}{r^{2}}", "r_1", "r_0", None, **R01)
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None and result.evidence is None


def test_an_order_the_assumptions_decide_needs_no_premise(engine: Engine) -> None:
    result = ordered(engine, "r", "0", "L", "lower_lt_upper", L=["positive"])
    assert result.status is Status.OK
    assert result.evidence is None and result.given == []


def test_a_stated_order_the_assumptions_contradict_is_refused(engine: Engine) -> None:
    result = ordered(engine, "r", "0", "L", "upper_lt_lower", L=["positive"])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


def test_a_premise_never_combines_with_the_routes_that_ignore_it(engine: Engine) -> None:
    result = engine.integrate(
        ExpressionInput(input="r", format="latex", assumptions=R01),
        "r",
        lower="r_1",
        upper="r_0",
        strategy="auto",
        bound_order="lower_lt_upper",
    )
    assert result.status is Status.PARSE_ERROR


def test_a_premise_does_not_rescue_a_value_off_by_a_millionth() -> None:
    r, r0, r1 = sp.symbols("r r_0 r_1", positive=True)
    f = 1 / r**2
    good = 1 / r1 - 1 / r0
    kwargs = {"deadline": time.monotonic() + 30, "order": "lower_lt_upper"}
    assert check_definite(f, r, r1, r0, good, **kwargs).passed
    assert not check_definite(f, r, r1, r0, good * (1 + sp.Rational(1, 10**6)), **kwargs).passed
    assert not check_definite(f, r, r1, r0, good + sp.Rational(1, 10**6), **kwargs).passed


def test_an_order_that_holds_only_for_large_parameters_is_sampled_there(engine: Engine) -> None:
    # 2 sqrt(s) < s needs s > 4, beyond the ordinary sampling region (QA problem b01).
    result = ordered(engine, "s", r"2\sqrt{s}", "s", "lower_lt_upper", s=["positive"])
    assert result.status is Status.OK, result.message
    assert result.evidence == "conditional"
    assert result.quadrature is not None and result.quadrature.points_checked >= 4


def test_the_far_points_still_reject_a_wrong_value() -> None:
    r, s = sp.symbols("r s", positive=True)
    low, good = 2 * sp.sqrt(s), s**2 - 2 * s ** sp.Rational(3, 2)
    kwargs = {"deadline": time.monotonic() + 30, "order": "lower_lt_upper"}
    assert check_definite(s, r, low, s, good, **kwargs).passed
    assert not check_definite(s, r, low, s, good * (1 + sp.Rational(1, 10**6)), **kwargs).passed
    # an order that no positive s satisfies stays without evidence
    assert not check_definite(s, r, s + 1, s, -s, **kwargs).passed
