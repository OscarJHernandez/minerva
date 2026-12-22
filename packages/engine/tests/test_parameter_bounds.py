"""Bounds the user states on a parameter (`a > 1`, `s >= 4`) as a premise of `integrate`."""

from __future__ import annotations

import random

import pytest
import sympy as sp
from minerva_engine.errors import ParseError
from minerva_engine.integrate import IntegrateResult, integrate
from minerva_engine.models import ExpressionInput, Status
from minerva_engine.parameter_bounds import Region, implied, read_bound, read_regions
from minerva_engine.testing import budget_limits

MEAN = r"\frac{b^a}{\Gamma(a)} y^{-a} e^{-b/y}"  # y times the inverse-gamma density
SIGNS = {"a": ["positive"], "b": ["positive"], "y": ["positive"]}


def run(
    latex: str,
    variable: str,
    lower: str,
    upper: str,
    assumptions: dict[str, list[str]],
    bounds: dict[str, list[str]] | None,
    target: str | None = None,
) -> IntegrateResult:
    return integrate(
        ExpressionInput(input=latex, assumptions=assumptions),
        variable,
        budget_limits(),
        lower,
        upper,
        target=target,
        parameter_bounds=bounds,
    )


def test_a_moment_that_exists_only_above_a_bound_is_conditional_on_it() -> None:
    result = run(MEAN, "y", "0", r"\infty", SIGNS, {"a": [">1"]})
    assert result.status is Status.OK
    assert result.evidence == "conditional"
    assert [g.latex for g in result.given] == ["a > 1"]
    a, b = sp.symbols("a b", positive=True)
    value = sp.sympify(result.result_text, locals={"a": a, "b": b})
    assert sp.simplify(value - b / (a - 1)) == 0


def test_without_the_bound_no_value_is_shown() -> None:
    result = run(MEAN, "y", "0", r"\infty", SIGNS, None)
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


@pytest.mark.parametrize("bound", [">0", ">1/2", "<1", ">=0.99"])
def test_a_bound_that_does_not_give_the_condition_is_refused(bound: str) -> None:
    result = run(MEAN, "y", "0", r"\infty", SIGNS, {"a": [bound]})
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


@pytest.mark.parametrize(
    ("claim", "verdict"),
    [
        (r"\frac{b}{a-1}", "confirmed"),
        (r"\frac{b}{a}", "differs"),
        (r"\frac{b}{a-1}(1+10^{-6})", "differs"),
        (r"\frac{b}{a+1}", "differs"),
    ],
)
def test_a_claimed_value_is_judged_inside_the_region_and_stays_withheld(
    claim: str, verdict: str
) -> None:
    result = run(MEAN, "y", "0", r"\infty", SIGNS, {"a": [">1"]}, claim)
    assert (result.status, result.claim_verdict) == (Status.OK, verdict)
    assert result.result_latex is result.result_text is result.numeric is None
    assert [g.latex for g in result.given] == ["a > 1"]


def test_the_order_of_two_bounds_can_follow_from_a_stated_bound() -> None:
    # the area where b^2 < 4 c for b, c uniform on (0, s), s >= 4: P(real roots) = 1 - 4/(3 sqrt(s))
    signs = {"s": ["positive"], "c": ["positive"]}
    whole = run(r"\frac{s-2\sqrt{c}}{s^2}", "c", "0", r"\frac{s^2}{4}", signs, {"s": ["<=4"]})
    assert whole.status is Status.OK
    gap = run(r"1", "x", r"2\sqrt{s}", "s", signs, {"s": [">=4"]}, r"s-2\sqrt{s}")
    assert gap.claim_verdict == "confirmed"
    wrong = run(r"1", "x", r"2\sqrt{s}", "s", signs, {"s": [">=4"]}, r"2\sqrt{s}-s")
    assert wrong.claim_verdict == "differs"


def test_an_order_the_bound_does_not_decide_is_refused() -> None:
    signs = {"s": ["positive"]}
    result = run(r"x", "x", r"2\sqrt{s}", "s", signs, {"s": [">=3"]})
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.result_latex is None


def test_the_random_quadratic_with_a_wide_range() -> None:
    signs = {"s": ["positive"], "c": ["positive"]}
    integrand, high = r"\frac{s-2\sqrt{c}}{s^2}", "s"
    right = run(integrand, "c", "0", high, signs, {"s": [">=4"]}, r"1-\frac{4}{3\sqrt{s}}")
    wrong = run(integrand, "c", "0", high, signs, {"s": [">=4"]}, r"1-\frac{2}{3\sqrt{s}}")
    assert (right.claim_verdict, wrong.claim_verdict) == ("confirmed", "differs")


def test_a_power_tail_converges_only_above_one() -> None:
    ok = run(r"x^{-n}", "x", "1", r"\infty", {"n": ["positive"]}, {"n": [">1"]})
    assert ok.status is Status.OK
    assert ok.evidence == "conditional"
    no = run(r"x^{-n}", "x", "1", r"\infty", {"n": ["positive"]}, {"n": [">=1"]})
    assert no.status is Status.CONDITIONS_NOT_SATISFIED
    assert no.result_latex is None


@pytest.mark.parametrize(
    ("signs", "bounds"),
    [
        ({"a": ["positive"]}, {"a": ["<0"]}),
        ({}, {"a": [">2", "<1"]}),
        ({}, {"a": [">1", "<1"]}),
        ({"a": ["integer"]}, {"a": [">1", "<2"]}),
        ({}, {"a": ["about 1"]}),
        ({}, {"q": [">1"]}),
        ({}, {"x": [">1"]}),
    ],
)
def test_bounds_that_cannot_be_used_are_refused(
    signs: dict[str, list[str]], bounds: dict[str, list[str]]
) -> None:
    result = run("a x", "x", "0", "1", signs, bounds)
    assert result.status is Status.PARSE_ERROR
    assert result.result_latex is None


def test_a_bound_is_not_combined_with_a_strategy() -> None:
    result = integrate(
        ExpressionInput(input="a x"),
        "x",
        budget_limits(),
        "0",
        "1",
        strategy="auto",
        parameter_bounds={"a": [">1"]},
    )
    assert result.status is Status.PARSE_ERROR


def test_reading_an_entry() -> None:
    assert read_bound("> 1") == (">", 1)
    assert read_bound(r"\geq 1/2") == (">=", sp.Rational(1, 2))
    assert read_bound("\u2264 0.25") == ("<=", sp.Rational(1, 4))
    for text in ("1", ">", "> b", ">1/0", "=1", "> 1; import os", "positive"):
        assert read_bound(text) is None


def test_implied_is_exact_and_undecided_is_false() -> None:
    a, b = sp.symbols("a b", real=True)
    region = {a: Region(low=sp.Integer(1))}
    assert implied(a > 1, region)
    assert implied(sp.And(a > 0, a - 1 > 0), region)
    assert not implied(a >= sp.Rational(1000001, 1000000), region)
    assert not implied(a > b, region)
    assert not implied(b > 0, region)
    assert implied(a + b > 3, {a: Region(low=sp.Integer(1)), b: Region(low=sp.Integer(2))})
    assert not implied(a - b > 0, {a: Region(low=sp.Integer(1)), b: Region(low=sp.Integer(1))})


def test_samples_stay_inside_and_reach_far() -> None:
    rng = random.Random(3)
    regions = read_regions(
        {"s": [">=4"], "p": ["<1"], "n": [">2", "<=5"]}, {"p": ["positive"], "n": ["integer"]}
    )
    s = [regions["s"].draw(rng, False, k % 3 == 2) for k in range(60)]
    assert min(s) >= 4 and max(s) > 20
    assert all(0 < regions["p"].draw(rng, False, False) < 1 for _ in range(60))
    assert {int(regions["n"].draw(rng, True, True)) for _ in range(60)} == {3, 4, 5}


def test_a_conflicting_sign_is_a_typed_refusal() -> None:
    with pytest.raises(ParseError) as caught:
        read_regions({"a": ["<0"]}, {"a": ["positive"]})
    assert caught.value.recoverable


POISSON = r"\frac{1}{1 - 2 r \cos\theta + r^2}"
TILTED = r"\frac{1}{a + 3\cos\theta + 4\sin\theta}"


@pytest.mark.parametrize(
    ("latex", "bounds", "value"),
    [
        (POISSON, {"r": [">0", "<1"]}, r"\frac{2 \pi}{1 - r^{2}}"),
        (POISSON, {"r": [">1"]}, r"\frac{2 \pi}{r^{2} - 1}"),
        (TILTED, {"a": [">5"]}, r"\frac{2 \pi}{\sqrt{a^{2} - 25}}"),
        (TILTED, {"a": ["<-5"]}, r"- \frac{2 \pi}{\sqrt{a^{2} - 25}}"),
    ],
)
def test_a_full_period_of_one_over_a_linear_form_in_cos_and_sin(
    latex: str, bounds: dict[str, list[str]], value: str
) -> None:
    result = run(latex, "theta", "0", r"2\pi", {}, bounds)
    assert (result.status, result.result_latex, result.evidence) == (
        Status.OK,
        value,
        "conditional",
    )
    assert result.quadrature is not None and result.quadrature.passed


@pytest.mark.parametrize(
    ("latex", "upper", "bounds"),
    [
        (POISSON, r"2\pi", {"r": [">0"]}),  # r = 1 is a pole
        (POISSON, r"2\pi", {"r": [">0", "<2"]}),
        (TILTED, r"2\pi", {"a": [">4"]}),
    ],
)
def test_a_region_that_reaches_the_pole_gives_no_value(
    latex: str, upper: str, bounds: dict[str, list[str]]
) -> None:
    result = run(latex, "theta", "0", upper, {}, bounds)
    assert result.status is not Status.OK and result.result_latex is None


def test_a_claimed_period_integral_is_compared_with_quadrature() -> None:
    bounds = {"r": [">0", "<1"]}
    good = run(POISSON, "theta", "0", r"2\pi", {}, bounds, r"\frac{2\pi}{1-r^2}")
    bad = run(POISSON, "theta", "0", r"2\pi", {}, bounds, r"\frac{2\pi}{1+r^2}")
    assert (good.claim_verdict, bad.claim_verdict) == ("confirmed", "differs")


def test_a_wrong_period_proposal_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    import minerva_engine.integrate as module

    right = module._full_period
    monkeypatch.setattr(module, "_full_period", lambda *a: right(*a) * (1 + sp.Rational(1, 10**6)))
    result = run(POISSON, "theta", "0", r"2\pi", {}, {"r": [">0", "<1"]})
    assert result.status is Status.NOT_VERIFIED and result.result_latex is None
