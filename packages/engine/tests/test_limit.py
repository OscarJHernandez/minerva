"""Limits: values from outside Minerva, wrong twins the numerical check must reject, honest refusals.

The references are hand-written textbook limits (and one numeric constant per Riemann sum). The wrong twins are
the mistakes the check exists for: a candidate off by 1e-6, a wrong sign, a one-sided limit given as the
two-sided one, an oscillating function, and a Riemann sum with the wrong integrand scaling."""

import time

import mpmath
import pytest
import sympy as sp
from minerva_engine import ExpressionInput, LimitInput, Limits, Status
from minerva_engine.limit import (
    TIME_SHARE,
    _Budget,
    _Problem,
    check_sequence,
    limit,
)
from minerva_engine.limit import _kind_of as kind_of
from minerva_engine.ops import parse_expression
from minerva_engine.testing import budget_limits

L = budget_limits()


def run(
    expression: str,
    variable: str,
    point: str,
    direction: str = "both",
    claimed: str | None = None,
    assumptions: dict[str, list[str]] | None = None,
    fmt: str = "latex",
):  # type: ignore[no-untyped-def]
    return limit(
        LimitInput(
            expression=ExpressionInput(input=expression, format=fmt, assumptions=assumptions or {}),  # type: ignore[arg-type]
            variable=variable,
            point=point,
            direction=direction,  # type: ignore[arg-type]
            claimed=claimed,
        ),
        L,
    )


def problem_of(expression: str, variable: str, point: str | None, assumptions=None):  # type: ignore[no-untyped-def]
    """A numeric problem for the wrong-twin tests, which hand `check_sequence` a candidate directly."""
    expr = parse_expression(
        ExpressionInput(input=expression, assumptions=assumptions or {}), L, allow_sums=True
    )
    var = next(s for s in expr.free_symbols if s.name == variable)
    params = sorted((s for s in expr.free_symbols if s != var), key=lambda s: s.name)
    where = None if point is None else sp.sympify(point)
    return _Problem(expr, var, params, where, _Budget(time.monotonic() + 30))


def mp_value(latex: str | None) -> mpmath.mpf:
    """The reported value as a number, evaluated by mpmath from the text of the result."""
    assert latex is not None
    return mpmath.mpf(sp.N(parse_expression(ExpressionInput(input=latex), L), 30))


# ------------------------------------------------------------------ references (textbook values, not Minerva's)
FINITE = [
    (r"\frac{\sin x}{x}", "x", "0", 1.0),
    (r"\frac{1-\cos x}{x^2}", "x", "0", 0.5),
    (r"\frac{\exp(x)-1-x}{x^2}", "x", "0", 0.5),
    (r"\frac{\sin x - x + x^3/6}{x^5}", "x", "0", 1 / 120),  # five orders of cancellation
    (r"\frac{x^2-1}{x-1}", "x", "1", 2.0),
    (
        r"x\sin\left(\frac{1}{x}\right)",
        "x",
        "0",
        0.0,
    ),  # damped oscillation: the window sees the envelope
    (r"\frac{\sin x}{x-\pi}", "x", "pi", -1.0),
]


@pytest.mark.parametrize(("expression", "variable", "point", "value"), FINITE)
def test_finite_limits_match_the_textbook_value(expression, variable, point, value):  # type: ignore[no-untyped-def]
    result = run(expression, variable, point)
    assert result.status is Status.OK, result.message
    assert result.existence == "exists"
    assert result.kind == "finite"
    assert abs(float(mp_value(result.limit_latex)) - value) < 1e-12
    assert {s.side for s in result.sides} == {"right", "left"}
    for side in result.sides:
        assert side.check is not None and side.check.passed
        assert side.check.verdict == "agrees"
        assert side.check.precisions == [150, 250]
    assert result.verification is not None
    assert result.verification.symbolic_zero is False  # numerical evidence, never "proved"
    assert "proof" in result.message


AT_INFINITY = [
    (r"\left(1+\frac{1}{n}\right)^n", "n", r"\infty", float(sp.E)),
    (r"\frac{x^2+1}{2x^2-3}", "x", r"-\infty", 0.5),
    (r"\sqrt{x^2+x}-x", "x", r"\infty", 0.5),
    (r"\frac{\ln x}{x}", "x", r"\infty", 0.0),
    (r"\frac{\sin x}{x}", "x", r"\infty", 0.0),
    (r"x^{1/x}", "x", r"\infty", 1.0),
]


@pytest.mark.parametrize(("expression", "variable", "point", "value"), AT_INFINITY)
def test_limits_at_infinity(expression, variable, point, value):  # type: ignore[no-untyped-def]
    result = run(expression, variable, point)
    assert result.status is Status.OK, result.message
    assert abs(float(mp_value(result.limit_latex)) - value) < 1e-12
    assert [s.side for s in result.sides] == ["infinity"]


def test_a_limit_with_a_parameter_is_checked_at_sampled_values():
    result = run(r"\left(1+\frac{a}{n}\right)^n", "n", r"\infty", assumptions={"a": ["real"]})
    assert result.status is Status.OK
    assert result.limit_latex is not None and "a" in result.limit_latex
    assert result.sides[0].check is not None and result.sides[0].check.parameter_sets >= 2


def test_an_infinite_limit_must_grow_monotonically():
    for expression, point, kind in [
        (r"\frac{1}{x^2}", "0", "plus_infinity"),
        (r"x+\sin x", r"\infty", "plus_infinity"),
        (r"\ln x", r"\infty", "plus_infinity"),
        (r"-x^2", r"\infty", "minus_infinity"),
    ]:
        result = run(expression, "x", point)
        assert result.status is Status.OK, (expression, result.message)
        assert result.kind == kind
        assert all(s.check and s.check.verdict == "grows" for s in result.sides)


def test_one_sided_limits_of_an_odd_pole_are_verified_apart():
    right = run(r"\frac{1}{x}", "x", "0", direction="+")
    left = run(r"\frac{1}{x}", "x", "0", direction="-")
    assert (right.status, right.kind) == (Status.OK, "plus_infinity")
    assert (left.status, left.kind) == (Status.OK, "minus_infinity")
    assert right.limit_latex == r"\infty" and left.limit_latex == r"-\infty"


# ------------------------------------------------------------------ the two-sided limit
def test_two_sided_limits_that_differ_do_not_exist_only_when_both_were_verified():
    result = run(r"\frac{|x|}{x}", "x", "0")
    assert result.status is Status.UNSUPPORTED
    assert result.existence == "does_not_exist"
    assert result.reason == "one_sided_limits_differ"
    assert result.limit_latex is None
    assert {(s.side, s.limit_latex) for s in result.sides} == {("right", "1"), ("left", "-1")}
    assert all(
        s.status is Status.OK for s in result.sides
    )  # each side was verified: that is the evidence

    pole = run(r"\frac{1}{x}", "x", "0")
    assert pole.status is Status.UNSUPPORTED and pole.existence == "does_not_exist"


def test_a_one_sided_limit_given_as_the_two_sided_one_is_refused():
    claimed = run(r"\frac{|x|}{x}", "x", "0", claimed="1")
    assert claimed.status is Status.UNSUPPORTED
    assert claimed.claim_verdict == "differs"
    assert claimed.limit_latex is None
    one_side = run(r"\frac{|x|}{x}", "x", "0", direction="+", claimed="1")
    assert one_side.status is Status.OK and one_side.claim_verdict == "confirmed"


def test_a_two_sided_limit_with_an_unverified_side_is_not_verified():
    # sqrt(x) from the left is complex and tends to 0 in modulus too, but 1/ln|x|-type slowness on one side is
    # enough: build a case where one side verifies and the other does not
    result = run(r"\frac{1}{\ln x}", "x", "0")
    assert result.status is Status.NOT_VERIFIED
    assert result.limit_latex is None


# ------------------------------------------------------------------ wrong twins: a candidate is rejected
@pytest.mark.parametrize(
    "wrong",
    [
        sp.Rational(1, 2) + sp.Rational(1, 10**6),  # off by 1e-6
        sp.Rational(1, 2) - sp.Rational(1, 10**9),  # off by 1e-9
        sp.Rational(-1, 2),  # wrong sign
        sp.Integer(0),
        sp.oo,
    ],
)
def test_a_wrong_finite_candidate_is_rejected(wrong):  # type: ignore[no-untyped-def]
    problem = problem_of(r"\frac{1-\cos x}{x^2}", "x", "0")
    for side in ("right", "left"):
        check = check_sequence(problem, wrong, kind_of(wrong), side)  # type: ignore[arg-type]
        assert not check.passed
        assert check.verdict in {"stalls", "not_monotone", "growth_slows", "wrong_sign"}


def test_the_right_candidate_passes_the_same_check():
    problem = problem_of(r"\frac{1-\cos x}{x^2}", "x", "0")
    assert check_sequence(problem, sp.Rational(1, 2), "finite", "right").passed


def test_a_wrong_infinite_candidate_is_rejected():
    problem = problem_of(r"\frac{1}{x}", "x", "0")
    assert check_sequence(problem, sp.oo, "plus_infinity", "right").passed
    assert not check_sequence(problem, -sp.oo, "minus_infinity", "right").passed  # wrong sign
    assert not check_sequence(problem, sp.oo, "plus_infinity", "left").passed  # the other side
    assert not check_sequence(problem, sp.Integer(0), "finite", "right").passed


def test_a_function_that_equals_its_candidate_only_on_round_points_is_not_confirmed():
    # sin(pi/x) is 0 at every x = 10^-j: a sequence of round points alone would "verify" the limit 0
    problem = problem_of(r"\sin\left(\frac{\pi}{x}\right)", "x", "0")
    check = check_sequence(problem, sp.Integer(0), "finite", "right")
    assert not check.passed and check.verdict == "stalls"


def test_a_claimed_value_off_by_1e_6_is_not_accepted():
    result = run(r"\frac{1-\cos x}{x^2}", "x", "0", claimed=r"\frac{1}{2}+\frac{1}{1000000}")
    assert result.claim_verdict == "differs"
    assert result.status is Status.OK and abs(float(mp_value(result.limit_latex)) - 0.5) < 1e-12
    wrong_sign = run(r"\frac{\sin x}{x}", "x", "0", claimed="-1")
    assert wrong_sign.claim_verdict == "differs" and wrong_sign.limit_latex == "1"
    right = run(r"\frac{1-\cos x}{x^2}", "x", "0", claimed=r"\frac{1}{2}")
    assert right.claim_verdict == "confirmed" and right.sides[0].source == "claimed"


# ------------------------------------------------------------------ oscillation and slowness are never verified
@pytest.mark.parametrize(
    ("expression", "point"),
    [
        (r"\sin\left(\frac{1}{x}\right)", "0"),
        (r"\sin\left(\frac{\pi}{x}\right)", "0"),
        (r"x\sin x", r"\infty"),
        (r"\cos x", r"\infty"),
    ],
)
def test_an_oscillating_function_has_no_limit_and_is_never_verified(expression, point):  # type: ignore[no-untyped-def]
    result = run(expression, "x", point)
    assert result.status is Status.NOT_VERIFIED
    assert result.limit_latex is None
    assert result.reason == "no_candidate"


def test_an_oscillating_function_is_not_confirmed_even_for_a_claimed_value():
    result = run(r"\sin\left(\frac{1}{x}\right)", "x", "0", claimed="0")
    assert result.status is Status.NOT_VERIFIED
    assert result.claim_verdict == "not_confirmed"
    assert result.limit_latex is None


def test_a_slowly_convergent_limit_is_not_verified():
    result = run(r"\frac{1}{\ln x}", "x", "0", direction="+")  # true limit 0, error ~ 1/|ln x|
    assert result.status is Status.NOT_VERIFIED and result.limit_latex is None
    slow = run(r"\ln(\ln x)", "x", r"\infty")  # tends to infinity, with shrinking increments
    assert slow.status is Status.NOT_VERIFIED and slow.limit_latex is None


# ------------------------------------------------------------------ Riemann sums
RIEMANN = [
    (r"\frac{1}{N}\sum_{k=1}^{N}\frac{k}{N}", 0.5),
    (r"\frac{1}{N}\sum_{k=1}^{N}\frac{k^2}{N^2}", 1 / 3),
    (r"\sum_{k=1}^{N}\frac{1}{N+k}", float(sp.log(2))),
    (r"\sum_{k=1}^{2N}\frac{1}{N+k}", float(sp.log(3))),
    (
        r"\frac{1}{N}\sum_{k=1}^{N}\sqrt{\frac{k}{N}}",
        2 / 3,
    ),  # corrections N^(-3/2): measured, not assumed
    (r"\sum_{k=0}^{N-1}\frac{1}{N}\sin\left(\frac{\pi k}{N}\right)", 2 / float(sp.pi)),
    (r"\frac{1}{N^2}\sum_{k=1}^{N}\frac{k}{N}", 0.0),
]


@pytest.mark.parametrize(("expression", "value"), RIEMANN)
def test_riemann_sums_converge_to_their_integral(expression, value):  # type: ignore[no-untyped-def]
    result = run(expression, "N", r"\infty")
    assert result.status is Status.OK, result.message
    assert result.method == "partial_sums" and result.source == "riemann_integral"
    assert abs(float(mp_value(result.limit_latex)) - value) < 1e-12
    check = result.sides[0].check
    assert check is not None and check.verdict == "extrapolated"
    assert check.sizes[0] == 25 and check.sizes[-1] == 3200
    assert check.precisions == [30, 50]
    assert "checked numerically" in result.message.lower()
    assert result.notes  # N was read as a positive integer, and the result says so


def test_a_riemann_sum_with_a_parameter_is_checked_at_sampled_parameters():
    result = run(
        r"\frac{1}{N}\sum_{k=1}^{N}\exp(-a k/N)", "N", r"\infty", assumptions={"a": ["positive"]}
    )
    assert result.status is Status.OK
    check = result.sides[0].check
    assert check is not None and check.parameter_sets >= 2


def test_a_riemann_sum_with_an_undeclared_complex_parameter_is_extrapolated_part_by_part():
    result = run(
        r"\frac{a}{N}\sum_{k=1}^{N}\frac{k}{N}", "N", r"\infty"
    )  # a is complex: not declared
    assert result.status is Status.OK, result.message
    assert result.limit_latex is not None and "a" in result.limit_latex
    check = result.sides[0].check
    assert check is not None and check.verdict == "extrapolated" and check.parameter_sets >= 2
    wrong = run(r"\frac{a}{N}\sum_{k=1}^{N}\frac{k}{N}", "N", r"\infty", claimed="\\frac{a}{2}+a")
    assert wrong.claim_verdict == "differs"


K = {"k": ["integer", "positive"]}


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        (r"\sum_{j=1}^{3N}\frac{1}{j}-\sum_{i=1}^{N}\frac{1}{i}", sp.log(3)),
        (r"2\sum_{j=1}^{N}\frac{1}{j}-2\sum_{j=1}^{2N}\frac{1}{j}", -2 * sp.log(2)),
        (r"\sum_{j=1}^{kN}\frac{1}{j}-\sum_{j=1}^{N}\frac{1}{j}", sp.log(5)),
    ],
)
def test_a_difference_of_two_sums_with_the_same_terms_is_joined(expression, value):  # type: ignore[no-untyped-def]
    # QA 2026-12-22: H_{kN} - H_N -> ln k, for a general k (here the answer is read at k = 5)
    result = run(expression, "N", r"\infty", assumptions=K if "k" in expression else None)
    assert result.status is Status.OK, result.message
    found = result.limit_latex.replace("k", "5")  # type: ignore[union-attr]
    assert abs(mp_value(found) - mpmath.mpf(sp.N(value, 30))) < 1e-14
    assert any("cancel exactly" in n for n in result.notes)
    assert any("not for every value" in n for n in result.notes) is ("k" in expression)


def test_a_claim_about_a_general_number_of_terms_is_compared():
    text = r"\sum_{j=1}^{kN}\frac{1}{j}-\sum_{j=1}^{N}\frac{1}{j}"
    right = run(text, "N", r"\infty", claimed=r"\ln k", assumptions=K)
    assert right.claim_verdict == "confirmed"
    for wrong in (r"\ln(k)+\frac{1}{1000000}", r"\ln(k+1)", r"-\ln k"):
        assert run(text, "N", r"\infty", claimed=wrong, assumptions=K).claim_verdict == "differs"


@pytest.mark.parametrize(
    "expression",
    [
        r"\sum_{j=1}^{2N}\frac{1}{j}-\sum_{j=2}^{N}\frac{1}{j}",  # another first index
        r"\sum_{j=1}^{2N}\frac{1}{j}-\sum_{j=1}^{N}\frac{1}{j^2}",  # other terms
        r"\sum_{j=1}^{2N}\frac{1}{j}+\sum_{j=1}^{N}\frac{1}{j}",  # a sum, not a difference
        r"\sum_{j=1}^{2N}\frac{1}{j}-2\sum_{j=1}^{N}\frac{1}{j}",  # other factors
    ],
)
def test_two_sums_that_do_not_cancel_are_not_joined(expression):  # type: ignore[no-untyped-def]
    result = run(expression, "N", r"\infty")
    assert result.status is Status.UNSUPPORTED and result.limit_latex is None


@pytest.mark.parametrize(
    "expression", [r"H_{kN} - H_N", r"H_{2N} - H_{N}", r"a_N", r"\frac{H_N}{N}"]
)
def test_a_variable_hidden_in_a_name_is_refused(expression):  # type: ignore[no-untyped-def]
    # it answered "limit = H_{kN} - H_N, checked numerically": the name was a constant to every sample
    result = run(expression, "N", r"\infty")
    assert result.status is Status.UNSUPPORTED and result.limit_latex is None
    assert r"\sum_{j=1}^{N}" in result.message


def test_a_subscript_that_only_contains_the_letter_is_a_constant():
    result = run(r"x_{min} + x_0 + \frac{1}{n}", "n", r"\infty")
    assert result.status is Status.OK


def test_a_riemann_sum_with_the_wrong_integrand_scaling_is_not_accepted():
    # the integral of x^2 is 1/3; 1/4 is the integral of x^3, 1/2 forgets the square
    for wrong in ("\\frac{1}{4}", "\\frac{1}{2}", "1", "\\frac{1}{3}+\\frac{1}{1000000}"):
        result = run(r"\frac{1}{N}\sum_{k=1}^{N}\frac{k^2}{N^2}", "N", r"\infty", claimed=wrong)
        assert result.claim_verdict == "differs", wrong
        assert (
            result.limit_latex is not None
            and mp_value(result.limit_latex) - mpmath.mpf(1) / 3 < 1e-25
        )
    confirmed = run(
        r"\frac{1}{N}\sum_{k=1}^{N}\frac{k^2}{N^2}", "N", r"\infty", claimed="\\frac{1}{3}"
    )
    assert confirmed.claim_verdict == "confirmed"


def test_a_sum_whose_summand_has_no_riemann_shape_gives_a_wrong_candidate_that_is_caught():
    # sum 1/k^2 -> pi^2/6, but the Riemann reading (integral of the limit shape) would say 0: the partial
    # sums show it is not zero, so nothing is shown
    result = run(r"\sum_{k=1}^{N}\frac{1}{k^2}", "N", r"\infty")
    assert result.status is Status.NOT_VERIFIED and result.limit_latex is None
    harmonic = run(r"\frac{1}{N}\sum_{k=1}^{N}\frac{1}{k}", "N", r"\infty")
    assert harmonic.status is Status.NOT_VERIFIED and harmonic.limit_latex is None


def test_a_diverging_sum_has_no_candidate():
    result = run(r"\sum_{k=1}^{N}\frac{k}{N}", "N", r"\infty")
    assert result.status is Status.NOT_VERIFIED and result.reason == "no_candidate"


def test_a_sum_is_only_supported_as_n_tends_to_infinity():
    assert (
        run(r"\sum_{k=1}^{N}\frac{1}{N}", "N", "5").status is Status.CONDITIONS_NOT_SATISFIED
    )  # the range is not provable unless N is declared (a finite point does not make it a size)
    declared = run(
        r"\sum_{k=1}^{N}\frac{1}{N}", "N", "5", assumptions={"N": ["integer", "positive"]}
    )
    assert declared.status is Status.UNSUPPORTED  # an integer tends only to infinity
    two = run(r"\sum_{k=1}^{N}\frac{1}{N}+\sum_{k=1}^{N}\frac{k}{N^2}", "N", r"\infty")
    assert two.status is Status.UNSUPPORTED and two.reason == "sum_form_not_supported"


# ------------------------------------------------------------------ refusals with a reason
def test_a_lim_operator_in_the_expression_is_a_typed_refusal():
    result = run(r"\lim_{x\to 0}\frac{\sin x}{x}", "x", "0")
    assert result.status is Status.PARSE_ERROR
    assert result.diagnostic is not None and result.diagnostic.code.value == "limit_in_expression"


@pytest.mark.parametrize("point", ["x+1", "a", "1/0", "oo+1"])
def test_an_unreadable_or_symbolic_point_is_refused(point):  # type: ignore[no-untyped-def]
    result = run(r"\frac{\sin x}{x}", "x", point)
    assert result.status in (Status.PARSE_ERROR, Status.UNSUPPORTED)
    assert result.reason == "point_unreadable"
    assert result.limit_latex is None


def test_an_integer_variable_can_only_tend_to_infinity():
    result = run("n^2", "n", "3", assumptions={"n": ["integer"]})
    assert result.status is Status.UNSUPPORTED


def test_products_and_indexed_data_are_refused():
    assert run(r"\prod_{k=1}^{N}\frac{k}{N}", "N", r"\infty").status in (
        Status.UNSUPPORTED,
        Status.PARSE_ERROR,
    )
    assert run(r"\mathbb{E}[X]", "x", "0").status in (Status.PARSE_ERROR, Status.UNSUPPORTED)


def test_a_direction_is_ignored_at_infinity_and_the_result_says_so():
    result = run(r"\frac{1}{x}", "x", r"\infty", direction="+")
    assert result.status is Status.OK and any("direction" in n for n in result.notes)


def test_text_syntax_and_infinity_spellings():
    for point in (r"\infty", "oo", "+oo", "infinity", "∞"):
        result = run("1/x", "x", point, fmt="text")
        assert result.status is Status.OK and mp_value(result.limit_latex) == 0
    minus = run("1/x", "x", "-oo", fmt="text")
    assert minus.status is Status.OK and mp_value(minus.limit_latex) == 0


def test_a_real_variable_with_non_real_values_on_a_side_is_noted():
    # sqrt(x) at 0 from the left is not a real function: the principal-branch limit 0 is stated with that caveat
    result = run(r"\sqrt{x}", "x", "0", assumptions={"x": ["real"]})
    assert result.status is Status.OK and mp_value(result.limit_latex) == 0
    assert any("non-real" in n and "from the left" in n for n in result.notes)
    assert not any("non-real" in n for n in run(r"\sqrt{x}", "x", "0", direction="+").notes)


def test_the_budget_turns_an_answer_into_a_refusal_never_the_reverse():
    tight = Limits(timeout_seconds=0.0001)
    result = limit(
        LimitInput(expression=ExpressionInput(input=r"\frac{\sin x}{x}"), variable="x", point="0"),
        tight,
    )
    assert result.status in (Status.RESOURCE_LIMIT, Status.NOT_VERIFIED)
    assert result.limit_latex is None
    assert 0 < TIME_SHARE < 1


def test_the_result_carries_no_symbolic_zero_and_counts_points():
    result = run(r"\frac{\sin x}{x}", "x", "0")
    assert result.verification is not None
    assert result.verification.points_checked > 0
    assert result.verification.points_agreed == result.verification.points_checked
    assert result.verification.symbolic_zero is False


def test_sequence_measurement_pairs_the_worst_sample_with_its_actual_window():
    from minerva_engine.limit import LimitCheck, _fill

    check = LimitCheck()
    _fill(
        check,
        [
            {"closest_error": 0.01, "closest_scale": 24},
            {"closest_error": 0.03, "closest_scale": 18},
        ],
        "finite",
        "right",
    )
    assert check.closest_scale == "1e-18"
    assert "worst sampled error 0.03" in check.sequence_summary
    assert "[1e-18, 1e-17)" in check.sequence_summary


@pytest.mark.parametrize(
    ("expr", "point", "scale"),
    [
        ("1/x", r"\infty", "1e+24"),
        ("1/x", r"-\infty", "1e+24"),
        ("1/x^2", "0", "1e-24"),
    ],
)
def test_sample_scale_tracks_point_not_candidate(expr, point, scale):
    result = run(expr, "x", point)
    assert result.status is Status.OK
    for side in result.sides:
        assert side.check.closest_scale == scale
        assert ("magnitude" if point != "0" else "distance") in side.check.sequence_summary
