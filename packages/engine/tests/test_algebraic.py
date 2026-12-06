"""Minimal polynomials of exact algebraic numbers and expanded products: references from outside Minerva,
wrong twins the checks must reject, and honest refusals."""

import mpmath
import pytest
import sympy as sp
from minerva_engine import Engine, Status
from minerva_engine.algebraic import (
    check_candidate,
    minimal_polynomial_of,
    product_of,
)
from minerva_engine.testing import budget_limits

L = budget_limits()
X = sp.Symbol("x")


def cosine(numerator: int, denominator: int):  # type: ignore[no-untyped-def]
    """`dps -> cos(numerator pi / denominator)` from mpmath alone, the independent evaluator of the tests."""

    def value(dps: int) -> mpmath.mpc:
        with mpmath.workdps(dps + 30):
            return mpmath.mpc(mpmath.cos(mpmath.pi * numerator / denominator))

    return value


def poly(expression: str) -> sp.Poly:
    return sp.Poly(sp.sympify(expression), X)


# ------------------------------------------------------------------ references (written by hand, not by Minerva)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # cos 36 degrees = (1 + sqrt 5)/4
        (r"\cos(\pi/5)", "4*x**2 - 2*x - 1"),
        # cos 18 degrees = sqrt(10 + 2 sqrt 5)/4
        (r"\cos(\pi/10)", "16*x**4 - 20*x**2 + 5"),
        # cos(2 pi/7): the cubic of the heptagon
        (r"\cos(2\pi/7)", "8*x**3 + 4*x**2 - 4*x - 1"),
        # degree phi(40)/2 = 8 (Niven, Lehmer)
        (r"\cos(\pi/20)", "256*x**8 - 512*x**6 + 304*x**4 - 48*x**2 + 1"),
        (r"\sqrt{2}+\sqrt{3}", "x**4 - 10*x**2 + 1"),
        (r"\sqrt[3]{2}", "x**3 - 2"),
        (r"\frac{3}{4}", "4*x - 3"),
        (r"\mathrm{i}\sqrt{3}", "x**2 + 3"),
    ],
)
def test_minimal_polynomial_matches_a_hand_known_reference(source: str, expected: str) -> None:
    report = minimal_polynomial_of(source, "x", L)
    assert report.status is Status.OK, report.message
    assert report.check is not None and report.check.passed
    assert report.check.vanishes_at_60 and report.check.vanishes_at_120
    assert report.check.irreducible is True
    got = sp.Poly([int(c) for c in report.coefficients], X)
    assert got == poly(expected)
    assert report.degree == poly(expected).degree()
    assert report.check.symbolic_zero is None  # a numerical check is never called a proof
    assert "not a proof" in report.message


def test_degree_of_cos_pi_over_20_is_the_totient_over_two() -> None:
    # Independent of the algorithm: [Q(cos(2 pi/40)) : Q] = phi(40)/2 = 8
    report = minimal_polynomial_of(r"\cos(\pi/20)", "x", L)
    assert report.degree == sp.totient(40) // 2 == 8


def test_the_second_algorithm_is_named_when_it_runs() -> None:
    report = minimal_polynomial_of(r"\sqrt{2}+\sqrt{3}", "x", L)
    assert report.check is not None and report.check.second_algorithm == "agrees"
    # SymPy's second algorithm refuses cos(pi/17): the leg is not run and says so, it is not an agreement
    other = minimal_polynomial_of(r"\cos(\pi/17)", "x", L)
    assert other.status is Status.OK
    assert other.check is not None and other.check.second_algorithm == "not_run"


# ------------------------------------------------------------------ wrong twins of the candidate


def test_a_coefficient_off_by_one_is_rejected() -> None:
    value = cosine(1, 5)
    assert check_candidate(value, poly("4*x**2 - 2*x - 1")).passed
    for wrong in ("4*x**2 - 2*x - 2", "4*x**2 - 2*x", "4*x**2 - 3*x - 1", "5*x**2 - 2*x - 1"):
        check = check_candidate(value, poly(wrong))
        assert not check.vanishes_at_60 and not check.vanishes_at_120 and not check.passed, wrong


def test_a_coefficient_off_by_a_tiny_amount_is_rejected_at_120_digits() -> None:
    # 10^-70 relative error: invisible at 60 digits, visible at 120. The check needs both.
    value = cosine(1, 5)
    wrong = sp.Poly(10**70 * (4 * X**2 - 2 * X - 1) - 1, X)
    check = check_candidate(value, wrong)
    assert check.vanishes_at_60 and not check.vanishes_at_120 and not check.passed
    # a candidate with a fraction in it is not an integer polynomial at all
    assert not check_candidate(value, sp.Poly(X**2 - X / 2 - sp.Rational(1, 4), X)).passed


def test_a_reducible_candidate_is_rejected_even_though_it_vanishes() -> None:
    value = cosine(1, 5)
    reducible = poly("(4*x**2 - 2*x - 1)*(x - 1)")
    check = check_candidate(value, reducible)
    assert check.vanishes_at_60 and check.vanishes_at_120
    assert check.irreducible is False and not check.passed
    assert not check_candidate(value, poly("(4*x**2 - 2*x - 1)*(x**2 + 3)")).passed


def test_a_non_primitive_candidate_is_rejected() -> None:
    value = cosine(1, 5)
    check = check_candidate(value, poly("8*x**2 - 4*x - 2"))
    assert check.vanishes_at_120 and not check.primitive and not check.passed
    assert not check_candidate(
        value, poly("-4*x**2 + 2*x + 1")
    ).passed  # negative leading coefficient


def test_the_minimal_polynomial_of_another_number_is_rejected() -> None:
    # cos(pi/10) has degree 4 and is irreducible, but it is not the polynomial of cos(pi/20)
    other = poly("16*x**4 - 20*x**2 + 5")
    assert check_candidate(cosine(1, 10), other).passed
    wrong = check_candidate(cosine(1, 20), other)
    assert wrong.irreducible is True
    assert not wrong.vanishes_at_60 and not wrong.vanishes_at_120 and not wrong.passed


def test_a_rejected_proposal_is_never_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    from minerva_engine import algebraic

    monkeypatch.setattr(
        algebraic, "_propose", lambda expr, x: (sp.Poly(4 * x**2 - 2 * x - 2, x), None)
    )
    report = minimal_polynomial_of(r"\cos(\pi/5)", "x", L)
    assert report.status is Status.NOT_VERIFIED
    assert report.polynomial_latex is None and report.coefficients == []


# ------------------------------------------------------------------ products


def test_product_of_conjugate_pairs_has_integer_coefficients() -> None:
    report = product_of([r"\sqrt{2}", r"-\sqrt{2}", r"\sqrt{3}", r"-\sqrt{3}"], "x", L)
    assert report.status is Status.OK
    assert report.all_rational and report.all_integer and report.distinct
    assert report.product_latex == "x^{4} - 5 x^{2} + 6"


def test_product_with_rational_but_not_integer_coefficients() -> None:
    # (x - cos(pi/7))(x - cos(3 pi/7))(x - cos(5 pi/7)) = x^3 - x^2/2 - x/2 + 1/8 (roots of 8x^3 - 4x^2 - 4x + 1)
    report = product_of([r"\cos(\pi/7)", r"\cos(3\pi/7)", r"\cos(5\pi/7)"], "x", L)
    assert report.status is Status.OK
    assert report.all_rational and not report.all_integer
    values = {c.power: mpmath.mpf(c.value) for c in report.product_coefficients}
    assert values == {3: 1, 2: -0.5, 1: -0.5, 0: 0.125}
    assert [c.minimal_polynomial_latex for c in report.product_coefficients] == [
        "y - 1",
        "2 y + 1",
        "2 y + 1",
        "8 y - 1",
    ]


def test_the_four_cosines_are_not_the_roots_of_a_rational_quartic() -> None:
    # The wrong claim this tool exists to prevent: cos(pi/20), cos(3pi/20), cos(7pi/20), cos(9pi/20) are four of the
    # eight conjugates of cos(pi/20), so the product (x - a_k) has irrational coefficients.
    roots = [rf"\cos({k}\pi/20)" for k in (1, 3, 7, 9)]
    report = product_of(roots, "x", L)
    assert report.status is Status.OK
    assert report.all_rational is False and report.distinct is True
    by_power = {c.power: c for c in report.product_coefficients}
    assert by_power[4].rational and by_power[0].rational
    assert by_power[0].value.startswith("0.0625")  # the product of the four cosines is 1/16
    assert not by_power[3].rational and not by_power[2].rational and not by_power[1].rational
    # the sum of the four is the (verified) number -2.489... with its own degree-8 minimal polynomial
    expected_sum = sum(mpmath.cos(mpmath.pi * k / 20) for k in (1, 3, 7, 9))
    assert abs(mpmath.mpf(by_power[3].value) + expected_sum) < mpmath.mpf(10) ** -25
    assert by_power[3].degree == 8 and by_power[3].check.passed
    assert any("no polynomial of degree 4 with rational coefficients" in n for n in report.notes)
    assert report.product_latex is None or "sqrt" in report.product_latex


def test_product_coefficients_are_compared_with_the_numbers_not_with_the_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An expansion that is wrong in one coefficient cannot agree with the elementary symmetric functions of the numbers.
    from minerva_engine import algebraic

    real = algebraic._elementary

    def shifted(values):  # type: ignore[no-untyped-def]
        out = real(values)
        out[1] = out[1] + mpmath.mpf(1) / 1000
        return out

    monkeypatch.setattr(algebraic, "_elementary", shifted)
    report = product_of([r"\sqrt{2}", r"-\sqrt{2}"], "x", L)
    assert report.status is Status.NOT_VERIFIED and report.product_latex is None


def test_repeated_numbers_are_not_called_distinct() -> None:
    report = product_of([r"\sqrt{2}", r"\sqrt{2}"], "x", L)
    assert report.status is Status.OK and report.distinct is False
    assert report.product_latex == "x^{2} - 2 \\sqrt{2} x + 2"
    assert not report.all_rational
    assert not any("no polynomial of degree" in n for n in report.notes)


# ------------------------------------------------------------------ honest refusals


@pytest.mark.parametrize(
    "source",
    [
        r"\pi",
        r"\cos(1)",
        r"\sin(\sqrt{2})",
        r"x + 1",
        r"e",
        r"\log 2",
        r"\exp(\sqrt{2})",
        r"\cos(\pi/7) + \pi",
    ],
)
def test_a_number_that_is_not_known_algebraic_is_unsupported_with_a_reason(source: str) -> None:
    report = minimal_polynomial_of(source, "x", L)
    assert report.status in (Status.UNSUPPORTED, Status.PARSE_ERROR), (source, report.message)
    assert report.polynomial_latex is None and report.coefficients == []
    assert report.message


def test_too_large_inputs_are_resource_limits() -> None:
    primes = "+".join(rf"\sqrt{{{p}}}" for p in (2, 3, 5, 7, 11, 13))
    for source in (r"\cos(\pi/1000)", primes, r"\cos(\pi/181)"):
        report = minimal_polynomial_of(source, "x", L)
        assert report.status is Status.RESOURCE_LIMIT, (source, report.message)
        assert report.polynomial_latex is None


def test_a_product_refuses_one_bad_number_and_says_which() -> None:
    report = product_of([r"\sqrt{2}", r"\pi"], "x", L)
    assert report.status is Status.UNSUPPORTED and report.action == "product"
    assert r"\pi" in report.message
    assert product_of([], "x", L).status is Status.PARSE_ERROR
    assert product_of([r"\sqrt{2}"] * 13, "x", L).status is Status.RESOURCE_LIMIT


def test_the_variable_must_be_a_plain_name() -> None:
    assert minimal_polynomial_of(r"\sqrt{2}", "x+1", L).status is Status.PARSE_ERROR
    report = minimal_polynomial_of(r"\sqrt{2}", "t", L)
    assert report.status is Status.OK and report.polynomial_latex == "t^{2} - 2 = 0"


def test_the_engine_runs_it_in_the_sandbox(engine: Engine) -> None:
    report = engine.algebraic("minimal_polynomial", expression=r"\cos(\pi/5)")
    assert report.status is Status.OK and report.polynomial_latex == "4 x^{2} - 2 x - 1 = 0"
    assert report.duration_ms >= 0
    product = engine.algebraic("product", roots=[r"\sqrt{2}", r"-\sqrt{2}"])
    assert product.status is Status.OK and product.product_latex == "x^{2} - 2"
