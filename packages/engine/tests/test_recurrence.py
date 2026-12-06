"""Linear recurrences with constant or polynomial coefficients (`solve_recurrence`).

Expected answers are written by hand (Fibonacci numbers, the gambler's-ruin probability
`(1 - (q/p)^m) / (1 - (q/p)^N)` and its `p = q` limit `m/N`, and small hand-solved problems), never generated from
the code. Wrong twins are handed to `verify_candidate`, the check that stands between rsolve's proposal and the
card: each must fail it."""

from __future__ import annotations

import re
from typing import Any

import sympy as sp
from minerva_engine import Engine, Status
from minerva_engine.claims import split_equation
from minerva_engine.latexparse import parse_latex
from minerva_engine.notation.models import InputCode
from minerva_engine.recurrence import (
    RecurrenceInput,
    RecurrenceReport,
    problem_of,
    solve_recurrence,
    verify_candidate,
)
from minerva_engine.testing import budget_limits

LIMITS = budget_limits()
GAMBLER = {
    "equation": "P_{m} = p P_{m+1} + q P_{m-1} + r P_{m}",
    "sequence": "P",
    "index": "m",
    "conditions": ["P_{0} = 0", "P_{N} = 1"],
    "given": ["r = 1 - p - q"],
    "assumptions": {
        "p": ["positive"],
        "q": ["positive"],
        "r": ["nonnegative"],
        "N": ["integer", "positive"],
    },
}
FIBONACCI = {
    "equation": "F_{n+2} = F_{n+1} + F_{n}",
    "sequence": "F",
    "index": "n",
    "conditions": ["F_{0} = 0", "F_{1} = 1"],
}
POLYNOMIAL = {
    "equation": "a_{n+1} = 2 a_{n} + n^2",
    "sequence": "a",
    "index": "n",
    "conditions": ["a_{0} = 1"],
}


def run(**spec: object) -> RecurrenceReport:
    return solve_recurrence(RecurrenceInput.model_validate(spec), LIMITS)


def right_side(latex: str, assumptions: dict[str, list[str]] | None = None) -> sp.Expr:
    sides = split_equation(latex)
    assert sides is not None and len(sides) == 2
    # the result is printed with `n!` (what a student writes); the parser has no factorial sign
    text = re.sub(r"\\left\((.*?)\\right\)!", r"\\Gamma(\1 + 1)", sides[1])
    text = re.sub(r"(?<![\\\w])(\w+)!", r"\\Gamma(\1 + 1)", text)
    return parse_latex(text, assumptions or {})


def symbols_of(expr: sp.Expr) -> dict[str, sp.Symbol]:
    return {s.name: s for s in expr.free_symbols if isinstance(s, sp.Symbol)}


# --- positive cases, answers by hand ------------------------------------------------------------------------
def test_fibonacci_gives_the_fibonacci_numbers() -> None:
    report = run(**FIBONACCI)
    assert report.status is Status.OK, report.message
    assert report.kind == "particular" and report.order == 2 and report.homogeneous is True
    assert report.result_latex is not None and report.result_latex.startswith("F_{n} =")
    formula = right_side(report.result_latex)
    n = symbols_of(formula)["n"]
    expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
    assert [sp.nsimplify(sp.expand(formula.subs(n, k))) for k in range(13)] == expected
    assert report.verification is not None and report.verification.passed
    assert report.verification.symbolic_zero is True
    assert report.checks.method == "iteration"
    assert (
        report.verification.numeric_points_agreed
        == report.verification.numeric_points_checked
        == 31
    )
    assert report.restrictions_latex == []


def test_first_order_with_a_polynomial_right_side() -> None:
    report = run(**POLYNOMIAL)
    assert report.status is Status.OK, report.message
    assert report.homogeneous is False
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    # a_n = 4 2^n - n^2 - 2n - 3, solved by hand (a_0 = 1, a_1 = 2, a_2 = 5, a_3 = 14)
    assert sp.simplify(formula - (4 * 2**n - n**2 - 2 * n - 3)) == 0


def test_gamblers_ruin_with_p_not_equal_to_q_and_its_limit_case() -> None:
    report = run(**GAMBLER)
    assert report.status is Status.OK, report.message
    assert report.given_latex == ["r = - p - q + 1"]
    assert report.checks.method == "boundary_system"
    assert report.verification is not None and report.verification.passed
    assert r"p \neq q" in report.restrictions_latex  # the characteristic roots 1 and q/p coincide
    assert report.roots_latex == ["1", r"\frac{q}{p}"]
    formula = right_side(report.result_latex or "", GAMBLER["assumptions"])  # type: ignore[arg-type]
    s = symbols_of(formula)
    p, q, N, m = s["p"], s["q"], s["N"], s["m"]
    hand = (1 - (q / p) ** m) / (1 - (q / p) ** N)
    for pv, qv, Nv, mv in [
        (sp.Rational(1, 3), sp.Rational(1, 2), 7, 3),
        (sp.Rational(2, 5), sp.Rational(1, 5), 10, 6),
    ]:
        point = {p: pv, q: qv, N: Nv, m: mv}
        assert sp.simplify(formula.subs(point) - hand.subs(point)) == 0
    (case,) = report.special_cases
    assert case.relation_latex == "p = q"
    assert case.status is Status.OK and case.kind == "particular"
    assert case.result_latex == r"P_{m} = \frac{m}{N}"
    assert case.verification is not None and case.verification.passed


def test_gamblers_ruin_with_p_equal_to_q_written_directly() -> None:
    report = run(
        equation="P_{m} = p P_{m+1} + p P_{m-1} + (1 - 2p) P_{m}",
        sequence="P",
        index="m",
        conditions=["P_{0} = 0", "P_{N} = 1"],
        assumptions={"p": ["positive"], "N": ["integer", "positive"]},
    )
    assert report.status is Status.OK, report.message
    assert report.result_latex == r"P_{m} = \frac{m}{N}"
    assert report.roots_latex == ["1", "1"]  # a repeated root
    assert report.special_cases == []


def test_boundary_value_problem_with_numeric_ends() -> None:
    report = run(
        equation="y_{n+2} - 2 y_{n+1} + y_{n} = 1",
        sequence="y",
        index="n",
        conditions=["y_{0} = 0", "y_{5} = 0"],
    )
    assert report.status is Status.OK, report.message
    assert report.checks.method == "boundary_system"
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    assert sp.expand(formula - n * (n - 5) / 2) == 0


def test_a_resonant_right_side_reports_the_restriction_and_solves_the_resonant_case() -> None:
    report = run(
        equation="u_{n+1} - a u_{n} = b^{n}", sequence="u", index="n", conditions=["u_{0} = 1"]
    )
    assert report.status is Status.OK, report.message
    assert r"a \neq b" in report.restrictions_latex
    resonant = next(c for c in report.special_cases if c.relation_latex == "a = b")
    assert resonant.status is Status.OK
    formula = right_side(resonant.result_latex or "")
    s = symbols_of(formula)
    b, n = s["b"], s["n"]
    assert sp.simplify(formula - (b**n + n * b ** (n - 1))) == 0


# --- honesty -------------------------------------------------------------------------------------------------
def test_missing_conditions_give_the_general_family() -> None:
    report = run(equation="F_{n+2} = F_{n+1} + F_{n}", sequence="F", index="n")
    assert report.status is Status.OK
    assert report.kind == "family"
    assert report.constants == ["C_{1}", "C_{2}"]
    assert report.checks.method == "family_iteration"
    assert report.checks.independent_constants is True
    assert "C_{1}" in (report.result_latex or "") and "C_{2}" in (report.result_latex or "")


def test_one_condition_for_order_two_leaves_one_constant() -> None:
    report = run(
        equation="F_{n+2} = F_{n+1} + F_{n}", sequence="F", index="n", conditions=["F_{0} = 0"]
    )
    assert report.status is Status.OK
    assert report.kind == "family" and report.constants == ["C_{1}"]


def test_nonlinear_is_unsupported() -> None:
    report = run(equation="y_{k+1} = y_{k}^2", sequence="y", index="k", conditions=["y_{0} = 2"])
    assert report.status is Status.UNSUPPORTED and report.reason == "nonlinear"
    assert report.result_latex is None


def test_coefficients_that_are_not_polynomial_in_the_index_are_unsupported() -> None:
    for equation in (
        "y_{k+1} = 2^{k} y_{k}",
        r"y_{k+1} = \sqrt{k} y_{k}",
        r"y_{k+1} = \sin(k) y_{k}",
        "y_{k+1} = k^{9} y_{k}",  # a polynomial, but of a degree above the limit
    ):
        report = run(equation=equation, sequence="y", index="k", conditions=["y_{1} = 1"])
        assert report.status is Status.UNSUPPORTED, equation
        assert report.reason == "variable_coefficients", equation
        assert report.result_latex is None
    third_order = run(equation="y_{k+3} = k y_{k+2} + y_{k}", sequence="y", index="k")
    assert third_order.status is Status.UNSUPPORTED and third_order.reason == "order_too_high"


# --- coefficients that are polynomials in the index ---------------------------------------------------------
BENCHMARK = {
    "equation": r"(n+1)(n+2) x_{n} = 4(n+1)(n+3) x_{n-1} - 4(n+2)(n+3) x_{n-2}",
    "sequence": "x",
    "index": "n",
    "conditions": ["x_{0} = 3", "x_{1} = 4"],
}
# solutions 2^n and n! (found by hand: both satisfy it for n >= 2); the coefficient of the highest term, n - 1,
# vanishes at n = 1
SINGULAR = {
    "equation": r"(n-1) y_{n+2} = (n^2+3n-2) y_{n+1} - 2n(n+1) y_{n}",
    "sequence": "y",
    "index": "n",
}


def iterate_benchmark(count: int) -> list[sp.Rational]:
    """The benchmark recurrence iterated from x_0 = 3, x_1 = 4 in exact rationals, written here and not read from
    the engine: x_n = (4(n+1)(n+3) x_{n-1} - 4(n+2)(n+3) x_{n-2}) / ((n+1)(n+2))."""
    values = [sp.Rational(3), sp.Rational(4)]
    for k in range(2, count + 1):
        values.append(
            (4 * (k + 1) * (k + 3) * values[k - 1] - 4 * (k + 2) * (k + 3) * values[k - 2])
            / ((k + 1) * (k + 2))
        )
    return values


def test_the_benchmark_recurrence_with_polynomial_coefficients_has_a_closed_form() -> None:
    report = run(**BENCHMARK)
    assert report.status is Status.OK, report.message
    assert report.kind == "particular" and report.order == 2 and report.valid_from == 0
    assert report.characteristic_latex is None  # constant-coefficient notions do not apply
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    expected = iterate_benchmark(40)  # independent of the engine, exact
    assert [formula.subs(n, k) for k in range(41)] == expected
    # by hand: x_2 = (60 x_1 - 80 x_0) / 12 = (240 - 240) / 12 = 0, and 2^n (6 - n - n^2) / 2 is 3, 4, 0 at n = 0, 1, 2
    assert sp.simplify(formula - 2**n * (6 - n - n**2) / 2) == 0
    assert report.verification is not None and report.verification.passed
    assert (
        report.verification.numeric_points_agreed
        == report.verification.numeric_points_checked
        == 31
    )
    assert report.verification.symbolic_zero is True
    assert r"n \geq 0" in report.restrictions_latex
    # the leading coefficient vanishes only at n = -1 and n = -2, before the first index the recurrence is used at
    assert report.restrictions_complete


def test_the_benchmark_without_conditions_is_a_family_of_two_hypergeometric_solutions() -> None:
    report = run(**{k: v for k, v in BENCHMARK.items() if k != "conditions"})
    assert report.status is Status.OK, report.message
    assert report.kind == "family" and report.constants == ["C_{1}", "C_{2}"]
    assert report.checks.independent_constants is True
    formula = right_side(report.result_latex or "")
    s = symbols_of(formula)
    n, c1, c2 = s["n"], s["C_1"], s["C_2"]
    # the iterated sequence from any two first values is in the family (checked here with exact rationals)
    for x0, x1 in [(3, 4), (1, 0), (-2, 7)]:
        solved = sp.solve([formula.subs(n, 0) - x0, formula.subs(n, 1) - x1], [c1, c2], dict=True)
        (point,) = solved
        values = [sp.Rational(x0), sp.Rational(x1)]
        for k in range(2, 21):
            values.append(
                (4 * (k + 1) * (k + 3) * values[k - 1] - 4 * (k + 2) * (k + 3) * values[k - 2])
                / ((k + 1) * (k + 2))
            )
        assert [formula.subs(point).subs(n, k) for k in range(21)] == values


def test_first_order_with_a_linear_coefficient() -> None:
    # n x_n = (n+1) x_{n-1}, x_1 = 2: x_n / (n+1) is constant, so x_n = n + 1
    report = run(
        equation="n x_{n} = (n+1) x_{n-1}", sequence="x", index="n", conditions=["x_{1} = 2"]
    )
    assert report.status is Status.OK, report.message
    assert report.valid_from == 1 and r"n \geq 1" in report.restrictions_latex
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    assert sp.expand(formula - (n + 1)) == 0
    family = run(equation="n x_{n} = (n+1) x_{n-1}", sequence="x", index="n")
    assert family.status is Status.OK and family.kind == "family" and family.constants == ["C_{1}"]
    # the coefficient n of the highest term is zero at n = 0, so the family starts where n = 0 is not used
    assert family.valid_from == 0


def test_first_order_with_a_factorial_solution_and_a_polynomial_right_side() -> None:
    report = run(
        equation="y_{n+1} = (n+1) y_{n} + n", sequence="y", index="n", conditions=["y_{0} = 1"]
    )
    assert report.status is Status.OK, report.message
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    values = [sp.Integer(1)]
    for k in range(40):
        values.append((k + 1) * values[k] + k)
    assert [formula.subs(n, k) for k in range(41)] == values


def test_a_denominator_in_the_index_is_cleared_and_stated() -> None:
    report = run(
        equation=r"y_{n} = \frac{1}{n} y_{n-1}", sequence="y", index="n", conditions=["y_{0} = 1"]
    )
    assert report.status is Status.OK, report.message
    assert report.recurrence_latex is not None and "n y_{n}" in report.recurrence_latex
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    assert [formula.subs(n, k) for k in range(12)] == [1 / sp.factorial(k) for k in range(12)]


def test_a_second_order_closed_form_that_starts_after_a_vanishing_leading_coefficient() -> None:
    # the coefficient of y_{n+2}, n - 1, is zero at n = 1: the sequence is not determined from y_0, y_1 ...
    refused = run(**SINGULAR, conditions=["y_{0} = 2", "y_{1} = 3"])
    assert refused.status is Status.UNSUPPORTED and refused.reason == "singular_index"
    assert refused.result_latex is None and "n = 1" in refused.message
    # ... but from y_2, y_3 on it is, and y_n = 2^n + n! (y_2 = 6, y_3 = 14)
    report = run(**SINGULAR, conditions=["y_{2} = 6", "y_{3} = 14"])
    assert report.status is Status.OK, report.message
    assert report.valid_from == 2 and r"n \geq 2" in report.restrictions_latex
    formula = right_side(report.result_latex or "")
    n = symbols_of(formula)["n"]
    values = {2: sp.Integer(6), 3: sp.Integer(14)}
    for k in range(2, 41):  # y_{k+2} = ((k^2+3k-2) y_{k+1} - 2k(k+1) y_k) / (k-1), exact
        values[k + 2] = (
            (k**2 + 3 * k - 2) * values[k + 1] - 2 * k * (k + 1) * values[k]
        ) / sp.Integer(k - 1)
    assert [formula.subs(n, k) for k in range(2, 41)] == [values[k] for k in range(2, 41)]
    assert sp.simplify(formula - (2**n + sp.factorial(n))) == 0
    # a family starts after the last index where the leading coefficient vanishes
    family = run(**SINGULAR)
    assert family.status is Status.OK and family.kind == "family" and family.valid_from == 2


def test_a_closed_form_undefined_at_the_first_index_is_not_shown_from_it() -> None:
    # y_{k+1} = k y_k, y_0 = 5: y_0 = 5 and every later term is 0 (the factor k = 0 at the first step)
    report = run(equation="y_{k+1} = k y_{k}", sequence="y", index="k", conditions=["y_{0} = 5"])
    assert report.status is Status.OK, report.message
    # printed with a rising factorial, 0^{(k)}, which is 1 at k = 0 and 0 after it
    assert report.result_latex == r"y_{k} = 5 {0}^{\left(k\right)}"
    assert report.verification is not None and report.verification.passed


def test_a_recurrence_that_sympy_cannot_solve_is_no_closed_form_and_never_none_exists() -> None:
    for equation, conditions in (
        ("y_{n} = n y_{n-1} + 1", ["y_{0} = 1"]),  # the sequence of the sums of 1/k!-type terms
        ("(n+1) y_{n+1} = (n+1) y_{n} + 1", ["y_{0} = 0"]),  # a harmonic number: not hypergeometric
    ):
        report = run(equation=equation, sequence="y", index="n", conditions=conditions)
        assert report.status is Status.UNSUPPORTED and report.reason == "no_closed_form", equation
        assert report.result_latex is None
        assert "does not mean none exists" in report.message
        assert "hypergeometric" in report.message


def test_conditions_at_a_symbolic_index_are_refused_with_polynomial_coefficients() -> None:
    report = run(
        equation="n x_{n+1} = (n+2) x_{n}",
        sequence="x",
        index="n",
        conditions=["x_{N} = 1"],
        assumptions={"N": ["integer", "positive"]},
    )
    assert report.status is Status.UNSUPPORTED and report.reason == "variable_coefficients"


def _check_expr(spec: dict[str, object], build: Any, **kwargs: Any) -> bool:
    problem = problem_of(RecurrenceInput.model_validate(spec))
    checks = verify_candidate(problem, build(problem.m), [], [], **kwargs)
    assert checks.iteration is not None
    return checks.iteration.passed


def test_the_true_polynomial_coefficient_candidates_pass_the_verifier() -> None:
    assert _check_expr(BENCHMARK, lambda n: 2**n * (6 - n - n**2) / 2)
    assert _check_expr(
        {**SINGULAR, "conditions": ["y_{2} = 6", "y_{3} = 14"]},
        lambda n: 2**n + sp.factorial(n),
        valid_from=2,
    )


def test_a_benchmark_closed_form_off_at_one_index_is_rejected() -> None:
    for index in (
        0,
        1,
        2,
        7,
        25,
    ):  # the first values, one in the middle, one near the end of the window
        assert not _check_expr(
            BENCHMARK, lambda n, i=index: 2**n * (6 - n - n**2) / 2 + sp.KroneckerDelta(n, i)
        ), index


def test_a_benchmark_closed_form_off_by_one_millionth_is_rejected() -> None:
    assert not _check_expr(
        BENCHMARK, lambda n: 2**n * (6 - n - n**2) / 2 * (1 + sp.Rational(1, 1_000_000))
    )
    assert not _check_expr(
        BENCHMARK, lambda n: 2**n * (6 - n - n**2) / 2 + sp.Rational(1, 1_000_000)
    )
    assert not _check_expr(
        BENCHMARK, lambda n: 2 ** (n + sp.Rational(1, 1_000_000)) * (6 - n - n**2) / 2
    )


def test_a_wrong_polynomial_factor_or_a_dropped_solution_is_rejected() -> None:
    assert not _check_expr(BENCHMARK, lambda n: 2**n * (6 - n + n**2) / 2)
    assert not _check_expr(
        BENCHMARK, lambda n: 2**n * (n + 3) * 3 / 3
    )  # only one of the two solutions
    assert not _check_expr(BENCHMARK, lambda n: sp.factorial(n) + 2**n)


def test_a_candidate_that_starts_late_is_rejected_unless_the_solver_states_where() -> None:
    spec = {**SINGULAR, "conditions": ["y_{2} = 6", "y_{3} = 14"]}

    def wrong_at_the_first_index(n: sp.Symbol) -> sp.Expr:
        return 2**n + sp.factorial(n) + sp.KroneckerDelta(n, 2)

    def wrong_at_five(n: sp.Symbol) -> sp.Expr:
        return 2**n + sp.factorial(n) + sp.KroneckerDelta(n, 5)

    assert not _check_expr(
        spec, wrong_at_the_first_index
    )  # the default is: from the first condition on
    assert _check_expr(
        spec, wrong_at_the_first_index, valid_from=3
    )  # the solver states "from 3 on"
    assert not _check_expr(spec, wrong_at_five, valid_from=3)


def test_a_scaled_index_and_two_indices_are_unsupported() -> None:
    scaled = run(equation="P_{2m} = P_{m} + 1", sequence="P", index="m")
    assert scaled.status is Status.UNSUPPORTED and scaled.reason == "index_not_a_shift"
    two = run(equation="P_{m,n} = P_{m-1,n} + P_{m,n-1}", sequence="P", index="m")
    assert two.status is Status.UNSUPPORTED and two.reason == "several_indices"


def test_more_conditions_than_the_order_are_refused() -> None:
    report = run(**{**POLYNOMIAL, "conditions": ["a_{0} = 1", "a_{1} = 2"]})
    assert report.status is Status.UNSUPPORTED and report.reason == "too_many_conditions"


def test_a_bare_sequence_name_and_a_bad_condition_are_typed_parse_errors() -> None:
    bare = run(equation="P_{m+1} = P + 1", sequence="P", index="m")
    assert bare.status is Status.PARSE_ERROR
    assert (
        bare.diagnostic is not None and bare.diagnostic.code is InputCode.SEQUENCE_TERM_UNREADABLE
    )
    bad = run(**{**POLYNOMIAL, "conditions": ["a_{n} = 1"]})
    assert bad.status is Status.PARSE_ERROR
    assert bad.diagnostic is not None and bad.diagnostic.code is InputCode.CONDITION_UNREADABLE
    undeclared = run(**{**GAMBLER, "assumptions": {"p": ["positive"], "q": ["positive"]}})
    assert (
        undeclared.status is Status.PARSE_ERROR
    )  # N in P_{N} must be declared integer by the user
    assert undeclared.diagnostic is not None
    assert undeclared.diagnostic.code is InputCode.SEQUENCE_TERM_UNREADABLE


# --- wrong twins: the verifier must reject each ------------------------------------------------------------------
def _check(
    spec: dict[str, object], candidate: str, assumptions: dict[str, list[str]] | None = None
) -> bool:
    problem = problem_of(RecurrenceInput.model_validate(spec))
    expr = parse_latex(candidate, {**(assumptions or {}), str(problem.m): ["integer"]})
    expr = expr.xreplace({s: problem.m for s in expr.free_symbols if s.name == problem.m.name})
    names = {s.name: s for c in problem.coeffs.values() for s in c.free_symbols}
    names |= {s.name: s for i, v in problem.conditions for s in (i.free_symbols | v.free_symbols)}
    expr = expr.xreplace({s: names[s.name] for s in expr.free_symbols if s.name in names})
    checks = verify_candidate(problem, expr, [], [])
    assert checks.iteration is not None
    return checks.iteration.passed


def test_the_true_candidates_pass_the_verifier() -> None:
    assert _check(
        FIBONACCI,
        r"\frac{1}{\sqrt{5}}\left(\left(\frac{1+\sqrt{5}}{2}\right)^{n} - \left(\frac{1-\sqrt{5}}{2}\right)^{n}\right)",
    )
    assert _check(POLYNOMIAL, r"4 \cdot 2^{n} - n^2 - 2n - 3")
    assert _check(GAMBLER, r"\frac{1 - (q/p)^{m}}{1 - (q/p)^{N}}", GAMBLER["assumptions"])  # type: ignore[arg-type]


def test_a_wrong_sign_in_one_root_is_rejected() -> None:
    assert not _check(
        FIBONACCI,
        r"\frac{1}{\sqrt{5}}\left(\left(\frac{1+\sqrt{5}}{2}\right)^{n} - \left(\frac{-1-\sqrt{5}}{2}\right)^{n}\right)",
    )


def test_a_constant_off_by_one_millionth_is_rejected() -> None:
    assert not _check(
        GAMBLER, r"\frac{1 - (q/p)^{m}}{1 - (q/p)^{N}} + \frac{1}{1000000}", GAMBLER["assumptions"]
    )  # type: ignore[arg-type]
    assert not _check(POLYNOMIAL, r"4.000001 \cdot 2^{n} - n^2 - 2n - 3")


def test_a_candidate_missing_the_particular_solution_is_rejected() -> None:
    assert not _check(POLYNOMIAL, r"2^{n}")
    assert not _check(POLYNOMIAL, r"4 \cdot 2^{n}")


def test_the_p_equal_q_formula_is_not_accepted_for_p_not_equal_q() -> None:
    assert not _check(GAMBLER, r"\frac{m}{N}", GAMBLER["assumptions"])  # type: ignore[arg-type]


def test_through_the_sandboxed_engine() -> None:
    report = Engine(limits=LIMITS).solve_recurrence(RecurrenceInput.model_validate(FIBONACCI))
    assert report.status is Status.OK
    assert report.duration_ms >= 0
