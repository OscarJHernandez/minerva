"""Linear recurrences with constant coefficients (`solve_recurrence`).

Expected answers are written by hand (Fibonacci numbers, the gambler's-ruin probability
`(1 - (q/p)^m) / (1 - (q/p)^N)` and its `p = q` limit `m/N`, and small hand-solved problems), never generated from
the code. Wrong twins are handed to `verify_candidate`, the check that stands between rsolve's proposal and the
card: each must fail it."""

from __future__ import annotations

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
    return parse_latex(sides[1], assumptions or {})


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


def test_variable_coefficients_are_unsupported() -> None:
    report = run(equation="y_{k+1} = k y_{k}", sequence="y", index="k")
    assert report.status is Status.UNSUPPORTED and report.reason == "variable_coefficients"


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
