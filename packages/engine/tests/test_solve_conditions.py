"""Simultaneous conditions: verified solutions, completeness wording, certificates and wrong twins."""

import pytest
import sympy as sp
from minerva_engine import solve_conditions as sc
from minerva_engine.models import Status


def run(equations: list[str], unknowns: str, **kwargs: object):
    return sc.solve_conditions(
        sc.SolveConditionsInput(equations=equations, unknowns=list(unknowns), **kwargs)
    )


def solutions(report) -> list[str]:
    return [row.latex for row in report.rows if row.label.startswith("Solution")]


def test_linear_system() -> None:
    report = run(["a+b+c=1", "a-b=0", "a+b-c=0"], "abc")
    assert report.status is Status.OK and report.message == "1 solution"
    assert solutions(report) == [
        "a = \\frac{1}{4}, \\quad b = \\frac{1}{4}, \\quad c = \\frac{1}{2}"
    ]


def test_inconsistent_system_has_a_certificate() -> None:
    report = run(["x+y=1", "2x+2y=3"], "xy")
    assert report.status is Status.OK and not solutions(report)
    assert report.rows[0].label == "Certificate of inconsistency"


def test_free_unknowns_are_named() -> None:
    report = run(["x+y+z=1", "x-y=0"], "xyz")
    assert report.message.endswith("unknowns left free: z")


def test_side_conditions_filter_and_show_the_rejected() -> None:
    report = run(["x^2+y^2=5", "x y=2"], "xy", side_conditions=["x>0"])
    assert len(solutions(report)) == 2
    assert [r.label for r in report.rows].count("Rejected solution") == 2
    assert any(c.startswith("All 4 distinct complex solutions") for c in report.conditions)


def test_solutions_without_radicals_are_numerical_and_counted() -> None:
    report = run(["x^5-x-1=0", "y=x^2"], "xy")
    assert report.status is Status.OK and len(solutions(report)) == 5
    assert "\\approx 1.16730397826141868" in solutions(report)[0]


def test_parameters_carry_their_restriction() -> None:
    report = run(["a x + y = 1", "x + a y = 1"], "xy")
    assert solutions(report) == ["x = \\frac{1}{a + 1}, \\quad y = \\frac{1}{a + 1}"]
    assert any("\\neq 0" in c for c in report.conditions)


def test_infinitely_many_solutions_are_not_called_complete() -> None:
    report = run(["x^2+y^2=1"], "xy")
    assert report.message.startswith("These solutions were verified; others may exist")


def test_no_common_solution() -> None:
    report = run(["x^2=1", "x^2=4"], "x")
    assert report.status is Status.OK and not solutions(report)


@pytest.mark.parametrize(
    "equation", ["\\sin x = 1", "e^{x} = 2", "\\sqrt{x} = 2", "x = 1 = 2", "x + 1"]
)
def test_refusals(equation: str) -> None:
    report = run([equation], "x")
    assert report.status in (Status.UNSUPPORTED, Status.PARSE_ERROR) and not report.rows


@pytest.mark.parametrize("error", [sp.Rational(1, 10**6), sp.Integer(1)])
def test_a_wrong_linear_proposal_is_not_shown(monkeypatch: pytest.MonkeyPatch, error) -> None:
    true = sp.linsolve

    def wrong(*args):
        ((first, *rest),) = true(*args)
        return sp.FiniteSet((first + error, *rest))

    monkeypatch.setattr(sc.sp, "linsolve", wrong)
    report = run(["a+b=1", "a-b=0"], "ab")
    assert report.status is Status.NOT_VERIFIED and not report.rows


def test_a_wrong_or_missing_root_is_never_part_of_a_complete_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    true = sc._exact_proposal

    def wrong(system):
        first, *_ = true(system)
        x, y = system.unknowns
        return [{x: first[x] + sp.Rational(1, 10**6), y: first[y]}]

    monkeypatch.setattr(sc, "_exact_proposal", wrong)
    monkeypatch.setattr(sc, "_numeric_solutions", lambda *a: None)
    report = run(["x^2+y^2=5", "x y=2"], "xy")
    assert report.status is not Status.OK and not report.rows

    monkeypatch.setattr(sc, "_exact_proposal", lambda system: true(system)[:1])
    report = run(["x^2+y^2=5", "x y=2"], "xy")
    assert report.message.startswith("These solutions were verified; others may exist")
    assert len(solutions(report)) == 1


@pytest.mark.parametrize(
    ("equations", "unknowns", "families"),
    [
        (
            ["x^2 = x y", "x z = 0"],
            "xyz",
            {"x = 0, \\quad y, z \\text{ free}", "x = y, \\quad z = 0, \\quad y \\text{ free}"},
        ),
        (
            ["x y = x", "x z = 0"],
            "xyz",
            {"x = 0, \\quad y, z \\text{ free}", "y = 1, \\quad z = 0, \\quad x \\text{ free}"},
        ),
        (["x y = 0"], "xy", {"x = 0, \\quad y \\text{ free}", "y = 0, \\quad x \\text{ free}"}),
    ],
)
def test_every_factor_branch_of_an_infinite_solution_set_is_listed(
    equations: list[str], unknowns: str, families: set[str]
) -> None:
    report = run(equations, unknowns)
    assert report.status is Status.OK and set(solutions(report)) == families
    assert "may exist" in report.message


def test_a_family_states_where_the_equations_are_undefined() -> None:
    report = run([r"y = \frac{x^2-1}{x-1}"], "xy")
    family = next(r for r in report.rows if r.label == "Solution 1")
    assert "x - 1 \\neq 0" in (family.condition or "")
    assert any(r.label == "Rejected solution" and r.latex.startswith("x = 1") for r in report.rows)


def test_nested_radicals_carry_a_decimal_and_close_roots_print_apart() -> None:
    cubic = run(["x^3 - 3 x + 1 = 0"], "x", side_conditions=["x > 0"])
    assert all("\\approx" in s and "0E-" not in s for s in solutions(cubic))
    close = solutions(run(["(x-1) (x-1-10^{-40}) (x^5-x-1) = 0"], "x"))
    assert len(close) == len(set(close)) == 7
