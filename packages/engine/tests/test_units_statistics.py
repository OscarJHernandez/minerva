"""`check_units` on statistics: moments of random quantities and an unknown written as a power.

Every expected dimension was worked out by hand: a mean or a standard deviation has the dimension of its
quantity, a variance its square, a covariance the product. The wrong twins (a variance given the dimension of
its quantity) must be rejected, by the ordinary checker and at the verification of the solver's answer.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp
from minerva_engine import pi_groups
from minerva_engine.dimension_solver import Solution
from minerva_engine.dimensions import dimension_of, read_unit
from minerva_engine.errors import MinervaMathError
from minerva_engine.indexed.randoms import Covariance, Expectation, Variance
from minerva_engine.latexparse import parse_latex
from minerva_engine.latexprint import to_latex
from minerva_engine.models import Status
from minerva_engine.pi_groups import QuantitySpec, check_units, unknown_name
from minerva_engine.testing import budget_limits


def q(name: str, unit: str) -> QuantitySpec:
    return QuantitySpec(name=name, unit=unit)


def run(
    equation: str, quantities: list[QuantitySpec], unknown: list[str] | None = None
) -> pi_groups.UnitsCheckReport:
    return check_units(equation, quantities, budget_limits(), unknown or [])


def derived(report: pi_groups.UnitsCheckReport) -> dict[str, str]:
    return {d.name: d.dimension_text for d in report.derived}


# --- the ordinary checker reads the moments -------------------------------------------------------
def test_dimension_of_moments() -> None:
    x, y = sp.Symbol("X"), sp.Symbol("Y")
    units = {"X": read_unit("m"), "Y": read_unit("s")}
    assert dimension_of(Expectation(x), units) == read_unit("m")
    assert dimension_of(Variance(x), units) == read_unit("m^2")
    assert dimension_of(Variance(x), units) != read_unit("m")  # the wrong twin
    assert dimension_of(Covariance(x, y), units) == read_unit("m s")
    assert dimension_of(sp.sqrt(Variance(x)), units) == read_unit("m")


@pytest.mark.parametrize(
    "spelling",
    [
        r"\operatorname{Var}(X)",
        r"\mathrm{Var}(X)",
        r"\operatorname{Var}[X]",
        r"\mathbb{E}[X^2] - \mathbb{E}[X]^2",
        r"E[X^2] - E[X]^2",
        r"\operatorname{SD}(X)^2",
        r"\operatorname{std}(X)^2",
        r"\operatorname{Cov}(X, X)",
    ],
)
def test_a_variance_and_its_spellings_have_the_square_of_the_dimension(spelling: str) -> None:
    report = run(rf"V = {spelling}", [q("V", "m^2"), q("X", "m")])
    assert report.status is Status.OK and report.consistent is True, report.message


def test_a_variance_given_the_dimension_of_its_quantity_is_inconsistent() -> None:
    wrong = run(r"\sigma = \operatorname{Var}(X)", [q("sigma", "m"), q("X", "m")])
    assert wrong.status is Status.OK and wrong.consistent is False
    assert wrong.missing_factor_text == "m^-1"
    dropped_square = run(r"V = \mathbb{E}[X^2] - \mathbb{E}[X]", [q("V", "m^2"), q("X", "m")])
    assert dropped_square.consistent is False and "sum" in (dropped_square.problem or "")


def test_mean_sd_and_covariance_with_an_unknown() -> None:
    assert derived(run(r"\mu = \mathbb{E}[X]", [q("X", "s")], ["mu"])) == {"mu": "s"}
    assert derived(run(r"\mu = E[X]", [q("X", "s")], ["mu"])) == {"mu": "s"}
    assert derived(run(r"\mu = \mathbb{E}\left[X\right]", [q("X", "s")], ["mu"])) == {"mu": "s"}
    assert derived(run(r"s = \operatorname{SD}(X)", [q("X", "kg")], ["s"])) == {"s": "kg"}
    assert derived(run(r"c = \operatorname{Cov}(X, Y)", [q("X", "m"), q("Y", "s")], ["c"])) == {
        "c": "m s"
    }
    rho = run(
        r"\rho = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y}",
        [q("X", "m"), q("Y", "s"), q("sigma_X", "m"), q("sigma_Y", "s")],
        ["rho"],
    )
    assert derived(rho) == {"rho": "1"}
    assert any("Var(X) its square" in note for note in rho.notes)


# --- an unknown written as a power ---------------------------------------------------------------
@pytest.mark.parametrize(
    "spelling", [r"\sigma^2", "sigma^2", r"\sigma^{2}", "sigma**2", "$\\sigma^2$"]
)
def test_an_unknown_written_as_a_square_is_the_name(spelling: str) -> None:
    report = run(r"\sigma^2 = \operatorname{Var}(X)", [q("X", "m")], [spelling])
    assert report.status is Status.OK and report.outcome == "determined"
    assert derived(report) == {"sigma": "m"}  # sigma^2 = m^2, by hand
    assert report.unknown == ["sigma"]
    assert "sigma^2 has dimension m^2" in report.message
    assert any(f"The unknown {spelling} was read as the name sigma." == n for n in report.notes)


def test_a_plain_or_latex_name_is_unchanged_or_respelled() -> None:
    assert unknown_name("sigma") == ("sigma", 1)
    assert unknown_name(r"\sigma") == ("sigma", 1)
    assert unknown_name(r"\sigma_X^2") == ("sigma_X", 2)
    assert unknown_name("x**3") == ("x", 3)


@pytest.mark.parametrize(
    "spelling", ["sigma^1", "sigma^0", "2 sigma", "sigma^{-2}", "sin(x)", "a b"]
)
def test_other_spellings_are_still_refused(spelling: str) -> None:
    assert unknown_name(spelling) is None
    report = run(r"\sigma^2 = x", [q("x", "m")], [spelling])
    assert report.status is Status.PARSE_ERROR and "sigma^2 is read as sigma" in report.message


def test_two_spellings_of_one_unknown_are_not_distinct() -> None:
    report = run(r"\sigma^2 = x", [q("x", "m")], ["sigma", r"\sigma^2"])
    assert report.status is Status.PARSE_ERROR


def test_a_variance_read_with_the_dimension_of_its_quantity_is_rejected_at_the_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A solver that read Var(X) as dim(X) would make sigma^2 = Var(X) give sigma = m^(1/2): the ordinary
    checker, which reads Var(X) as dim(X)^2 on its own, does not accept it and nothing is shown."""
    half = (Fraction(0), Fraction(1, 2), *(Fraction(0),) * 5)
    monkeypatch.setattr(
        pi_groups,
        "solve_unknown_dimensions",
        lambda *a, **k: Solution("determined", {"sigma": half}),
    )
    report = run(r"\sigma^2 = \operatorname{Var}(X)", [q("X", "m")], [r"\sigma^2"])
    assert report.status is Status.NOT_VERIFIED and report.derived == []


# --- nothing changes outside check_units ---------------------------------------------------------
def test_the_new_spellings_are_read_only_with_moment_notation() -> None:
    limits = budget_limits()
    with pytest.raises(MinervaMathError):
        parse_latex("E[X]", {}, limits)
    with pytest.raises(MinervaMathError):
        parse_latex("E[X]", {}, limits, random_variables=["X"])
    with pytest.raises(MinervaMathError):
        parse_latex(r"\operatorname{SD}(X)", {}, limits, random_variables=["X"])
    with pytest.raises(MinervaMathError):
        parse_latex(r"\operatorname{Var}(X)", {}, limits)
    read = parse_latex(
        r"\operatorname{SD}(X)", {}, limits, random_variables=["X"], moment_notation=True
    )
    assert read == sp.sqrt(Variance(sp.Symbol("X")))


def test_a_power_of_a_moment_prints_and_reads_back() -> None:
    x = sp.Symbol("X")
    for expr in (Expectation(x) ** 2, Variance(x) ** 2, Covariance(x, sp.Symbol("Y")) ** 3):
        text = to_latex(expr)
        assert parse_latex(text, {}, budget_limits(), random_variables=["X", "Y"]) == expr
