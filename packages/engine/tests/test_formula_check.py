"""check_formula: a formula against its stated units and limiting cases. Right formulas and wrong twins."""

from __future__ import annotations

from minerva_engine import Engine
from minerva_engine.formula_check import FormulaCheckInput
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

ENGINE = Engine(budget_limits())

REL = {
    "quantities": [
        {"name": "E", "unit": "J"},
        {"name": "p", "unit": "kg m/s"},
        {"name": "m", "unit": "kg"},
        {"name": "c", "unit": "m/s"},
    ],
    "assumptions": {"p": ["positive"], "m": ["positive"], "c": ["positive"]},
}
FILM = {
    "quantities": [
        {"name": "d", "unit": "m"},
        {"name": "m", "unit": "1"},
        {"name": "lambda", "unit": "m"},
        {"name": "n", "unit": "1"},
    ],
    "assumptions": {"m": ["nonnegative"], "lambda": ["positive"], "n": ["positive"]},
}


def run(**kw):
    return ENGINE.check_formula(FormulaCheckInput.model_validate(kw))


def failed(report):
    return [r.label for r in report.rows if r.condition and "FAILED" in r.condition]


def test_relativistic_energy_reduces_to_rest_energy_plus_newtonian():
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + m^2 c^4}",
        limit_cases=[
            {"symbol": "p", "point": "0", "expected": r"m c^2 + \frac{p^2}{2 m}", "direction": "+"},
            {"symbol": "m", "point": "0", "expected": r"p c", "direction": "+"},
        ],
        **REL,
    )
    assert r.status == Status.OK
    assert r.message.startswith("Consistent with the stated units and limits")
    assert "does not show that the formula is correct" in r.message
    assert not failed(r)


def test_wrong_newtonian_limit_is_named_as_the_failing_case():
    # p^2/m is dimensionally fine and its ratio to the truth tends to 1 less one-half of the correction
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + m^2 c^4}",
        limit_cases=[
            {"symbol": "p", "point": "0", "expected": r"m c^2", "direction": "+"},
            {"symbol": "p", "point": "0", "expected": r"m c^2 + \frac{p^2}{m}", "direction": "+"},
        ],
        **REL,
    )
    assert r.status == Status.OK
    assert r.message.startswith("NOT consistent")
    assert failed(r) == ["limit 2: p -> 0"]


def test_wrong_formula_fails_the_correct_limit():
    # E = sqrt(p^2 c^2 + m^2 c^4) with the mass term squared wrongly: m c^2 -> m^2 c^2 is also dimension-wrong,
    # so use a dimensionally fine error: a factor 2 in the rest energy
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + 4 m^2 c^4}",
        limit_cases=[{"symbol": "p", "point": "0", "expected": r"m c^2", "direction": "+"}],
        **REL,
    )
    assert r.message.startswith("NOT consistent") and failed(r)


def test_thin_film_thickness_and_its_factor_two_twin():
    expected = r"\frac{\lambda}{4 n}"
    good = run(
        formula=r"d = \frac{(m + \frac{1}{2}) \lambda}{2 n}",
        limit_cases=[{"symbol": "m", "point": "0", "expected": expected}],
        **FILM,
    )
    assert good.message.startswith("Consistent")
    bad = run(
        formula=r"d = \frac{(m + \frac{1}{2}) \lambda}{n}",  # dimensionally fine, factor 2 too large
        limit_cases=[{"symbol": "m", "point": "0", "expected": expected}],
        **FILM,
    )
    assert bad.message.startswith("NOT consistent")
    units_row = next(r for r in bad.rows if r.label == "Units")
    assert "FAILED" not in (
        units_row.condition or ""
    )  # the dimension check alone cannot see the error
    assert failed(bad) == ["limit 1: m -> 0"]


def test_dimensionally_inconsistent_formula_is_named_as_units():
    r = run(
        formula=r"E = p c + m c",
        limit_cases=[{"symbol": "p", "point": "0", "expected": r"m c", "direction": "+"}],
        **REL,
    )
    assert r.message.startswith("NOT consistent") and "units" in r.message


def test_expected_with_the_wrong_dimension_fails():
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + m^2 c^4}",
        limit_cases=[{"symbol": "p", "point": "0", "expected": r"m c", "direction": "+"}],
        **REL,
    )
    assert r.message.startswith("NOT consistent")


def test_symbol_not_in_formula_is_not_decided_and_never_a_pass():
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + m^2 c^4}",
        limit_cases=[{"symbol": "q", "point": "0", "expected": r"m c^2"}],
        **REL,
    )
    assert "not decided" in r.message and not r.message.startswith("Consistent")


def test_unit_the_tool_cannot_read_is_refused():
    bad = {**REL, "quantities": [{"name": "E", "unit": "furlong"}, *REL["quantities"][1:]]}
    r = run(formula=r"E = p c", limit_cases=[{"symbol": "p", "point": "0", "expected": "0"}], **bad)
    assert r.status != Status.OK


def test_a_stated_limit_of_zero_is_not_judged_by_units():
    # kinetic energy p^2/(2m) -> 0 as p -> 0: zero has the dimension of energy (and every other)
    r = run(
        formula=r"E = \frac{p^2}{2 m}",
        limit_cases=[{"symbol": "p", "point": "0", "expected": "0", "direction": "+"}],
        **REL,
    )
    assert r.status == Status.OK
    assert failed(r) == []
    assert r.message.startswith("Consistent with the stated units and limits")


def test_a_stated_zero_limit_that_is_false_still_fails_by_the_limit():
    # the rest energy does not vanish as p -> 0: the case fails, and for the limit, not for a dimension
    r = run(
        formula=r"E = \sqrt{p^2 c^2 + m^2 c^4}",
        limit_cases=[{"symbol": "p", "point": "0", "expected": "0", "direction": "+"}],
        **REL,
    )
    assert r.status == Status.OK
    assert len(failed(r)) == 1
    cond = next(x.condition for x in r.rows if x.condition and "FAILED" in x.condition)
    assert "dimension" not in cond and "verified limit" in cond
