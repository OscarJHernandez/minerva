"""Weighted Poisson checks against direct finite sums of joint probability masses."""

from itertools import product
from math import factorial

import pytest
import sympy as sp
from minerva_engine import Engine, PoissonCountsInput, PoissonTerm, Status, parse_text
from minerva_engine.testing import budget_limits
from pydantic import ValidationError


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits())


def _request(rates: list[str], weights: list[int], **kwargs) -> PoissonCountsInput:
    return PoissonCountsInput(
        terms=[
            PoissonTerm(rate=rate, weight=weight)
            for rate, weight in zip(rates, weights, strict=True)
        ],
        **kwargs,
    )


def test_symbolic_pgf_coefficient_and_wrong_twins(engine: Engine) -> None:
    result = engine.poisson_counts(
        _request(["a", "b"], [2, 3], coefficients=[0, 1, 6], dependence="independent")
    )
    assert result.status == Status.OK and result.evidence == "conditional"
    assert result.premises == ["the supplied counts are mutually independent"]
    assert len(result.conditions) == 2 and not any(c.established for c in result.conditions)
    assert all(check.passed for check in result.checks)
    # Independent reference: sum the two possible pairs (3, 0), (0, 2).
    a, b, z = sp.symbols("a b z")
    pgf = parse_text(result.expressions["PGF"])
    prob = parse_text(result.expressions["P(total=6)"])
    assert sp.simplify(pgf - sp.exp(a * (z**2 - 1)) * sp.exp(b * (z**3 - 1))) == 0
    assert sp.simplify(prob - sp.exp(-a - b) * (a**3 / 6 + b**2 / 2)) == 0
    assert result.expressions["P(total=1)"] == "0"
    assert sp.simplify(prob - sp.exp(-a - b) * (a**3 / 6 + b**2)) != 0
    assert sp.simplify(prob - sp.exp(-a - b) * (a**3 / 6 - b**2 / 2)) != 0
    assert sp.simplify(pgf - sp.exp((a + b) * (z - 1))) != 0


def test_repeated_and_large_weights_against_product_mass(engine: Engine) -> None:
    rates = [sp.Rational(1, 2), sp.Rational(5, 2), sp.S.One, sp.S(3)]
    weights = [2, 2, 7, 100]
    indices = [0, 2, 7, 8, 24]
    result = engine.poisson_counts(
        _request(
            [str(rate) for rate in rates], weights, coefficients=indices, dependence="independent"
        )
    )
    assert result.status == Status.OK and all(c.established for c in result.conditions)
    for count in indices:
        mass = sum(
            sp.prod(rate**k / factorial(k) for rate, k in zip(rates, counts, strict=True))
            for counts in product(*(range(count // weight + 1) for weight in weights))
            if sum(k * w for k, w in zip(counts, weights, strict=True)) == count
        )
        expected = sp.exp(-sum(rates)) * mass
        assert sp.simplify(parse_text(result.expressions[f"P(total={count})"]) - expected) == 0


def test_marginals_do_not_determine_joint_but_zero_is_deterministic(engine: Engine) -> None:
    without_joint = engine.poisson_counts(_request(["3", "3"], [1, 2], coefficients=[0]))
    assert without_joint.status == Status.CONDITIONS_NOT_SATISFIED
    assert without_joint.reason == "independence_not_declared" and not without_joint.expressions
    assert "shared Poisson component" in without_joint.message
    independent = engine.poisson_counts(
        _request(["3", "3"], [1, 2], coefficients=[0], dependence="independent")
    )
    # Shared model A=B=C with C~Poisson(3): both marginals match, but P(total=0)=P(C=0).
    assert sp.simplify(parse_text(independent.expressions["P(total=0)"]) - sp.exp(-3)) != 0
    degenerate = engine.poisson_counts(_request(["0", "3"], [1, 2], coefficients=[1, 2]))
    assert degenerate.evidence == "identity" and not degenerate.premises
    assert degenerate.expressions["P(total=1)"] == "0"
    assert parse_text(degenerate.expressions["P(total=2)"]) == 3 * sp.exp(-3)
    all_zero = engine.poisson_counts(_request(["0", "0"], [1, 2], coefficients=[0, 2]))
    assert all_zero.expressions == {"PGF": "1", "P(total=0)": "1", "P(total=2)": "0"}


@pytest.mark.parametrize(
    ("rate", "reason"),
    [
        ("-1", "parameter_invalid"),
        ("oo", "parameter_invalid"),
        ("z+1", "parameter_invalid"),
        ("__import__('os')", "parse_error"),
    ],
)
def test_invalid_rates_refuse_without_result(engine: Engine, rate: str, reason: str) -> None:
    result = engine.poisson_counts(_request([rate], [1], coefficients=[2]))
    assert result.reason == reason and result.status != Status.OK
    assert not result.expressions_latex


def test_strict_bounded_integer_weights_and_degree() -> None:
    for weight in (0, -1, True, 1.5, 1025):
        with pytest.raises(ValidationError):
            PoissonTerm(rate="a", weight=weight)
    with pytest.raises(ValidationError):
        _request(["a"], [1], coefficients=[25])


def test_cancelled_rate_still_carries_its_original_domain(engine: Engine) -> None:
    result = engine.poisson_counts(_request(["a/a"], [1], coefficients=[0]))
    assert result.status == Status.OK
    assert result.evidence == "conditional"
    assert any(not item.established and "denominator" in item.how for item in result.conditions)
    positive = engine.poisson_counts(_request(["a/a"], [1], assumptions={"a": ["positive"]}))
    assert positive.status == Status.OK and positive.evidence == "identity"
    assert engine.poisson_counts(_request(["z/z"], [1])).status == Status.PARSE_ERROR
