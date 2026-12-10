"""Finite likelihood and score against hand-derived and independent numeric references."""

import numpy as np
import pytest
import sympy as sp
from minerva_engine import Engine, LogisticRegressionInput, Status, parse_text
from minerva_engine.stats import logistic_regression as implementation
from scipy.special import expit

CALL = {
    "design": [["1"], ["2"]],
    "outcomes": [1, 0],
    "coefficients": ["b"],
    "independent_observations": True,
}


def test_mixed_binary_outcomes_keep_the_score_sign() -> None:
    result = Engine().logistic_regression(LogisticRegressionInput(**CALL))
    assert result.status is Status.OK
    assert result.log_likelihood_text == "-log(1 + exp(-b)) - log(exp(2*b) + 1)"
    assert result.score_text == ["1/(exp(b) + 1) - 2/(1 + exp(-2*b))"]
    assert result.rows[0].label == "Bernoulli likelihood"
    assert result.checks and all(check.passed for check in result.checks)


def test_multiple_columns_against_stable_log_likelihood_and_score() -> None:
    x = np.array([[1.0, 2 / 3], [1.0, -2.0], [1.0, 1.0]])
    y = np.array([1.0, 0.0, 1.0])
    result = Engine().logistic_regression(
        LogisticRegressionInput(
            design=[["1", "2/3"], ["1", "-2"], ["1", "1"]],
            outcomes=[1, 0, 1],
            coefficients=["a", "b"],
            independent_observations=True,
        )
    )
    assert result.status is Status.OK
    for point in (np.array([0.0, 0.0]), np.array([3.0, 1.0]), np.array([-3.0, 1.0])):
        values = dict(zip(("a", "b"), point, strict=True))
        z = x @ point
        expected = np.sum(y * z - np.logaddexp(0.0, z))
        assert float(parse_text(result.log_likelihood_text).subs(values)) == pytest.approx(expected)
        assert [
            float(parse_text(item).subs(values)) for item in result.score_text
        ] == pytest.approx(x.T @ (y - expit(z)))


def test_independent_check_rejects_a_wrong_sign(monkeypatch: pytest.MonkeyPatch) -> None:
    read = implementation._forms

    def flipped(design, outcomes, coefficients):
        result = read(design, outcomes, coefficients)
        assert result is not None
        factors, likelihood, score = result
        score[0] += 4 / (1 + sp.exp(-2 * coefficients[0]))
        return factors, likelihood, score

    monkeypatch.setattr(implementation, "_forms", flipped)
    result = implementation.logistic_regression(LogisticRegressionInput(**CALL))
    assert (result.status, result.reason) == (Status.NOT_VERIFIED, "verification_failed")
    assert result.rows == [] and result.score_text == [] and not result.log_likelihood_text


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"independent_observations": False}, "independence_not_declared"),
        ({"design": [[1, 2], [1, 4]]}, "shape_mismatch"),
        ({"design": [["a"], ["1"]]}, "parse_error"),
        ({"design": [[r"\frac{1}{2}"], ["1"]]}, "parse_error"),
    ],
)
def test_incomplete_or_damaged_input_does_not_yield_a_likelihood(changes, reason) -> None:
    result = Engine().logistic_regression(LogisticRegressionInput(**{**CALL, **changes}))
    assert result.reason == reason
    assert not result.log_likelihood_text and not result.score_text
