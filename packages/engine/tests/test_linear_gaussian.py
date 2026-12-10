"""Checked finite Gaussian prediction and conditioning through the normal sandbox."""

from fractions import Fraction

import numpy as np
import pytest
from minerva_engine import Engine, LinearGaussianInput, Status
from scipy.linalg import solve

PREDICT = {
    "action": "predict",
    "mean": ["0", "1"],
    "covariance": [["2", "1"], ["1", "2"]],
    "matrix": [["1", "1"], ["0", "1"]],
    "offset": ["0", "0"],
    "noise_covariance": [["1", "1"], ["1", "1"]],
    "independent_noise": True,
}


def test_matrix_kalman_prediction_and_update() -> None:
    engine = Engine()
    prediction = engine.linear_gaussian(LinearGaussianInput(**PREDICT))
    assert prediction.status is Status.OK
    assert prediction.mean_text == ["1", "1"]
    assert prediction.covariance_text == [["7", "4"], ["4", "3"]]
    posterior = engine.linear_gaussian(
        LinearGaussianInput(
            action="condition",
            mean=prediction.mean_text,
            covariance=prediction.covariance_text,
            matrix=[["1", "0"]],
            offset=["0"],
            noise_covariance=[["1"]],
            observation=["2"],
            independent_noise=True,
        )
    )
    assert posterior.status is Status.OK
    assert posterior.mean_text == ["15/8", "3/2"]
    assert posterior.covariance_text == [["7/8", "1/2"], ["1/2", "1"]]
    assert posterior.innovation_text == ["1"]
    assert posterior.innovation_covariance_text == [["8"]]
    assert posterior.gain_text == [["7/8"], ["1/2"]]
    for result in (prediction, posterior):
        assert result.checks and result.checks[0].passed
        assert "independence" in result.conditions[0]


def test_finite_bayesian_linear_regression_against_batch_information_form() -> None:
    x = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    prior = np.array([[2.0, 0.5], [0.5, 3.0]])
    noise = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.5], [0.0, 0.5, 2.0]])
    y = np.array([1.0, 3.0, 2.0])
    m, b = np.array([1.0, -1.0]), np.array([0.0, 1.0, 0.0])
    result = Engine().linear_gaussian(
        LinearGaussianInput(
            action="condition",
            mean=["1", "-1"],
            covariance=[["2", "1/2"], ["1/2", "3"]],
            matrix=[["1", "0"], ["1", "1"], ["1", "2"]],
            offset=["0", "1", "0"],
            noise_covariance=[["2", "1/2", "0"], ["1/2", "3", "1/2"], ["0", "1/2", "2"]],
            observation=["1", "3", "2"],
            independent_noise=True,
        )
    )
    precision = solve(prior, np.eye(2), assume_a="pos") + x.T @ solve(noise, x, assume_a="pos")
    covariance = solve(precision, np.eye(2), assume_a="pos")
    mean = covariance @ (
        solve(prior, m, assume_a="pos") + x.T @ solve(noise, y - b, assume_a="pos")
    )
    assert result.status is Status.OK
    rows = {row.label: row.latex for row in result.rows}
    assert "quadratic coefficient (posterior precision)" in rows
    assert "information vector in the prior times likelihood" in rows
    assert len(result.checks) == 2 and all(check.passed for check in result.checks)
    assert [float(Fraction(t)) for t in result.mean_text] == pytest.approx(mean)
    assert np.array(
        [[float(Fraction(t)) for t in row] for row in result.covariance_text]
    ) == pytest.approx(covariance)


def test_exact_zero_posterior_mean_survives_numeric_roundoff() -> None:
    result = Engine().linear_gaussian(
        LinearGaussianInput(
            action="condition",
            mean=["1"],
            covariance=[["1"]],
            matrix=[["1"]],
            offset=["0"],
            noise_covariance=[["1"]],
            independent_noise=True,
            observation=["-1"],
        )
    )
    assert result.status is Status.OK
    assert result.mean_text == ["0"] and result.covariance_text == [["1/2"]]


def test_zero_observation_matrix_preserves_state_despite_nonzero_innovation() -> None:
    mean = ["1/2", "-2"]
    covariance = [["2", "1/3"], ["1/3", "1"]]
    noise = [["2", "1/2"], ["1/2", "1"]]
    result = Engine().linear_gaussian(
        LinearGaussianInput(
            action="condition",
            mean=mean,
            covariance=covariance,
            matrix=[["0", "0"], ["0", "0"]],
            offset=["1", "-2"],
            noise_covariance=noise,
            observation=["4", "-4"],
            independent_noise=True,
        )
    )
    assert result.status is Status.OK
    assert result.checks and all(check.passed for check in result.checks)
    assert result.innovation_text == ["3", "-2"]
    assert result.innovation_covariance_text == noise
    assert result.gain_text == [["0", "0"], ["0", "0"]]
    assert result.mean_text == mean
    assert result.covariance_text == covariance


def test_independent_regression_updates_agree_in_batch_and_either_order() -> None:
    engine = Engine()
    initial_mean = ["1", "-1"]
    initial_covariance = [["2", "1"], ["1", "1"]]
    design = [["1", "-1"], ["1", "2"], ["1", "3"]]
    offsets = ["1", "-1", "2"]
    observations = ["3", "0", "1"]

    def condition(mean, covariance, rows):
        result = engine.linear_gaussian(
            LinearGaussianInput(
                action="condition",
                mean=mean,
                covariance=covariance,
                matrix=[design[i] for i in rows],
                offset=[offsets[i] for i in rows],
                noise_covariance=[["2" if i == j else "0" for j in rows] for i in rows],
                observation=[observations[i] for i in rows],
                independent_noise=True,
            )
        )
        assert result.status is Status.OK and result.checks
        assert all(check.passed for check in result.checks)
        return result

    # Completing the square gives posterior precision [[5/2, 1], [1, 9]]
    # and information vector [3, -9/2]. Invert the 2 by 2 matrix and multiply.
    expected_mean = ["63/43", "-57/86"]
    expected_covariance = [["18/43", "-2/43"], ["-2/43", "5/43"]]
    batch = condition(initial_mean, initial_covariance, [0, 1, 2])
    assert batch.mean_text == expected_mean
    assert batch.covariance_text == expected_covariance

    for order in ([0, 1, 2], [2, 1, 0]):
        mean, covariance = initial_mean, initial_covariance
        for i in order:
            updated = condition(mean, covariance, [i])
            mean, covariance = updated.mean_text, updated.covariance_text
        assert mean == batch.mean_text
        assert covariance == batch.covariance_text


def test_deterministic_prediction_accepts_zero_process_noise() -> None:
    result = Engine().linear_gaussian(
        LinearGaussianInput(**{**PREDICT, "noise_covariance": [["0", "0"], ["0", "0"]]})
    )
    assert result.status is Status.OK
    assert result.covariance_text == [["6", "3"], ["3", "2"]]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"independent_noise": None}, "independence_not_declared"),
        ({"noise_covariance": [["1", "2"], ["2", "1"]]}, "not_positive_semidefinite"),
        ({"covariance": [["1", "2"], ["0", "1"]]}, "not_symmetric"),
        ({"covariance": [["1", "1"], ["1", "1"]]}, "not_positive_definite"),
        ({"action": "condition", "observation": ["1", "2"]}, "not_positive_definite"),
        ({"offset": ["a", "0"]}, "parse_error"),
        ({"offset": [r"\frac{1}{2}", "0"]}, "parse_error"),
        ({"offset": ["1/0", "0"]}, "parse_error"),
        ({"matrix": [["1"], ["0"]]}, "shape_mismatch"),
    ],
)
def test_invalid_or_unsupported_inputs_refuse_without_values(changes, reason) -> None:
    result = Engine().linear_gaussian(LinearGaussianInput(**{**PREDICT, **changes}))
    assert result.status is not Status.OK
    assert result.reason == reason
    assert not result.mean_text and not result.covariance_text and not result.rows
