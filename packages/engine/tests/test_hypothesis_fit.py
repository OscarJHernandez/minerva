"""Finite fit tests and correlation, exercised through the normal sandbox entry point."""

from math import acos, log, pi, sqrt
from typing import Any

import numpy as np
import pytest
from minerva_engine import Engine
from minerva_engine.hypothesis.common import HypothesisInput, TestName
from minerva_engine.testing import budget_limits
from scipy import stats


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def _call(engine: Engine, test: TestName, **args: Any):
    return engine.hypothesis_test(HypothesisInput(test=test, assumptions_confirmed=True, **args))


def test_shapiro_three_exact_order_projection(engine: Engine) -> None:
    result = _call(engine, "shapiro_wilk", samples=[[3, 0, 1]])
    w = 27 / 28
    assert result.status == "ok" and result.calibration == "exact"
    assert result.statistic == pytest.approx(w, abs=1e-15)
    assert result.p_value == pytest.approx(1 - 6 / pi * acos(sqrt(w)), abs=1e-14)
    assert not result.degrees_of_freedom


def test_shapiro_three_retains_precision_near_a_tie(engine: Engine) -> None:
    result = _call(engine, "shapiro_wilk", samples=[[0, 1e-20, 3]])
    assert result.status == "ok"
    assert result.p_value == pytest.approx(sqrt(3) / pi * 1e-20, rel=1e-12, abs=0)


@pytest.mark.parametrize("n", [4, 5, 6, 11, 12, 128])
def test_shapiro_royston_statistic_and_finite_sample_approximation(engine: Engine, n: int) -> None:
    values = np.random.default_rng(n).normal(size=n).tolist()
    result = _call(engine, "shapiro_wilk", samples=[values])
    reference = stats.shapiro(values)
    assert result.status == "ok" and result.calibration == "asymptotic"
    assert result.statistic == pytest.approx(reference.statistic, rel=2e-8)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-7, abs=0)
    assert "approximate" in (result.law or "")


def test_shapiro_royston_preserves_a_tiny_tail_without_rounding_to_zero(engine: Engine) -> None:
    values = [*(i / 126 for i in range(127)), 5000.0]
    result = _call(engine, "shapiro_wilk", samples=[values])
    assert result.status == "ok" and result.calibration == "asymptotic"
    assert result.p_value is not None and 0 < result.p_value < 1e-20
    assert result.p_value == pytest.approx(stats.shapiro(values).pvalue, rel=1e-7, abs=0)


def test_ks_can_use_exact_order_simplex_probability(engine: Engine) -> None:
    # D=0.4 for two observations. F_D(0.4)=2! (2D-1/2)^2=0.18.
    result = _call(engine, "kolmogorov_smirnov", samples=[[0.2, 0.6]], null_distribution="uniform")
    assert result.status == "ok" and result.calibration == "exact"
    assert result.statistic == pytest.approx(0.4)
    assert result.p_value == pytest.approx(0.82)


def test_ks_exact_disjoint_tail_at_extreme_d(engine: Engine) -> None:
    result = _call(engine, "kolmogorov_smirnov", samples=[[0.25]], null_distribution="uniform")
    assert result.status == "ok" and result.calibration == "exact"
    assert result.statistic == pytest.approx(0.75)
    assert result.p_value == pytest.approx(0.5)


def test_ks_smaller_displacement_in_larger_sample_uses_limiting_law(engine: Engine) -> None:
    samples = [[(i + 0.5) / 100 for i in range(65)]]
    result = _call(engine, "kolmogorov_smirnov", samples=samples, null_distribution="uniform")
    assert result.status == "ok" and result.calibration == "asymptotic"
    assert result.statistic == pytest.approx(0.355)
    assert result.p_value == pytest.approx(2 * np.exp(-2 * 65 * 0.355**2), rel=1e-13, abs=0)


def test_ad_exact_single_observation_transform(engine: Engine) -> None:
    result = _call(engine, "anderson_darling", samples=[[0.25]], null_distribution="uniform")
    assert result.status == "ok" and result.calibration == "exact"
    assert result.statistic == pytest.approx(-1 - log(3 / 16))
    assert result.p_value == pytest.approx(0.5)


def test_ad_no_fitted_normal_correction_for_a_fixed_null(engine: Engine) -> None:
    values = [float(stats.norm.ppf(u)) for u in (0.1, 0.9)]
    result = _call(engine, "anderson_darling", samples=[values], null_distribution="normal")
    assert result.status == "ok" and result.calibration == "asymptotic"
    assert result.statistic == pytest.approx(-2 - log(0.1) - 3 * log(0.9))
    assert result.p_value == pytest.approx(0.630521406320907, abs=5e-10)
    assert "no finite-sample correction" in (result.law or "")


def test_ad_withholds_an_out_of_range_limiting_tail(engine: Engine) -> None:
    result = _call(
        engine, "anderson_darling", samples=[[1e-20, 1e-19]], null_distribution="uniform"
    )
    assert result.status == "ok" and result.calibration == "statistic_only"
    assert result.statistic is not None and result.statistic > 12
    assert result.p_value is None


def test_chi_squared_known_probabilities_have_k_minus_one_degrees(engine: Engine) -> None:
    result = _call(engine, "chi_squared", samples=[[24, 16, 20]], probabilities=[1 / 3] * 3)
    assert result.status == "ok" and result.calibration == "asymptotic"
    assert result.statistic == pytest.approx(1.6)
    assert result.degrees_of_freedom == [2]
    assert result.p_value == pytest.approx(np.exp(-0.8))


def test_chi_squared_independence_uses_product_margins(engine: Engine) -> None:
    result = _call(engine, "chi_squared", table=[[20, 30], [30, 20]])
    assert result.status == "ok" and result.statistic == pytest.approx(4.0)
    assert result.degrees_of_freedom == [1]
    assert result.p_value == pytest.approx(0.0455002638963584)


def test_pearson_signed_r_and_exact_two_sided_tail(engine: Engine) -> None:
    # For n=3, a symmetric Beta(1/2,1/2) law for (r+1)/2 gives p=2 acos(|r|)/pi.
    result = _call(engine, "pearson", samples=[[0, 1, 2], [4, 1, 0]])
    r = -sqrt(12 / 13)
    assert result.status == "ok" and result.calibration == "exact"
    assert result.statistic == pytest.approx(r)
    assert result.degrees_of_freedom == [1]
    assert result.p_value == pytest.approx(2 * acos(abs(r)) / pi)


def test_pearson_near_collinearity_keeps_nonzero_tail(engine: Engine) -> None:
    result = _call(engine, "pearson", samples=[[0, 1, 2], [0, 2, 4.000001]])
    assert result.status == "ok"
    assert result.statistic == pytest.approx(0.9999999999999896)
    assert result.p_value == pytest.approx(9.188812627777707e-8, rel=1e-8, abs=0)


def test_pearson_zero_correlation_returns_unit_tail(engine: Engine) -> None:
    result = _call(engine, "pearson", samples=[[0, 1, 2], [2, 0, 2]])
    assert result.status == "ok"
    assert result.statistic == 0
    assert result.p_value == 1


@pytest.mark.parametrize(
    ("test", "args", "message"),
    [
        ("shapiro_wilk", {"samples": [[0, 0, 1]]}, "Tied observations"),
        ("shapiro_wilk", {"samples": [[1, 2]]}, "at least 3"),
        ("kolmogorov_smirnov", {"samples": [[0, 1]]}, "fully specified"),
        ("kolmogorov_smirnov", {"samples": [[0, 1.1]], "null_distribution": "uniform"}, "outside"),
        (
            "anderson_darling",
            {"samples": [[0, 0.1]], "null_distribution": "uniform"},
            "strictly between",
        ),
        (
            "anderson_darling",
            {"samples": [[0.1, 0.1]], "null_distribution": "uniform"},
            "Tied observations",
        ),
        ("chi_squared", {"samples": [[20, 10.1]], "probabilities": [0.5, 0.5]}, "whole counts"),
        ("chi_squared", {"samples": [[20, 10]], "probabilities": [0.5, 0.1]}, "summing to one"),
        ("chi_squared", {"samples": [[3, 1]], "probabilities": [0.5, 0.5]}, "below five"),
        ("chi_squared", {"table": [[0, 12], [0, 18]]}, "unobserved categories"),
        (
            "kolmogorov_smirnov",
            {"samples": [[9, 10, 11]], "null_distribution": "normal"},
            "rounded distinct",
        ),
        ("pearson", {"samples": [[2, 4, 5], [5, 11, 14]]}, "perfectly collinear"),
        ("pearson", {"samples": [[1, 1, 1], [1, 2, 3]]}, "constant"),
        ("pearson", {"samples": [[1, 2, 3], [1, 2]]}, "equally long"),
    ],
)
def test_fit_refuses_invalid_calibration_inputs(
    engine: Engine, test: TestName, args: dict[str, Any], message: str
) -> None:
    result = _call(engine, test, **args)
    assert result.status == "conditions_not_satisfied"
    assert result.reason == "invalid_test_input"
    assert message in result.message
    assert result.statistic is None and result.p_value is None
