"""Independent references for the likelihood and regression diagnostic operations."""

import math

import pytest
from minerva_engine.hypothesis import operation
from minerva_engine.hypothesis.common import HypothesisInput
from scipy import stats


def calculate(test: str, **values):
    return operation.hypothesis_test(
        HypothesisInput.model_validate({"test": test, "assumptions_confirmed": True, **values})
    )


def test_binomial_likelihood_ratio_and_wald_have_distinct_denominators():
    args = dict(successes=70, trials=100, null_value=0.5)
    lr = calculate("likelihood_ratio", **args)
    assert lr.statistic == pytest.approx(2 * (70 * math.log(1.4) + 30 * math.log(0.6)))
    w = calculate("wald", **args)
    assert w.statistic == pytest.approx(400 / 21)
    assert w.p_value == pytest.approx(2 * stats.norm.sf(math.sqrt(400 / 21)))
    assert lr.calibration == w.calibration == "asymptotic"
    assert calculate("likelihood_ratio", **(args | {"successes": 0})).statistic == pytest.approx(
        200 * math.log(2)
    )
    assert calculate("wald", **(args | {"successes": 0})).p_value is None


def test_breusch_pagan_original_gaussian_score_and_residual_scale_invariance():
    # Sorted residual magnitudes yield f=(2/5,2/5,8/5,8/5); the dummy projects f exactly.
    data = dict(covariates=[[0], [0], [1], [1]])
    for scale in [1, 7]:
        result = calculate(
            "breusch_pagan", samples=[[-scale, scale, -2 * scale, 2 * scale]], **data
        )
        assert result.status == "ok" and result.statistic == pytest.approx(0.72)
        assert result.degrees_of_freedom == [1]
    assert (
        calculate("breusch_pagan", samples=[[1, -1, 2, -2]], covariates=[[1]] * 4).statistic is None
    )


def test_ljung_box_uses_lag_specific_weights_and_fitted_degrees_of_freedom():
    # (-1,1,-1,1) already has mean zero. Lag-one and lag-two correlations are -3/4 and 1/2.
    args = dict(samples=[[-1, 1, -1, 1]], lags=2)
    result = calculate("ljung_box", fitted_parameters=1, **args)
    assert result.statistic == pytest.approx(7.5)
    assert result.p_value == pytest.approx(stats.chi2.sf(7.5, 1))
    assert calculate("ljung_box", fitted_parameters=2, **args).statistic is None


def test_wrong_candidate_is_withheld(monkeypatch):
    from minerva_engine.hypothesis import diagnostics

    real = diagnostics.run

    def changed(request):
        result = real(request)
        result.statistic += 1
        return result

    monkeypatch.setattr(diagnostics, "run", changed)
    result = calculate("wald", successes=70, trials=100, null_value=0.5)
    assert result.status == "not_verified" and result.statistic is None and not result.rows


def test_sparse_counts_and_underflow_do_not_report_a_zero_tail():
    sparse = calculate("likelihood_ratio", successes=2, trials=2, null_value=0.01)
    assert sparse.statistic is not None and sparse.calibration == "statistic_only"
    tiny = calculate("likelihood_ratio", successes=10000, trials=10000, null_value=0.5)
    assert tiny.statistic is not None and tiny.p_value is None
    assert "machine precision" in tiny.law
    assert (
        calculate("breusch_pagan", samples=[[1, 2, 3]], covariates=[[0], [1], [2]]).statistic
        is None
    )
