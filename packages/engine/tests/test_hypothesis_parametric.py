"""Finite parametric statistics, checked against independent numerical and hand references."""

import math

import pytest
from minerva_engine import Engine, Status
from minerva_engine.hypothesis.common import HypothesisInput, InvalidCase
from minerva_engine.hypothesis.parametric import run


@pytest.mark.parametrize(
    ("test", "samples", "extra", "calibration", "df"),
    [
        ("z_test", [[1, 3, 5]], {"null_value": 1, "known_sd": 2}, "exact", []),
        ("student_t", [[-1, 0, 3, 3]], {"null_value": 0.5}, "exact", [3]),
        ("student_t", [[1, 1, 3], [2, 4, 5, 5]], {"null_value": 0.25}, "exact", [5]),
        ("welch_t", [[1, 2, 3], [4, 4, 9, 15]], {"null_value": -1}, "asymptotic", None),
        ("paired_t", [[1, 3, 4, 8], [0, 1, 3, 6]], {"null_value": 0.25}, "exact", [3]),
        ("f_test", [[1, 2, 3], [2, 3, 5, 8]], {"null_value": 0.5}, "exact", [2, 3]),
        ("anova", [[1, 1, 3], [3, 3, 5], [2, 2, 4]], {}, "exact", [2, 6]),
        (
            "ancova",
            [[1, 0, 3], [4, 5, 7]],
            {"covariates": [[-1, 0, 1], [-1, 0, 1]]},
            "exact",
            [1, 3],
        ),
        ("levene", [[1, 1, 3, 5], [2, 2, 2, 4, 8], [1, 3, 5]], {}, "asymptotic", [2, 9]),
        ("bartlett", [[1, 1, 3], [0, 2, 5, 6], [1, 3, 4, 7, 9]], {}, "asymptotic", [2]),
    ],
)
def test_statistics_and_tails_agree_with_independent_reference(
    test, samples, extra, calibration, df
):
    request = HypothesisInput(test=test, samples=samples, assumptions_confirmed=True, **extra)
    result = run(request)
    assert math.isfinite(result.statistic)
    assert result.statistic == pytest.approx(result.reference_statistic, rel=1e-10, abs=1e-12)
    assert result.p_value == pytest.approx(result.reference_p_value, rel=1e-10, abs=1e-12)
    assert result.p_value is not None and 0 <= result.p_value <= 1
    assert result.calibration == calibration
    if df is not None:
        assert result.degrees_of_freedom == df
    else:
        # Welch does not replace the fractional effective df with an integer.
        (dof,) = result.degrees_of_freedom
        assert dof == pytest.approx((1 / 3 + 41 / 6) ** 2 / ((1 / 3) ** 2 / 2 + (41 / 6) ** 2 / 3))
    assert len(result.derivation) >= 3
    verified = Engine().hypothesis_test(request)
    assert verified.status is Status.OK, verified.message
    assert verified.statistic == result.statistic
    assert verified.p_value == result.p_value
    assert verified.checks and all(check.passed for check in verified.checks)


def test_anova_equal_observed_means_produce_zero_with_positive_residual_variation():
    result = run(HypothesisInput(test="anova", samples=[[1, 3], [0, 4], [2]]))
    assert result.statistic == 0
    assert result.p_value == 1


def test_parallel_slopes_ancova_matches_hand_projection_and_affine_covariate():
    q = HypothesisInput(
        test="ancova",
        samples=[[1, 0, 3], [4, 5, 7]],
        covariates=[[-1, 0, 1], [-1, 0, 1]],
        assumptions_confirmed=True,
    )
    base = run(q)
    # Both x means are zero, so adding group intercepts removes exactly 24
    # squared residual units. The full slope is 5/4 and the full RSS is 37/12.
    assert base.statistic == pytest.approx(864 / 37)
    changed = run(q.model_copy(update={"covariates": [[9, 11, 13], [9, 11, 13]]}))
    assert changed.statistic == pytest.approx(base.statistic)
    assert changed.p_value == pytest.approx(base.p_value)


def test_paired_row_reversal_changes_sign_but_not_two_sided_tail():
    q = HypothesisInput(
        test="paired_t",
        samples=[[1, 3, 5, 7], [0, 1, 2, 4]],
        null_value=1,
        assumptions_confirmed=True,
    )
    first = run(q)
    reversed_pairs = run(q.model_copy(update={"samples": q.samples[::-1], "null_value": -1}))
    assert reversed_pairs.statistic == pytest.approx(-first.statistic)
    assert reversed_pairs.p_value == pytest.approx(first.p_value)


@pytest.mark.parametrize(
    ("test", "samples", "extra", "message"),
    [
        ("z_test", [[1, 2]], {"known_sd": 1}, "null hypothesis"),
        ("z_test", [[1, 2]], {"null_value": 1, "known_sd": 0}, "positive population"),
        ("student_t", [[0.1, 0.1, 0.1]], {"null_value": 0}, "standard error is zero"),
        ("student_t", [[1]], {"null_value": 0}, "at least 2"),
        ("welch_t", [[3, 3], [5, 5]], {}, "zero estimated"),
        ("paired_t", [[1, 3, 5], [0, 2, 4]], {}, "zero estimated"),
        ("paired_t", [[1, 3, 5], [0, 2]], {}, "same number"),
        ("f_test", [[1, 2, 3], [1, 2, 3]], {"null_value": -1}, "ratio.*positive"),
        ("f_test", [[1, 2, 3], [1, 1, 1]], {}, "positive variance"),
        ("anova", [[1, 1, 1], [2, 2, 2]], {}, "mean square is zero"),
        ("anova", [[1, 2], [3, 5]], {"null_value": 1}, "no scalar null"),
        (
            "ancova",
            [[1, 0, 3], [4, 5, 7]],
            {"covariates": [[0, 0, 0], [1, 1, 1]]},
            "not identifiable",
        ),
        ("ancova", [[1, 0, 3], [4, 5, 7]], {"covariates": [[0, 1], [0, 1, 2]]}, "aligned group"),
        (
            "ancova",
            [[3, 5, 7], [6, 8, 10]],
            {"covariates": [[-1, 0, 1], [-1, 0, 1]]},
            "zero residual",
        ),
        ("levene", [[0, 2], [1, 5]], {}, "zero within-group mean square"),
        ("bartlett", [[1, 1, 1], [2, 3, 4]], {}, "every sample variance"),
    ],
)
def test_degenerate_or_ill_formed_cases_refuse(test, samples, extra, message):
    with pytest.raises(InvalidCase, match=message):
        run(HypothesisInput(test=test, samples=samples, assumptions_confirmed=True, **extra))
