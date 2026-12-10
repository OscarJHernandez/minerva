"""Finite likelihood, information, variance-score and serial-correlation examples."""

from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

from .common import Calculation, HypothesisInput, InvalidCase


def _binomial_model(q: HypothesisInput) -> Calculation:
    k, n, p0 = q.successes, q.trials, q.null_value
    if n is None or k is None or p0 is None or n < 1 or k > n or not 0 < p0 < 1:
        raise InvalidCase(
            "Supply successes between zero and trials, positive trials, and a null probability strictly between zero and one."
        )
    fitted = k / n
    rows = [("Unrestricted Bernoulli maximum likelihood estimate", rf"\hat p={k}/{n}={fitted:.8g}")]
    if q.test == "likelihood_ratio":
        # The binomial coefficient cancels. Terms with an empty cell contribute zero.
        value = 2 * math.fsum(
            count * (math.log(count) - math.log(expected))
            for count, expected in ((k, n * p0), (n - k, n * (1 - p0)))
            if count
        )
        value = max(0.0, value)
        ref = max(0.0, 2 * float(stats.binom.logpmf(k, n, fitted) - stats.binom.logpmf(k, n, p0)))
        rows.append(
            (
                "Twice the fitted minus null log likelihood",
                rf"G^2=2[\ell(\hat p)-\ell(p_0)]={value:.8g}",
            )
        )
    else:
        if k in (0, n):
            raise InvalidCase(
                "The fitted Bernoulli variance is zero at the boundary, so this Wald statistic is undefined."
            )
        variance = fitted * (1 - fitted) / n
        value = (fitted - p0) ** 2 / variance
        information = k / fitted**2 + (n - k) / (1 - fitted) ** 2
        ref = information * (fitted - p0) ** 2
        rows.extend(
            [
                (
                    "Sampling variance at the unrestricted estimate",
                    rf"\widehat{{\mathrm{{Var}}}}(\hat p)={variance:.8g}",
                ),
                (
                    "Squared standardized displacement from the null",
                    rf"W=(\hat p-p_0)^2/\widehat{{\mathrm{{Var}}}}(\hat p)={value:.8g}",
                ),
            ]
        )
    if min(n * p0, n * (1 - p0)) < 5 or (q.test == "wald" and min(k, n - k) < 5):
        return Calculation(
            value,
            None,
            ref,
            None,
            rows,
            "Statistic only: the large-sample chi-squared calibration is withheld for sparse binomial cells (fewer than five expected under the null, or observed for Wald). The exact binomial test is available.",
            "statistic_only",
            [1.0],
        )
    return Calculation(
        value,
        float(stats.chi2.sf(value, 1)),
        ref,
        float(2 * stats.norm.sf(math.sqrt(ref))),
        rows,
        "Asymptotic chi-squared with one degree of freedom, upper tail.",
        "asymptotic",
        [1.0],
    )


def _breusch_pagan(q: HypothesisInput) -> Calculation:
    if len(q.samples) != 1 or len(q.samples[0]) < 3 or len(q.covariates) != len(q.samples[0]):
        raise InvalidCase(
            "Supply one row of fitted OLS residuals and one variance-predictor row per observation."
        )
    if not q.covariates[0] or len({len(row) for row in q.covariates}) != 1:
        raise InvalidCase("Supply a rectangular variance design without its intercept.")
    e = np.asarray(q.samples[0])
    if abs(math.fsum(e)) > 1e-10 * math.fsum(abs(e)):
        raise InvalidCase(
            "OLS residuals from a model with an intercept must sum to zero up to numerical precision."
        )
    z = np.asarray(q.covariates)
    n, df = z.shape
    x = np.column_stack((np.ones(n), z))
    if n <= df + 1 or np.linalg.matrix_rank(x) != df + 1:
        raise InvalidCase(
            "The auxiliary design with its intercept needs full column rank and residual degrees of freedom."
        )
    variance = float(e @ e / n)
    if variance <= 0 or not math.isfinite(variance):
        raise InvalidCase("A finite positive residual variance is required.")
    scaled = e**2 / variance
    beta = np.linalg.lstsq(x, scaled, rcond=None)[0]
    centered_fit = x @ beta - np.mean(scaled)
    value = float(centered_fit @ centered_fit / 2)
    centered = z - z.mean(axis=0)
    qmat, _ = np.linalg.qr(centered)
    score_projection = qmat.T @ (scaled - 1)
    ref = float(score_projection @ score_projection / 2)
    return Calculation(
        value,
        float(stats.chi2.sf(value, df)),
        ref,
        float(special.gammaincc(df / 2, ref / 2)),
        [
            (
                "Null maximum likelihood variance",
                rf"\hat\sigma^2=n^{{-1}}\sum_i e_i^2={variance:.8g}",
            ),
            (
                "Auxiliary fit to the scaled squared residuals",
                r"f_i=e_i^2/\hat\sigma^2,\qquad \hat f=P_{[1,Z]}f",
            ),
            ("Half the explained sum of squares", rf"LM=\tfrac12\sum_i(\hat f_i-1)^2={value:.8g}"),
        ],
        f"Original Gaussian Breusch-Pagan score test, asymptotic chi-squared({df}), upper tail.",
        "asymptotic",
        [float(df)],
    )


def _ljung_box(q: HypothesisInput) -> Calculation:
    h, fitted = q.lags, q.fitted_parameters
    if (
        len(q.samples) != 1
        or h is None
        or fitted is None
        or not 0 <= fitted < h < len(q.samples[0])
    ):
        raise InvalidCase(
            "Supply one ordered series, a lag smaller than its length, and a fitted parameter count smaller than the lag."
        )
    x = np.array(q.samples[0], dtype=float)
    x -= x.mean()
    n = len(x)
    ss = float(x @ x)
    if ss == 0:
        raise InvalidCase("Sample autocorrelations are undefined for a constant series.")
    r = [float(x[:-k] @ x[k:] / ss) for k in range(1, h + 1)]
    value = n * (n + 2) * math.fsum(a * a / (n - k) for k, a in enumerate(r, 1))
    correlations = np.correlate(x, x, mode="full")[n - 1 :]
    ref = float(
        n
        * (n + 2)
        * np.sum((correlations[1 : h + 1] / correlations[0]) ** 2 / (n - np.arange(1, h + 1)))
    )
    df = h - fitted
    return Calculation(
        value,
        float(stats.chi2.sf(value, df)),
        ref,
        float(special.gammaincc(df / 2, ref / 2)),
        [
            (
                "Autocorrelations from lagged centered products",
                r"\hat r_k=\frac{\sum_{t=k+1}^n(x_t-\bar x)(x_{t-k}-\bar x)}{\sum_{t=1}^n(x_t-\bar x)^2}",
            ),
            (
                "Finite sample weights in the portmanteau statistic",
                rf"Q=n(n+2)\sum_{{k=1}}^{{{h}}}\hat r_k^2/(n-k)={value:.8g}",
            ),
        ],
        f"Asymptotic chi-squared({df}) for the joint zero-autocorrelation null through lag {h}, upper tail. The approximation can be poor for short series or many lags.",
        "asymptotic",
        [float(df)],
    )


def run(q: HypothesisInput) -> Calculation:
    if q.test in ("likelihood_ratio", "wald"):
        return _binomial_model(q)
    if q.test == "breusch_pagan":
        return _breusch_pagan(q)
    return _ljung_box(q)
