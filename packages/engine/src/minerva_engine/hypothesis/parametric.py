"""Finite parametric tests. The statistic is computed from its defining quantities."""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import median

import numpy as np
from numpy.typing import NDArray
from scipy import linalg, special, stats

from .common import Calculation, HypothesisInput, InvalidCase


def _groups(q: HypothesisInput, count: int | None = None, minimum: int = 2) -> list[list[float]]:
    groups = q.samples
    if count is not None and len(groups) != count:
        raise InvalidCase(f"This test needs {count} sample(s).")
    if len(groups) < 2 and count is None:
        raise InvalidCase("This test needs at least two groups.")
    if any(len(group) < minimum for group in groups):
        raise InvalidCase(f"Each sample needs at least {minimum} observation(s).")
    return groups


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _summary(values: list[float]) -> tuple[float, float]:
    anchor = values[0]
    shifted = [value - anchor for value in values]
    center = _mean(shifted)
    variance = math.fsum((value - center) ** 2 for value in shifted) / (len(values) - 1)
    return anchor + center, variance


def _math(value: float) -> str:
    """Render a finite number without the ambiguous plain-text scientific notation '1e-8'."""
    mantissa, _, exponent = format(value, ".8g").partition("e")
    return mantissa if not exponent else rf"{mantissa}\times 10^{{{int(exponent)}}}"


def _location_null(q: HypothesisInput, *, one_sample: bool = False) -> float:
    if q.null_value is None:
        if one_sample:
            raise InvalidCase("Give the population mean under the null hypothesis.")
        return 0.0
    return q.null_value


def _t_result(
    statistic: float,
    df: float,
    reference: tuple[float, float],
    derivation: list[tuple[str, str]],
    *,
    approximate: bool = False,
) -> Calculation:
    probability = 2 * special.stdtr(df, -abs(statistic))
    derivation.extend(
        [
            ("Reference degrees of freedom", rf"\nu = {_math(df)}"),
            ("Two-sided tail", rf"p=2\Pr(T_\nu\geq |t|)={_math(probability)}"),
        ]
    )
    qualifier = (
        "Welch-Satterthwaite approximation" if approximate else "exact under the normal model"
    )
    return Calculation(
        statistic=statistic,
        p_value=float(probability),
        reference_statistic=float(reference[0]),
        reference_p_value=float(reference[1]),
        derivation=derivation,
        law=f"Student t, df {_math(df)} ({qualifier}); two-sided",
        calibration="asymptotic" if approximate else "exact",
        degrees_of_freedom=[df],
    )


def _z(q: HypothesisInput) -> Calculation:
    (values,) = _groups(q, 1, minimum=1)
    null = _location_null(q, one_sample=True)
    sigma = q.known_sd
    if sigma is None or sigma <= 0 or not math.isfinite(sigma):
        raise InvalidCase("Give the known positive population standard deviation.")
    center = _mean(values)
    se = sigma / math.sqrt(len(values))
    if se == 0:
        raise InvalidCase("The standard error is too small to represent.")
    statistic = (center - null) / se
    probability = math.erfc(abs(statistic) / math.sqrt(2))
    reference = (np.mean(values) - null) / (sigma / np.sqrt(len(values)))
    return Calculation(
        statistic=statistic,
        p_value=probability,
        reference_statistic=float(reference),
        reference_p_value=float(2 * stats.norm.sf(abs(reference))),
        derivation=[
            ("Observed and null means", rf"\bar x={_math(center)},\quad\mu_0={_math(null)}"),
            ("Known standard error", rf"\sigma/\sqrt{{n}}={_math(se)}"),
            (
                "Standardized difference",
                rf"z=\frac{{\bar x-\mu_0}}{{\sigma/\sqrt{{n}}}}={_math(statistic)}",
            ),
            ("Two-sided tail", rf"p=2\Pr(Z\geq |z|)={_math(probability)}"),
        ],
        law="Standard normal under independent normal sampling; two-sided",
        calibration="exact",
    )


def _one_sample_t(q: HypothesisInput) -> Calculation:
    (values,) = _groups(q, 1)
    null = _location_null(q, one_sample=True)
    center, variance = _summary(values)
    se = math.sqrt(variance / len(values))
    if se == 0:
        raise InvalidCase("The sample standard error is zero.")
    return _t_result(
        (center - null) / se,
        len(values) - 1,
        stats.ttest_1samp(values, null),
        [
            (
                "Sample mean, null mean and variance",
                rf"\bar x={_math(center)},\quad\mu_0={_math(null)},\quad s^2=\frac{{\sum_i(x_i-\bar x)^2}}{{n-1}}={_math(variance)}",
            ),
            (
                "Studentized mean",
                rf"t=\frac{{\bar x-\mu_0}}{{s/\sqrt{{n}}}}={_math((center - null) / se)}",
            ),
        ],
    )


def _two_sample_t(q: HypothesisInput, *, pooled: bool) -> Calculation:
    first, second = _groups(q, 2)
    null = _location_null(q)
    n1, n2 = len(first), len(second)
    m1, v1 = _summary(first)
    m2, v2 = _summary(second)
    if pooled:
        df = float(n1 + n2 - 2)
        pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        se = math.sqrt(pooled_var * (1 / n1 + 1 / n2))
        variance_step = (
            "Pooled variance estimate",
            rf"s_p^2=\frac{{(n_1-1)s_1^2+(n_2-1)s_2^2}}{{n_1+n_2-2}}={_math(pooled_var)}",
        )
    else:
        a, b = v1 / n1, v2 / n2
        se = math.sqrt(a + b)
        if se == 0:
            raise InvalidCase("The difference has zero estimated standard error.")
        # Divide first to avoid squaring variances with very large or small scales.
        df = 1 / ((a / (a + b)) ** 2 / (n1 - 1) + (b / (a + b)) ** 2 / (n2 - 1))
        variance_step = (
            "Separate contributions and moment-matched degrees of freedom",
            rf"a=s_1^2/n_1={_math(a)},\quad b=s_2^2/n_2={_math(b)},\quad SE=\sqrt{{a+b}},\quad\nu=\frac{{(a+b)^2}}{{a^2/(n_1-1)+b^2/(n_2-1)}}",
        )
    if se == 0:
        raise InvalidCase("The difference has zero estimated standard error.")
    statistic = (m1 - m2 - null) / se
    return _t_result(
        statistic,
        df,
        stats.ttest_ind(np.asarray(first) - null, second, equal_var=pooled),
        [
            (
                "Sample means and variances",
                rf"\bar x_1={_math(m1)},\ \bar x_2={_math(m2)},\ s_1^2={_math(v1)},\ s_2^2={_math(v2)}",
            ),
            variance_step,
            (
                "Studentized difference",
                rf"\Delta_0={_math(null)},\quad SE={_math(se)},\quad t=\frac{{\bar x_1-\bar x_2-\Delta_0}}{{SE}}={_math(statistic)}",
            ),
        ],
        approximate=not pooled,
    )


def _student(q: HypothesisInput) -> Calculation:
    if len(q.samples) == 1:
        return _one_sample_t(q)
    return _two_sample_t(q, pooled=True)


def _welch(q: HypothesisInput) -> Calculation:
    return _two_sample_t(q, pooled=False)


def _paired(q: HypothesisInput) -> Calculation:
    first, second = _groups(q, 2)
    if len(first) != len(second):
        raise InvalidCase(
            "A paired test needs the same number of observations in both aligned rows."
        )
    null = _location_null(q)
    differences = [x - y for x, y in zip(first, second, strict=True)]
    center, variance = _summary(differences)
    se = math.sqrt(variance / len(differences))
    if se == 0:
        raise InvalidCase("The paired differences have zero estimated standard error.")
    statistic = (center - null) / se
    return _t_result(
        statistic,
        len(differences) - 1,
        stats.ttest_rel(np.asarray(first) - null, second),
        [
            (
                "Aligned differences",
                rf"d_i=x_i-y_i,\quad\bar d={_math(center)},\quad s_d^2={_math(variance)}",
            ),
            (
                "Studentized difference",
                rf"\Delta_0={_math(null)},\quad t=\frac{{\bar d-\Delta_0}}{{s_d/\sqrt{{n}}}}={_math(statistic)}",
            ),
        ],
    )


def _f_upper(value: float, df1: int, df2: int) -> float:
    return float(special.betainc(df2 / 2, df1 / 2, 1 / (1 + value * (df1 / df2))))


def _f_ratio(q: HypothesisInput) -> Calculation:
    first, second = _groups(q, 2)
    ratio = 1.0 if q.null_value is None else q.null_value
    if ratio <= 0:
        raise InvalidCase("The variance ratio under the null must be positive.")
    _, v1 = _summary(first)
    _, v2 = _summary(second)
    if v1 == 0 or v2 == 0:
        raise InvalidCase("Each sample must have positive variance for the variance-ratio F test.")
    df1, df2 = len(first) - 1, len(second) - 1
    statistic = v1 / v2 / ratio
    lower_arg = 1 / (1 + (df2 / df1) / statistic) if statistic else 0
    lower = special.betainc(df1 / 2, df2 / 2, lower_arg)
    probability = min(1.0, 2 * min(float(lower), _f_upper(statistic, df1, df2)))
    reference = float(np.var(first, ddof=1) / np.var(second, ddof=1) / ratio)
    return Calculation(
        statistic=statistic,
        p_value=probability,
        reference_statistic=reference,
        reference_p_value=float(
            min(1, 2 * min(stats.f.cdf(reference, df1, df2), stats.f.sf(reference, df1, df2)))
        ),
        derivation=[
            ("Sample variances", rf"s_1^2={_math(v1)},\quad s_2^2={_math(v2)}"),
            (
                "Ratio scaled by its null",
                rf"\theta_0={_math(ratio)},\quad F=\frac{{s_1^2/s_2^2}}{{\theta_0}}={_math(statistic)}",
            ),
            ("Equal tails", rf"p=2\min\{{\Pr(F_0\leq F),\Pr(F_0\geq F)\}}={_math(probability)}"),
        ],
        law=f"F({df1}, {df2}) under independent normal sampling; two-sided equal tails",
        calibration="exact",
        degrees_of_freedom=[df1, df2],
    )


def _anova_components(groups: list[list[float]]) -> tuple[float, float]:
    # Center around an actual observation first, so a large common offset does
    # not contaminate the between-group sums of squares.
    anchor = groups[0][0]
    centered = [[x - anchor for x in group] for group in groups]
    means = [_mean(group) for group in centered]
    n = sum(map(len, centered))
    grand = math.fsum(len(g) * m for g, m in zip(centered, means, strict=True)) / n
    between = math.fsum(len(g) * (m - grand) ** 2 for g, m in zip(centered, means, strict=True))
    within = math.fsum((x - m) ** 2 for g, m in zip(centered, means, strict=True) for x in g)
    return between, within


def _omnibus_f(
    numerator: float,
    denominator: float,
    df1: int,
    df2: int,
    reference_statistic: float,
    reference_p_value: float,
    derivation: list[tuple[str, str]],
    *,
    approximate: bool = False,
) -> Calculation:
    statistic = (numerator / df1) / (denominator / df2)
    probability = _f_upper(statistic, df1, df2)
    derivation.append(
        (
            "Mean-square ratio and upper tail",
            rf"F=\frac{{{_math(numerator)}/{df1}}}{{{_math(denominator)}/{df2}}}={_math(statistic)},\quad p=\Pr(F_0\geq F)={_math(probability)}",
        )
    )
    return Calculation(
        statistic=statistic,
        p_value=probability,
        reference_statistic=reference_statistic,
        reference_p_value=reference_p_value,
        derivation=derivation,
        law=f"F({df1}, {df2}), upper tail" + (" (approximate)" if approximate else ""),
        calibration="asymptotic" if approximate else "exact",
        degrees_of_freedom=[df1, df2],
    )


def _anova(q: HypothesisInput) -> Calculation:
    groups = _groups(q, minimum=1)
    between, within = _anova_components(groups)
    if within == 0:
        raise InvalidCase("The within-group mean square is zero.")
    ref = stats.f_oneway(*groups)
    return _omnibus_f(
        between,
        within,
        len(groups) - 1,
        sum(map(len, groups)) - len(groups),
        float(ref.statistic),
        float(ref.pvalue),
        [
            ("Between-group sum of squares", rf"B=\sum_j n_j(\bar x_j-\bar x)^2={_math(between)}"),
            (
                "Within-group sum of squares",
                rf"W=\sum_{{j,i}}(x_{{ji}}-\bar x_j)^2={_math(within)}",
            ),
        ],
    )


def _ancova(q: HypothesisInput) -> Calculation:
    outcomes = _groups(q, minimum=1)
    covariates = q.covariates or []
    if list(map(len, outcomes)) != list(map(len, covariates)):
        raise InvalidCase("Give one numerical covariate for each outcome, in each aligned group.")
    k = len(outcomes)
    n = sum(map(len, outcomes))
    df1, df2 = k - 1, n - k - 1
    if df2 <= 0:
        raise InvalidCase(
            "The full parallel-slopes regression needs positive residual degrees of freedom."
        )

    x_anchor, y_anchor = covariates[0][0], outcomes[0][0]
    x = [[v - x_anchor for v in group] for group in covariates]
    y = [[v - y_anchor for v in group] for group in outcomes]

    def centered(groups: list[list[float]]) -> list[float]:
        return [v - center for g, center in zip(groups, map(_mean, groups), strict=True) for v in g]

    def rss(xs: list[float], ys: list[float]) -> tuple[float, float]:
        xx = math.fsum(v * v for v in xs)
        if xx == 0:
            raise InvalidCase(
                "The covariate has no within-group variation, so the common slope is not identifiable."
            )
        slope = math.fsum(a * b for a, b in zip(xs, ys, strict=True)) / xx
        return slope, math.fsum((b - slope * a) ** 2 for a, b in zip(xs, ys, strict=True))

    x_flat, y_flat = [v for g in x for v in g], [v for g in y for v in g]
    reduced_slope, reduced = rss(centered([x_flat]), centered([y_flat]))
    full_slope, full = rss(centered(x), centered(y))
    y_scale = math.fsum(v * v for v in y_flat)
    if full <= y_scale * 1e-28:
        raise InvalidCase(
            "The full model has zero residual mean square at the available precision."
        )
    gain = max(0.0, reduced - full)

    # Reference via scipy.linalg least squares, fitting both full design matrices
    # directly rather than using the within-group projection formula above.
    col = np.asarray(x_flat)
    col = col - col.mean()
    col = col / np.max(np.abs(col))
    group_ids = np.repeat(np.arange(k), [len(g) for g in y])
    reduced_design = np.column_stack((np.ones(n), col))
    full_design = np.column_stack((col, np.eye(k)[group_ids]))
    ref_y = np.asarray(y_flat)

    def fitted_rss(design: NDArray[np.float64]) -> float:
        coef, _, rank, _ = linalg.lstsq(design, ref_y)
        if rank != design.shape[1]:
            raise InvalidCase("The nested designs must both have full column rank.")
        residual = ref_y - design @ coef
        return float(residual @ residual)

    ref_full, ref_reduced = fitted_rss(full_design), fitted_rss(reduced_design)
    ref_stat = max(0.0, ref_reduced - ref_full) / df1 / (ref_full / df2)
    return _omnibus_f(
        gain,
        full,
        df1,
        df2,
        ref_stat,
        float(stats.f.sf(ref_stat, df1, df2)),
        [
            (
                "Reduced model: common intercept and slope",
                rf"y_i=\alpha+\beta_0 x_i+\epsilon_i,\quad\hat\beta_0={_math(reduced_slope)},\quad RSS_0={_math(reduced)}",
            ),
            (
                "Full model: group intercepts and a common slope",
                rf"y_{{ji}}=\alpha_j+\beta_1 x_{{ji}}+\epsilon_{{ji}},\quad\hat\beta_1=\frac{{\sum_{{j,i}}(x_{{ji}}-\bar x_j)(y_{{ji}}-\bar y_j)}}{{\sum_{{j,i}}(x_{{ji}}-\bar x_j)^2}}={_math(full_slope)},\quad RSS_1={_math(full)}",
            ),
            (
                "Adjusted improvement",
                rf"RSS_0-RSS_1={_math(gain)},\quad\nu_1={df1},\quad\nu_2={df2}",
            ),
        ],
    )


def _levene(q: HypothesisInput) -> Calculation:
    groups = _groups(q)
    centers = [median(group) for group in groups]
    deviations = [[abs(x - m) for x in group] for group, m in zip(groups, centers, strict=True)]
    between, within = _anova_components(deviations)
    if within == 0:
        raise InvalidCase("Median-centered deviations have zero within-group mean square.")
    ref = stats.levene(*groups, center="median")
    return _omnibus_f(
        between,
        within,
        len(groups) - 1,
        sum(map(len, groups)) - len(groups),
        float(ref.statistic),
        float(ref.pvalue),
        [
            ("Median-centered absolute deviations", r"z_{ji}=|x_{ji}-\operatorname{median}(x_j)|"),
            ("Between deviations", rf"B_z=\sum_j n_j(\bar z_j-\bar z)^2={_math(between)}"),
            ("Within deviations", rf"W_z=\sum_{{j,i}}(z_{{ji}}-\bar z_j)^2={_math(within)}"),
        ],
        approximate=True,
    )


def _bartlett(q: HypothesisInput) -> Calculation:
    groups = _groups(q)
    group_df = [len(g) - 1 for g in groups]
    variances = [_summary(g)[1] for g in groups]
    if any(v == 0 for v in variances):
        raise InvalidCase("Bartlett's logarithms require every sample variance to be positive.")
    nu = sum(group_df)
    pooled = math.fsum(d / nu * v for d, v in zip(group_df, variances, strict=True))
    k = len(groups)
    df = k - 1
    raw = max(
        0.0,
        math.fsum(
            d * (math.log(pooled) - math.log(v)) for d, v in zip(group_df, variances, strict=True)
        ),
    )
    correction = 1 + (math.fsum(1 / d for d in group_df) - 1 / nu) / (3 * df)
    statistic = raw / correction
    probability = float(special.gammaincc(df / 2, statistic / 2))
    ref = stats.bartlett(*groups)
    return Calculation(
        statistic=statistic,
        p_value=probability,
        reference_statistic=float(ref.statistic),
        reference_p_value=float(ref.pvalue),
        derivation=[
            ("Pooled variance", rf"s_p^2=\frac{{\sum_j (n_j-1)s_j^2}}{{N-k}}={_math(pooled)}"),
            (
                "Pooled-versus-separate log variance contrast",
                rf"B=(N-k)\log s_p^2-\sum_j(n_j-1)\log s_j^2={_math(raw)}",
            ),
            (
                "Small-sample correction",
                rf"C=1+\frac{{\sum_j (n_j-1)^{{-1}}-(N-k)^{{-1}}}}{{3(k-1)}}={_math(correction)}",
            ),
            (
                "Corrected statistic and upper tail",
                rf"\chi^2=B/C={_math(statistic)},\quad p=\Pr(\chi^2_{{{df}}}\geq B/C)={_math(probability)}",
            ),
        ],
        law=f"Approximate chi-square({df}) under independent normal sampling; upper tail",
        calibration="asymptotic",
        degrees_of_freedom=[df],
    )


_TESTS: dict[str, Callable[[HypothesisInput], Calculation]] = {
    "z_test": _z,
    "student_t": _student,
    "welch_t": _welch,
    "paired_t": _paired,
    "f_test": _f_ratio,
    "anova": _anova,
    "ancova": _ancova,
    "levene": _levene,
    "bartlett": _bartlett,
}


def run(q: HypothesisInput) -> Calculation:
    if q.null_value is not None and q.test in {"anova", "ancova", "levene", "bartlett"}:
        raise InvalidCase("This omnibus test has an equality null and takes no scalar null value.")
    try:
        return _TESTS[q.test or ""](q)
    except (OverflowError, FloatingPointError, ZeroDivisionError) as exc:
        raise InvalidCase("The statistic cannot be represented for data at this scale.") from exc
