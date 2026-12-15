"""Finite classical fit statistics and independent checks of their reference tails."""

from __future__ import annotations

from fractions import Fraction
from math import (
    atan2,
    comb,
    copysign,
    exp,
    expm1,
    factorial,
    floor,
    fsum,
    hypot,
    isclose,
    log,
    log1p,
    pi,
    sqrt,
)

import mpmath as mp
import numpy as np
from scipy import integrate, special, stats

from .common import Calculation, HypothesisInput, InvalidCase

# Royston (1992, 1995) regressions for the departures from normalized Normal order scores.
_OUTER = (0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056)
_NEXT = (0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633)
# AS R94 fits for the location and log scale of the transformed statistic.
_TAIL_SMALL: tuple[tuple[float, ...], tuple[float, ...]] = (
    (0.544, -0.39978, 0.025054, -0.0006714),
    (1.3822, -0.77857, 0.062767, -0.0020322),
)
_TAIL_LARGE: tuple[tuple[float, ...], tuple[float, ...]] = (
    (-1.5861, -0.31082, -0.083751, 0.0038915),
    (-0.4803, -0.082676, 0.0030302),
)


def _sample(q: HypothesisInput, minimum: int, *, ordered: bool = True) -> list[float]:
    if len(q.samples) != 1 or len(q.samples[0]) < minimum:
        raise InvalidCase(f"Supply one sample with at least {minimum} observations.")
    values = q.samples[0]
    if ordered and len(set(values)) != len(values):
        raise InvalidCase(
            "Tied observations need a rounding or discreteness model for this continuous-null test."
        )
    return sorted(values) if ordered else values


def _scaled(values: list[float]) -> list[float]:
    scale = max(map(abs, values))
    return [value / scale for value in values] if scale else values.copy()


def _center(values: list[float]) -> list[float]:
    scaled = _scaled(values)
    center = fsum(scaled) / len(scaled)
    return [value - center for value in scaled]


def _royston_weights(n: int) -> list[float]:
    # Positive half of the antisymmetric vector, from outside ranks toward the center.
    raw = [-float(special.ndtri((i + 0.625) / (n + 0.25))) for i in range(n // 2)]
    norm_squared = 2 * fsum(value**2 for value in raw)
    x = 1 / sqrt(n)
    polynomials = (_OUTER, _NEXT) if n > 5 else (_OUTER,)
    outside = [
        raw[i] / sqrt(norm_squared) + float(np.polynomial.polynomial.polyval(x, coefficients))
        for i, coefficients in enumerate(polynomials)
    ]
    remaining = raw[len(outside) :]
    if not remaining:
        return outside
    scale = sqrt(
        (1 - 2 * fsum(value**2 for value in outside)) / (2 * fsum(value**2 for value in remaining))
    )
    return outside + [value * scale for value in remaining]


def _shapiro_three_tail(values: list[float]) -> float:
    lower_gap = values[1] - values[0]
    upper_gap = values[2] - values[1]
    # Angle to the closer sector boundary, using the gap form to avoid subtracting angles.
    return (
        6
        / pi
        * atan2(
            sqrt(3) * min(lower_gap, upper_gap),
            2 * max(lower_gap, upper_gap) + min(lower_gap, upper_gap),
        )
    )


def _reference_shapiro_three_tail(values: list[float], reference_p: float) -> float:
    if 1e-6 < reference_p < 1 - 1e-6:
        return reference_p
    # Near the ends SciPy's double-precision angular subtraction can lose the tail.
    with mp.workdps(470):
        x = list(map(mp.mpf, values))
        mean = mp.fsum(x) / 3
        w = (x[2] - x[0]) ** 2 / (2 * mp.fsum((value - mean) ** 2 for value in x))
        return float(1 - 6 / mp.pi * mp.acos(min(1, w) ** mp.mpf("0.5")))


def _royston_tail(residual_fraction: float, n: int) -> float | None:
    if not residual_fraction:
        return 1.0
    transformed = log(residual_fraction)
    if n <= 11:
        gap = (0.459 * n - 2.273) - transformed
        if gap <= 0:
            # AS R94 has a numerical floor here, rather than a calibrated p-value.
            return None
        transformed = -log(gap)
        location_poly, log_scale_poly = _TAIL_SMALL
        size = float(n)
    else:
        location_poly, log_scale_poly = _TAIL_LARGE
        size = log(n)
    location = float(np.polynomial.polynomial.polyval(size, location_poly))
    scale = exp(float(np.polynomial.polynomial.polyval(size, log_scale_poly)))
    return float(special.ndtr((location - transformed) / scale))


def _shapiro(q: HypothesisInput) -> Calculation:
    values = _sample(q, 3)
    n = len(values)
    if n > 5000:
        raise InvalidCase(
            "The supported Royston coefficient approximation ends at 5000 observations."
        )
    centered = _center(values)
    weights = [sqrt(0.5)] if n == 3 else _royston_weights(n)
    projection = fsum(weight * (centered[-i - 1] - centered[i]) for i, weight in enumerate(weights))
    w = min(1.0, projection**2 / fsum(value**2 for value in centered))
    reference = stats.shapiro(centered)
    derivation = [
        ("Normal-order regression direction", r"a=\frac{V^{-1}m}{\lVert V^{-1}m\rVert_2}"),
        (
            "Normalized projection onto ordered data",
            r"W=\frac{(\sum_i a_i x_{(i)})^2}{\sum_i(x_i-\bar x)^2}",
        ),
    ]
    if n == 3:
        derivation += [
            ("Reversal-odd direction for three ranks", r"a=(-1,0,1)/\sqrt{2}"),
            ("Small W from the uniform sector angle", r"p=1-\frac6\pi\arccos\sqrt W"),
        ]
        return Calculation(
            statistic=w,
            p_value=_shapiro_three_tail(values),
            reference_statistic=float(reference.statistic),
            reference_p_value=_reference_shapiro_three_tail(values, float(reference.pvalue)),
            derivation=derivation,
            law="Exact lower tail for three iid Normal observations, with unknown location and scale.",
            calibration="exact",
        )
    derivation.insert(
        1,
        (
            "Royston expected-order score approximation",
            r"c_i=\Phi^{-1}\!\left(\frac{i-3/8}{n+1/4}\right),\quad c\leftarrow c/\lVert c\rVert_2",
        ),
    )
    derivation.insert(
        2,
        (
            "Correct the outer ranks and renormalize the interior",
            r"a_n=c_n+P_1(n^{-1/2}),\quad a_{n-1}=c_{n-1}+P_2(n^{-1/2})\ (n>5),\quad a_i=-a_{n+1-i}",
        ),
    )
    # Project onto the orthogonal complement to obtain 1-W without cancellation.
    direction = [-value for value in weights] + ([0.0] if n % 2 else []) + list(reversed(weights))
    residual_fraction = fsum(
        (value - projection * coefficient) ** 2
        for value, coefficient in zip(centered, direction, strict=True)
    ) / fsum(value**2 for value in centered)
    tail = _royston_tail(residual_fraction, n)
    derivation += [
        (
            "Royston transformed Normal reference",
            r"Y=\log(1-W),\quad Y_*=-\log(0.459n-2.273-Y)\ (n\le11),\quad Y_*=Y\ (n\ge12)",
        ),
        ("Approximate lower W tail", r"p\approx 1-\Phi\!\left(\frac{Y_*-\mu_n}{s_n}\right)"),
    ]
    return Calculation(
        statistic=w,
        p_value=tail,
        reference_statistic=float(reference.statistic),
        reference_p_value=float(reference.pvalue) if tail is not None else None,
        derivation=derivation,
        law="Royston AS R94 approximate weights and transformed-Normal p-value, not an exact finite-sample law."
        if tail is not None
        else "Royston AS R94 statistic only because the small-sample transform is outside its calibration range.",
        calibration="asymptotic" if tail is not None else "statistic_only",
    )


def _uniform_values(q: HypothesisInput) -> list[float]:
    values = _sample(q, 1)
    if q.null_distribution == "uniform":
        if values[0] < 0 or values[-1] > 1:
            raise InvalidCase("A Uniform(0,1) null cannot produce observations outside [0,1].")
        return values
    if q.null_distribution == "normal":
        transformed = [float(special.ndtr(value)) for value in values]
        if transformed[0] <= 0 or transformed[-1] >= 1 or len(set(transformed)) != len(transformed):
            raise InvalidCase(
                "The standard Normal CDF rounded distinct observations to ties or an endpoint."
            )
        return transformed
    raise InvalidCase(
        "Choose the fully specified Uniform(0,1) or standard Normal null in null_distribution."
    )


def _smirnov_tail(d: float, n: int) -> float:
    # Closed binomial sum for the one-sided exact upper tail.
    return d * fsum(
        comb(n, j) * (d + j / n) ** (j - 1) * max(0.0, 1 - d - j / n) ** (n - j)
        for j in range(floor(n * (1 - d)) + 1)
    )


def _ks_tail(d: float, n: int) -> float:
    """Finite two-sided Durbin matrix law for the central range."""
    if d <= 1 / (2 * n):
        return 1.0
    k = floor(n * d) + 1
    size = 2 * k - 1
    h = k - n * d
    inverse_factorials = [1 / factorial(i) for i in range(size + 1)]
    matrix = np.zeros((size, size), dtype=np.longdouble)
    for i in range(size):
        for j in range(min(i + 2, size)):
            matrix[i, j] = inverse_factorials[i - j + 1]
    for i in range(size):
        matrix[i, 0] -= h ** (i + 1) * inverse_factorials[i + 1]
        matrix[-1, i] -= h ** (size - i) * inverse_factorials[size - i]
    matrix[-1, 0] += max(2 * h - 1, 0) ** size * inverse_factorials[size]
    order_volume = np.longdouble(factorial(n)) / np.longdouble(n) ** n
    cdf = np.linalg.matrix_power(matrix, n)[k - 1, k - 1] * order_volume
    return max(0.0, float(1 - cdf))


def _ks_asymptotic_tail(z: float) -> float:
    if z < 1:
        # Jacobi-transformed series avoids cancellation in the small-z CDF.
        cdf = (
            sqrt(2 * pi)
            / z
            * fsum(exp(-((2 * k - 1) ** 2) * pi**2 / (8 * z**2)) for k in range(1, 12))
        )
        return 1 - cdf
    return 2 * fsum((-1) ** (k - 1) * exp(-2 * k**2 * z**2) for k in range(1, 12))


def _ks(q: HypothesisInput) -> Calculation:
    u = _uniform_values(q)
    n = len(u)
    d_plus = max(i / n - value for i, value in enumerate(u, 1))
    d_minus = max(value - i / n for i, value in enumerate(u))
    d = max(d_plus, d_minus)
    reference_d = float(stats.kstest(u, "uniform", method="exact").statistic)
    if d >= 0.5 or (n <= 64 and n * d**2 > 4):
        exact = d >= 0.5
        tail = 2 * _smirnov_tail(d, n)
        reference_tail = 2 * float(special.smirnov(n, reference_d))
        law = (
            "Exact two-sided Kolmogorov law from two disjoint one-sided upper tails."
            if exact
            else "Miller far-tail approximation for the two-sided Kolmogorov law, twice the exact one-sided tail."
        )
    elif n <= 64:
        exact = True
        tail = _ks_tail(d, n)
        reference_tail = float(stats.kstwo.sf(reference_d, n))
        law = "Exact finite two-sided Kolmogorov law by uniform ordered-simplex volume."
    else:
        exact = False
        tail = _ks_asymptotic_tail(sqrt(n) * d)
        reference_tail = float(stats.kstwobign.sf(sqrt(n) * reference_d))
        law = "Asymptotic Kolmogorov law for sqrt(n) D; finite-sample error remains."
    return Calculation(
        statistic=d,
        p_value=tail,
        reference_statistic=reference_d,
        reference_p_value=reference_tail,
        derivation=[
            (
                "Probability integral transform",
                r"u_i=F_0(x_{(i)}),\quad G_n(u_i^-)=\frac{i-1}{n},\quad G_n(u_i)=\frac in",
            ),
            (
                "Maximal jumps on each side",
                r"D^+=\max_i\!\left(\frac in-u_i\right),\quad D^-=\max_i\!\left(u_i-\frac{i-1}{n}\right)",
            ),
            ("Two-sided distance", r"D_n=\max(D^+,D^-)"),
        ],
        law=law,
        calibration="exact" if exact else "asymptotic",
    )


def _ad_integral(u: list[float]) -> float:
    n = len(u)
    # Each interval has G_n=k/n. Terms with zero coefficients vanish at the endpoints.
    terms = []
    for k, (left, right) in enumerate(zip([0.0, *u], [*u, 1.0], strict=True)):
        lo, hi = k / n, 1 - k / n
        terms.append(
            (lo**2 * (log(right) - log(left)) if k else 0.0)
            + (hi**2 * (log1p(-left) - log1p(-right)) if k < n else 0.0)
            - (right - left)
        )
    return n * fsum(terms)


def _ad_limit(z: float, *, independent: bool = False) -> float:
    if independent:
        nodes, weights = special.roots_hermite(2048)
    coefficient = 1.0
    terms = []
    # Anderson-Darling's outer series as written by Marsaglia & Marsaglia (2004), §2.
    for j in range(24):
        odd = 4 * j + 1
        rate = odd**2 * pi**2 / (8 * z)
        leading = sqrt(2 * pi / rate) * exp(-rate)
        if j and leading * exp(z / 8) * odd / z < 1e-17:
            break
        if independent:
            quadrature = float(np.dot(weights, np.exp(z / (8 * (1 + nodes**2 / rate))))) / 2
        else:
            quadrature = integrate.quad(
                lambda y, rate=rate: exp(-(y**2) + z / (8 * (1 + y**2 / rate))),
                0,
                np.inf,
                epsabs=2e-13,
            )[0]
        terms.append(coefficient * odd * leading * quadrature / z)
        coefficient *= -(j + 0.5) / (j + 1)
    return min(1.0, max(0.0, 1 - fsum(terms)))


def _ad(q: HypothesisInput) -> Calculation:
    u = _uniform_values(q)
    if u[0] <= 0 or u[-1] >= 1 or len(set(u)) != len(u):
        raise InvalidCase(
            "The Anderson-Darling tail logs need distinct transformed values strictly between zero and one."
        )
    n = len(u)
    a2 = (
        -n
        - fsum(
            (2 * i + 1) * (log(left) + log1p(-right))
            for i, (left, right) in enumerate(zip(u, reversed(u), strict=True))
        )
        / n
    )
    reference_a2 = _ad_integral(u)
    derivation = [
        ("Uniform null scale", r"u_i=F_0(x_{(i)}),\qquad G_n(u)=k/n\quad(u_k<u<u_{k+1})"),
        (
            "Tail-weighted integrand on each interval",
            r"\frac{(G_n(u)-u)^2}{u(1-u)}=\frac{(k/n)^2}{u}+\frac{(1-k/n)^2}{1-u}-1",
        ),
        (
            "Collect adjoining logarithms",
            r"A^2=-n-\frac1n\sum_i(2i-1)\left[\log u_i+\log(1-u_{n+1-i})\right]",
        ),
    ]
    if n == 1:
        log_inside = min(0.0, log(4) - 1 - a2)
        return Calculation(
            statistic=a2,
            p_value=exp(log_inside) / (1 + sqrt(-expm1(log_inside))),
            reference_statistic=reference_a2,
            reference_p_value=2 * min(u[0], 1 - u[0]),
            derivation=[
                *derivation,
                ("Exact single-observation tail", r"p=1-\sqrt{1-4e^{-1-A^2}}"),
            ],
            law="Exact Uniform-transform tail for one observation.",
            calibration="exact",
        )
    supported_tail = 0 < a2 <= 12
    return Calculation(
        statistic=a2,
        p_value=_ad_limit(a2) if supported_tail else None,
        reference_statistic=reference_a2,
        reference_p_value=_ad_limit(reference_a2, independent=True) if supported_tail else None,
        derivation=derivation,
        law="Asymptotic fixed-CDF Anderson-Darling law (Brownian bridge weighted by 1/[u(1-u)]); no finite-sample correction."
        if supported_tail
        else (
            "Anderson-Darling statistic only because the calibrated limiting tail is outside the checked range."
        ),
        calibration="asymptotic" if supported_tail else "statistic_only",
    )


def _chi_tail(statistic: float, df: int) -> float:
    return float(special.gammaincc(df / 2, statistic / 2))


def _reference_chi_tail(statistic: float, df: int) -> float:
    with mp.workdps(45):
        return float(mp.gammainc(mp.mpf(df) / 2, mp.mpf(statistic) / 2, mp.inf, regularized=True))


def _chi_independence(q: HypothesisInput) -> Calculation:
    if (
        len(q.table) < 2
        or len(q.table[0]) < 2
        or any(len(row) != len(q.table[0]) for row in q.table)
    ):
        raise InvalidCase("Supply a rectangular table with at least two rows and two columns.")
    if any(value < 0 for row in q.table for value in row):
        raise InvalidCase("Contingency cells must contain nonnegative counts.")
    rows = [sum(row) for row in q.table]
    columns = [sum(column) for column in zip(*q.table, strict=True)]
    if min(*rows, *columns) <= 0:
        raise InvalidCase(
            "Remove unobserved categories before using the chi-squared independence approximation."
        )
    total = sum(rows)
    expected = [[row * column / total for column in columns] for row in rows]
    if min(min(row) for row in expected) < 5:
        raise InvalidCase(
            "At least one expected cell count is below five, outside this chi-squared approximation."
        )
    statistic = fsum(
        (observed - expected_cell) ** 2 / expected_cell
        for row, expected_row in zip(q.table, expected, strict=True)
        for observed, expected_cell in zip(row, expected_row, strict=True)
    )
    df = (len(rows) - 1) * (len(columns) - 1)
    reference = stats.chi2_contingency(q.table, correction=False)
    return Calculation(
        statistic=statistic,
        p_value=_chi_tail(statistic, df),
        reference_statistic=float(reference.statistic),
        reference_p_value=_reference_chi_tail(float(reference.statistic), df),
        derivation=[
            ("Fit the product of observed marginal proportions", r"E_{ij}=\frac{R_iC_j}{N}"),
            (
                "Squared standardized discrepancies",
                r"X^2=\sum_{ij}\frac{(O_{ij}-E_{ij})^2}{E_{ij}}",
            ),
            ("Remove the row and column constraints", r"\nu=rc-1-(r-1)-(c-1)=(r-1)(c-1)"),
        ],
        law="Asymptotic chi-square upper tail for table independence, without continuity correction.",
        calibration="asymptotic",
        degrees_of_freedom=[float(df)],
    )


def _chi(q: HypothesisInput) -> Calculation:
    if q.table:
        if q.samples or q.probabilities:
            raise InvalidCase(
                "Supply either a contingency table or observed category counts and fixed probabilities."
            )
        return _chi_independence(q)
    counts = _sample(q, 2, ordered=False)
    probabilities = q.probabilities
    if not all(value >= 0 and value == floor(value) for value in counts):
        raise InvalidCase("Observed categories must contain nonnegative whole counts.")
    if (
        len(probabilities) != len(counts)
        or min(probabilities) <= 0
        or not isclose(fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise InvalidCase(
            "Supply one positive, fixed probability per category, with probabilities summing to one."
        )
    total = fsum(counts)
    expected = [total * probability for probability in probabilities]
    if min(expected) < 5:
        raise InvalidCase(
            "At least one expected category count is below five, outside this chi-squared approximation."
        )
    statistic = fsum(
        (observed - exp_count) ** 2 / exp_count
        for observed, exp_count in zip(counts, expected, strict=True)
    )
    df = len(counts) - 1
    reference = stats.chisquare(counts, expected)
    return Calculation(
        statistic=statistic,
        p_value=_chi_tail(statistic, df),
        reference_statistic=float(reference.statistic),
        reference_p_value=_reference_chi_tail(float(reference.statistic), df),
        derivation=[
            ("Multinomial expectations", r"E_i=Np_i"),
            ("Squared standardized discrepancies", r"X^2=\sum_i\frac{(O_i-E_i)^2}{E_i}"),
            ("One fixed total constraint", r"\sum_i(O_i-E_i)=0\quad\Longrightarrow\quad \nu=k-1"),
        ],
        law="Asymptotic chi-square upper tail under fully specified category probabilities.",
        calibration="asymptotic",
        degrees_of_freedom=[float(df)],
    )


def _pearson_reference(x: list[float], y: list[float], df: int) -> tuple[float, float]:
    # Exact uncentered Gram minors preserve near-perfect correlation for the independent beta tail.
    a, b = list(map(Fraction, x)), list(map(Fraction, y))
    n = len(a)
    sx, sy = sum(a, Fraction(0)), sum(b, Fraction(0))
    aa = n * sum((value * value for value in a), Fraction(0)) - sx**2
    bb = n * sum((value * value for value in b), Fraction(0)) - sy**2
    ab = n * sum((left * right for left, right in zip(a, b, strict=True)), Fraction(0)) - sx * sy
    complement = 1 - ab**2 / (aa * bb)
    if not complement:
        raise InvalidCase(
            "The pairs are perfectly collinear, a probability-zero case under the continuous null."
        )
    with mp.workdps(45):
        argument = mp.mpf(complement.numerator) / complement.denominator
        p = float(mp.betainc(mp.mpf(df) / 2, mp.mpf("0.5"), 0, argument, regularized=True))
    return copysign(sqrt(float(ab**2 / (aa * bb))), float(ab)), p


def _near_collinear_t(x: list[float], y: list[float], df: int) -> float:
    # Recompute the residual projection with enough digits for finite floating-point input ranges.
    with mp.workdps(470):
        a, b = list(map(mp.mpf, x)), list(map(mp.mpf, y))
        ma, mb = mp.fsum(a) / len(a), mp.fsum(b) / len(b)
        a, b = [v - ma for v in a], [v - mb for v in b]
        slope = mp.fsum(left * right for left, right in zip(a, b, strict=True)) / mp.fsum(
            v**2 for v in a
        )
        residual = mp.sqrt(
            mp.fsum((right - slope * left) ** 2 for left, right in zip(a, b, strict=True))
        )
        return float(abs(slope) * mp.sqrt(df * mp.fsum(v**2 for v in a)) / residual)


def _pearson(q: HypothesisInput) -> Calculation:
    if len(q.samples) != 2 or len(q.samples[0]) != len(q.samples[1]) or len(q.samples[0]) < 3:
        raise InvalidCase("Supply at least three matched observations in two equally long samples.")
    x, y = q.samples
    xc, yc = _center(x), _center(y)
    x_norm, y_norm = hypot(*xc), hypot(*yc)
    if not x_norm or not y_norm:
        raise InvalidCase("Pearson correlation is undefined when either sample is constant.")
    unit_x = [value / x_norm for value in xc]
    unit_y = [value / y_norm for value in yc]
    r = min(1.0, max(-1.0, fsum(a * b for a, b in zip(unit_x, unit_y, strict=True))))
    df = len(x) - 2
    # Residual norm avoids subtracting two nearly equal variances near perfect correlation.
    residual_norm = hypot(*(b - r * a for a, b in zip(unit_x, unit_y, strict=True)))
    reference_r, reference_p = _pearson_reference(x, y, df)
    t = _near_collinear_t(x, y, df) if abs(r) > 0.99999 else abs(r) * sqrt(df) / residual_norm
    return Calculation(
        statistic=r,
        p_value=2 * float(special.stdtr(df, -t)),
        reference_statistic=reference_r,
        reference_p_value=reference_p,
        derivation=[
            ("Centered sample correlation", r"r=\frac{S_{xy}}{\sqrt{S_{xx} S_{yy}}}"),
            (
                "Regression slope and residual sum of squares",
                r"\hat\beta=\frac{S_{xy}}{S_{xx}},\qquad \mathrm{SSE}=S_{yy}(1-r^2)",
            ),
            (
                "Standardize the null slope",
                r"T=r\sqrt{\frac{n-2}{1-r^2}},\quad T\mid H_0\sim t_{n-2}",
            ),
        ],
        law="Exact two-sided Student t tail for zero correlation of iid bivariate Normal pairs.",
        calibration="exact",
        degrees_of_freedom=[float(df)],
    )


_TESTS = {
    "shapiro_wilk": _shapiro,
    "kolmogorov_smirnov": _ks,
    "anderson_darling": _ad,
    "chi_squared": _chi,
    "pearson": _pearson,
}


def run(q: HypothesisInput) -> Calculation:
    """Run the selected fit or correlation calculation."""
    return _TESTS[q.test or ""](q)
