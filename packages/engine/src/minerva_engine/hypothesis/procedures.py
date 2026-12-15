"""Multiple-testing corrections, power and sample size, and confidence intervals (action != "test").

Everything is the user's: the p-values, alpha, the method, the standardised effect size, the target power,
the confidence level and the interval kind. Nothing has a default. Each result is shown only if a second
route that shares no code with the first agrees:

* Holm and Benjamini-Hochberg: the first route computes adjusted p-values (a running maximum or minimum
  over the sorted values) and rejects those at most alpha; the second is the textbook step loop written
  separately. Both are exact rationals (decimals and fractions are read exactly), so they must agree
  exactly on the rejected set.
* Power: SciPy (`norm`, `nct`, `t`) against mpmath written from the definition: the critical value is found
  by root finding on mpmath's regularised incomplete beta function (t) or `ncdf` (z), and the power is a
  quadrature at 20 digits of the normal density (z) or of the chi-square mixture
  T = (Z + lambda) / sqrt(V / nu) behind the noncentral t law (t). The noncentrality and the degrees of
  freedom are recomputed from the raw inputs by the second route.
* Sample size: the smallest n whose power is at least the target, found by search with SciPy, and then
  both n and n - 1 are evaluated by the mpmath route (n reaches the target, n - 1 does not).
* Confidence intervals: z and t by their closed forms, Wilson by its closed form, Clopper-Pearson by
  beta quantiles; each endpoint is checked by inverting the test it comes from in mpmath (the z or t
  p-value of the endpoint equals alpha, the Wilson score statistic equals the critical value, the exact
  binomial tail at the endpoint equals alpha / 2).

Numerical agreement is evidence, not a proof. Premises (normal errors, independence, a common standard
deviation, valid p-values) are listed and are the user's to confirm.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import mpmath as mp
import numpy as np
from scipy import stats

from ..field_report import FieldToolCheck, FieldToolRow
from ..notation.models import InputCode, InputDiagnostic
from .common import HypothesisInput, HypothesisResult, InvalidCase

DPS = 30
QUAD_DPS = 20
TOL = 1e-8  # relative agreement of SciPy with the mpmath route
MAX_N = 1_000_000
MAX_CP_TRIALS = 5000

CONDITIONS = {
    "holm": "Each p-value is valid (stochastically at least uniform under its own true null). Holm's step-down procedure controls the familywise error rate at alpha under any dependence between the p-values.",
    "benjamini_hochberg": "Each p-value is valid. The Benjamini-Hochberg step-up procedure controls the false discovery rate at alpha times the share of true nulls when the p-values are independent or positively dependent (PRDS); that dependence is the user's premise and is not checked.",
    "power": "Normal observations, independent, with a common standard deviation (two samples) that is known (z) or estimated from the data (t). The standardised effect size is the user's number and is treated as the true effect.",
    "mean": "Independent observations from a Normal population (t: unknown standard deviation; z: the known standard deviation the user gives).",
    "proportion": "A fixed number of independent Bernoulli trials with a common success probability.",
}


def _read(text: str, what: str) -> Fraction:
    from ..numeric import compute

    try:
        return compute.read_number(text, what)
    except Exception as exc:  # NumericRefusal: the message says what is wrong
        raise InvalidCase(f"{what}: {exc}") from exc


def _unit(text: str | None, what: str) -> Fraction:
    if text is None:
        raise InvalidCase(f"Give {what}: it is the user's choice and has no default.")
    value = _read(text, what)
    if not 0 < value < 1:
        raise InvalidCase(f"{what} must be strictly between 0 and 1.")
    return value


def _fmt(x: float | Fraction | mp.mpf) -> str:
    return f"{float(x):.10g}"


def _frac_latex(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    sign = "-" if value < 0 else ""
    return rf"{sign}\frac{{{abs(value.numerator)}}}{{{value.denominator}}}={_fmt(value)}"


def _need[T](value: T | None) -> T:
    """The value of a field `_allowed` has already shown to be given."""
    if value is None:
        raise InvalidCase("A required input is missing.")
    return value


def _allowed(q: HypothesisInput, names: set[str]) -> None:
    base = {"action", "assumptions_confirmed"}
    extra = [
        key
        for key, value in q.model_dump().items()
        if key not in names | base and value is not None and value != []
    ]
    if extra:
        raise InvalidCase("This action does not use " + ", ".join(sorted(extra)) + ".")
    missing = [n for n in sorted(names) if getattr(q, n) in (None, [])]
    if missing:
        raise InvalidCase(
            "Give " + ", ".join(missing) + ": each is the user's choice and has no default."
        )


# ------------------------------------------------------------------------------ multiple testing


def _holm_adjusted(p: list[Fraction]) -> list[Fraction]:
    """Holm adjusted p-values: min(1, max_{j <= i} (m - j + 1) p_(j)), in the original order."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    out = [Fraction(0)] * m
    running = Fraction(0)
    for rank, i in enumerate(order):
        running = max(running, min(Fraction(1), (m - rank) * p[i]))
        out[i] = running
    return out


def _bh_adjusted(p: list[Fraction]) -> list[Fraction]:
    """Benjamini-Hochberg adjusted p-values: min_{j >= i} min(1, m p_(j) / j), in the original order."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    out = [Fraction(0)] * m
    running = Fraction(1)
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, min(Fraction(1), m * p[i] / (rank + 1)))
        out[i] = running
    return out


def _holm_loop(p: list[Fraction], alpha: Fraction) -> set[int]:
    """The step-down procedure as written in the textbook: test the smallest remaining p-value against
    alpha / (number of hypotheses still in play) and stop at the first failure."""
    remaining = list(range(len(p)))
    rejected: set[int] = set()
    while remaining:
        smallest = min(remaining, key=lambda i: (p[i], i))
        if p[smallest] <= alpha / len(remaining):
            rejected.add(smallest)
            remaining.remove(smallest)
        else:
            break
    return rejected


def _bh_loop(p: list[Fraction], alpha: Fraction) -> set[int]:
    """The step-up procedure: scan from the largest p-value down for the first k with p_(k) <= k alpha / m."""
    m = len(p)
    order = sorted(range(m), key=lambda i: (p[i], i))
    for k in range(m, 0, -1):
        if p[order[k - 1]] <= Fraction(k) * alpha / m:
            return set(order[:k])
    return set()


def _multiple_testing(q: HypothesisInput) -> HypothesisResult:
    _allowed(q, {"p_values", "alpha", "method"})
    method = _need(q.method)
    p = [_read(t, f"p-value {i + 1}") for i, t in enumerate(q.p_values)]
    if any(not 0 <= v <= 1 for v in p):
        raise InvalidCase("Every p-value must be between 0 and 1.")
    alpha = _unit(q.alpha, "alpha")
    adjust = _holm_adjusted if method == "holm" else _bh_adjusted
    loop = _holm_loop if method == "holm" else _bh_loop
    adjusted = adjust(p)
    rejected = {i for i, a in enumerate(adjusted) if a <= alpha}
    reference = loop(p, alpha)
    ok = rejected == reference
    name = "Holm" if method == "holm" else "Benjamini-Hochberg"
    conditions = [CONDITIONS[method]]
    if not ok:
        return HypothesisResult(
            action=q.action,
            status="not_verified",
            reason="verification_failed",
            message="The independent step loop did not confirm the rejected set; nothing is shown.",
            conditions=conditions,
        )
    rows = [
        FieldToolRow(
            label=f"{name} adjusted p-value of hypothesis {i + 1} (p = {_fmt(p[i])})",
            latex=rf"\tilde p_{{{i + 1}}}={_frac_latex(adjusted[i])}",
            condition="rejected" if i in rejected else "not rejected",
        )
        for i in range(len(p))
    ]
    rows.append(
        FieldToolRow(
            label=f"Rejected at alpha = {q.alpha}",
            latex=r"\{"
            + ",".join(str(i + 1) for i in sorted(rejected))
            + r"\}"
            + rf"\ (m={len(p)},\ {len(rejected)}\ \text{{rejected}})",
        )
    )
    control = "familywise error rate" if method == "holm" else "false discovery rate"
    return HypothesisResult(
        action=q.action,
        status="ok",
        law=f"{name} procedure at alpha = {q.alpha} on {len(p)} p-values: controls the {control} "
        "under the premise listed (not checked).",
        rows=rows,
        conditions=conditions,
        checks=[
            FieldToolCheck(
                name="Exact agreement of the adjusted-p-value rule with a separately written step loop",
                passed=True,
            )
        ],
        message=f"{name} procedure, exact rational arithmetic; the p-values are the user's and are "
        "not checked to be valid.",
    )


# ------------------------------------------------------------------------------ power (SciPy)


def _noncentrality(design: str, effect: float, n: int) -> float:
    return effect * math.sqrt(n) if design == "one_sample" else effect * math.sqrt(n / 2)


def _degrees_of_freedom(design: str, n: int) -> int:
    return n - 1 if design == "one_sample" else 2 * (n - 1)


def _z_critical(alpha: float, tails: str) -> float:
    return float(stats.norm.isf(alpha / 2 if tails == "two_sided" else alpha))


def _t_critical(alpha: float, tails: str, df: int) -> float:
    return float(stats.t.isf(alpha / 2 if tails == "two_sided" else alpha, df))


def _power_z(design: str, tails: str, effect: float, alpha: float, n: int) -> float:
    lam = _noncentrality(design, effect, n)
    zc = _z_critical(alpha, tails)
    upper = float(stats.norm.sf(zc - lam))
    return upper + float(stats.norm.cdf(-zc - lam)) if tails == "two_sided" else upper


def _power_t(design: str, tails: str, effect: float, alpha: float, n: int) -> float:
    lam = _noncentrality(design, effect, n)
    df = _degrees_of_freedom(design, n)
    tc = _t_critical(alpha, tails, df)
    upper = float(stats.nct.sf(tc, df, lam))
    return upper + float(stats.nct.cdf(-tc, df, lam)) if tails == "two_sided" else upper


def _power(family: str, design: str, tails: str, effect: float, alpha: float, n: int) -> float:
    fn = _power_z if family == "z" else _power_t
    return fn(design, tails, effect, alpha, n)


# ------------------------------------------------------------------------------ power (mpmath)


def _mp_t_tail(t2: mp.mpf, df: int) -> mp.mpf:
    """P(|T| > t) for T ~ t_df by the regularised incomplete beta function."""
    return mp.betainc(mp.mpf(df) / 2, mp.mpf(1) / 2, 0, df / (df + t2), regularized=True)


def _mp_power(
    family: str, design: str, tails: str, effect: Fraction, alpha: Fraction, n: int
) -> mp.mpf:
    """The power from the definition, written without SciPy and without the helpers above."""
    with mp.workdps(QUAD_DPS):
        delta = mp.mpf(effect.numerator) / effect.denominator
        a = mp.mpf(alpha.numerator) / alpha.denominator
        lam = delta * mp.sqrt(n) if design == "one_sample" else delta * mp.sqrt(mp.mpf(n) / 2)
        two = tails == "two_sided"
        if family == "z":
            target = a / 2 if two else a
            zc = mp.findroot(lambda x: mp.ncdf(-x) - target, mp.mpf(2))

            def density(x: mp.mpf) -> mp.mpf:
                return mp.npdf(x - lam)

            total = mp.quad(density, [zc, mp.inf])
            if two:
                total += mp.quad(density, [-mp.inf, -zc])
            return total
        nu = n - 1 if design == "one_sample" else 2 * (n - 1)
        tail_target = a if two else 2 * a  # P(|T| > t) = 2 P(T > t)
        tc = mp.findroot(
            lambda x: _mp_t_tail(x * x, nu) - tail_target,
            (mp.mpf(0), mp.mpf(10) ** 9),
            solver="illinois",
        )
        log_const = -(mp.mpf(nu) / 2) * mp.log(2) - mp.loggamma(mp.mpf(nu) / 2)

        def chi(v: mp.mpf) -> mp.mpf:
            return mp.exp(log_const + (mp.mpf(nu) / 2 - 1) * mp.log(v) - v / 2)

        def gap(v: mp.mpf) -> mp.mpf:
            s = tc * mp.sqrt(v / nu)
            value = mp.ncdf(-(s - lam))
            if two:
                value += mp.ncdf(-s - lam)
            return chi(v) * value

        points = [0, nu / 4, nu, 3 * nu, 10 * nu + 50, 100 * nu + 500, mp.inf]
        return mp.quad(gap, [mp.mpf(v) for v in points])


def _check_power(
    family: str, design: str, tails: str, effect: Fraction, alpha: Fraction, n: int, value: float
) -> bool:
    ref = _mp_power(family, design, tails, effect, alpha, n)
    return bool(abs(ref - value) <= TOL * max(abs(ref), mp.mpf("1e-12")))


def _power_input(q: HypothesisInput, *, need_n: bool) -> tuple[Fraction, Fraction, int | None]:
    effect = _read(q.effect_size or "", "the effect size")
    alpha = _unit(q.alpha, "alpha")
    n = q.sample_size
    if need_n:
        if n is None:
            raise InvalidCase("Give sample_size (observations per group): it has no default.")
        if q.family == "t" and (n < 2):
            raise InvalidCase("A t-test needs at least two observations per group.")
        if q.family == "z" and n < 1:
            raise InvalidCase("Give at least one observation.")
    return effect, alpha, n


def _power_action(q: HypothesisInput) -> HypothesisResult:
    _allowed(q, {"family", "design", "tails", "effect_size", "alpha", "sample_size"})
    family, design, tails = _need(q.family), _need(q.design), _need(q.tails)
    effect, alpha, n = _power_input(q, need_n=True)
    n = _need(n)
    if n > MAX_N:
        raise InvalidCase(f"At most {MAX_N} observations per group.")
    value = _power(family, design, tails, float(effect), float(alpha), n)
    conditions = [CONDITIONS["power"]]
    if not _check_power(family, design, tails, effect, alpha, n, value):
        return _failed(conditions)
    return _power_report(q, value, n, conditions)


def _power_report(
    q: HypothesisInput,
    value: float,
    n: int,
    conditions: list[str],
    extra: list[FieldToolRow] | None = None,
) -> HypothesisResult:
    family, design, tails = _need(q.family), _need(q.design), _need(q.tails)
    lam = _noncentrality(design, float(_read(q.effect_size or "", "effect")), n)
    df = _degrees_of_freedom(design, n)
    kind = "Z" if family == "z" else "t"
    rows = [
        FieldToolRow(
            label="Noncentrality",
            latex=rf"\lambda={_fmt(lam)}"
            + (r"=\delta\sqrt{n}" if design == "one_sample" else r"=\delta\sqrt{n/2}"),
        ),
        FieldToolRow(label="Power", latex=rf"1-\beta={_fmt(value)}"),
        *(extra or []),
    ]
    if family == "t":
        rows.insert(1, FieldToolRow(label="Degrees of freedom", latex=rf"\nu={df}"))
    return HypothesisResult(
        action=q.action,
        status="ok",
        law=f"Power of the {tails.replace('_', '-')} {design.replace('_', '-')} {kind}-test at "
        f"alpha = {q.alpha}, standardised effect {q.effect_size}, n = {n}"
        + (" per group" if design == "two_sample" else "")
        + (
            f": the statistic is Normal({_fmt(lam)}, 1) under the alternative"
            if family == "z"
            else f": the statistic is noncentral t with {df} d.f. and noncentrality {_fmt(lam)}"
        )
        + ".",
        rows=rows,
        conditions=conditions,
        checks=[
            FieldToolCheck(
                name="Agreement (relative 1e-8) with mpmath: critical value by root finding on the "
                + ("normal CDF" if family == "z" else "regularised incomplete beta function")
                + ", power by quadrature of "
                + (
                    "the normal density"
                    if family == "z"
                    else "the chi-square mixture behind the noncentral t law"
                ),
                passed=True,
            )
        ],
        message="Numerically checked; the effect size is the user's and is taken as the true effect.",
    )


def _sample_size_action(q: HypothesisInput) -> HypothesisResult:
    _allowed(q, {"family", "design", "tails", "effect_size", "alpha", "target_power"})
    family, design, tails = _need(q.family), _need(q.design), _need(q.tails)
    effect, alpha, _ = _power_input(q, need_n=False)
    target = _unit(q.target_power, "the target power")
    if effect == 0:
        raise InvalidCase("A zero effect cannot reach a power above alpha at any sample size.")
    if tails == "one_sided" and effect < 0:
        raise InvalidCase(
            "The effect lies opposite to the one-sided alternative: no sample size works."
        )
    if tails == "two_sided" and effect < 0:
        effect = -effect
    if target <= alpha and tails == "one_sided":
        raise InvalidCase("The target power must exceed alpha.")
    e, a, t = float(effect), float(alpha), float(target)
    lo = 2 if family == "t" else 1

    def reaches(n: int) -> bool:
        return _power(family, design, tails, e, a, n) >= t

    if reaches(lo):
        n = lo
    else:
        hi = lo * 2
        while not reaches(hi):
            hi *= 2
            if hi > MAX_N:
                raise InvalidCase(f"More than {MAX_N} observations per group would be needed.")
        low = hi // 2
        while (
            hi - low > 1
        ):  # power increases with n: bisect for the first n that reaches the target
            mid = (low + hi) // 2
            low, hi = (low, mid) if reaches(mid) else (mid, hi)
        n = hi
    conditions = [CONDITIONS["power"]]
    at = _power(family, design, tails, e, a, n)
    below = _power(family, design, tails, e, a, n - 1) if n > lo else None
    ref_at = _mp_power(family, design, tails, effect, alpha, n)
    ok = (
        bool(ref_at >= mp.mpf(target.numerator) / target.denominator)
        and abs(ref_at - at) <= TOL * ref_at
    )
    if n > lo:
        ref_below = _mp_power(family, design, tails, effect, alpha, n - 1)
        ok = ok and bool(ref_below < mp.mpf(target.numerator) / target.denominator)
    if not ok:
        return _failed(conditions)
    rows = [
        FieldToolRow(
            label="Smallest sufficient n" + (" per group" if design == "two_sample" else ""),
            latex=rf"n={n}",
        ),
        FieldToolRow(label=f"Power at n = {n}", latex=rf"1-\beta={_fmt(at)}"),
    ]
    if below is not None:
        rows.append(FieldToolRow(label=f"Power at n = {n - 1}", latex=rf"1-\beta={_fmt(below)}"))
    report = _power_report(q, at, n, conditions)
    report.rows = [rows[0], *report.rows, *rows[2:]]
    report.law = f"Smallest n reaching power {q.target_power}: " + (report.law or "")
    report.checks = [
        FieldToolCheck(
            name=f"mpmath power at n = {n} reaches the target"
            + (
                f" and at n = {n - 1} does not"
                if below is not None
                else f" (n = {n} is the minimum allowed)"
            ),
            passed=True,
        )
    ]
    return report


def _failed(conditions: list[str]) -> HypothesisResult:
    return HypothesisResult(
        status="not_verified",
        reason="verification_failed",
        message="The independent mpmath calculation did not confirm the result; nothing is shown.",
        conditions=conditions,
    )


# ------------------------------------------------------------------------------ intervals


def _mp(x: float | Fraction | int) -> mp.mpf:
    if isinstance(x, Fraction):
        return mp.mpf(x.numerator) / x.denominator
    return mp.mpf(x)


def _mp_z_critical(alpha: Fraction) -> mp.mpf:
    return mp.findroot(lambda x: mp.ncdf(-x) - _mp(alpha) / 2, mp.mpf(2))


def _interval_mean(q: HypothesisInput) -> HypothesisResult:
    _allowed(
        q, {"interval", "level", "samples"} | ({"known_sd"} if q.interval == "mean_z" else set())
    )
    level = _unit(q.level, "the confidence level")
    alpha = 1 - level
    if len(q.samples) != 1:
        raise InvalidCase("Give exactly one sample.")
    data = q.samples[0]
    n = len(data)
    mean = math.fsum(data) / n
    if q.interval == "mean_z":
        if q.known_sd is None or q.known_sd <= 0:
            raise InvalidCase("Give the known population standard deviation (positive).")
        scale = q.known_sd / math.sqrt(n)
        crit = float(stats.norm.isf(float(alpha) / 2))
    else:
        if n < 2:
            raise InvalidCase("A t interval needs at least two observations.")
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in data) / (n - 1))
        if sd == 0:
            raise InvalidCase("All observations are equal: the sample standard deviation is zero.")
        scale = sd / math.sqrt(n)
        crit = float(stats.t.isf(float(alpha) / 2, n - 1))
    lo, hi = mean - crit * scale, mean + crit * scale
    # invert the test in mpmath: the two-sided p-value of H0: mu = endpoint must be alpha
    ok = True
    with mp.workdps(DPS):
        mdata = [mp.mpf(v) for v in data]
        m_mean = mp.fsum(mdata) / n
        if q.interval == "mean_z":
            m_scale = mp.mpf(q.known_sd or 0) / mp.sqrt(n)
        else:
            m_scale = mp.sqrt(mp.fsum((v - m_mean) ** 2 for v in mdata) / (n - 1)) / mp.sqrt(n)
        for end in (lo, hi):
            stat = (m_mean - mp.mpf(end)) / m_scale
            p = (
                2 * mp.ncdf(-abs(stat))
                if q.interval == "mean_z"
                else _mp_t_tail(stat * stat, n - 1)
            )
            ok = ok and abs(p - _mp(alpha)) <= mp.mpf("1e-8") * _mp(alpha)
    conditions = [CONDITIONS["mean"]]
    if not ok:
        return _failed(conditions)
    kind = "Z" if q.interval == "mean_z" else "t"
    return HypothesisResult(
        action=q.action,
        status="ok",
        law=f"{kind} interval for a mean at level {q.level}: mean +/- critical value x standard error "
        f"(n = {n}).",
        rows=[
            FieldToolRow(label="Sample mean", latex=rf"\bar x={_fmt(mean)}"),
            FieldToolRow(label="Critical value", latex=rf"c={_fmt(crit)}"),
            FieldToolRow(label="Confidence interval", latex=rf"[{_fmt(lo)},\ {_fmt(hi)}]"),
        ],
        conditions=conditions,
        checks=[
            FieldToolCheck(
                name="Each endpoint inverts the two-sided test: its p-value in mpmath equals 1 - level",
                passed=True,
            )
        ],
        message="Numerically checked interval; coverage holds under the premise listed.",
    )


def _interval_proportion(q: HypothesisInput) -> HypothesisResult:
    _allowed(q, {"interval", "level", "successes", "trials"})
    level = _unit(q.level, "the confidence level")
    alpha = 1 - level
    x, n = q.successes, q.trials
    x, n = _need(x), _need(n)
    if n < 1 or x > n:
        raise InvalidCase("Give 0 <= successes <= trials with at least one trial.")
    a = float(alpha)
    conditions = [CONDITIONS["proportion"]]
    phat = x / n
    with mp.workdps(DPS):
        if q.interval == "wilson":
            z = float(stats.norm.isf(a / 2))
            centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
            half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            lo, hi = max(0.0, centre - half), min(1.0, centre + half)
            zc = _mp_z_critical(alpha)
            ok = True
            for end, boundary in ((lo, x == 0), (hi, x == n)):
                if boundary:
                    ok = ok and abs(end - (0.0 if end < 0.5 else 1.0)) < 1e-12
                    continue
                p0 = mp.mpf(end)
                score = abs(mp.mpf(x) / n - p0) / mp.sqrt(p0 * (1 - p0) / n)
                ok = ok and abs(score - zc) <= mp.mpf("1e-8") * zc
            check = "Each interior endpoint inverts the score test: its score statistic in mpmath equals the critical value"
        else:
            if n > MAX_CP_TRIALS:
                raise InvalidCase(
                    f"Clopper-Pearson is checked by exact summation: at most {MAX_CP_TRIALS} trials."
                )
            lo = 0.0 if x == 0 else float(stats.beta.ppf(a / 2, x, n - x + 1))
            hi = 1.0 if x == n else float(stats.beta.isf(a / 2, x + 1, n - x))

            def upper_tail(p: mp.mpf) -> mp.mpf:  # P(X >= x)
                return mp.fsum(
                    mp.binomial(n, k) * p**k * (1 - p) ** (n - k) for k in range(x, n + 1)
                )

            def lower_tail(p: mp.mpf) -> mp.mpf:  # P(X <= x)
                return mp.fsum(
                    mp.binomial(n, k) * p**k * (1 - p) ** (n - k) for k in range(0, x + 1)
                )

            half_alpha = _mp(alpha) / 2
            ok = True
            if x > 0:
                ok = ok and abs(upper_tail(mp.mpf(lo)) - half_alpha) <= mp.mpf("1e-8") * half_alpha
            if x < n:
                ok = ok and abs(lower_tail(mp.mpf(hi)) - half_alpha) <= mp.mpf("1e-8") * half_alpha
            check = "Each endpoint inverts the exact binomial test: the exact tail sum in mpmath equals (1 - level) / 2"
    if not ok:
        return _failed(conditions)
    name = "Wilson score" if q.interval == "wilson" else "Clopper-Pearson"
    return HypothesisResult(
        action=q.action,
        status="ok",
        law=f"{name} interval for a binomial proportion at level {q.level}: {x} successes in {n} trials.",
        rows=[
            FieldToolRow(label="Sample proportion", latex=rf"\hat p={_fmt(phat)}"),
            FieldToolRow(label=f"{name} interval", latex=rf"[{_fmt(lo)},\ {_fmt(hi)}]"),
        ],
        conditions=conditions,
        checks=[FieldToolCheck(name=check, passed=True)],
        message="Numerically checked interval; Clopper-Pearson is conservative and Wilson is approximate"
        " in coverage.",
    )


def _confidence_interval(q: HypothesisInput) -> HypothesisResult:
    if q.interval is None:
        raise InvalidCase("Name the interval (mean_z, mean_t, wilson or clopper_pearson).")
    if q.interval in {"mean_z", "mean_t"}:
        return _interval_mean(q)
    return _interval_proportion(q)


# ------------------------------------------------------------------------------ entry point

_ACTIONS: dict[str, Callable[[HypothesisInput], HypothesisResult]] = {
    "multiple_testing": _multiple_testing,
    "power": _power_action,
    "sample_size": _sample_size_action,
    "confidence_interval": _confidence_interval,
}


def run(q: HypothesisInput) -> HypothesisResult:
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = _ACTIONS[q.action](q)
    except InvalidCase as exc:
        return HypothesisResult(
            action=q.action,
            status="conditions_not_satisfied",
            reason="invalid_test_input",
            message=str(exc),
            diagnostic=InputDiagnostic(code=InputCode.HYPOTHESIS_INPUT, recoverable=True),
        )
    except (ArithmeticError, ValueError, mp.libmp.NoConvergence):
        return HypothesisResult(
            action=q.action,
            status="not_verified",
            reason="numerical_failure",
            message="The numerical calculation could not establish a finite result.",
        )
    result.action = q.action
    return result
