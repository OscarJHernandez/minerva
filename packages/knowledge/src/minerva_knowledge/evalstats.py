"""Statistics for the evaluation harnesses: intervals, paired comparisons and power.

Standard library only, deterministic given a seed. Used by the agent benchmark reports
(`minerva_api.agent.evaluation`), the tutoring QA metrics and any retrieval benchmark.

What each function answers (see `docs/reliability/statistics.md`):

* `wilson`: an interval for a proportion of *independent* trials.
* `bootstrap_ci`: a seeded percentile interval for the mean of independent values.
* `cluster_bootstrap_ci`: the same when one case is run several times (or a conversation has several
  turns): whole cases are resampled, so repeats of a case are never treated as independent evidence.
* `mcnemar` / `sign_test`: exact test on discordant pairs of two single runs over the same cases.
* `paired_bootstrap`: paired difference of per-case pass rates (repeats averaged inside a case) with an
  interval from resampling cases.
* `min_detectable_difference`, `required_cases`: a normal-approximation power calculation.

Nothing here knows about Minerva; a pass rate is only a number between 0 and 1.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 20261213


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (0, 0 when n is 0)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact binomial (McNemar) p-value for discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail: float = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2 * tail)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 1]) of an already sorted sequence."""
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo))


def _interval(means: list[float], level: float) -> tuple[float, float]:
    means.sort()
    alpha = (1 - level) / 2
    return (_percentile(means, alpha), _percentile(means, 1 - alpha))


def bootstrap_ci(
    values: Sequence[float],
    *,
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of independent values (0, 0 when empty).

    A constant sample gives a zero-width interval; it says nothing about cases not drawn.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)  # noqa: S311 - seeded resampling, not security
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    return _interval(means, level)


def case_means(by_case: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Mean of each case's repeats (cases with no repeat are dropped)."""
    return {c: sum(v) / len(v) for c, v in by_case.items() if len(v) > 0}


def cluster_bootstrap_ci(
    by_case: Mapping[str, Sequence[float]],
    *,
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Interval for the mean pass rate when each case has repeats: cases are the resampling unit.

    The statistic is the mean over cases of the per-case mean, so a case with more repeats does not
    weigh more. Repeats shrink the within-case noise but cannot add cases: the interval stays as wide
    as the spread between cases allows.
    """
    means = case_means(by_case)
    ordered = [means[c] for c in sorted(means)]
    return bootstrap_ci(ordered, level=level, n_boot=n_boot, seed=seed)


@dataclass(frozen=True)
class McNemar:
    shared: int
    both: int  # passed on both sides
    neither: int
    gained: int  # passed in the new run only
    lost: int  # passed in the baseline only
    p_value: float
    verdict: str  # "better", "worse" or "no detectable difference"


def mcnemar(base: Mapping[str, bool], new: Mapping[str, bool], alpha: float = 0.05) -> McNemar:
    """Exact McNemar test on the cases present in both single runs."""
    shared = sorted(set(base) & set(new))
    gained = sum(1 for c in shared if new[c] and not base[c])
    lost = sum(1 for c in shared if base[c] and not new[c])
    both = sum(1 for c in shared if base[c] and new[c])
    p = sign_test(gained, lost)
    verdict = "no detectable difference"
    if p < alpha:
        verdict = "better" if gained > lost else "worse"
    return McNemar(len(shared), both, len(shared) - both - gained - lost, gained, lost, p, verdict)


@dataclass(frozen=True)
class PairedDiff:
    cases: int
    base_rate: float
    new_rate: float
    difference: float  # new - base, mean over shared cases of the per-case difference
    ci: tuple[float, float]
    verdict: str  # "better", "worse" or "no detectable difference"


def paired_bootstrap(
    base: Mapping[str, Sequence[float]],
    new: Mapping[str, Sequence[float]],
    *,
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> PairedDiff | None:
    """Paired difference of per-case pass rates on the shared cases, with a case-level bootstrap interval.

    Repeats are averaged inside a case first. The verdict is "better" or "worse" only when the interval
    excludes zero. None when no case is in both runs.
    """
    a, b = case_means(base), case_means(new)
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    diffs = [b[c] - a[c] for c in shared]
    lo, hi = bootstrap_ci(diffs, level=level, n_boot=n_boot, seed=seed)
    mean = sum(diffs) / len(diffs)
    verdict = "no detectable difference"
    if lo > 0:
        verdict = "better"
    elif hi < 0:
        verdict = "worse"
    return PairedDiff(
        cases=len(shared),
        base_rate=sum(a[c] for c in shared) / len(shared),
        new_rate=sum(b[c] for c in shared) / len(shared),
        difference=mean,
        ci=(lo, hi),
        verdict=verdict,
    )


def _z(alpha: float, power: float) -> float:
    nd = NormalDist()
    return nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)


def paired_sd(repeats: int, *, pass_rate: float = 0.8, between_sd: float = 0.1) -> float:
    """Standard deviation of one case's difference between two runs, under a stated model.

    Each side's per-case mean over `repeats` runs has binomial variance p(1-p)/repeats; the two sides
    add. `between_sd` is the spread of the true per-case effect (cases the change affects differently).
    The defaults describe a benchmark at about 80% with a modest case-to-case spread; they are
    assumptions, not measurements: replace them with the observed values of a real pair of runs.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    within = 2 * pass_rate * (1 - pass_rate) / repeats
    return math.sqrt(within + between_sd**2)


def min_detectable_difference(
    n_cases: int,
    repeats: int = 1,
    *,
    pass_rate: float = 0.8,
    between_sd: float = 0.1,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest true change in pass rate (absolute, 0..1) a paired comparison detects with the given power.

    Normal approximation: `(z_{1-alpha/2} + z_power) * sd / sqrt(n_cases)` with `sd` from `paired_sd`.
    """
    if n_cases < 1:
        raise ValueError("n_cases must be at least 1")
    return (
        _z(alpha, power)
        * paired_sd(repeats, pass_rate=pass_rate, between_sd=between_sd)
        / math.sqrt(n_cases)
    )


def required_cases(
    difference: float,
    repeats: int = 1,
    *,
    pass_rate: float = 0.8,
    between_sd: float = 0.1,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Cases needed to detect a change of `difference` (inverse of `min_detectable_difference`)."""
    if difference <= 0:
        raise ValueError("difference must be positive")
    sd = paired_sd(repeats, pass_rate=pass_rate, between_sd=between_sd)
    return math.ceil((_z(alpha, power) * sd / difference) ** 2)
