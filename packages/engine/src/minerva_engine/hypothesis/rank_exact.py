"""Finite rank tests and exact conditional tests, independently checked with SciPy."""

from __future__ import annotations

import itertools as it
import math
from collections.abc import Callable, Iterator
from fractions import Fraction

import numpy as np
from scipy import stats

from .common import Calculation, HypothesisInput, InvalidCase

_MAX_ASSIGNMENTS = 8192
_MAX_EXACT_COUNT = 1024


def _ranks(values: list[float]) -> tuple[list[int], int]:
    """Twice each midrank, with the sum of t^3-t for tie group sizes t."""
    doubled = [0] * len(values)
    tied = 0
    start = 0
    for _, group in it.groupby(
        sorted(range(len(values)), key=values.__getitem__), values.__getitem__
    ):
        indices = list(group)
        size = len(indices)
        doubled_rank = 2 * start + size + 1
        for index in indices:
            doubled[index] = doubled_rank
        tied += size**3 - size
        start += size
    return doubled, tied


def _check_samples(
    q: HypothesisInput, minimum: int, maximum: int | None = None
) -> list[list[float]]:
    samples = q.samples or []
    if len(samples) < minimum or (maximum is not None and len(samples) > maximum):
        raise InvalidCase("Give the required number of nonempty samples.")
    if any(not sample or any(not math.isfinite(value) for value in sample) for sample in samples):
        raise InvalidCase("Each sample must contain finite values.")
    return samples


def _independent_samples(q: HypothesisInput, max_groups: int | None = None) -> list[list[float]]:
    samples = _check_samples(q, 2, max_groups)
    if any(len(sample) < 2 for sample in samples):
        raise InvalidCase(
            "This finite test requires at least two observations in each independent sample."
        )
    return samples


def _permutation_reference(
    samples: list[list[float]], statistic: Callable[..., np.ndarray], design: str = "independent"
) -> float:
    return float(
        stats.permutation_test(
            samples,
            statistic,
            permutation_type=design,
            alternative="greater",
            vectorized=True,
            n_resamples=np.inf,
            batch=128,
            axis=-1,
        ).pvalue
    )


def _tail(hits: int, total: int) -> list[tuple[str, str]]:
    return [("Inclusive permutation tail", rf"p=\frac{{{hits}}}{{{total}}}")]


def _mann_whitney(q: HypothesisInput) -> Calculation:
    a, b = _independent_samples(q, 2)
    na, nb = len(a), len(b)
    n = na + nb
    ranks, tied = _ranks(a + b)
    pooled = math.comb(n, na)
    total_a = sum(ranks[:na])
    u = (total_a - na * (na + 1)) / 2
    centre = na * (n + 1)
    derivation = [
        ("First sample midrank sum", rf"R_1={total_a / 2:g}"),
        ("Rank sum to U", rf"U_1=R_1-\frac{{n_1(n_1+1)}}{{2}}={u:g},\quad U_2={na * nb - u:g}"),
    ]
    if pooled <= _MAX_ASSIGNMENTS:

        def score(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
            joint = stats.rankdata(np.concatenate((x, y), axis=axis), axis=axis)
            return np.asarray(np.abs(np.sum(joint[..., :na], axis=axis) - centre / 2))

        cutoff = abs(total_a - centre)
        hits = sum(abs(sum(group) - centre) >= cutoff for group in it.combinations(ranks, na))
        return Calculation(
            u,
            hits / pooled,
            float(np.sum(stats.rankdata(a + b)[:na]) - na * (na + 1) / 2),
            _permutation_reference([a, b], score),
            derivation + _tail(hits, pooled),
            "Uniform fixed-size label assignments; two-sided absolute deviation from n1*n2/2, including ties.",
            "exact",
        )
    variance = na * nb * (n + 1 - tied / (n * (n - 1))) / 12
    if variance <= 0:
        raise InvalidCase(
            "All pooled measurements tie, so the standardized rank statistic is undefined."
        )
    z = max(0.0, abs(u - na * nb / 2) - 0.5) / math.sqrt(variance)
    reference = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    return Calculation(
        u,
        math.erfc(z / math.sqrt(2)),
        float(reference.statistic),
        float(reference.pvalue),
        [
            *derivation,
            ("Tie-adjusted null variance", rf"\mathrm{{Var}}_0(U_1)={variance:.12g}"),
            (
                "Continuity-corrected distance",
                rf"z=\frac{{\max(0,|U_1-n_1n_2/2|-1/2)}}{{\sqrt{{\mathrm{{Var}}_0(U_1)}}}}={z:.12g}",
            ),
        ],
        "Tie-adjusted normal approximation with a half-unit continuity correction, two-sided.",
        "asymptotic",
    )


def _wilcoxon(q: HypothesisInput) -> Calculation:
    samples = _check_samples(q, 1, 2)
    if len(samples) == 2 and len(samples[0]) != len(samples[1]):
        raise InvalidCase("Give equal-length paired samples.")
    differences = (
        samples[0] if len(samples) == 1 else [a - b for a, b in zip(*samples, strict=True)]
    )
    shift = q.null_value if q.null_value is not None else 0.0
    differences = [value - shift for value in differences]
    if not all(map(math.isfinite, differences)):
        raise InvalidCase("The differences must be finite.")
    retained = [d for d in differences if d != 0]
    n = len(retained)
    if n == 0:
        raise InvalidCase("Every paired difference is zero, so no signed ranks remain.")
    ranks, _ = _ranks([abs(d) for d in retained])
    plus = sum(rank for rank, d in zip(ranks, retained, strict=True) if d > 0)
    total = sum(ranks)
    w = min(plus, total - plus) / 2
    derivation = [
        (
            "Center at null shift and drop zeros",
            rf"d_0={shift:g},\quad m={n},\quad n_0={len(differences) - n}",
        ),
        (
            "Positive and negative midrank sums",
            rf"W^+={plus / 2:g},\quad W^-={(total - plus) / 2:g},\quad W={w:g}",
        ),
    ]
    assignments = 2**n
    if assignments <= _MAX_ASSIGNMENTS:

        def score(d: np.ndarray, axis: int) -> np.ndarray:
            ranks_numeric = stats.rankdata(np.abs(d), axis=axis)
            return np.asarray(np.abs(np.sum(np.sign(d) * ranks_numeric, axis=axis)))

        numeric = np.asarray(retained)
        ranks_numeric = stats.rankdata(np.abs(numeric))
        ref_plus = float(np.sum(ranks_numeric[numeric > 0]))
        ref_minus = float(np.sum(ranks_numeric[numeric < 0]))
        target = abs(2 * plus - total)
        hits = sum(
            abs(sum(s * r for s, r in zip(signs, ranks, strict=True))) >= target
            for signs in it.product((-1, 1), repeat=n)
        )
        if n == 1:
            both_signs = score(np.stack((numeric, -numeric)), axis=-1)
            ref_p = float(np.mean(both_signs >= score(numeric, axis=-1)))
        else:
            ref_p = _permutation_reference([retained], score, "samples")
        return Calculation(
            w,
            hits / assignments,
            min(ref_plus, ref_minus),
            ref_p,
            derivation + _tail(hits, assignments),
            "Uniform sign flips of the retained paired differences; two-sided absolute signed-rank tail.",
            "exact",
        )
    reference = stats.wilcoxon(
        retained, method="asymptotic", correction=False, zero_method="wilcox"
    )
    variance = sum(rank**2 for rank in ranks) / 16
    z = abs(plus / 2 - total / 4) / math.sqrt(variance)
    return Calculation(
        w,
        math.erfc(z / math.sqrt(2)),
        float(reference.statistic),
        float(reference.pvalue),
        [
            *derivation,
            (
                "Variance of positive ranks from independent fair signs",
                rf"\frac14\sum_i R_i^2={variance:.12g}",
            ),
            ("Standardized absolute distance", rf"|z|={z:.12g}"),
        ],
        "Tie-adjusted normal approximation after discarding zeros, without continuity correction.",
        "asymptotic",
    )


def _group_sums(values: tuple[int, ...], sizes: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if len(sizes) == 1:
        yield (sum(values),)
        return
    for group in it.combinations(range(len(values)), sizes[0]):
        selected = set(group)
        remainder = tuple(x for i, x in enumerate(values) if i not in selected)
        group_sum = sum(values[i] for i in group)
        for sums in _group_sums(remainder, sizes[1:]):
            yield (group_sum, *sums)


def _rank_total_row(label: str, sums: tuple[int, ...] | list[int]) -> tuple[str, str]:
    shown = ", ".join(f"{r / 2:g}" for r in sums)
    return label, rf"\left({shown}\right)"


def _kruskal_wallis(q: HypothesisInput) -> Calculation:
    samples = _independent_samples(q)
    sizes = tuple(map(len, samples))
    n, k = sum(sizes), len(sizes)
    ranks, tied = _ranks([x for row in samples for x in row])
    correction = 1 - tied / (n**3 - n)
    if correction <= 0:
        raise InvalidCase("All pooled observations tie, so the rank variance is zero.")
    boundaries = list(it.accumulate((0, *sizes)))
    totals = [sum(ranks[lo:hi]) for lo, hi in it.pairwise(boundaries)]
    scale = math.lcm(*sizes)
    weights = [scale // count for count in sizes]

    def distance(sums: tuple[int, ...] | list[int]) -> int:
        return sum(weight * total**2 for weight, total in zip(weights, sums, strict=True))

    observed = distance(totals)
    h = max(0.0, (3 * observed / (n * (n + 1) * scale) - 3 * (n + 1)) / correction)
    reference = stats.kruskal(*samples)
    derivation = [
        _rank_total_row("Pooled midrank sums by sample", totals),
        ("Tie correction", rf"C=1-\frac{{\sum(t^3-t)}}{{N^3-N}}={correction:.12g}"),
        (
            "Rank dispersion statistic",
            rf"H=\frac{{12\sum_j R_j^2/n_j}}{{C N(N+1)}}-\frac{{3(N+1)}}{{C}}={h:.12g}",
        ),
    ]
    partitions = math.prod(math.comb(boundaries[i + 1], size) for i, size in enumerate(sizes))
    if partitions <= _MAX_ASSIGNMENTS:

        def score(*rows: np.ndarray, axis: int) -> np.ndarray:
            ranks_numeric = stats.rankdata(np.concatenate(rows, axis=axis), axis=axis)
            return np.asarray(
                sum(
                    np.sum(ranks_numeric[..., lo:hi], axis=axis) ** 2 / count
                    for lo, hi, count in zip(boundaries[:-1], boundaries[1:], sizes, strict=True)
                )
            )

        hits = sum(
            distance(totals_perm) >= observed for totals_perm in _group_sums(tuple(ranks), sizes)
        )
        return Calculation(
            h,
            hits / partitions,
            float(reference.statistic),
            _permutation_reference(samples, score),
            derivation + _tail(hits, partitions),
            "Uniform fixed-size group assignments, upper tail.",
            "exact",
        )
    if min(sizes) < 5:
        raise InvalidCase(
            "Exact group assignments exceed the limit and the chi-square approximation needs at least five observations per group."
        )
    return Calculation(
        h,
        float(stats.chi2.sf(h, k - 1)),
        float(reference.statistic),
        float(reference.pvalue),
        derivation,
        "Tie-adjusted chi-square approximation, upper tail.",
        "asymptotic",
        degrees_of_freedom=[float(k - 1)],
    )


def _friedman(q: HypothesisInput) -> Calculation:
    blocks = _check_samples(q, 2)
    n, k = len(blocks), len(blocks[0])
    if k < 3 or any(len(block) != k for block in blocks):
        raise InvalidCase(
            "Each complete block must contain one measurement for each of at least three treatments."
        )
    ranked = [_ranks(row) for row in blocks]
    ranks = [r for r, _ in ranked]
    tied = sum(t for _, t in ranked)
    correction = 1 - tied / (n * (k**3 - k))
    if correction <= 0:
        raise InvalidCase(
            "Every block has all treatments tied, so the rank statistic is undefined."
        )
    totals = tuple(sum(column) for column in zip(*ranks, strict=True))
    observed = sum(x**2 for x in totals)
    h = max(0.0, (3 * observed / (n * k * (k + 1)) - 3 * n * (k + 1)) / correction)
    treatments = [list(column) for column in zip(*blocks, strict=True)]
    reference = stats.friedmanchisquare(*treatments)
    derivation = [
        _rank_total_row("Within-block ranks summed by treatment", totals),
        ("Tie correction", rf"C=1-\frac{{\sum(t^3-t)}}{{b(k^3-k)}}={correction:.12g}"),
        (
            "Corrected rank dispersion",
            rf"Q=\frac{{12\sum_j R_j^2/[bk(k+1)]-3b(k+1)}}{{C}}={h:.12g}",
        ),
    ]
    assignments = math.factorial(k) ** n
    if assignments <= _MAX_ASSIGNMENTS:

        def score(*rows: np.ndarray, axis: int) -> np.ndarray:
            data = np.stack(rows, axis=-1)
            ranks_numeric = stats.rankdata(data, axis=-1)
            return np.asarray(np.sum(np.sum(ranks_numeric, axis=-2) ** 2, axis=-1))

        hits = sum(
            sum(sum(column) ** 2 for column in zip(*permuted, strict=True)) >= observed
            for permuted in it.product(*(it.permutations(block) for block in ranks))
        )
        return Calculation(
            h,
            hits / assignments,
            float(reference.statistic),
            _permutation_reference(treatments, score, "samples"),
            derivation + _tail(hits, assignments),
            "Uniform treatment-label permutations within each independent block, upper tail.",
            "exact",
        )
    if n < 11:
        raise InvalidCase(
            "Exact block permutations exceed the limit and there are too few blocks for the chi-square approximation."
        )
    return Calculation(
        h,
        float(stats.chi2.sf(h, k - 1)),
        float(reference.statistic),
        float(reference.pvalue),
        derivation,
        "Tie-adjusted chi-square approximation across blocks, upper tail.",
        "asymptotic",
        degrees_of_freedom=[float(k - 1)],
    )


def _table(q: HypothesisInput) -> tuple[int, int, int, int]:
    counts = q.table or []
    if len(counts) != 2 or any(len(row) != 2 for row in counts):
        raise InvalidCase("Give a two-by-two count table.")
    (a, b), (c, d) = counts
    if min(a, b, c, d) < 0:
        raise InvalidCase("All table counts must be nonnegative.")
    return a, b, c, d


def _probability(numerator: int, denominator: int) -> float:
    value = numerator / denominator
    if numerator and value == 0:
        raise InvalidCase("The positive exact tail is too small to report as a float.")
    return value


def _fisher_exact(q: HypothesisInput) -> Calculation:
    a, b, c, d = _table(q)
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if min(r1, r2, c1, n - c1) == 0:
        raise InvalidCase("A zero table margin leaves no association to test.")
    if n > 2 * _MAX_EXACT_COUNT:
        raise InvalidCase("The table total exceeds the finite Fisher enumeration limit.")
    lo, hi = max(0, c1 - r2), min(c1, r1)
    weights = [math.comb(r1, x) * math.comb(r2, c1 - x) for x in range(lo, hi + 1)]
    observed = weights[a - lo]
    denominator = math.comb(n, c1)
    mass = _probability(observed, denominator)
    p = _probability(sum(w for w in weights if w <= observed), denominator)
    reference = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return Calculation(
        mass,
        p,
        float(stats.hypergeom.pmf(a, n, r1, c1)),
        float(reference.pvalue),
        [
            (
                "Fixed margins and observed top-left count",
                rf"N={n},\quad r_1={r1},\quad c_1={c1},\quad a={a}",
            ),
            (
                "Observed conditional probability",
                rf"P(A=a)=\frac{{\binom{{r_1}}{{a}}\binom{{N-r_1}}{{c_1-a}}}}{{\binom{{N}}{{c_1}}}}={mass:.12g}",
            ),
            ("Two-sided probability ordering", r"p=\sum_{x:P(A=x)\le P(A=a)}P(A=x)"),
        ],
        "Hypergeometric fixed-margin null; the statistic is the observed table probability, with a probability-ordered two-sided tail.",
        "exact",
    )


def _mcnemar(q: HypothesisInput) -> Calculation:
    a, b, c, d = _table(q)
    n, discordant = a + b + c + d, b + c
    if n == 0:
        raise InvalidCase("Give at least one matched pair.")
    if discordant > _MAX_EXACT_COUNT:
        raise InvalidCase("The discordant count exceeds the finite McNemar limit.")
    k = min(b, c)
    tail = min(2**discordant, 2 * sum(math.comb(discordant, j) for j in range(k + 1)))
    p = _probability(tail, 2**discordant)
    reference = float(stats.binomtest(b, discordant, 0.5).pvalue) if discordant else 1.0
    return Calculation(
        float(k),
        p,
        float(discordant - max(b, c)),
        reference,
        [
            (
                "Discordant directions",
                rf"b={b},\quad c={c},\quad m=b+c={discordant},\quad T=\min(b,c)={k}",
            ),
            ("Conditional two-sided tail", r"p=\min\left(1,2\sum_{j=0}^T\binom{m}{j}2^{-m}\right)"),
        ],
        "Binomial(m, 1/2) for independent matched pairs conditional on the number of discordances.",
        "exact",
    )


def _binomial(q: HypothesisInput) -> Calculation:
    n, k, p0 = q.trials, q.successes, q.null_value
    if (
        n is None
        or k is None
        or p0 is None
        or not (1 <= n <= _MAX_EXACT_COUNT and 0 <= k <= n and 0 <= p0 <= 1)
    ):
        raise InvalidCase(
            "Give trials from 1 to 1024, successes in [0, trials] and a null probability in [0, 1]."
        )
    probability = Fraction(str(p0))
    a, denominator = probability.numerator, probability.denominator
    b = denominator - a
    if not a or not b:
        p = float(k == n * int(p0))
        reference = float(stats.binomtest(k, n, p0).pvalue)
    else:
        if denominator > 10**100:
            raise InvalidCase(
                "The null probability is too close to the boundary for the exact finite weight calculation."
            )
        weights = [b**n]
        for j in range(n):
            weights.append(weights[-1] * (n - j) * a // ((j + 1) * b))
        observed = weights[k]
        p = _probability(sum(w for w in weights if w <= observed), denominator**n)

        # Compare probability ordering by a separately constructed binomial term,
        # then use SciPy's independent CDF/SF evaluations on the contiguous tails.
        def reference_weight(j: int) -> int:
            return int(math.comb(n, j) * a**j * b ** (n - j))

        threshold = reference_weight(k)
        mode = (n + 1) * a // denominator
        if reference_weight(mode) <= threshold:
            reference = 1.0
        else:
            lo, hi = -1, mode
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if reference_weight(mid) <= threshold:
                    lo = mid
                else:
                    hi = mid
            lower = float(stats.binom.cdf(lo, n, p0))
            lo, hi = mode, n + 1
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if reference_weight(mid) <= threshold:
                    hi = mid
                else:
                    lo = mid
            reference = min(1.0, lower + float(stats.binom.sf(hi - 1, n, p0)))
    return Calculation(
        k / n,
        p,
        float(stats.binomtest(k, n, p0).statistic),
        reference,
        [
            (
                "Success proportion and null probability",
                rf"k={k},\quad n={n},\quad \widehat p={k / n:.12g},\quad p_0={p0:.12g}",
            ),
            (
                "Binomial weights and two-sided tail",
                r"w_j=\binom{n}{j}p_0^j(1-p_0)^{n-j},\quad p=\sum_{j:w_j\le w_k}w_j",
            ),
        ],
        "Binomial(n, p0) with probability-ordered two-sided mass, including equal-mass outcomes.",
        "exact",
    )


def _spearman(q: HypothesisInput) -> Calculation:
    a, b = _check_samples(q, 2, 2)
    n = len(a)
    if n != len(b) or n < 3:
        raise InvalidCase("Give two aligned measurements for each of at least three pairs.")
    ra, _ = _ranks(a)
    rb, _ = _ranks(b)
    x = [r - n - 1 for r in ra]
    y = [r - n - 1 for r in rb]
    aa, bb = sum(r**2 for r in x), sum(r**2 for r in y)
    if not aa or not bb:
        raise InvalidCase("Both rank vectors must vary.")
    cross = sum(u * v for u, v in zip(x, y, strict=True))
    rho = cross / math.sqrt(aa * bb)
    reference = stats.spearmanr(a, b)
    derivation = [
        (
            "Centered midrank cross products (ranks multiplied by two)",
            rf"S_{{xx}}={aa},\quad S_{{yy}}={bb},\quad S_{{xy}}={cross}",
        ),
        (
            "Pearson correlation of the ranks",
            rf"\rho_s=\frac{{S_{{xy}}}}{{\sqrt{{S_{{xx}}S_{{yy}}}}}}={rho:.12g}",
        ),
    ]
    assignments = math.factorial(n)
    if assignments <= _MAX_ASSIGNMENTS:
        ref_x = stats.rankdata(a) - (n + 1) / 2

        def score(y_values: np.ndarray, axis: int) -> np.ndarray:
            yr = stats.rankdata(y_values, axis=axis) - (n + 1) / 2
            return np.asarray(np.abs(np.sum(yr * ref_x, axis=axis)))

        hits = sum(
            abs(sum(u * v for u, v in zip(x, yp, strict=True))) >= abs(cross)
            for yp in it.permutations(y)
        )
        return Calculation(
            rho,
            hits / assignments,
            float(reference.statistic),
            _permutation_reference([b], score, "pairings"),
            derivation + _tail(hits, assignments),
            "Uniform permutations of one pairing coordinate; two-sided absolute rank correlation.",
            "exact",
        )
    if cross**2 == aa * bb:
        return Calculation(
            rho,
            None,
            float(reference.statistic),
            None,
            derivation,
            "The exact pairing distribution exceeds the enumeration limit. The Student t transform is singular at perfect rank correlation.",
            "statistic_only",
        )
    t = abs(rho) * math.sqrt((n - 2) / (1 - rho**2))
    return Calculation(
        rho,
        float(2 * stats.t.sf(t, n - 2)),
        float(reference.statistic),
        float(reference.pvalue),
        derivation,
        "Large-sample Student t approximation for rank correlation, two-sided; can be inaccurate for small samples.",
        "asymptotic",
        degrees_of_freedom=[float(n - 2)],
    )


def _permutation(q: HypothesisInput) -> Calculation:
    a, b = _independent_samples(q, 2)
    n, m = len(a), len(b)
    count = math.comb(n + m, n)
    if count > _MAX_ASSIGNMENTS:
        raise InvalidCase(
            f"The exact test would need {count} label assignments, exceeding the {_MAX_ASSIGNMENTS} limit."
        )
    pool = [Fraction(str(x)) for x in a + b]
    pooled_sum = sum(pool, Fraction())
    observed = sum(pool[:n], Fraction()) * (n + m) - n * pooled_sum
    statistic = float(observed / (n * m))
    hits = sum(
        abs(sum(assigned, Fraction()) * (n + m) - n * pooled_sum) >= abs(observed)
        for assigned in it.combinations(pool, n)
    )

    def score(x: np.ndarray, y: np.ndarray, axis: int) -> np.ndarray:
        return np.asarray(np.abs(np.mean(x, axis=axis) - np.mean(y, axis=axis)))

    return Calculation(
        statistic,
        hits / count,
        float(np.mean(a) - np.mean(b)),
        _permutation_reference([a, b], score),
        [
            ("Observed difference of means", rf"T=\bar x-\bar y={statistic:.12g}"),
            *_tail(hits, count),
        ],
        "Uniform fixed-size allocations of exchangeable independent observations; two-sided absolute mean-difference tail.",
        "exact",
    )


_RUN = {
    "mann_whitney": _mann_whitney,
    "wilcoxon": _wilcoxon,
    "kruskal_wallis": _kruskal_wallis,
    "friedman": _friedman,
    "fisher_exact": _fisher_exact,
    "mcnemar": _mcnemar,
    "binomial": _binomial,
    "spearman": _spearman,
    "permutation": _permutation,
}


def run(q: HypothesisInput) -> Calculation:
    """Compute one of the finite rank and conditional test families."""
    return _RUN[q.test or ""](q)
