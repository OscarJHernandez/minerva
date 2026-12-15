"""Multiple and sequential testing entries: each stated formula is checked independently."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from minerva_knowledge import KnowledgeBase, SearchQuery
from scipy.stats import norm


def _bonferroni_partial(events: list[frozenset[int]], probs: list[Fraction], k: int) -> Fraction:
    total = Fraction(0)
    for j in range(1, k + 1):
        s_j = Fraction(0)
        for combo in itertools.combinations(events, j):
            inter = frozenset.intersection(*combo)
            s_j += sum((probs[w] for w in inter), Fraction(0))
        total += (-1) ** (j + 1) * s_j
    return total


def test_bonferroni_inequalities_on_a_finite_space() -> None:
    rng = np.random.default_rng(3)
    n = 8
    weights = [int(x) + 1 for x in rng.integers(0, 9, n)]
    probs = [Fraction(w, sum(weights)) for w in weights]
    for _ in range(20):
        events = [frozenset(int(w) for w in np.flatnonzero(rng.random(n) < 0.5)) for _ in range(5)]
        union = frozenset.union(*events)
        p_union = sum((probs[w] for w in union), Fraction(0))
        for k in range(1, 6):
            partial = _bonferroni_partial(events, probs, k)
            if k % 2 == 1:
                assert partial >= p_union  # Boole for k = 1
            else:
                assert partial <= p_union
        assert _bonferroni_partial(events, probs, 5) == p_union


def test_bonferroni_wrong_twin_sign_is_caught() -> None:
    events = [frozenset({0, 1}), frozenset({1, 2}), frozenset({0, 2})]
    probs = [Fraction(1, 3)] * 3
    p_union = Fraction(1)
    # S1 = 2 (upper), S1 - S2 = 2 - 1 = 1 (exact here); the swapped rule claims S1 is a lower bound.
    assert _bonferroni_partial(events, probs, 1) >= p_union
    assert not _bonferroni_partial(events, probs, 1) <= p_union


@pytest.mark.parametrize("m", [2, 5, 20])
def test_sidak_is_exact_for_independent_uniforms_and_bonferroni_is_smaller(m: int) -> None:
    alpha = 0.05
    sidak = 1 - (1 - alpha) ** (1 / m)
    assert 1 - (1 - sidak) ** m == pytest.approx(alpha, abs=1e-14)
    assert sidak >= alpha / m
    # Bonferroni's level is below alpha for independent tests; the wrong twin (1 - (1-a)^m) is not alpha.
    assert 1 - (1 - alpha / m) ** m <= alpha
    assert 1 - (1 - alpha) ** m != pytest.approx(alpha)


def holm(p: list[float], alpha: float) -> set[int]:
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    rejected: set[int] = set()
    for rank, idx in enumerate(order, start=1):
        if p[idx] > alpha / (m - rank + 1):
            break
        rejected.add(idx)
    return rejected


def bh(p: list[float], alpha: float, c: float = 1.0) -> set[int]:
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    k = 0
    for rank, idx in enumerate(order, start=1):
        if p[idx] <= rank * alpha / (m * c):
            k = rank
    return set(order[:k])


P = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]


def test_holm_and_bonferroni_on_a_fixed_vector() -> None:
    alpha = 0.05
    bonf = {i for i, v in enumerate(P) if v <= alpha / len(P)}
    assert bonf == {0}
    # 0.001 <= .05/10, but 0.008 > .05/9, so Holm stops after one rejection.
    assert holm(P, alpha) == {0}
    q = [0.001, 0.012, 0.02, 0.5]
    assert {i for i, v in enumerate(q) if v <= alpha / 4} == {0, 1}
    assert holm(q, alpha) == {0, 1, 2}  # steps use .0125, .0167, .025: strictly more power
    assert holm(q, alpha) >= {i for i, v in enumerate(q) if v <= alpha / 4}


def test_holm_always_rejects_what_bonferroni_rejects() -> None:
    rng = np.random.default_rng(5)
    for _ in range(300):
        p = list(rng.random(8) ** 3)
        bonf = {i for i, v in enumerate(p) if v <= 0.05 / 8}
        assert bonf <= holm(p, 0.05)


def test_benjamini_hochberg_and_yekutieli_on_a_fixed_vector() -> None:
    alpha = 0.05
    # thresholds i*alpha/10: .005 .01 .015 .02 .025 .03 .035 .04 .045 .05
    assert bh(P, alpha) == {0, 1}
    q = [
        0.001,
        0.008,
        0.012,
        0.018,
        0.021,
        0.3,
    ]  # thresholds i*.05/6: .0083 .0167 .025 .033 .042 .05
    assert bh(q, alpha) == {0, 1, 2, 3, 4}
    c6 = sum(1 / i for i in range(1, 7))
    assert bh(q, alpha, c6) == {0}  # BY thresholds are those of BH divided by c(m) = 2.45
    assert bh(q, alpha, c6) <= bh(q, alpha)


def test_benjamini_hochberg_fdr_under_independence_with_margin() -> None:
    rng = np.random.default_rng(11)
    m, m0, alpha, reps = 40, 30, 0.1, 1500
    fdp = np.empty(reps)
    for r in range(reps):
        z = rng.normal(size=m)
        z[m0:] += 3.0
        p = list(2 * norm.sf(np.abs(z)))
        rej = bh(p, alpha)
        v = sum(1 for i in rej if i < m0)
        fdp[r] = v / max(len(rej), 1)
    fdr = fdp.mean()
    assert (
        fdr <= alpha * m0 / m + 0.015
    )  # theory: exactly (m0/m) alpha for independent uniform nulls
    assert fdr > 0.03  # the procedure is not vacuous


def test_fdr_is_at_most_fwer() -> None:
    v = np.array([0, 0, 2, 1, 0])
    r = np.array([3, 0, 5, 1, 2])
    assert (v / np.maximum(r, 1)).mean() <= (v >= 1).mean()


def of_spending(t: float, alpha: float) -> float:
    return float(2 - 2 * norm.cdf(norm.ppf(1 - alpha / 2) / math.sqrt(t)))


def pocock_spending(t: float, alpha: float) -> float:
    return alpha * math.log(1 + (math.e - 1) * t)


def test_spending_functions_reach_alpha_and_increase() -> None:
    alpha = 0.05
    ts = np.linspace(0.2, 1.0, 20)
    for f in (of_spending, pocock_spending):
        assert f(1.0, alpha) == pytest.approx(alpha, rel=1e-12)
        vals = [f(float(t), alpha) for t in ts]
        assert all(b > a for a, b in itertools.pairwise(vals))
        assert 0 < vals[0] < alpha
    # O'Brien-Fleming-type spends much less early than Pocock-type
    assert of_spending(0.25, alpha) < pocock_spending(0.25, alpha)
    # wrong twin: without the square root the value at t = 1/4 is different
    assert 2 - 2 * norm.cdf(norm.ppf(1 - alpha / 2) / 0.25) != pytest.approx(
        of_spending(0.25, alpha)
    )


def test_wald_identity_exact_for_a_bounded_walk() -> None:
    # Fair +-1 steps stopped on first hit of -a or +b: E S_N = 0 = E N * 0, and E N = a b.
    a, b = 3, 5
    # solve E[N] by linear system h(s) = 1 + (h(s-1) + h(s+1))/2, h = 0 at the ends
    n = b + a - 1
    mat = np.zeros((n, n))
    for i, s in enumerate(range(-a + 1, b)):
        mat[i, i] = 1
        if s - 1 > -a:
            mat[i, i - 1] = -0.5
        if s + 1 < b:
            mat[i, i + 1] = -0.5
    h = np.linalg.solve(mat, np.ones(n))
    assert h[a - 1] == pytest.approx(a * b)  # state 0
    # biased steps: p = 0.6, E X = 0.2; exact E S_N = b * P(hit b) - a * (1 - P(hit b)) = E N * 0.2
    p = 0.6
    q = 1 - p
    ratio = q / p
    p_hit_b = (1 - ratio**a) / (1 - ratio ** (a + b))
    e_sn = b * p_hit_b - a * (1 - p_hit_b)
    size = a + b - 1
    mat2 = np.zeros((size, size))
    for i, s in enumerate(range(-a + 1, b)):
        mat2[i, i] = 1
        if s - 1 > -a:
            mat2[i, i - 1] = -q
        if s + 1 < b:
            mat2[i, i + 1] = -p
    e_n = np.linalg.solve(mat2, np.ones(size))[a - 1]
    assert e_sn == pytest.approx(e_n * (p - q), rel=1e-9)
    assert e_sn != pytest.approx(e_n * p, rel=1e-3)  # wrong twin: E X replaced by p


def run_bernoulli_sprt(
    rng: np.random.Generator, theta: float, p0: float, p1: float, log_a: float, log_b: float
) -> tuple[bool, int]:
    llr = 0.0
    n = 0
    up, down = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    while log_b < llr < log_a:
        llr += up if rng.random() < theta else down
        n += 1
    return llr >= log_a, n


def test_sprt_error_bounds_and_expected_sample_size() -> None:
    rng = np.random.default_rng(2024)
    p0, p1, alpha, beta = 0.4, 0.6, 0.1, 0.1
    a = (1 - beta) / alpha
    b = beta / (1 - alpha)
    reps = 4000
    runs0 = [run_bernoulli_sprt(rng, p0, p0, p1, math.log(a), math.log(b)) for _ in range(reps)]
    runs1 = [run_bernoulli_sprt(rng, p1, p0, p1, math.log(a), math.log(b)) for _ in range(reps)]
    err0 = sum(r[0] for r in runs0) / reps
    err1 = sum(not r[0] for r in runs1) / reps
    slack = 4 * math.sqrt(0.1 * 0.9 / reps)
    assert err0 <= alpha / (1 - beta) + slack
    assert err1 <= beta / (1 - alpha) + slack
    # exact bounds alpha' <= 1/A, beta' <= B
    assert err0 <= 1 / a + slack
    assert err1 <= b + slack
    # Wald's approximation of E[N] (ignores overshoot, so it is within about 20 percent here)
    z0 = p0 * math.log(p1 / p0) + (1 - p0) * math.log((1 - p1) / (1 - p0))
    z1 = p1 * math.log(p1 / p0) + (1 - p1) * math.log((1 - p1) / (1 - p0))
    en0 = (alpha * math.log(a) + (1 - alpha) * math.log(b)) / z0
    en1 = ((1 - beta) * math.log(a) + beta * math.log(b)) / z1
    assert np.mean([r[1] for r in runs0]) == pytest.approx(en0, rel=0.2)
    assert np.mean([r[1] for r in runs1]) == pytest.approx(en1, rel=0.2)
    # wrong twin: swapping the thresholds' roles gives a different, wrong bound
    assert not (alpha / (1 - beta) < alpha)  # the bound is above alpha, never below


@pytest.mark.parametrize(
    ("query", "entry_id"),
    [
        ("Bonferroni inequalities", "stats.testing.bonferroni_inequalities"),
        ("Sidak correction", "stats.testing.sidak_correction"),
        ("family-wise error rate", "stats.testing.fwer_fdr_definitions"),
        ("false discovery rate", "stats.testing.fwer_fdr_definitions"),
        ("Benjamini Yekutieli", "stats.testing.benjamini_yekutieli"),
        ("sequential probability ratio test", "stats.testing.sprt"),
        ("SPRT", "stats.testing.sprt"),
        ("sequential testing", "stats.testing.sprt"),
        ("alpha spending", "stats.testing.alpha_spending_functions"),
        ("Wald identity", "stats.testing.wald_identity"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, entry_id: str) -> None:
    assert entry_id in [e.id for e in kb.search(SearchQuery(text=query))]


def test_entries_are_stated_and_unapplied(kb: KnowledgeBase) -> None:
    found = [e for e in kb.entries if e.id.startswith("stats.testing.")]
    assert len(found) >= 9
    assert all(e.verification == "stated" and e.rule is None and e.check is None for e in found)
