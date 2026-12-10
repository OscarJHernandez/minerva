"""Finite rank tests and exact conditional laws through the normal guarded operation."""

from dataclasses import replace
from fractions import Fraction
from math import sqrt

import pytest
from minerva_engine import Engine, Status
from minerva_engine.hypothesis.common import HypothesisInput
from minerva_engine.hypothesis.operation import hypothesis_test
from minerva_engine.hypothesis.rank_exact import run


@pytest.mark.parametrize(
    ("name", "data", "statistic", "p"),
    [
        ("mann_whitney", {"samples": [[0, 0], [0, 1, 1]]}, 1, Fraction(2, 5)),
        ("wilcoxon", {"samples": [[0, 2, 2, -1, -1, 4, 0]]}, 3, Fraction(1, 4)),
        (
            "kruskal_wallis",
            {"samples": [[0, 1], [1, 2], [4, 5]]},
            Fraction(285, 68),
            Fraction(2, 15),
        ),
        (
            "friedman",
            {"samples": [[1, 2, 2], [0, 2, 4], [1, 3, 1], [2, 3, 4]]},
            Fraction(37, 7),
            Fraction(7, 54),
        ),
        ("fisher_exact", {"table": [[8, 2], [1, 5]]}, Fraction(27, 1144), Fraction(5, 143)),
        ("mcnemar", {"table": [[8, 1], [7, 5]]}, 1, Fraction(9, 128)),
        (
            "binomial",
            {"trials": 10, "successes": 7, "null_value": 0.5},
            Fraction(7, 10),
            Fraction(11, 32),
        ),
        ("spearman", {"samples": [[1, 2, 2, 4], [1, 2, 3, 4]]}, sqrt(0.9), Fraction(1, 6)),
        ("permutation", {"samples": [[2, 5, 11], [1, 2, 3, 4]]}, Fraction(7, 2), Fraction(8, 35)),
    ],
)
def test_exact_statistics_and_inclusive_tails(name, data, statistic, p) -> None:
    result = hypothesis_test(HypothesisInput(test=name, assumptions_confirmed=True, **data))
    assert result.status is Status.OK, result.message
    assert result.calibration == "exact"
    assert result.statistic == pytest.approx(float(statistic), abs=1e-12)
    assert result.p_value == pytest.approx(float(p), abs=1e-12)
    assert result.checks and result.checks[0].passed and result.rows


@pytest.mark.parametrize(
    ("name", "samples", "df"),
    [
        ("mann_whitney", [list(range(10)), list(range(8, 18))], []),
        ("wilcoxon", [[(-1) ** i * (i // 3 + 1) for i in range(25)]], []),
        ("kruskal_wallis", [list(range(j, j + 7)) for j in (0, 3, 6)], [2]),
        ("friedman", [[i, i + 1, i + 2] for i in range(12)], [2]),
        ("spearman", [list(range(20)), [1, 0, *range(2, 20)]], [18]),
    ],
)
def test_larger_rank_tests_label_and_verify_the_approximation(name, samples, df) -> None:
    result = hypothesis_test(
        HypothesisInput(test=name, samples=samples, assumptions_confirmed=True)
    )
    assert result.status is Status.OK, result.message
    assert result.calibration == "asymptotic"
    assert result.degrees_of_freedom == df
    assert result.p_value is not None and 0 <= result.p_value <= 1


@pytest.mark.parametrize(
    ("name", "data", "p"),
    [
        ("mann_whitney", {"samples": [[1, 1], [1, 1]]}, 1),
        ("wilcoxon", {"samples": [[2, 2, 2, 3]], "null_value": 2.0}, 1),
        ("mcnemar", {"table": [[8, 0], [0, 5]]}, 1),
        ("binomial", {"trials": 4, "successes": 0, "null_value": 0.0}, 1),
        ("binomial", {"trials": 4, "successes": 1, "null_value": 0.0}, 0),
        ("binomial", {"trials": 4, "successes": 0, "null_value": 0.2}, 1),
        ("binomial", {"trials": 4, "successes": 0, "null_value": 0.200000000000001}, 0.5904),
    ],
)
def test_exact_degenerate_or_tied_cases(name, data, p) -> None:
    result = hypothesis_test(HypothesisInput(test=name, assumptions_confirmed=True, **data))
    assert result.status is Status.OK, result.message
    assert result.p_value == pytest.approx(p)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("wilcoxon", {"samples": [[1, 1, 1]], "null_value": 1}),
        ("wilcoxon", {"samples": [[1, 2], [1]]}),
        ("kruskal_wallis", {"samples": [[1, 1], [1, 1]]}),
        ("friedman", {"samples": [[0, 0, 0], [1, 1, 1]]}),
        ("fisher_exact", {"table": [[1, 2], [0, 0]]}),
        ("mcnemar", {"table": [[0, 0], [0, 0]]}),
        ("binomial", {"trials": 3, "successes": 4, "null_value": 0.2}),
        ("spearman", {"samples": [[1, 1, 1], [1, 2, 3]]}),
        ("permutation", {"samples": [list(range(10)), list(range(10))]}),
    ],
)
def test_undefined_or_unbounded_tests_withhold_statistics(name, data) -> None:
    result = hypothesis_test(HypothesisInput(test=name, assumptions_confirmed=True, **data))
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "invalid_test_input"
    assert result.statistic is None and result.p_value is None


def test_perfect_large_sample_spearman_does_not_report_a_zero_tail() -> None:
    result = hypothesis_test(
        HypothesisInput(
            test="spearman", samples=[list(range(20)), list(range(20))], assumptions_confirmed=True
        )
    )
    assert result.status is Status.OK and result.statistic == 1
    assert result.calibration == "statistic_only" and result.p_value is None


def test_independent_tail_disagreement_withholds_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from minerva_engine.hypothesis import rank_exact

    def wrong(q):
        return replace(run(q), p_value=1.0)

    monkeypatch.setattr(rank_exact, "run", wrong)
    query = HypothesisInput(
        test="mann_whitney",
        samples=[[0, 0], [0, 1, 1]],
        assumptions_confirmed=True,
    )
    result = hypothesis_test(query)
    assert result.status is Status.NOT_VERIFIED
    assert result.reason == "verification_failed" and result.p_value is None


def test_permutation_runs_through_engine_sandbox() -> None:
    result = Engine().hypothesis_test(
        HypothesisInput(
            test="permutation",
            samples=[[2, 5, 11], [1, 2, 3, 4]],
            assumptions_confirmed=True,
        )
    )
    assert result.status is Status.OK
    assert result.p_value == pytest.approx(8 / 35)


def test_wilcoxon_midrank_squares_equal_untied_baseline_minus_tie_decrement() -> None:
    from itertools import product

    from scipy.stats import rankdata

    ranks = rankdata([1, 1, 2, 2, 4], method="average")
    untied = sum(i**2 for i in range(1, len(ranks) + 1))
    decrement = 2 * Fraction(2**3 - 2, 12)
    squared_midranks = sum(Fraction(float(r)) ** 2 for r in ranks)
    assert squared_midranks == untied - decrement == 54

    positive_totals = [
        sum(r * sign for r, sign in zip(ranks, signs, strict=True))
        for signs in product((0, 1), repeat=len(ranks))
    ]
    mean = sum(positive_totals) / len(positive_totals)
    variance = sum((total - mean) ** 2 for total in positive_totals) / len(positive_totals)
    assert variance == squared_midranks / 4
    assert variance != (squared_midranks - decrement) / 4


def test_kruskal_centered_and_uncentered_rank_sums_agree_with_scipy() -> None:
    from scipy.stats import kruskal, rankdata, tiecorrect

    groups = [[0, 1], [1, 2], [4, 5]]
    ranks = rankdata([x for row in groups for x in row], method="average")
    sizes = [len(row) for row in groups]
    n = len(ranks)
    totals = [sum(ranks[lo : lo + 2]) for lo in range(0, n, 2)]
    average = (n + 1) / 2
    correction = tiecorrect(ranks)
    centered = (
        12
        * sum(
            (rank_total - size * average) ** 2 / size
            for rank_total, size in zip(totals, sizes, strict=True)
        )
        / (correction * n * (n + 1))
    )
    uncentered = (
        12 * sum(total**2 / size for total, size in zip(totals, sizes, strict=True)) / (n * (n + 1))
        - 3 * (n + 1)
    ) / correction
    reference = kruskal(*groups).statistic
    assert centered == pytest.approx(reference)
    assert uncentered == pytest.approx(reference)
    assert centered - 3 * (n + 1) / correction != pytest.approx(reference)


def test_kruskal_fixed_rank_partition_covariance_is_the_contrast_projector() -> None:
    from itertools import combinations

    import numpy as np
    import sympy as sp
    from scipy.stats import rankdata, tiecorrect

    # Distinct assignment indices retain their multiplicities even when ranks tie.
    ranks = rankdata([0, 0, 1, 1, 2, 4, 5], method="average")
    # Doubled centered midranks are integers, including for tied ranks.
    centered_twice = [int(2 * rank) - (len(ranks) + 1) for rank in ranks]
    sizes = np.array([2, 3, 2])
    n = len(ranks)
    variance = float(np.var(ranks, ddof=1))
    assert variance == pytest.approx(tiecorrect(ranks) * n * (n + 1) / 12)

    vectors = []
    for first in combinations(range(n), sizes[0]):
        remainder = set(range(n)) - set(first)
        for second in combinations(sorted(remainder), sizes[1]):
            third = sorted(remainder - set(second))
            vectors.append(
                [sum(centered_twice[i] for i in group) for group in (first, second, third)]
            )
    scaled = np.asarray(vectors) / (2 * np.sqrt(sizes * variance))
    unit = np.sqrt(sizes / n)
    covariance = np.cov(scaled, rowvar=False, ddof=0)
    assert np.allclose(scaled @ unit, 0)
    assert covariance == pytest.approx(np.eye(len(sizes)) - np.outer(unit, unit))
    # Centering is exact across the full enumeration. Nonzero column scaling and the
    # population divisor preserve rank, so the integer Gram matrix gives the exact answer.
    exact = sp.Matrix(vectors)
    assert sp.ones(1, exact.rows) * exact == sp.zeros(1, exact.cols)
    assert (exact.T * exact).rank() == len(sizes) - 1
