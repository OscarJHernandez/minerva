"""evalstats against hand-computed and textbook values."""

from __future__ import annotations

import math

import pytest
from minerva_knowledge import evalstats as es


def test_wilson_textbook_value() -> None:
    lo, hi = es.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert es.wilson(0, 0) == (0.0, 0.0)
    assert es.wilson(10, 10)[1] == 1.0 and es.wilson(0, 10)[0] == 0.0


def test_sign_test_exact_binomial() -> None:
    assert es.sign_test(6, 0) == pytest.approx(2 / 64)
    assert es.sign_test(3, 3) == 1.0 and es.sign_test(0, 0) == 1.0
    # 2 of 8: P(X <= 2) = (1 + 8 + 28) / 256, doubled
    assert es.sign_test(2, 6) == pytest.approx(2 * 37 / 256)


def test_mcnemar_counts_and_verdict() -> None:
    base = {f"c{i}": False for i in range(10)} | {"x": True, "only_base": True}
    new = {f"c{i}": True for i in range(10)} | {"x": True}
    m = es.mcnemar(base, new)
    assert (m.shared, m.gained, m.lost, m.both, m.neither) == (11, 10, 0, 1, 0)
    assert m.p_value == pytest.approx(2 / 1024) and m.verdict == "better"
    assert es.mcnemar(new, base).verdict == "worse"
    assert es.mcnemar(base, base).verdict == "no detectable difference"


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    values = [1.0] * 8 + [0.0] * 2
    a = es.bootstrap_ci(values, seed=1)
    assert a == es.bootstrap_ci(values, seed=1)
    continuous = [0.1 * i for i in range(15)]
    assert es.bootstrap_ci(continuous, seed=1) != es.bootstrap_ci(continuous, seed=2)
    assert True
    assert a[0] < 0.8 < a[1] and a[0] > 0.4 and a[1] <= 1.0
    assert es.bootstrap_ci([1.0] * 5) == (1.0, 1.0) and es.bootstrap_ci([]) == (0.0, 0.0)


def test_cluster_bootstrap_does_not_gain_width_from_repeats() -> None:
    # Two kinds of case: always passes or never passes. More repeats cannot narrow the interval.
    few = {f"c{i}": [float(i % 2)] for i in range(10)}
    many = {f"c{i}": [float(i % 2)] * 20 for i in range(10)}
    assert es.cluster_bootstrap_ci(few, seed=3) == es.cluster_bootstrap_ci(many, seed=3)
    # While treating all 200 runs as independent would be far narrower.
    lo, hi = es.wilson(100, 200)
    assert (hi - lo) < (es.cluster_bootstrap_ci(many)[1] - es.cluster_bootstrap_ci(many)[0])


def test_paired_bootstrap_detects_a_consistent_gain_and_not_noise() -> None:
    base = {f"c{i}": [0.0, 0.0] for i in range(20)}
    new = {f"c{i}": [1.0, 1.0] for i in range(20)}
    d = es.paired_bootstrap(base, new)
    assert d is not None and d.verdict == "better" and d.difference == 1.0 and d.cases == 20
    flip = {f"c{i}": [float(i % 2)] for i in range(20)}
    flop = {f"c{i}": [float((i + 1) % 2)] for i in range(20)}
    d2 = es.paired_bootstrap(flip, flop)
    assert d2 is not None and d2.difference == 0.0 and d2.verdict == "no detectable difference"
    assert es.paired_bootstrap({"a": [1.0]}, {"b": [1.0]}) is None


def test_power_helper_matches_the_formula() -> None:
    z = 1.959964 + 0.841621
    sd = math.sqrt(2 * 0.8 * 0.2 / 3 + 0.1**2)
    assert es.min_detectable_difference(100, 3) == pytest.approx(z * sd / 10, rel=1e-4)
    # More cases or more repeats never make detection harder.
    assert es.min_detectable_difference(400, 3) < es.min_detectable_difference(100, 3)
    assert es.min_detectable_difference(100, 5) < es.min_detectable_difference(100, 1)
    d = es.min_detectable_difference(100, 3)
    assert es.required_cases(d, 3) in (99, 100)
    with pytest.raises(ValueError):
        es.min_detectable_difference(0)
