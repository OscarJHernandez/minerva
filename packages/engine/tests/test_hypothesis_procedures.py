"""Multiple testing, power and sample size, confidence intervals (hypothesis_test, action != "test").

Expected values are worked by hand or come from published tables / outside formulas, never from the code under
test. Each wrong twin injects a mistake into the first route (a helper of `procedures`) and the independent
route must reject it, so nothing is shown."""

import pytest
from minerva_engine import HypothesisInput
from minerva_engine.hypothesis import procedures as P
from minerva_engine.hypothesis.operation import hypothesis_test
from scipy import stats


def call(**kw):
    return hypothesis_test(HypothesisInput(assumptions_confirmed=True, **kw))


def rows(r):
    return {row.label: row for row in r.rows}


def withheld(r) -> None:
    assert r.status == "not_verified" and r.reason == "verification_failed", r.message
    assert not r.rows


# ------------------------------------------------------------------------- multiple testing
# p = (0.01, 0.04, 0.03, 0.005), m = 4, alpha = 0.05. Sorted: 0.005, 0.01, 0.03, 0.04.
# Holm: thresholds alpha/4, alpha/3, alpha/2, alpha = .0125, .01667, .025, .05: .005 ok, .01 ok, .03 > .025 stop.
#   adjusted (running max of (m-j+1) p_(j)): .02, .03, .06, .06.  Rejects hypotheses 4 and 1.
# BH: k alpha/m = .0125, .025, .0375, .05: the largest k with p_(k) <= k alpha/m is 4 (.04 <= .05): all four.
#   adjusted (running min from the top of m p_(j)/j): .02, .02, .04, .04.
PS = ["0.01", "0.04", "0.03", "0.005"]


def test_holm_by_hand() -> None:
    r = call(action="multiple_testing", method="holm", p_values=PS, alpha="0.05")
    assert r.status == "ok", r.message
    r1 = rows(r)
    assert r1["Holm adjusted p-value of hypothesis 4 (p = 0.005)"].latex.endswith("=0.02")
    assert r1["Holm adjusted p-value of hypothesis 1 (p = 0.01)"].latex.endswith("=0.03")
    assert r1["Holm adjusted p-value of hypothesis 3 (p = 0.03)"].latex.endswith("=0.06")
    assert r1["Rejected at alpha = 0.05"].latex.startswith(r"\{1,4\}")
    assert r.checks and "step loop" in r.checks[0].name


def test_benjamini_hochberg_by_hand() -> None:
    r = call(action="multiple_testing", method="benjamini_hochberg", p_values=PS, alpha="0.05")
    assert r.status == "ok", r.message
    r1 = rows(r)
    assert r1["Benjamini-Hochberg adjusted p-value of hypothesis 4 (p = 0.005)"].latex.endswith(
        "=0.02"
    )
    assert r1["Benjamini-Hochberg adjusted p-value of hypothesis 2 (p = 0.04)"].latex.endswith(
        "=0.04"
    )
    assert r1["Rejected at alpha = 0.05"].latex.startswith(r"\{1,2,3,4\}")
    # at a stricter level only the smallest two survive: thresholds .005, .01, .015, .02 -> k = 2
    r = call(action="multiple_testing", method="benjamini_hochberg", p_values=PS, alpha="0.02")
    assert rows(r)["Rejected at alpha = 0.02"].latex.startswith(r"\{1,4\}")


def test_holm_and_bh_differ_where_theory_says_they_do() -> None:
    # p = (0.014, 0.02, 0.03): BH rejects all three at 0.05 (0.03 <= 0.05), Holm rejects none (0.014 > 0.05/3 = 0.0167? no, 0.014 <= 0.0167
    # rejects the first; then 0.02 > 0.025? no 0.02 <= 0.025 rejects; then 0.03 <= 0.05 rejects: all)
    p = ["0.018", "0.02", "0.03"]
    holm = call(action="multiple_testing", method="holm", p_values=p, alpha="0.05")
    bh = call(action="multiple_testing", method="benjamini_hochberg", p_values=p, alpha="0.05")
    assert rows(holm)["Rejected at alpha = 0.05"].latex.startswith(r"\{2,3\}") is False
    # Holm: 0.018 > 0.05/3 = 0.01667, so it stops at once and rejects nothing; BH rejects all
    assert rows(holm)["Rejected at alpha = 0.05"].latex.startswith(r"\{\}")
    assert rows(bh)["Rejected at alpha = 0.05"].latex.startswith(r"\{1,2,3\}")


def test_ties_and_exact_fractions() -> None:
    r = call(
        action="multiple_testing", method="holm", p_values=["1/100", "1/100", "1"], alpha="1/20"
    )
    assert r.status == "ok" and rows(r)["Rejected at alpha = 1/20"].latex.startswith(r"\{1,2\}")


def test_multiple_testing_inputs_are_the_users() -> None:
    for missing in ({"alpha": None}, {"method": None}):
        kw = {
            "action": "multiple_testing",
            "method": "holm",
            "p_values": PS,
            "alpha": "0.05",
        } | missing
        r = call(**kw)
        assert r.status == "conditions_not_satisfied" and r.reason == "invalid_test_input"
    r = call(action="multiple_testing", method="holm", p_values=["1.2"], alpha="0.05")
    assert r.reason == "invalid_test_input"
    r = call(action="multiple_testing", method="holm", p_values=PS, alpha="0.05", level="0.95")
    assert r.reason == "invalid_test_input" and "level" in r.message
    r = hypothesis_test(
        HypothesisInput(action="multiple_testing", method="holm", p_values=PS, alpha="0.05")
    )
    assert r.reason == "assumptions_missing" and not r.rows


def test_wrong_twin_holm_with_the_bonferroni_threshold_is_withheld(monkeypatch) -> None:
    monkeypatch.setattr(P, "_holm_adjusted", lambda p: [min(P.Fraction(1), len(p) * v) for v in p])
    # Bonferroni rejects only hypothesis 4 here, Holm rejects 1 and 4
    # p = (.011, .02, .9): Holm rejects {1, 2} (adjusted .033, .04); Bonferroni only {1} (.033, .06)
    withheld(
        call(
            action="multiple_testing",
            method="holm",
            p_values=["0.011", "0.02", "0.9"],
            alpha="0.05",
        )
    )


def test_wrong_twin_bh_without_the_running_minimum_is_withheld(monkeypatch) -> None:
    def no_cummin(p):
        m = len(p)
        order = sorted(range(m), key=lambda i: p[i])
        out = [P.Fraction(0)] * m
        for rank, i in enumerate(order):
            out[i] = min(P.Fraction(1), m * p[i] / (rank + 1))
        return out

    monkeypatch.setattr(P, "_bh_adjusted", no_cummin)
    # p = (0.01, 0.03, 0.02, 0.04) pattern where m p_(j)/j is not monotone: BH rejects everything, the raw rule not
    r = call(
        action="multiple_testing",
        method="benjamini_hochberg",
        p_values=["0.02", "0.04", "0.045"],
        alpha="0.05",
    )
    withheld(r)


def test_wrong_twin_holm_that_does_not_stop_is_withheld(monkeypatch) -> None:
    def no_running_max(p):
        m = len(p)
        order = sorted(range(m), key=lambda i: p[i])
        out = [P.Fraction(0)] * m
        for rank, i in enumerate(order):
            out[i] = min(P.Fraction(1), (m - rank) * p[i])
        return out

    monkeypatch.setattr(P, "_holm_adjusted", no_running_max)
    # sorted p = .01, .011, .5 (m = 3): adjusted without the running max .03, .022, .5: the second
    # looks rejected but the first alone... use a pattern where the raw value dips: .02, .0101
    r = call(
        action="multiple_testing", method="holm", p_values=["0.02", "0.0201", "0.9"], alpha="0.05"
    )
    withheld(r)


# ------------------------------------------------------------------------- power and sample size
# Published values: a two-sided one-sample z-test at alpha .05 with d = 0.5 and n = 32 has power
# Phi(2.8284 - 1.95996) + Phi(-2.8284 - 1.95996) = 0.8074 (and n = 32 is the smallest n for 0.8);
# the two-sample t-test with d = 0.5, 64 per group has power 0.8015 and 64 is the textbook n (G*Power).
Z1 = {
    "family": "z",
    "design": "one_sample",
    "tails": "two_sided",
    "effect_size": "0.5",
    "alpha": "0.05",
}
T2 = {
    "family": "t",
    "design": "two_sample",
    "tails": "two_sided",
    "effect_size": "0.5",
    "alpha": "0.05",
}


def power_of(r) -> float:
    return float(rows(r)["Power"].latex.split("=")[1])


def test_z_power_closed_form() -> None:
    r = call(action="power", sample_size=32, **Z1)
    assert r.status == "ok", r.message
    lam = 0.5 * 32**0.5
    zc = stats.norm.isf(0.025)
    expected = stats.norm.cdf(lam - zc) + stats.norm.cdf(-lam - zc)
    assert power_of(r) == pytest.approx(expected, rel=1e-9) and power_of(r) == pytest.approx(
        0.8074, abs=5e-5
    )
    one = call(action="power", sample_size=32, **{**Z1, "tails": "one_sided"})
    assert power_of(one) == pytest.approx(stats.norm.cdf(lam - stats.norm.isf(0.05)), rel=1e-9)
    assert power_of(one) > power_of(r)


def test_t_power_two_sample_matches_the_published_value() -> None:
    r = call(action="power", sample_size=64, **T2)
    assert r.status == "ok", r.message
    assert power_of(r) == pytest.approx(0.8015, abs=5e-5)
    assert rows(r)["Degrees of freedom"].latex == r"\nu=126"
    one_sample = call(action="power", sample_size=32, **{**T2, "design": "one_sample"})
    assert power_of(one_sample) == pytest.approx(0.7823, abs=5e-4)  # 31 d.f., lambda = 2.83


def test_sample_size_is_the_smallest_n_checked_at_n_and_n_minus_1() -> None:
    r = call(action="sample_size", target_power="0.8", **T2)
    assert r.status == "ok", r.message
    assert rows(r)["Smallest sufficient n per group"].latex == "n=64"
    assert power_of(r) >= 0.8 > float(rows(r)["Power at n = 63"].latex.split("=")[1])
    assert "does not" in r.checks[0].name
    z = call(
        action="sample_size", target_power="0.8", **Z1
    )  # (1.95996 + 0.84162)^2 / 0.25 = 31.4 -> 32
    assert rows(z)["Smallest sufficient n"].latex == "n=32"
    one_sided = call(action="sample_size", target_power="0.8", **{**Z1, "tails": "one_sided"})
    assert (
        rows(one_sided)["Smallest sufficient n"].latex == "n=25"
    )  # (1.64485 + 0.84162)^2 / 0.25 = 24.7


def test_power_and_sample_size_refusals() -> None:
    for kw in (
        {"alpha": None},
        {"effect_size": None},
        {"family": None},
        {"design": None},
        {"tails": None},
        {"sample_size": None},
    ):
        r = call(action="power", **({"sample_size": 20, **Z1} | kw))
        assert r.status == "conditions_not_satisfied", kw
    r = call(action="sample_size", **{**Z1, "effect_size": "0"}, target_power="0.8")
    assert r.reason == "invalid_test_input" and "zero effect" in r.message
    r = call(
        action="sample_size",
        **{**Z1, "tails": "one_sided", "effect_size": "-0.5"},
        target_power="0.8",
    )
    assert r.reason == "invalid_test_input"
    r = call(action="sample_size", **Z1)
    assert r.reason == "invalid_test_input" and "target_power" in r.message
    r = call(action="sample_size", **{**Z1, "effect_size": "0.0001"}, target_power="0.9")
    assert r.reason == "invalid_test_input" and "observations" in r.message
    r = call(action="power", sample_size=1, **T2)
    assert r.reason == "invalid_test_input"


def test_wrong_twin_two_sample_noncentrality_without_the_root_two(monkeypatch) -> None:
    monkeypatch.setattr(P, "_noncentrality", lambda design, e, n: e * n**0.5)
    withheld(call(action="power", sample_size=64, **T2))
    withheld(call(action="power", sample_size=32, **Z1 | {"design": "two_sample"}))


def test_wrong_twin_t_degrees_of_freedom_n_instead_of_n_minus_1(monkeypatch) -> None:
    monkeypatch.setattr(
        P, "_degrees_of_freedom", lambda design, n: n if design == "one_sample" else 2 * n
    )
    withheld(call(action="power", sample_size=10, **{**T2, "effect_size": "1"}))


def test_wrong_twin_z_critical_value_of_the_one_sided_level(monkeypatch) -> None:
    monkeypatch.setattr(P, "_z_critical", lambda alpha, tails: float(stats.norm.isf(alpha)))
    withheld(call(action="power", sample_size=32, **Z1))


def test_wrong_twin_z_power_without_the_lower_tail(monkeypatch) -> None:
    monkeypatch.setattr(
        P,
        "_power_z",
        lambda design, tails, e, a, n: float(
            stats.norm.sf(stats.norm.isf(a / 2) - P._noncentrality(design, e, n))
        ),
    )
    withheld(call(action="power", sample_size=20, **{**Z1, "effect_size": "0.1"}))


def test_wrong_twin_power_off_by_one_part_in_a_million(monkeypatch) -> None:
    real = P._power_z
    monkeypatch.setattr(P, "_power_z", lambda *a: real(*a) * 1.000001)
    # relative 1e-6 > the 1e-8 agreement required
    withheld(call(action="power", sample_size=32, **Z1))


def test_wrong_twin_sample_size_search_that_uses_n_degrees_of_freedom(monkeypatch) -> None:
    monkeypatch.setattr(
        P, "_degrees_of_freedom", lambda design, n: n if design == "one_sample" else 2 * n
    )
    withheld(
        call(
            action="sample_size",
            target_power="0.8",
            **{**T2, "design": "one_sample", "effect_size": "0.9"},
        )
    )


# ------------------------------------------------------------------------- confidence intervals


def interval(r) -> tuple[float, float]:
    text = rows(r)[next(k for k in rows(r) if "interval" in k.lower())].latex
    lo, hi = text.strip("[]").split(r",\ ")
    return float(lo), float(hi)


def test_mean_intervals_by_hand() -> None:
    # data 4, 8, 6, 9, 5: mean 6.4, s^2 = 17.2 / 4 = 4.3; t(0.975, 4) = 2.7764451 (table) -> 6.4 +/- 2.5748
    r = call(
        action="confidence_interval", interval="mean_t", level="0.95", samples=[[4, 8, 6, 9, 5]]
    )
    lo, hi = interval(r)
    half = 2.7764451 * (4.3 / 5) ** 0.5
    assert (lo, hi) == pytest.approx((6.4 - half, 6.4 + half), abs=1e-6)
    z = call(
        action="confidence_interval",
        interval="mean_z",
        level="0.95",
        samples=[[4, 8, 6, 9, 5]],
        known_sd=2,
    )
    lo, hi = interval(z)
    assert (lo, hi) == pytest.approx(
        (6.4 - 1.959964 * 2 / 5**0.5, 6.4 + 1.959964 * 2 / 5**0.5), abs=1e-5
    )
    assert "inverts the two-sided test" in z.checks[0].name


def test_proportion_intervals_against_published_values() -> None:
    # 7 successes of 20 at 95%: Wilson (0.1812, 0.5671), Clopper-Pearson (0.1539, 0.5922) (Brown, Cai, DasGupta; R binom)
    w = call(action="confidence_interval", interval="wilson", level="0.95", successes=7, trials=20)
    assert interval(w) == pytest.approx((0.1812, 0.5671), abs=5e-5)
    c = call(
        action="confidence_interval",
        interval="clopper_pearson",
        level="0.95",
        successes=7,
        trials=20,
    )
    assert interval(c) == pytest.approx((0.1539, 0.5922), abs=5e-5)
    zero = call(
        action="confidence_interval",
        interval="clopper_pearson",
        level="0.95",
        successes=0,
        trials=20,
    )
    assert interval(zero)[0] == 0 and interval(zero)[1] == pytest.approx(
        1 - 0.025 ** (1 / 20), abs=1e-9
    )
    full = call(
        action="confidence_interval", interval="wilson", level="0.9", successes=10, trials=10
    )
    assert interval(full)[1] == pytest.approx(1.0, abs=1e-12)


def test_interval_inputs_are_the_users() -> None:
    base = {"action": "confidence_interval", "interval": "wilson", "successes": 7, "trials": 20}
    assert call(**base).reason == "invalid_test_input"  # no level
    assert call(**base, level="95").reason == "invalid_test_input"
    assert call(action="confidence_interval", level="0.95").reason == "invalid_test_input"
    assert call(**base, level="0.95", samples=[[1.0, 2.0]]).reason == "invalid_test_input"
    t = {"action": "confidence_interval", "interval": "mean_t", "level": "0.95"}
    assert call(**t, samples=[[1.0]]).reason == "invalid_test_input"
    assert call(**t, samples=[[2.0, 2.0, 2.0]]).reason == "invalid_test_input"
    assert (
        call(
            action="confidence_interval", interval="mean_z", level="0.9", samples=[[1.0, 2.0]]
        ).reason
        == "invalid_test_input"
    )


def test_wrong_twin_z_critical_value_in_a_t_interval(monkeypatch) -> None:
    monkeypatch.setattr(stats.t, "isf", lambda q, df: stats.norm.isf(q))
    withheld(
        call(
            action="confidence_interval", interval="mean_t", level="0.95", samples=[[4, 8, 6, 9, 5]]
        )
    )


def test_wrong_twin_one_sided_critical_value_in_a_wilson_interval(monkeypatch) -> None:
    monkeypatch.setattr(stats.norm, "isf", lambda q: stats.norm.ppf(1 - 2 * q) if q < 0.5 else 0.0)
    withheld(
        call(action="confidence_interval", interval="wilson", level="0.95", successes=7, trials=20)
    )


def test_wrong_twin_clopper_pearson_with_shifted_beta_parameters(monkeypatch) -> None:
    real = stats.beta.ppf
    monkeypatch.setattr(stats.beta, "ppf", lambda q, a, b: real(q, a + 1, b))
    withheld(
        call(
            action="confidence_interval",
            interval="clopper_pearson",
            level="0.95",
            successes=7,
            trials=20,
        )
    )


def test_wrong_twin_a_mean_interval_with_n_instead_of_n_minus_1(monkeypatch) -> None:
    real = stats.t.isf
    monkeypatch.setattr(stats.t, "isf", lambda q, df: real(q, df + 1))
    withheld(
        call(
            action="confidence_interval", interval="mean_t", level="0.95", samples=[[4, 8, 6, 9, 5]]
        )
    )
