"""Ranking and recommender maths: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from itertools import combinations, pairwise
from typing import Any

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import ranking as rk


def run(**kwargs: Any) -> rk.RankingResult:
    return rk.ranking(rk.RankingInput(**kwargs))


def rows(result: rk.RankingResult) -> dict[str, str]:
    return {r.label: r.latex for r in result.rows}


def nums(text: str) -> list[float]:
    """Every decimal number in a LaTeX string."""
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


def one(text: str) -> float:
    return nums(text)[0]


def sigma(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def assert_ok(result: rk.RankingResult) -> None:
    assert result.status is Status.OK, result.message
    assert result.checks and all(getattr(c, "passed", False) for c in result.checks)


def assert_withheld(result: rk.RankingResult) -> None:
    assert (
        result.status is Status.NOT_VERIFIED
        and result.reason == "verification_failed"
        and not result.rows
    )


def assert_missing(result: rk.RankingResult) -> None:
    assert (
        result.status is Status.CONDITIONS_NOT_SATISFIED and result.reason == "convention_missing"
    )
    assert not result.rows


def twin(monkeypatch: pytest.MonkeyPatch, name: str, wrong: Callable[..., Any]) -> None:
    real = getattr(rk, name)
    monkeypatch.setattr(rk, name, lambda *a, **k: wrong(real(*a, **k)))


# --- metrics ------------------------------------------------------------------------------------------

GRADES = [3, 2, 3, 0, 1, 2]


def test_dcg_ndcg_exponential_by_hand() -> None:
    result = run(action="metrics", grades=GRADES, gain="exponential", k=6)
    assert_ok(result)
    dcg = 7 + 3 / math.log2(3) + 7 / 2 + 0 + 1 / math.log2(6) + 3 / math.log2(7)
    ideal = 7 + 7 / math.log2(3) + 3 / 2 + 3 / math.log2(5) + 1 / math.log2(6)
    found = rows(result)
    assert one(found["DCG@6 (decimal)"]) == pytest.approx(dcg, abs=1e-12)
    assert one(found["nDCG@6 (decimal)"]) == pytest.approx(dcg / ideal, abs=1e-12)
    assert "2^rel - 1" in result.conditions[0]


def test_linear_gain_cutoff_and_unretrieved_items() -> None:
    result = run(action="metrics", grades=[1, 0, 2], gain="linear", k=2, unretrieved_grades=[3])
    assert_ok(result)
    found = rows(result)
    assert one(found["DCG@2 (decimal)"]) == pytest.approx(1.0, abs=1e-12)
    # the unretrieved grade 3 leads the ideal list: 3 + 2 / log2(3)
    assert one(found["nDCG@2 (decimal)"]) == pytest.approx(1 / (3 + 2 / math.log2(3)), abs=1e-12)


def test_binary_metrics_by_hand() -> None:
    result = run(action="metrics", grades=[1, 0, 1, 0], gain="linear", k=3, relevant_threshold=1)
    assert_ok(result)
    found = rows(result)
    assert found["Precision@3"] == "\\frac{2}{3}"
    assert found["Recall@3"] == "1"
    assert found["Average precision AP (whole list)"] == "\\frac{5}{6}"  # (1/1 + 2/3) / 2
    assert found["Reciprocal rank (MRR for one list)"] == "1"
    missed = run(
        action="metrics",
        grades=[1, 0, 1],
        gain="linear",
        k=2,
        relevant_threshold=1,
        unretrieved_grades=[1, 1],
    )
    assert rows(missed)["Recall@2"] == "\\frac{1}{4}"


def test_err_by_hand() -> None:
    assert (
        rows(run(action="metrics", grades=[2, 0], gain="linear", k=2, max_grade=2))[
            "ERR = sum (1/r) R_r prod_{i<r}(1 - R_i)"
        ]
        == "\\frac{3}{4}"
    )
    both = run(action="metrics", grades=[1, 1], gain="linear", k=2, max_grade=1)
    assert_ok(both)
    assert (
        rows(both)["ERR = sum (1/r) R_r prod_{i<r}(1 - R_i)"] == "\\frac{5}{8}"
    )  # 1/2 + (1/2)(1/2)(1/2)


def test_metrics_refusals() -> None:
    assert_missing(run(action="metrics", grades=GRADES, k=3))
    assert_missing(run(action="metrics", grades=GRADES, gain="linear"))
    assert run(action="metrics", grades=[-1, 1], gain="linear", k=2).reason == "out_of_range"
    assert (
        run(action="metrics", grades=[1, 4], gain="linear", k=2, max_grade=2).reason
        == "out_of_range"
    )


def test_wrong_dcg_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_dcg", lambda v: v + sp.Rational(1, 10**6))
    assert_withheld(run(action="metrics", grades=GRADES, gain="exponential", k=6))


# --- auc ----------------------------------------------------------------------------------------------


def test_auc_logloss_accuracy_by_hand() -> None:
    result = run(
        action="auc",
        scores=["0.9", "0.8", "0.8", "0.3", "0.1"],
        labels=[1, 0, 1, 0, 0],
        scores_are_probabilities=True,
        threshold="0.5",
    )
    assert_ok(result)
    found = rows(result)
    assert found["Mann-Whitney U (ties count 1/2)"] == "\\frac{11}{2}"
    assert found["AUC = U / (n+ n-)"] == "\\frac{11}{12}"
    expected = -(math.log(0.9) + math.log(0.2) + math.log(0.8) + math.log(0.7) + math.log(0.9)) / 5
    assert one(found["Log loss (decimal)"]) == pytest.approx(expected, abs=1e-12)
    assert found["Accuracy at threshold 0.5 (predict 1 when score >= threshold)"] == "\\frac{4}{5}"


def test_auc_with_clipping_and_refusals() -> None:
    clipped = run(
        action="auc",
        scores=["1", "0"],
        labels=[0, 1],
        scores_are_probabilities=True,
        clip_eps="1/100",
    )
    assert_ok(clipped)
    assert one(rows(clipped)["Log loss (decimal)"]) == pytest.approx(-math.log(0.01), abs=1e-12)
    assert (
        run(action="auc", scores=["1", "0"], labels=[0, 1], scores_are_probabilities=True).reason
        == "degenerate"
    )
    assert run(action="auc", scores=["1", "2"], labels=[1, 1]).reason == "degenerate"
    assert run(action="auc", scores=["1", "2"], labels=[1]).reason == "shape_mismatch"
    no_loss = run(action="auc", scores=["3", "1", "2"], labels=[1, 0, 1])
    assert_ok(no_loss)
    assert "Log loss (decimal)" not in rows(no_loss)


def test_wrong_auc_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_mann_whitney", lambda v: v + sp.Rational(1, 10**6))
    assert_withheld(run(action="auc", scores=["1", "2", "3"], labels=[0, 1, 1]))


# --- Bradley-Terry ------------------------------------------------------------------------------------

WINS = [[0, 3, 1], [1, 0, 2], [2, 1, 0]]


def test_bradley_terry_start_and_first_mm_step() -> None:
    result = run(
        action="bradley_terry",
        wins=WINS,
        strengths=[1, 1, 1],
        identifiability="reference",
        reference_item=0,
        steps=1,
    )
    assert_ok(result)
    found = rows(result)
    assert one(found["Log-likelihood at the starting strengths (decimal)"]) == pytest.approx(
        10 * math.log(0.5), abs=1e-12
    )
    assert found["Gradient d loglik / d ln p_i at the start"].replace(" ", "") == (
        "\\left[\\begin{matrix}\\frac{1}{2}\\\\-\\frac{1}{2}\\\\0\\end{matrix}\\right]"
    )
    # by hand: p0 = 4/3.5, p1 = 3/3.5, p2 = 3/3, normalised by p0 -> (1, 3/4, 7/8)
    assert nums(found["MM step 1: strengths (decimal)"]) == pytest.approx([1.0, 0.75, 0.875])


def test_bradley_terry_mle_of_two_items() -> None:
    result = run(
        action="bradley_terry", wins=[[0, 3], [1, 0]], identifiability="reference", reference_item=0
    )
    assert_ok(result)
    assert nums(rows(result)["MLE strengths by Newton's method (decimal)"]) == pytest.approx(
        [1.0, 1 / 3]
    )
    assert "unique up to scale" in " ".join(result.conditions)


def test_bradley_terry_mle_matches_mm_and_sum_one() -> None:
    result = run(
        action="bradley_terry", wins=WINS, strengths=[1, 2, 3], identifiability="sum_one", steps=50
    )
    assert_ok(result)
    mle = nums(rows(result)["MLE strengths by Newton's method (decimal)"])
    last = nums(rows(result)["MM step 50: strengths (decimal)"])
    assert sum(mle) == pytest.approx(1.0)
    assert last == pytest.approx(mle, abs=1e-3)


def test_bradley_terry_without_mle() -> None:
    result = run(
        action="bradley_terry", wins=[[0, 2, 0], [0, 0, 0], [1, 1, 0]], identifiability="sum_one"
    )
    assert result.status is Status.OK
    assert "does not exist" in " ".join(result.conditions)
    assert "MLE strengths by Newton's method (decimal)" not in rows(result)


def test_bradley_terry_refusals() -> None:
    assert_missing(run(action="bradley_terry", wins=WINS))
    assert_missing(run(action="bradley_terry", wins=WINS, identifiability="reference"))
    assert_missing(run(action="bradley_terry", wins=WINS, identifiability="sum_one", steps=3))
    assert (
        run(action="bradley_terry", wins=[[0, 0], [0, 0]], identifiability="sum_one").reason
        == "degenerate"
    )
    assert (
        run(action="bradley_terry", wins=[[1, 1], [1, 1]], identifiability="sum_one").reason
        == "out_of_range"
    )


def test_wrong_mm_step_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_mm_step", lambda v: [x * (1 + mp.mpf("1e-6")) for x in v])
    assert_withheld(
        run(
            action="bradley_terry",
            wins=WINS,
            strengths=[1, 1, 1],
            identifiability="sum_one",
            steps=2,
        )
    )


def test_wrong_bt_gradient_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_bt_gradient", lambda g: [g[0] + sp.Rational(1, 10**6), *g[1:]])
    assert_withheld(
        run(action="bradley_terry", wins=WINS, strengths=[1, 2, 3], identifiability="sum_one")
    )


# --- feature Bradley-Terry and online SGD ------------------------------------------------------------


def test_feature_bt_probability_loss_and_gradient() -> None:
    result = run(
        action="feature_bt",
        w=["0.5", "-1"],
        x_a=[1, 2],
        x_b=[0, 1],
        a_won=True,
        l2="0.1",
        w0=[0, 0],
    )
    assert_ok(result)
    found = rows(result)
    p = sigma(-0.5)  # d = (1, 1), z = 0.5 - 1
    assert one(found["P(A beats B) (decimal)"]) == pytest.approx(p, abs=1e-12)
    assert one(found["Loss (decimal)"]) == pytest.approx(-math.log(p), abs=1e-12)
    gradient = nums(found["Gradient of the MAP objective (decimal)"])
    assert gradient == pytest.approx([(p - 1) + 0.1 * 0.5, (p - 1) + 0.1 * -1], abs=1e-12)


def test_feature_bt_probability_only_and_refusals() -> None:
    only = run(action="feature_bt", w=[0, 0], x_a=[1, 2], x_b=[0, 1])
    assert_ok(only)
    assert rows(only)["P(A beats B) = sigma(z)"] == "\\frac{1}{2}"
    assert_missing(run(action="feature_bt", w=[0, 0], x_a=[1, 2], x_b=[0, 1], a_won=True, l2="0.1"))


def test_wrong_feature_gradient_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_bce_grad_logit", lambda v: v + sp.Rational(1, 10**6))
    assert_withheld(run(action="feature_bt", w=["0.5", "-1"], x_a=[1, 2], x_b=[0, 1], a_won=True))


def test_online_steps_match_project_rank_update() -> None:
    result = run(
        action="online_step",
        w=[0, 0],
        w0=[0, 0],
        lr0="0.3",
        tau=50,
        l2="0.01",
        n_updates=0,
        coverage_reg=1,
        comparisons=[
            {"x_a": [1, 0], "x_b": [0, 1], "a_won": True},
            {"x_a": [1, 1], "x_b": [0, 1], "a_won": False},
        ],
    )
    assert_ok(result)
    found = rows(result)
    # step 1 by hand: d = (1, -1), z = 0, p = 1/2, gradient (p - 1) d = (-1/2, 1/2), w = 0.3 * (1/2, -1/2)
    assert nums(found["Step 1: weights after the step (decimal)"]) == pytest.approx([0.15, -0.15])
    lr2 = 0.3 / (1 + 1 / 50)
    w = np.array([0.15, -0.15])
    d2 = np.array([1.0, 0.0])
    p2 = sigma(float(w @ d2))
    expected = w - lr2 * ((p2 - 0) * d2 + 0.01 * w)
    assert nums(found["Step 2: weights after the step (decimal)"]) == pytest.approx(
        list(expected), abs=1e-12
    )
    assert (
        found["Step 2: learning rate lr0/(1 + t/tau), t = 1"] == "\\frac{5}{17}"
    )  # 0.3 / (1 + 1/50)
    assert "Coverage matrix A = lambda I + sum d d^T after all steps" in found
    assert (
        found["Coverage matrix A = lambda I + sum d d^T after all steps"].replace(" ", "")
        == (
            "\\left[\\begin{matrix}3&-1\\\\-1&2\\end{matrix}\\right]"  # I + (1,-1)(1,-1)^T + (1,0)(1,0)^T
        )
    )


def test_online_step_needs_every_hyperparameter() -> None:
    base: dict[str, Any] = dict(
        action="online_step",
        w=[0, 0],
        w0=[0, 0],
        lr0="0.3",
        tau=50,
        l2="0.01",
        n_updates=0,
        comparisons=[{"x_a": [1, 0], "x_b": [0, 1], "a_won": True}],
    )
    assert_ok(run(**base))
    for missing in ("lr0", "tau", "l2", "n_updates", "w0"):
        trimmed = {k: v for k, v in base.items() if k != missing}
        assert_missing(run(**trimmed))


def test_wrong_online_update_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(
        monkeypatch,
        "_online_run",
        lambda out: [[x + mp.mpf("1e-6") for x in step] for step in out],
    )
    assert_withheld(
        run(
            action="online_step",
            w=[0, 0],
            w0=[0, 0],
            lr0="0.3",
            tau=50,
            l2="0.01",
            n_updates=0,
            comparisons=[{"x_a": [1, 0], "x_b": [0, 1], "a_won": True}],
        )
    )


# --- Elo ----------------------------------------------------------------------------------------------


def test_elo_update_and_sgd_reading() -> None:
    result = run(action="elo", rating_a=1500, rating_b=1400, k_factor=32, scale=400, score_a=1)
    assert_ok(result)
    found = rows(result)
    e = 1 / (1 + 10 ** (-100 / 400))
    assert one(found["Expected score of A (decimal)"]) == pytest.approx(e, abs=1e-12)
    assert one(found["New rating of A (decimal)"]) == pytest.approx(1500 + 32 * (1 - e), abs=1e-10)
    assert one(found["New rating of B (decimal)"]) == pytest.approx(1400 - 32 * (1 - e), abs=1e-10)


def test_elo_equal_ratings_and_refusals() -> None:
    result = run(action="elo", rating_a=1000, rating_b=1000, k_factor=20, scale=400, score_a="1/2")
    assert rows(result)["Expected score of A, 1/(1 + 10^((r_B - r_A)/scale))"] == "\\frac{1}{2}"
    assert rows(result)["New rating of A, r_A + K (S - E)"] == "1000"
    for missing in ("scale", "k_factor", "score_a"):
        args = dict(action="elo", rating_a=1500, rating_b=1400, k_factor=32, scale=400, score_a=1)
        del args[missing]
        assert_missing(run(**args))


def test_wrong_elo_update_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_elo_update", lambda t: (t[0], t[1] + sp.Rational(1, 10**6), t[2]))
    assert_withheld(
        run(action="elo", rating_a=1500, rating_b=1400, k_factor=32, scale=400, score_a=1)
    )


# --- Plackett-Luce ------------------------------------------------------------------------------------


def test_plackett_luce_by_hand() -> None:
    result = run(
        action="plackett_luce", weights=[3, 2, 1], parametrisation="weights", order=[0, 2, 1]
    )
    assert_ok(result)
    assert (
        rows(result)["P(ranking) = prod_i v_(i) / sum_{j >= i} v_(j)"] == "\\frac{1}{6}"
    )  # 3/6 * 1/3 * 1
    log_scores = run(
        action="plackett_luce",
        weights=["0.3", "0.2", "0.1"],
        parametrisation="log_scores",
        order=[1, 0, 2],
    )
    assert_ok(log_scores)
    v = np.exp([0.3, 0.2, 0.1])
    assert one(rows(log_scores)["P(ranking) (decimal)"]) == pytest.approx(
        v[1] / v.sum() * v[0] / (v[0] + v[2]), abs=1e-12
    )


def test_plackett_luce_gradient_two_items() -> None:
    result = run(action="plackett_luce", weights=[1, 3], parametrisation="weights", order=[1, 0])
    # P = 3/4; d ln P / d theta_1 = 1 - 3/4 = 1/4, d ln P / d theta_0 = 1 - (1/4 + 1) = -1/4
    assert rows(result)["Gradient of the log-likelihood in the log-scores"].replace(" ", "") == (
        "\\left[\\begin{matrix}-\\frac{1}{4}\\\\\\frac{1}{4}\\end{matrix}\\right]"
    )


def test_plackett_luce_refusals() -> None:
    assert_missing(run(action="plackett_luce", weights=[1, 2], order=[0, 1]))
    assert (
        run(action="plackett_luce", weights=[1, 2], parametrisation="weights", order=[0, 0]).reason
        == "shape_mismatch"
    )
    assert (
        run(action="plackett_luce", weights=[1, -2], parametrisation="weights", order=[0, 1]).reason
        == "out_of_range"
    )


def test_wrong_plackett_luce_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_pl_grad_theta", lambda g: [g[0] + sp.Rational(1, 10**6), *g[1:]])
    assert_withheld(
        run(action="plackett_luce", weights=[3, 2, 1], parametrisation="weights", order=[0, 2, 1])
    )


# --- LinUCB -------------------------------------------------------------------------------------------


def test_linucb_width_and_sherman_morrison() -> None:
    result = run(
        action="linucb",
        differences=[[1, 0], [1, 1]],
        lambda_reg=1,
        candidate=[0, 1],
        observed=[0, 1],
        p_values=["1/2", "4/5"],
        observed_p="3/5",
    )
    assert_ok(result)
    found = rows(result)
    assert (
        found["A"].replace(" ", "") == "\\left[\\begin{matrix}3&1\\\\1&2\\end{matrix}\\right]"
    )  # I + dd^T + dd^T
    assert one(found["Width (decimal)"]) == pytest.approx(math.sqrt(3 / 5), abs=1e-12)
    updated = found["Width of the candidate after observing it (A)"]
    assert updated == "\\frac{\\sqrt{6}}{4}"  # A' = [[3,1],[1,3]], d^T A'^-1 d = 3/8
    # weighted: c = (1/4, 4/25), A_w = I + c0 e1 e1^T + c1 [[1,1],[1,1]]
    c0, c1 = 0.25, 0.16
    a_w = np.array([[1 + c0 + c1, c1], [c1, 1 + c1]])
    width_w = math.sqrt((np.linalg.inv(a_w))[1, 1])
    assert one(found["Width with p(1-p) weights (decimal)"]) == pytest.approx(width_w, abs=1e-12)
    assert one(found["Weighted width divided by unweighted width (decimal)"]) == pytest.approx(
        width_w / math.sqrt(3 / 5), abs=1e-12
    )
    c_obs = 0.6 * 0.4
    a_new = a_w + c_obs * np.outer([0, 1], [0, 1])
    assert "Width of the candidate after observing it (weighted A)" in found
    assert math.sqrt(np.linalg.inv(a_new)[1, 1]) < width_w  # observing d shrinks its own width


def test_linucb_from_a_matrix_and_refusals() -> None:
    result = run(action="linucb", a_matrix=[[2, 0], [0, 4]], candidate=[2, 4])
    assert_ok(result)
    assert rows(result)["Width sqrt(d^T A^-1 d)"] == "\\sqrt{6}"  # 4/2 + 16/4 = 6


def test_linucb_refusals() -> None:
    assert_missing(run(action="linucb", differences=[[1, 0]], candidate=[1, 0]))
    assert (
        run(action="linucb", a_matrix=[[1, 2], [2, 1]], candidate=[1, 0]).reason
        == "not_positive_definite"
    )
    assert (
        run(
            action="linucb",
            differences=[[1, 0]],
            lambda_reg=1,
            candidate=[1, 0],
            p_values=["1/2", "1/2"],
        ).reason
        == "shape_mismatch"
    )


def test_wrong_sherman_morrison_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_inverse_update", lambda m: m + sp.eye(m.rows) * sp.Rational(1, 10**6))
    assert_withheld(
        run(action="linucb", differences=[[1, 0]], lambda_reg=1, candidate=[0, 1], observed=[0, 1])
    )


# --- bandits ------------------------------------------------------------------------------------------


def test_ucb1_by_hand() -> None:
    result = run(action="ucb1", counts=[3, 5, 2], reward_sums=[2, 3, 2], exploration_c=2)
    assert_ok(result)
    found = rows(result)
    t = 10
    expected = [
        2 / 3 + math.sqrt(2 * math.log(t) / 3),
        3 / 5 + math.sqrt(2 * math.log(t) / 5),
        1 + math.sqrt(2 * math.log(t) / 2),
    ]
    for k, value in enumerate(expected):
        assert one(found[f"Arm {k}: index (decimal)"]) == pytest.approx(value, abs=1e-12)
    assert found["Arm to pull next"] == "2"


def test_ucb1_unpulled_arm_and_refusals() -> None:
    result = run(action="ucb1", counts=[0, 4], reward_sums=[0, 2], exploration_c=2)
    assert_ok(result)
    assert rows(result)["Arm 0: index"] == "\\infty" and rows(result)["Arm to pull next"] == "0"
    assert_missing(run(action="ucb1", counts=[1, 2], reward_sums=[1, 1]))
    assert (
        run(action="ucb1", counts=[1, 2], reward_sums=[2, 1], exploration_c=2).reason
        == "out_of_range"
    )
    assert (
        run(action="ucb1", counts=[0, 0], reward_sums=[0, 0], exploration_c=2).reason
        == "degenerate"
    )


def test_wrong_ucb_index_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_ucb_index", lambda v: v + sp.Rational(1, 10**6))
    assert_withheld(run(action="ucb1", counts=[3, 5], reward_sums=[2, 3], exploration_c=2))


def test_thompson_probability_best_by_hand() -> None:
    result = run(
        action="thompson_beta", counts=[2, 2], reward_sums=[2, 0], prior_alpha=1, prior_beta=1
    )
    assert_ok(result)
    found = rows(result)
    # Beta(3, 1) against Beta(1, 3): 1 - 3 B(3, 4) = 1 - 3 * (2! 3! / 6!) = 19/20
    assert found["P(arm 0 is best), exact"] == "\\frac{19}{20}"
    assert found["P(arm 1 is best), exact"] == "\\frac{1}{20}"
    assert found["Arm 0: posterior mean"] == "\\frac{3}{4}"
    flat = run(
        action="thompson_beta", counts=[0, 0, 0], reward_sums=[0, 0, 0], prior_alpha=1, prior_beta=1
    )
    assert rows(flat)["P(arm 2 is best), exact"] == "\\frac{1}{3}"


def test_thompson_non_integer_prior_is_numerical() -> None:
    result = run(
        action="thompson_beta",
        counts=[1, 1],
        reward_sums=[1, 0],
        prior_alpha="1/2",
        prior_beta="1/2",
    )
    assert_ok(result)
    assert "numerical" in " ".join(result.conditions)
    assert any("(decimal, quadrature)" in label for label in rows(result))


def test_thompson_refusals() -> None:
    assert_missing(run(action="thompson_beta", counts=[1, 1], reward_sums=[1, 0], prior_alpha=1))
    assert (
        run(
            action="thompson_beta",
            counts=[2, 1],
            reward_sums=["1/2", 0],
            prior_alpha=1,
            prior_beta=1,
        ).reason
        == "out_of_range"
    )
    assert (
        run(
            action="thompson_beta", counts=[1] * 5, reward_sums=[0] * 5, prior_alpha=1, prior_beta=1
        ).reason
        == "too_large"
    )


def test_wrong_probability_best_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(
        monkeypatch,
        "_prob_best_exact",
        lambda v: [v[0] + sp.Rational(1, 10**6), v[1] - sp.Rational(1, 10**6)],
    )
    assert_withheld(
        run(action="thompson_beta", counts=[2, 2], reward_sums=[2, 0], prior_alpha=1, prior_beta=1)
    )


# --- off-policy ---------------------------------------------------------------------------------------

LOGGED = [
    {"action": 0, "reward": 1, "logging_propensity": "1/4"},
    {"action": 1, "reward": 0, "logging_propensity": "3/4"},
]


def test_logged_estimators_by_hand() -> None:
    result = run(
        action="off_policy",
        target_policy=["1/2", "1/2"],
        logged=LOGGED,
        clip=1,
        reward_model=["1/2", 0],
    )
    assert_ok(result)
    found = rows(result)
    assert found["IPS = mean of w r"] == "1"  # weights (2, 2/3): (2 * 1 + 0) / 2
    assert found["SNIPS = sum w r / sum w"] == "\\frac{3}{4}"  # 2 / (8/3)
    assert found["Clipped IPS (weights capped at 1)"] == "\\frac{1}{2}"
    assert (
        found["Doubly robust estimate"] == "\\frac{3}{4}"
    )  # DM = 1/4; ((1/4 + 2 * 1/2) + (1/4 + 0)) / 2


def test_table_ips_is_unbiased_with_true_propensities() -> None:
    result = run(
        action="off_policy",
        target_policy=["1/2", "1/2"],
        true_rewards=[1, 0],
        logging_policy=["1/4", "3/4"],
    )
    assert_ok(result)
    found = rows(result)
    assert found["True value of the target policy, sum_a pi(a) r(a)"] == "\\frac{1}{2}"
    assert found["Bias of IPS"] == "0"


def test_table_bias_with_wrong_logged_propensity() -> None:
    result = run(
        action="off_policy",
        target_policy=["1/2", "1/2"],
        true_rewards=[1, 0],
        logging_policy=["1/4", "3/4"],
        assumed_logging=["1/2", "1/2"],
        clip=1,
    )
    assert_ok(result)
    found = rows(result)
    # E[IPS] = (1/4)(1/2)/(1/2) * 1 = 1/4, bias = pi0 r0 (mu0/mu0_logged - 1) = (1/2)(1/2 - 1) = -1/4
    assert found["Expected IPS estimate, sum_a mu(a) (pi(a)/mu_logged(a)) r(a)"] == "\\frac{1}{4}"
    assert found["Bias of IPS"] == "- \\frac{1}{4}"
    assert "biased" in " ".join(result.conditions)


def test_table_support_violation_and_doubly_robust() -> None:
    result = run(
        action="off_policy",
        target_policy=["1/2", "1/2"],
        true_rewards=[0, 2],
        logging_policy=[1, 0],
        reward_model=[0, 1],
    )
    assert_ok(result)
    found = rows(result)
    assert (
        found["Bias of IPS"] == "-1"
    )  # the action the target plays but never logged carries all of the value
    assert "Support violation" in " ".join(result.conditions)
    # doubly robust recovers the part through the reward model: DM = 1/2, correction on a=0 is 0
    assert found["Expected doubly robust estimate"] == "\\frac{1}{2}"


def test_off_policy_refusals() -> None:
    assert (
        run(action="off_policy", target_policy=["1/2", "1/4"], logged=LOGGED).reason
        == "out_of_range"
    )
    assert run(action="off_policy", target_policy=["1/2", "1/2"]).reason == "parse_error"
    assert_missing(run(action="off_policy", target_policy=["1/2", "1/2"], true_rewards=[1, 0]))
    zero = [{"action": 0, "reward": 1, "logging_propensity": 0}]
    assert (
        run(action="off_policy", target_policy=["1/2", "1/2"], logged=zero).reason == "out_of_range"
    )
    assert (
        run(
            action="off_policy",
            target_policy=["1/2", "1/2"],
            true_rewards=[1, 0],
            logging_policy=["1/2", "1/2"],
            assumed_logging=[1, 0],
        ).reason
        == "support_violation"
    )


def test_wrong_weights_are_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_weights", lambda w: [w[0] + sp.Rational(1, 10**6), *w[1:]])
    assert_withheld(run(action="off_policy", target_policy=["1/2", "1/2"], logged=LOGGED))


# --- click models -------------------------------------------------------------------------------------


def test_position_based_by_hand() -> None:
    result = run(
        action="click_model",
        click_kind="position_based",
        examination=[1, "1/2"],
        attractiveness=["1/2", "1/2"],
    )
    assert_ok(result)
    found = rows(result)
    assert found["Expected number of clicks"] == "\\frac{3}{4}"
    assert found["P(no click) = prod (1 - theta_k alpha_k)"] == "\\frac{3}{8}"


def test_cascade_by_hand() -> None:
    result = run(action="click_model", click_kind="cascade", attractiveness=["1/2", "1/2"])
    assert_ok(result)
    found = rows(result)
    assert found["P(no click) = prod (1 - alpha_i)"] == "\\frac{1}{4}"
    assert (
        found["Expected reciprocal rank of the click (ERR when alpha = R)"] == "\\frac{5}{8}"
    )  # 1/2 + (1/4)/2


def test_click_refusals() -> None:
    assert_missing(run(action="click_model", attractiveness=["1/2"]))
    assert (
        run(
            action="click_model",
            click_kind="position_based",
            attractiveness=["1/2", "1/2"],
            examination=[1],
        ).reason
        == "shape_mismatch"
    )
    assert (
        run(action="click_model", click_kind="cascade", attractiveness=["3/2"]).reason
        == "out_of_range"
    )


def test_wrong_cascade_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(
        monkeypatch,
        "_cascade_probs",
        lambda t: ([t[0][0] + sp.Rational(1, 10**6), *t[0][1:]], t[1]),
    )
    assert_withheld(run(action="click_model", click_kind="cascade", attractiveness=["1/2", "1/2"]))


# --- PageRank -----------------------------------------------------------------------------------------


def test_pagerank_symmetric_two_cycle() -> None:
    result = run(
        action="pagerank", adjacency=[[0, 1], [1, 0]], damping="17/20", teleport=["1/2", "1/2"]
    )
    assert_ok(result)
    assert nums(rows(result)["PageRank (decimal)"]) == pytest.approx([0.5, 0.5])


def test_pagerank_with_a_dangling_node_matches_numpy() -> None:
    result = run(
        action="pagerank",
        adjacency=[[0, 1, 0], [0, 0, 1], [0, 0, 0]],
        damping="1/2",
        teleport=["1/3", "1/3", "1/3"],
        dangling="uniform",
    )
    assert_ok(result)
    p = np.array([[0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3]])
    v = np.ones(3) / 3
    expected = np.linalg.solve(np.eye(3) - 0.5 * p.T, 0.5 * v)
    assert nums(rows(result)["PageRank (decimal)"]) == pytest.approx(list(expected), abs=1e-12)
    assert "uniform" in " ".join(result.conditions)


def test_pagerank_conventions_are_the_users() -> None:
    sink = [[0, 1], [0, 0]]
    assert_missing(run(action="pagerank", adjacency=sink, damping="1/2", teleport=["1/2", "1/2"]))
    assert_missing(
        run(action="pagerank", adjacency=sink, teleport=["1/2", "1/2"], dangling="uniform")
    )
    assert_missing(run(action="pagerank", adjacency=sink, damping="1/2", dangling="uniform"))
    assert (
        run(
            action="pagerank",
            adjacency=sink,
            damping="1",
            teleport=["1/2", "1/2"],
            dangling="uniform",
        ).reason
        == "out_of_range"
    )
    stay = run(
        action="pagerank",
        adjacency=sink,
        damping="1/2",
        teleport=["1/2", "1/2"],
        dangling="self_loop",
    )
    assert_ok(stay)
    # a sink that keeps itself: x1 = 1/2 x0 * ... solved by hand: x = (1/4 * ... ) -> x0 = 1/4 + 0 = 1/4 of the mass
    assert nums(rows(stay)["PageRank (decimal)"]) == pytest.approx([0.25, 0.75])


def test_wrong_pagerank_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(
        monkeypatch,
        "_pagerank_solve",
        lambda x: x + sp.Matrix([sp.Rational(1, 10**6), -sp.Rational(1, 10**6)]),
    )
    assert_withheld(
        run(action="pagerank", adjacency=[[0, 1], [1, 0]], damping="1/2", teleport=["1/4", "3/4"])
    )


# --- matrix factorisation -----------------------------------------------------------------------------


def test_als_one_by_one_by_hand() -> None:
    result = run(
        action="matrix_factorisation",
        ratings=[[4]],
        mask=[[1]],
        rank=1,
        ridge=1,
        user_factors=[[1]],
        item_factors=[[1]],
        steps=1,
    )
    assert_ok(result)
    found = rows(result)
    # u = v r / (v^2 + 1) = 2, then v = u r / (u^2 + 1) = 8/5; loss = (4 - 16/5)^2 + 4 + 64/25
    assert one(found["Loss at the start (decimal)"]) == pytest.approx(9 + 2)
    assert one(found["Step 1: loss after the user and item updates (decimal)"]) == pytest.approx(
        0.64 + 4 + 2.56
    )
    assert one(found["Item factors V after the last step (decimal)"]) == pytest.approx(1.6)


def test_als_loss_decreases_over_many_steps() -> None:
    result = run(
        action="matrix_factorisation",
        ratings=[[5, 3, 0], [4, 0, 1], [1, 1, 5]],
        mask=[[1, 1, 0], [1, 0, 1], [1, 1, 1]],
        rank=2,
        ridge="0.1",
        user_factors=[[1, 0], [0, 1], [1, 1]],
        item_factors=[[1, 1], [1, 0], [0, 1]],
        steps=20,
    )
    assert_ok(result)
    losses = [one(v) for k, v in rows(result).items() if k.startswith("Step ") and "loss" in k]
    assert len(losses) == 20 and all(a >= b - 1e-12 for a, b in pairwise(losses))


def test_als_refusals() -> None:
    base: dict[str, Any] = dict(
        action="matrix_factorisation",
        ratings=[[4]],
        mask=[[1]],
        rank=1,
        ridge=1,
        user_factors=[[1]],
        item_factors=[[1]],
        steps=1,
    )
    for missing in ("ridge", "steps", "rank"):
        assert_missing(run(**{k: v for k, v in base.items() if k != missing}))
    assert run(**{**base, "mask": [[2]]}).reason == "shape_mismatch"
    assert (
        run(**{**base, "ridge": 0, "item_factors": [[0]]}).reason == "degenerate"
    )  # singular normal equations


def test_wrong_als_half_step_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    twin(monkeypatch, "_als_half", lambda out: [[x + mp.mpf("1e-6") for x in r] for r in out])
    assert_withheld(
        run(
            action="matrix_factorisation",
            ratings=[[4]],
            mask=[[1]],
            rank=1,
            ridge=1,
            user_factors=[[1]],
            item_factors=[[1]],
            steps=1,
        )
    )


def test_bpr_by_hand() -> None:
    result = run(
        action="bpr",
        user=[1, "1/2"],
        positive_item=[1, 0],
        negative_item=[0, 0],
        ridge=0,
        lr="1/10",
    )
    assert_ok(result)
    found = rows(result)
    x = 1.0  # u . (v_i - v_j)
    s = sigma(x)
    assert one(found["Loss (decimal)"]) == pytest.approx(math.log(1 + math.exp(-x)), abs=1e-12)
    assert nums(found["Gradient in u (decimal)"]) == pytest.approx(
        [-(1 - s), 0.0], abs=1e-12
    )  # -(1 - sigma) (v_i - v_j)
    assert nums(found["Gradient in v_i (decimal)"]) == pytest.approx(
        [-(1 - s), -(1 - s) * 0.5], abs=1e-12
    )
    assert nums(found["Gradient in v_j (decimal)"]) == pytest.approx(
        [(1 - s), (1 - s) * 0.5], abs=1e-12
    )


def test_bpr_regulariser_and_refusals() -> None:
    result = run(action="bpr", user=[1], positive_item=[2], negative_item=[1], ridge="1/10")
    assert_ok(result)
    x = 1 * (2 - 1)
    assert one(rows(result)["Loss (decimal)"]) == pytest.approx(
        math.log(1 + math.exp(-x)) + 0.1 * (1 + 4 + 1), abs=1e-12
    )
    assert_missing(run(action="bpr", user=[1], positive_item=[2], negative_item=[1]))
    assert (
        run(action="bpr", user=[1], positive_item=[2, 3], negative_item=[1], ridge=0).reason
        == "shape_mismatch"
    )


def test_wrong_bpr_gradient_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = rk._sigma
    monkeypatch.setattr(rk, "_sigma", lambda z: real(z) + sp.Rational(1, 10**6))
    # the loss and gradient both use the shifted sigma, but the independent loss differs
    assert_withheld(run(action="bpr", user=[1], positive_item=[2], negative_item=[1], ridge=0))


# --- top-k with a group cap ---------------------------------------------------------------------------


def test_group_cap_greedy_by_hand() -> None:
    scores = [9, 8, 7, 6, 5, 4]
    groups = ["a", "a", "a", "b", "b", "c"]
    result = run(action="top_k_group_cap", scores=scores, groups=groups, k=4, max_share="1/2")
    assert_ok(result)
    found = rows(result)
    assert found["Cap per group, max(1, ceil(k * max_share))"] == "2"
    assert found["Chosen items in order"] == "0, 1, 3, 4"  # item 2 is skipped: group a is full
    assert found["Total score"] == "28"
    best = max(
        sum(scores[i] for i in s)
        for s in combinations(range(6), 4)
        if all(sum(groups[i] == g for i in s) <= 2 for g in "abc")
    )
    assert best == 28


def test_group_cap_short_list_exclusion_and_no_groups() -> None:
    short = run(
        action="top_k_group_cap",
        scores=[9, 8, 7, 6],
        groups=["a", "a", "a", "b"],
        k=4,
        max_share="1/4",
    )
    assert_ok(short)
    assert rows(short)["Chosen items in order"] == "0, 3"  # cap 1 per group
    assert "fewer than k" in " ".join(short.conditions)
    plain = run(action="top_k_group_cap", scores=[1, 3, 2], k=2, exclude=[1])
    assert_ok(plain)
    assert rows(plain)["Chosen items in order"] == "2, 0"
    ties = run(action="top_k_group_cap", scores=[5, 5, 5], k=2)
    assert rows(ties)["Chosen items in order"] == "0, 1"  # ties: lower index first


def test_group_cap_refusals() -> None:
    assert_missing(run(action="top_k_group_cap", scores=[1, 2]))
    assert_missing(run(action="top_k_group_cap", scores=[1, 2], k=1, groups=["a", "b"]))
    assert (
        run(action="top_k_group_cap", scores=[1, 2], k=1, groups=["a"], max_share="1/2").reason
        == "shape_mismatch"
    )
    assert run(action="top_k_group_cap", scores=list(range(11)), k=2).reason == "too_large"


def test_a_greedy_that_ignores_the_cap_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rk, "_greedy_top_k", lambda scores, groups, k, cap, exclude: [0, 1, 2, 3])
    assert_withheld(
        run(
            action="top_k_group_cap",
            scores=[9, 8, 7, 6, 5, 4],
            groups=["a", "a", "a", "b", "b", "c"],
            k=4,
            max_share="1/2",
        )
    )


def test_a_suboptimal_greedy_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rk, "_greedy_top_k", lambda scores, groups, k, cap, exclude: [0, 1, 3, 5])
    assert_withheld(
        run(
            action="top_k_group_cap",
            scores=[9, 8, 7, 6, 5, 4],
            groups=["a", "a", "a", "b", "b", "c"],
            k=4,
            max_share="1/2",
        )
    )
