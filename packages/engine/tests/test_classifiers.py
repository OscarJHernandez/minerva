"""Classifiers on explicit data: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import classifiers as cl


def run(**kwargs: Any) -> cl.ClassifierResult:
    return cl.classifier(cl.ClassifierInput(**kwargs))


def rows(result: cl.ClassifierResult) -> dict[str, str]:
    return {row.label: row.latex for row in result.rows}


def find(result: cl.ClassifierResult, start: str) -> str:
    for label, value in rows(result).items():
        if label.startswith(start):
            return value
    raise AssertionError(f"no row starting with {start!r}: {list(rows(result))}")


def ok(result: cl.ClassifierResult) -> cl.ClassifierResult:
    assert result.status is Status.OK, (result.reason, result.message)
    assert result.checks and all(c.passed for c in result.checks)
    return result


def not_verified(result: cl.ClassifierResult) -> None:
    assert result.status is Status.NOT_VERIFIED
    assert result.reason == "verification_failed"
    assert not result.rows


BAYES = {
    "action": "bayes_decision",
    "priors": ["1/2", "1/2"],
    "likelihoods": [["3/4", "1/4"], ["1/5", "4/5"]],
}


# --- Bayes decision ---------------------------------------------------------------------------


def test_bayes_risk_under_zero_one_loss() -> None:
    result = ok(run(**BAYES, zero_one_loss=True))
    # joint P(c, x): x=0: 3/8, 1/10; x=1: 1/8, 2/5. R* = 1 - (3/8 + 2/5) = 9/40.
    assert find(result, "Bayes risk") == "\\frac{9}{40}"
    assert "\\frac{15}{19}" in find(result, "Posterior P(class | x = 0)")


def test_bayes_decision_with_an_asymmetric_loss() -> None:
    result = ok(
        run(
            action="bayes_decision",
            priors=["1/3", "2/3"],
            likelihoods=[["3/4", "1/4"], ["1/5", "4/5"]],
            loss=[["0", "5"], ["1", "0"]],
            observation=1,
        )
    )
    # x=1: joint 1/12 and 8/15. Loss of action 0 = 5 * 8/15 = 8/3; of action 1 = 1/12.
    # x=0: joint 1/4 and 2/15: action 0 loss 2/3, action 1 loss 1/4 -> minimum 1/4.
    # Risk = 1/12 + 1/4 = 1/3.
    assert find(result, "Bayes risk") == "\\frac{1}{3}"
    assert find(result, "Bayes-optimal action at x = 1") == "1"


def test_bayes_needs_a_loss_convention() -> None:
    result = run(**BAYES)
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"


def test_bayes_priors_must_sum_to_one() -> None:
    result = run(
        action="bayes_decision",
        priors=["1/2", "1/3"],
        likelihoods=[["1", "0"], ["0", "1"]],
        zero_one_loss=True,
    )
    assert result.status is not Status.OK
    assert result.reason in ("not_probability", "parse_error")


def test_bayes_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = cl._expected_losses

    def wrong(joint: sp.Matrix, loss: sp.Matrix, x: int) -> list[sp.Basic]:
        values = original(joint, loss, x)
        values[0] = values[0] + sp.Rational(1, 1_000_000)
        return values

    monkeypatch.setattr(cl, "_expected_losses", wrong)
    not_verified(run(**BAYES, zero_one_loss=True))


# --- naive Bayes ------------------------------------------------------------------------------

NB = {
    "action": "naive_bayes",
    "data": [["0", "1"], ["1", "1"], ["0", "0"], ["1", "0"]],
    "labels": ["0", "0", "1", "1"],
    "n_values": ["2", "2"],
    "query": ["0", "1"],
}


def test_naive_bayes_with_laplace_smoothing() -> None:
    result = ok(run(**NB, alpha="1"))
    # class 0: x2 = 1 twice of 2 -> (2+1)/(2+2) = 3/4, x1 = 0 once -> 2/4 = 1/2.
    # class 1: x2 = 1 zero times -> 1/4, x1 = 0 once -> 1/2. Scores 3/16 and 1/16.
    assert "\\frac{3}{4}" in find(result, "Posterior")
    assert find(result, "Predicted class") == "0"


def test_naive_bayes_needs_alpha() -> None:
    result = run(**NB)
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"
    assert "alpha" in result.message


def test_naive_bayes_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = cl._smoothed

    def wrong(count: int, total: int, alpha: sp.Rational, k: int) -> sp.Basic:
        return original(count, total, alpha, k) + sp.Rational(1, 1_000_000)

    monkeypatch.setattr(cl, "_smoothed", wrong)
    not_verified(run(**NB, alpha="1"))


# --- LDA, QDA, Fisher ---------------------------------------------------------------------------

LDA = {
    "action": "discriminant",
    "method": "lda",
    "means": [["0", "0"], ["2", "1"]],
    "covariances": [[["1", "0"], ["0", "1"]]],
    "priors": ["1/2", "1/2"],
    "query": ["1", "1"],
}


def test_lda_boundary_is_the_perpendicular_bisector() -> None:
    result = ok(run(**LDA))
    # delta_1 - delta_0 = 2 x1 + x2 - 5/2 with identity covariance and equal priors.
    assert "\\frac{5}{2}" in find(result, "Decision boundary")
    assert (
        find(result, "A point on the boundary")
        == "\\left[\\begin{matrix}1.0\\\\0.5\\end{matrix}\\right]"
    )
    assert find(result, "Predicted class") == "1"


def test_qda_runs_with_two_covariances() -> None:
    result = ok(
        run(
            action="discriminant",
            method="qda",
            means=[["0", "0"], ["2", "1"]],
            covariances=[[["1", "0"], ["0", "1"]], [["2", "1/2"], ["1/2", "1"]]],
            priors=["1/3", "2/3"],
            query=["1", "1"],
        )
    )
    assert "conic" in " ".join(rows(result))


def test_fisher_direction_and_criterion() -> None:
    result = ok(
        run(
            action="discriminant",
            method="fisher",
            data=[["1", "2"], ["2", "3"], ["3", "3"], ["4", "5"], ["5", "5"], ["6", "7"]],
            labels=["0", "0", "0", "1", "1", "1"],
        )
    )
    # S_w = [[4, 3], [3, 10/3]], m1 - m0 = (3, 3) -> w = (3/13, 9/13), J = 36/13.
    assert (
        find(result, "Fisher direction")
        == "\\left[\\begin{matrix}\\frac{3}{13}\\\\\\frac{9}{13}\\end{matrix}\\right]"
    )
    assert find(result, "Rayleigh quotient") == "\\frac{36}{13}"


def test_lda_rejects_an_indefinite_covariance() -> None:
    bad = dict(LDA, covariances=[[["1", "2"], ["2", "1"]]])
    result = run(**bad)
    assert result.status is not Status.OK
    assert result.reason == "not_positive_definite"


def test_fisher_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cl, "_fisher_direction", lambda s_w, delta: s_w * delta)
    not_verified(
        run(
            action="discriminant",
            method="fisher",
            data=[["1", "2"], ["2", "3"], ["3", "3"], ["4", "5"], ["5", "5"], ["6", "7"]],
            labels=["0", "0", "0", "1", "1", "1"],
        )
    )


def test_lda_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = cl._gaussian_log_term

    def wrong(mu: sp.Matrix, sigma: sp.Matrix, prior: sp.Rational, x: sp.Matrix) -> sp.Basic:
        return original(mu, sigma, prior, x) + sp.Rational(1, 1_000_000) * mu[0, 0]

    monkeypatch.setattr(cl, "_gaussian_log_term", wrong)
    not_verified(run(**LDA))


# --- SVM --------------------------------------------------------------------------------------

SVM = {
    "action": "svm_dual",
    "data": [["1", "1"], ["2", "2"], ["0", "0"], ["-1", "0"]],
    "labels": ["1", "1", "-1", "-1"],
}


def test_hard_margin_svm_solution() -> None:
    result = ok(run(**SVM, margin="hard"))
    # The support vectors (1,1) and (0,0): w = (1, 1), b = -1, margin 1/||w|| = sqrt(2)/2.
    assert (
        find(result, "Dual coefficients")
        == "\\left[\\begin{matrix}1\\\\0\\\\1\\\\0\\end{matrix}\\right]"
    )
    assert find(result, "Bias") == "-1"
    assert find(result, "Dual objective") == find(result, "Primal objective") == "1"


def test_soft_margin_svm_has_slack() -> None:
    result = ok(
        run(
            action="svm_dual",
            margin="soft",
            c="1",
            data=[["1", "1"], ["2", "2"], ["0", "0"], ["-1", "0"], ["1/2", "1/2"]],
            labels=["1", "1", "-1", "-1", "-1"],
        )
    )
    assert find(result, "Dual objective") == find(result, "Primal objective") == "\\frac{7}{4}"


def test_svm_needs_a_margin_convention_and_c() -> None:
    assert run(**SVM).reason == "convention_missing"
    assert run(**SVM, margin="soft").reason == "convention_missing"


def test_hard_margin_refuses_data_that_is_not_separable() -> None:
    result = run(
        action="svm_dual",
        margin="hard",
        data=[["0", "0"], ["1", "1"], ["2", "2"]],
        labels=["1", "-1", "1"],
    )
    assert result.status is not Status.OK
    assert result.reason == "not_separable"


def test_kernel_evaluation_with_given_alphas() -> None:
    result = ok(
        run(
            action="svm_dual",
            kernel="rbf",
            gamma="1/2",
            data=[["0", "0"], ["1", "1"]],
            labels=["-1", "1"],
            alphas=["1", "1"],
            bias="0",
            queries=[["0", "1"]],
        )
    )
    assert "Gram matrix" in " ".join(rows(result))


def test_svm_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    # A selector that accepts every pattern can no longer pick one solution: the run must not
    # present a result.
    monkeypatch.setattr(cl, "_kkt_ok", lambda *args, **kwargs: True)
    result = run(**SVM, margin="hard")
    assert result.status is not Status.OK
    assert not result.rows


# --- perceptron ---------------------------------------------------------------------------------

PERCEPTRON = {
    "action": "perceptron",
    "data": [["1", "1"], ["2", "2"], ["0", "0"], ["-1", "0"]],
    "labels": ["1", "1", "-1", "-1"],
    "w0": ["0", "0"],
    "bias0": "0",
    "learning_rate": "1",
    "order": ["0", "2", "1", "3"],
    "epochs": 10,
    "separator": ["1", "1"],
    "separator_bias": "-1/2",
}


def test_perceptron_run_and_novikoff_bound() -> None:
    result = ok(run(**PERCEPTRON))
    assert find(result, "Total number of updates") == "3"
    assert (
        find(result, "Final weights") == "\\left[\\begin{matrix}1\\\\1\\\\-1\\end{matrix}\\right]"
    )
    # R^2 = 9 (point (2, 2) with a 1), gamma^2 = 1/9 -> bound 81
    assert find(result, "Novikoff bound") == "81"


def test_perceptron_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(
        w: sp.Matrix, b: sp.Basic, point: sp.Matrix, label: sp.Basic, eta: sp.Basic
    ) -> tuple[sp.Matrix, sp.Basic]:
        return w + eta * label * point, b + eta * label + sp.Rational(1, 1_000_000)

    monkeypatch.setattr(cl, "_perceptron_step", wrong)
    not_verified(run(**PERCEPTRON))


# --- kNN ----------------------------------------------------------------------------------------

KNN = {
    "action": "knn",
    "data": [["0", "0"], ["1", "0"], ["0", "1"], ["3", "3"]],
    "labels": ["0", "1", "1", "0"],
    "query": ["1/2", "1/2"],
    "k": 3,
    "metric": "euclidean",
    "distance_tie": "first_index",
    "vote_tie": "smallest_label",
}


def test_knn_vote_with_a_distance_tie() -> None:
    result = ok(run(**KNN))
    assert find(result, "Predicted label") == "1"
    assert find(result, "Nearest neighbours") == "\\{0, 1, 2\\}"


def test_knn_needs_k_and_a_metric() -> None:
    no_metric = {k: v for k, v in KNN.items() if k != "metric"}
    assert run(**no_metric).reason == "convention_missing"


def test_knn_needs_a_tie_rule_only_when_a_tie_occurs() -> None:
    no_ties = {k: v for k, v in KNN.items() if k not in ("distance_tie", "vote_tie")}
    # k = 2 cuts through three equidistant points: a tie rule is needed
    assert run(**dict(no_ties, k=2)).reason == "convention_missing"
    # k = 3 takes all three equidistant points and the votes 1 to 2 do not tie
    ok(run(**no_ties))


def test_knn_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = cl._power_distance

    def wrong(diff: list[sp.Rational], metric: str, p: int) -> sp.Basic:
        return original(diff, metric, p) + sp.Rational(1, 1_000_000) * len(diff)

    monkeypatch.setattr(cl, "_power_distance", wrong)
    not_verified(run(**KNN))


# --- evaluation ---------------------------------------------------------------------------------


def test_confusion_matrix_metrics() -> None:
    result = ok(run(action="evaluate", tp="40", fp="10", fn="5", tn="45"))
    # precision 40/50, recall 40/45, F1 = 2*40/(2*40+10+5) = 16/19, MCC = 7 sqrt(11) / 33
    assert find(result, "Precision") == "\\frac{4}{5}"
    assert find(result, "Recall") == "\\frac{8}{9}"
    assert find(result, "F1") == "\\frac{16}{19}"
    assert find(result, "Accuracy") == "\\frac{17}{20}"
    assert find(result, "Matthews") == "\\frac{7 \\sqrt{11}}{33}"


def test_undefined_metric_is_reported_as_undefined() -> None:
    result = run(action="evaluate", tp="0", fp="0", fn="3", tn="7")
    assert result.status is Status.OK
    assert "undefined" in find(result, "Precision")


def test_auc_brier_and_calibration() -> None:
    result = ok(
        run(
            action="evaluate",
            scores=["9/10", "8/10", "7/10", "6/10", "1/2", "3/10"],
            labels=["1", "1", "0", "1", "0", "0"],
            bins=["0", "1/2", "1"],
        )
    )
    # 9 positive-negative pairs, 8 ranked correctly -> AUC = 8/9
    assert find(result, "AUC") == "\\frac{8}{9}"
    assert find(result, "Brier") == "\\frac{13}{75}"


def test_auc_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = cl._trapezoid
    monkeypatch.setattr(cl, "_trapezoid", lambda pts: original(pts) + sp.Rational(1, 1_000_000))
    not_verified(
        run(
            action="evaluate",
            scores=["9/10", "8/10", "7/10", "6/10", "1/2", "3/10"],
            labels=["1", "1", "0", "1", "0", "0"],
            bins=["0", "1/2", "1"],
        )
    )


def test_input_shape_errors_are_refused() -> None:
    result = run(**dict(KNN, labels=["0", "1"]))
    assert result.status is not Status.OK
    assert result.reason in ("shape_mismatch", "parse_error")
