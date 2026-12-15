"""Trees and ensembles on explicit data: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import trees as tr


def run(**kwargs: Any) -> tr.TreeEnsembleResult:
    return tr.tree_ensemble(tr.TreeEnsembleInput(**kwargs))


def rows(result: tr.TreeEnsembleResult) -> dict[str, str]:
    return {row.label: row.latex for row in result.rows}


def find(result: tr.TreeEnsembleResult, start: str) -> str:
    for label, value in rows(result).items():
        if label.startswith(start):
            return value
    raise AssertionError(f"no row starting with {start!r}: {list(rows(result))}")


def ok(result: tr.TreeEnsembleResult) -> tr.TreeEnsembleResult:
    assert result.status is Status.OK, (result.reason, result.message)
    assert result.checks and all(c.passed for c in result.checks)
    return result


def not_verified(result: tr.TreeEnsembleResult) -> None:
    assert result.status is Status.NOT_VERIFIED
    assert result.reason == "verification_failed"
    assert not result.rows


SPLIT = {
    "action": "split",
    "labels": ["0", "0", "1", "1", "1", "0"],
    "feature": ["1", "2", "3", "4", "5", "6"],
}


def test_gini_split_is_chosen_by_impurity_decrease() -> None:
    result = ok(run(**SPLIT, criterion="gini"))
    # parent gini 1/2; threshold 5/2: left {0,0} gini 0, right {1,1,0,... } = labels 1,1,1,0 -> 3/8,
    # weighted 4/6 * 3/8 = 1/4, decrease 1/2 - 1/4 = 1/4.
    assert find(result, "Impurity of the node (gini)") == "\\frac{1}{2}"
    assert find(result, "Largest impurity decrease") == "\\frac{1}{4}"
    assert find(result, "Best threshold") == "\\{\\frac{5}{2}\\}"


def test_entropy_split_needs_a_log_base() -> None:
    result = run(**SPLIT, criterion="entropy")
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"
    result = ok(run(**SPLIT, criterion="entropy", log_base="2"))
    assert find(result, "Impurity of the node (entropy)") == "1"


def test_variance_split_for_regression() -> None:
    result = ok(
        run(
            action="split",
            targets=["1", "2", "10", "11"],
            feature=["1", "2", "3", "4"],
            criterion="variance",
        )
    )
    # parent variance 41/2 (mean 6): (25+16+16+25)/4 = 41/2; children variance 1/4 each, decrease 81/4.
    assert find(result, "Largest impurity decrease") == "\\frac{81}{4}"


def test_split_without_a_criterion_is_refused() -> None:
    result = run(**SPLIT)
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"


def test_split_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = tr._impurity

    def wrong(kind: str, values: list[sp.Rational], base: sp.Basic | None) -> sp.Basic:
        return original(kind, values, base) + sp.Rational(1, 1_000_000) * len(values)

    monkeypatch.setattr(tr, "_impurity", wrong)
    not_verified(run(**SPLIT, criterion="gini"))


def test_bagging_out_of_bag_sets_and_the_limit() -> None:
    result = ok(
        run(
            action="bagging",
            bootstraps=[["0", "0", "1", "2"], ["1", "2", "3", "3"]],
            predictions=[["1", "2", "3", "4"], ["2", "2", "4", "5"]],
            targets=["1", "2", "3", "4"],
        )
    )
    assert find(result, "Model 0: out-of-bag") == "\\{3\\}"
    assert find(result, "Model 1: out-of-bag") == "\\{0\\}"
    assert find(result, "Probability a given row") == "\\frac{81}{256}"
    assert find(result, "Its limit") == "\\mathrm{e}^{-1}"
    # OOB predictions: row 0 -> model 1 -> 2, row 3 -> model 0 -> 4; MSE = ((2-1)^2 + 0)/2 = 1/2
    assert "\\frac{1}{2}" in find(result, "Out-of-bag mean squared error")


def test_bagging_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tr, "_oob_sets", lambda boots, n: [[i for i in range(n)] for _ in boots])
    not_verified(
        run(
            action="bagging",
            bootstraps=[["0", "0", "1", "2"], ["1", "2", "3", "3"]],
            predictions=[["1", "2", "3", "4"], ["2", "2", "4", "5"]],
            targets=["1", "2", "3", "4"],
        )
    )


ADA = {
    "action": "adaboost",
    "labels": ["1", "1", "1", "-1", "-1", "-1"],
    "weak_predictions": [
        ["1", "1", "-1", "-1", "-1", "-1"],
        ["1", "1", "1", "1", "-1", "-1"],
        ["-1", "1", "1", "-1", "1", "-1"],
    ],
}


def test_adaboost_rounds() -> None:
    result = ok(run(**ADA))
    # Round 1 with uniform weights: one error of six -> eps = 1/6, alpha = ln(5)/2,
    # Z = 2 sqrt(eps (1 - eps)) = sqrt(5)/3, the misclassified point's weight becomes 1/2.
    assert find(result, "Round 1: weighted error") == "\\frac{1}{6}"
    assert find(result, "Round 1: normaliser") == "\\frac{\\sqrt{5}}{3}"
    assert find(result, "Round 2: weighted error") == "\\frac{1}{10}"
    assert find(result, "Exponential loss") == find(result, "Product of the normalisers")


def test_adaboost_refuses_a_weak_learner_worse_than_chance() -> None:
    result = run(
        action="adaboost",
        labels=["1", "1", "-1", "-1"],
        weak_predictions=[["-1", "-1", "1", "1"]],
    )
    assert result.status is not Status.OK
    assert not result.rows


def test_adaboost_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tr, "_alpha", lambda eps: sp.log((1 - eps) / eps) / 2 + sp.Rational(1, 1_000_000)
    )
    not_verified(run(**ADA))


GB = {
    "action": "gradient_boosting",
    "loss": "squared",
    "targets": ["3", "5", "8", "10"],
    "scores": ["4", "4", "4", "4"],
    "leaves": ["0", "0", "1", "1"],
    "reg_lambda": "1",
    "gamma_penalty": "1/2",
    "split_pair": ["0", "1"],
}


def test_gradient_boosting_squared_loss_and_xgboost_gain() -> None:
    result = ok(run(**GB))
    # g = F - y = (1, -1, -4, -6): leaf 1 has G = -10, H = 2, w* = 10/3.
    assert (
        find(result, "Pseudo-residuals")
        == "\\left[\\begin{matrix}-1\\\\1\\\\4\\\\6\\end{matrix}\\right]"
    )
    assert find(result, "Leaf 1: XGBoost weight") == "\\frac{10}{3}"
    # gain = 1/2 [0 + 100/3 - 100/5] - 1/2 = 20/3 - 1/2 ... evaluated exactly below
    gain = sp.Rational(1, 2) * (0 + sp.Rational(100, 3) - sp.Rational(100, 5)) - sp.Rational(1, 2)
    assert find(result, "Gain of splitting") == sp.latex(gain)


def test_gradient_boosting_logistic_loss_at_zero_scores() -> None:
    result = ok(
        run(
            action="gradient_boosting",
            loss="logistic",
            targets=["1", "0", "1", "0"],
            scores=["0", "0", "0", "0"],
            leaves=["0", "0", "1", "1"],
            reg_lambda="1",
            gamma_penalty="0",
            split_pair=["0", "1"],
        )
    )
    # p = 1/2, g = p - y = -1/2 or 1/2, h = p (1 - p) = 1/4
    assert (
        find(result, "Hessian")
        == "\\left[\\begin{matrix}\\frac{1}{4}\\\\\\frac{1}{4}\\\\\\frac{1}{4}\\\\\\frac{1}{4}\\end{matrix}\\right]"
    )


def test_gradient_boosting_needs_a_loss_and_gamma_for_a_gain() -> None:
    assert run(**{k: v for k, v in GB.items() if k != "loss"}).reason == "convention_missing"
    result = run(**{k: v for k, v in GB.items() if k != "gamma_penalty"})
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"


def test_gradient_boosting_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = tr._gradient_hessian

    def wrong(kind: str, y: sp.Rational, f: sp.Rational) -> tuple[sp.Basic, sp.Basic]:
        g, h = original(kind, y, f)
        return g + sp.Rational(1, 1_000_000), h

    monkeypatch.setattr(tr, "_gradient_hessian", wrong)
    not_verified(run(**GB))
