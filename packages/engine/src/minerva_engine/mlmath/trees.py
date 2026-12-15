"""Trees and ensembles on the user's explicit numbers: split criteria, bagging, AdaBoost, gradient boosting, XGBoost.

Exact arithmetic (SymPy) is the main route. A result is shown only if independent routes agree: a brute-force
recomputation of every candidate threshold in mpmath, enumeration of bootstrap draws, the closed-form normaliser
of AdaBoost against the exponential loss, central differences of the original loss, and a direct minimisation of
the second-order objective against the closed-form leaf weight. A failed check withholds every row.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, latex, matrix, rational, row

Action = Literal["split", "bagging", "adaboost", "gradient_boosting"]
TOL = mp.mpf("1e-40")


class TreeEnsembleInput(BaseModel):
    """One action on the user's explicit data. Fill only the fields the action uses."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "split: impurity of a node and the best threshold of one feature. bagging: out-of-bag sets and "
            "averaged predictions for given bootstrap index lists. adaboost: rounds from given +/-1 weak "
            "predictions. gradient_boosting: pseudo-residuals, leaf values and the XGBoost second-order weight and gain."
        )
    )
    labels: Vector | None = Field(
        default=None,
        description="split (classification): integer class codes. adaboost: +1/-1 labels.",
    )
    targets: Vector | None = Field(
        default=None,
        description="split (regression), bagging OOB error, gradient_boosting: the targets y.",
    )
    feature: Vector | None = Field(
        default=None, description="split: the feature value of each row."
    )
    criterion: Literal["gini", "entropy", "misclassification", "variance"] | None = Field(
        default=None, description="split: the user's impurity measure."
    )
    log_base: str | None = Field(
        default=None,
        max_length=16,
        description="split with entropy: the user's logarithm base, a number > 1 or the letter e.",
    )
    bootstraps: Grid | None = Field(
        default=None,
        description="bagging: one row of sampled row indices (with repetition) per model.",
    )
    predictions: Grid | None = Field(
        default=None,
        description="bagging: predictions[b][i] of model b for row i. gradient_boosting: not used.",
    )
    weak_predictions: Grid | None = Field(
        default=None, description="adaboost: +/-1 predictions of the weak learner of each round."
    )
    initial_weights: Vector | None = Field(
        default=None,
        description="adaboost: starting weights (sum 1); leave out only for uniform 1/n.",
    )
    loss: Literal["squared", "logistic"] | None = Field(
        default=None,
        description="gradient_boosting: squared (1/2 (y-F)^2) or logistic (ln(1+e^F) - yF, y in {0,1}).",
    )
    scores: Vector | None = Field(
        default=None, description="gradient_boosting: the current model output F(x_i) of each row."
    )
    leaves: Vector | None = Field(
        default=None, description="gradient_boosting: the leaf index (integer) each row falls in."
    )
    learning_rate: Entry | None = Field(
        default=None, description="gradient_boosting: shrinkage, only if the user gave one."
    )
    reg_lambda: Entry | None = Field(
        default=None, description="XGBoost: the user's lambda >= 0. Needed for w* and the gain."
    )
    gamma_penalty: Entry | None = Field(
        default=None,
        description="XGBoost: the user's gamma, the price of a leaf. Needed for the gain.",
    )
    split_pair: Vector | None = Field(
        default=None,
        description="XGBoost gain: the two leaf indices that are the children of one split.",
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "degenerate",
    "input_missing",
    "convention_missing",
    "verification_failed",
]


class TreeEnsembleResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: Action, status: Status, reason: Reason, message: str) -> TreeEnsembleResult:
    return TreeEnsembleResult(status=status, action=action, reason=reason, message=message)


def _missing(action: Action, what: str) -> TreeEnsembleResult:
    return _refuse(
        action,
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"This needs {what} from you. Ask for it; there is no default.",
    )


def _need(action: Action, what: str) -> TreeEnsembleResult:
    return _refuse(action, Status.PARSE_ERROR, "input_missing", f"Give {what}.")


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> TreeEnsembleResult:
    if not all_passed(checks):
        return TreeEnsembleResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return TreeEnsembleResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


def _mp(x: sp.Basic) -> mp.mpf:
    return mp.mpmathify(sp.N(x, DIGITS + 10))


def _vec(values: list[sp.Basic]) -> str:
    return latex(sp.Matrix(values))


def _show(value: sp.Basic) -> str:
    if value.is_Rational:
        return latex(value)
    exact = latex(value)
    return exact if len(exact) <= 60 else "\\approx " + latex(sp.N(value, 20))


def _int(text: str, name: str, low: int = 0) -> int:
    value = rational(text)
    if value.q != 1 or int(value) < low:
        raise InputError(f"{name} must be an integer of at least {low}.")
    return int(value)


def _zero(name: str, expr: sp.Basic) -> FieldToolCheck:
    """Exact when SymPy proves the difference is zero, otherwise a 45-digit numerical agreement."""
    if sp.simplify(expr) == 0:
        return check(f"{name} (exact)", True)
    with mp.workdps(DIGITS):
        return check(f"{name} (checked numerically)", abs(_mp(expr)) <= mp.mpf("1e-45"))


# --- split -------------------------------------------------------------------------------------------


def _impurity(kind: str, values: list[sp.Rational], base: sp.Basic | None) -> sp.Basic:
    n = len(values)
    if kind == "variance":
        mean = sum(values) / n
        return sum((v - mean) ** 2 for v in values) / n
    props = [sp.Rational(values.count(c), n) for c in sorted(set(values))]
    if kind == "gini":
        return 1 - sum(p**2 for p in props)
    if kind == "misclassification":
        return 1 - max(props)
    if base is None:
        raise InputError("Entropy needs a logarithm base.")
    return -sum(p * sp.log(p) for p in props) / base


def _split(d: TreeEnsembleInput) -> TreeEnsembleResult:
    action: Action = "split"
    if d.feature is None or d.criterion is None:
        return _missing(action, "the feature values and the impurity criterion")
    regression = d.targets is not None
    if regression == (d.labels is not None):
        return _need(
            action, "either class labels (classification) or targets (regression), not both"
        )
    raw = d.targets if d.targets is not None else (d.labels or [])
    values = [rational(t) for t in raw]
    feature = [rational(t) for t in d.feature]
    n = len(values)
    if len(feature) != n or n < 2:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One feature value per row, at least two rows.",
        )
    if regression != (d.criterion == "variance"):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Variance goes with targets; Gini, entropy and misclassification go with class labels.",
        )
    base: sp.Basic | None = None
    if d.criterion == "entropy" or (not regression and d.log_base is not None):
        if d.log_base is None:
            return _missing(action, "the logarithm base for entropy (2, e, ...)")
        if d.log_base.strip() == "e":
            base = sp.Integer(1)
        else:
            b = rational(d.log_base)
            if b <= 1:
                return _refuse(
                    action, Status.PARSE_ERROR, "parse_error", "The logarithm base must exceed 1."
                )
            base = sp.log(b)
    kinds = (
        ["variance"]
        if regression
        else ["gini", "misclassification"] + (["entropy"] if base is not None else [])
    )
    rows = [
        row(f"Impurity of the node ({kind})", _show(_impurity(kind, values, base)))
        for kind in kinds
    ]
    order = sorted(range(n), key=lambda i: feature[i])
    distinct = sorted(set(feature))
    candidates = [(a + b) / 2 for a, b in itertools.pairwise(distinct)]
    if not candidates:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "degenerate",
            "The feature has one value, so there is no threshold.",
        )
    parent = _impurity(d.criterion, values, base)
    table: list[tuple[sp.Rational, int, sp.Basic]] = []
    for t in candidates:
        left = [values[i] for i in order if feature[i] <= t]
        right = [values[i] for i in order if feature[i] > t]
        weighted = (
            len(left) * _impurity(d.criterion, left, base)
            + len(right) * _impurity(d.criterion, right, base)
        ) / n
        table.append((t, len(left), parent - weighted))
    decreases = [_mp(dec) for _, _, dec in table]
    top = max(decreases)
    best = [i for i, v in enumerate(decreases) if abs(v - top) <= mp.mpf("1e-40")]
    for t, n_left, dec in table:
        rows.append(
            row(
                f"Threshold {latex(t)} ({n_left} left, {n - n_left} right): impurity decrease",
                _show(dec),
            )
        )
    rows.append(
        row(
            "Best threshold(s) by impurity decrease",
            "\\{" + ", ".join(latex(table[i][0]) for i in best) + "\\}",
        )
    )
    rows.append(row("Largest impurity decrease", _show(table[best[0]][2])))
    conditions = [
        f"Candidates are the midpoints between consecutive distinct feature values; a row goes left when feature <= threshold; criterion {d.criterion}.",
        "Variance is the population variance (divided by n)."
        if regression
        else "A class proportion of 0 contributes 0 to entropy.",
    ]
    if len(best) > 1:
        conditions.append("Several thresholds tie for the best decrease; none is preferred here.")
    # independent: every threshold recomputed in mpmath from the counts
    with mp.workdps(DIGITS):
        brute: list[mp.mpf] = []
        for t, _, _ in table:
            parts = (
                [_mp(values[i]) for i in range(n) if feature[i] <= t],
                [_mp(values[i]) for i in range(n) if feature[i] > t],
            )
            brute.append(
                _mp_impurity(d.criterion, [_mp(v) for v in values], base)
                - sum(len(p) * _mp_impurity(d.criterion, p, base) for p in parts) / n
            )
        agree = all(abs(a - b) <= TOL for a, b in zip(brute, decreases, strict=True))
        brute_best = {i for i, v in enumerate(brute) if abs(v - max(brute)) <= mp.mpf("1e-40")}
        nonneg = all(v >= -mp.mpf("1e-45") for v in decreases)
    checks = [
        check(
            "Every threshold's decrease agrees with a brute-force recomputation in mpmath at 60 digits",
            agree,
        ),
        check(
            "The best threshold(s) are the same in the brute-force recomputation",
            brute_best == set(best),
        ),
        check("No split increases impurity (concavity of the criterion)", nonneg),
        check(
            "Both sides of every threshold are non-empty",
            all(0 < n_left < n for _, n_left, _ in table),
        ),
    ]
    return _finish(action, rows, checks, "Impurity and best threshold.", conditions)


def _mp_impurity(kind: str, values: list[mp.mpf], base: sp.Basic | None) -> mp.mpf:
    n = len(values)
    if kind == "variance":
        mean = sum(values) / n
        return sum((v - mean) ** 2 for v in values) / n
    counts: dict[mp.mpf, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    probs = [mp.mpf(c) / n for c in counts.values()]
    if kind == "gini":
        return mp.mpf(1) - sum(p * p for p in probs)
    if kind == "misclassification":
        return mp.mpf(1) - max(probs)
    if base is None:
        raise InputError("Entropy needs a logarithm base.")
    return -sum(p * mp.log(p) for p in probs) / _mp(base)


# --- bagging -----------------------------------------------------------------------------------------


def _oob_sets(boots: list[list[int]], n: int) -> list[list[int]]:
    return [[i for i in range(n) if i not in set(b)] for b in boots]


def _bagging(d: TreeEnsembleInput) -> TreeEnsembleResult:
    action: Action = "bagging"
    if d.bootstraps is None or d.predictions is None:
        return _need(action, "the bootstrap index lists and each model's predictions")
    boots = [[_int(t, "A row index") for t in r] for r in d.bootstraps]
    pred = matrix(d.predictions, "the predictions")
    n_models, n = pred.rows, pred.cols
    if len(boots) != n_models or any(i >= n for r in boots for i in r):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One bootstrap list per model; indices from 0 to n - 1.",
        )
    oob = _oob_sets(boots, n)
    rows: list[FieldToolRow] = []
    ensemble = [sum(pred[b, i] for b in range(n_models)) / n_models for i in range(n)]
    oob_pred: list[sp.Basic | None] = []
    for i in range(n):
        models = [b for b in range(n_models) if i in oob[b]]
        oob_pred.append(sum(pred[b, i] for b in models) / len(models) if models else None)
    for b in range(n_models):
        rows.append(
            row(f"Model {b}: out-of-bag rows", "\\{" + ", ".join(str(i) for i in oob[b]) + "\\}")
        )
    rows.append(row("Averaged prediction of all models, per row", _vec(ensemble)))
    rows.append(
        row(
            "Out-of-bag averaged prediction per row (undefined when no model left the row out)",
            "\\left["
            + ",\\ ".join("\\text{undefined}" if v is None else latex(v) for v in oob_pred)
            + "\\right]",
        )
    )
    conditions = [
        "Predictions are averaged with equal weights (the mean); this is the regression form of bagging."
    ]
    if d.targets is not None:
        y = [rational(t) for t in d.targets]
        if len(y) != n:
            return _refuse(action, Status.PARSE_ERROR, "shape_mismatch", "One target per row.")
        used = [i for i in range(n) if oob_pred[i] is not None]
        if used:
            mse = sum((y[i] - oob_pred[i]) ** 2 for i in used) / len(used)
            rows.append(
                row(
                    f"Out-of-bag mean squared error over the {len(used)} rows that have an OOB prediction",
                    mse,
                )
            )
    p_out = sp.Rational(n - 1, n) ** n
    rows.append(
        row(
            f"Probability a given row is out of bag in one bootstrap of size n = {n}: (1 - 1/n)^n",
            p_out,
        )
    )
    rows.append(row("Its limit as n grows", sp.exp(-1)))
    rows.append(row("Expected number of rows out of bag per model", n * p_out))
    checks: list[FieldToolCheck] = []
    brute_oob = [{i for i in range(n)} - set(b) for b in boots]
    checks.append(
        check("Out-of-bag sets agree with set difference", brute_oob == [set(o) for o in oob])
    )
    with mp.workdps(DIGITS):
        binom = sum(mp.binomial(n, k) * (-mp.mpf(1) / n) ** k for k in range(n + 1))
        checks.append(
            check(
                "(1 - 1/n)^n agrees with its binomial expansion at 60 digits",
                abs(binom - _mp(p_out)) <= TOL,
            )
        )
    with mp.workdps(100):
        huge = mp.mpf(10) ** 30
        checks.append(
            check(
                "(1 - 1/N)^N at N = 10^30 is within 1e-29 of e^-1",
                abs((1 - 1 / huge) ** huge - mp.exp(-1)) <= mp.mpf("1e-29"),
            )
        )
    if n <= 5:
        draws = list(itertools.product(range(n), repeat=n))
        avoiding = sum(1 for dr in draws if 0 not in dr)
        checks.append(
            check(
                f"Enumerating all {len(draws)} bootstrap samples gives the same out-of-bag probability",
                sp.Rational(avoiding, len(draws)) == p_out,
            )
        )
    return _finish(action, rows, checks, "Out-of-bag sets and averaged predictions.", conditions)


# --- adaboost ----------------------------------------------------------------------------------------


def _alpha(eps: sp.Rational) -> sp.Basic:
    return sp.log((1 - eps) / eps) / 2


def _adaboost(d: TreeEnsembleInput) -> TreeEnsembleResult:
    action: Action = "adaboost"
    if d.weak_predictions is None or d.labels is None:
        return _need(
            action, "the +1/-1 labels and the weak learner's +1/-1 predictions in each round"
        )
    h = matrix(d.weak_predictions, "the weak predictions")
    y = [rational(t) for t in d.labels]
    n, rounds = len(y), h.rows
    if h.cols != n or any(v not in (1, -1) for v in y) or any(v not in (1, -1) for v in h):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Labels and predictions must be +1 or -1, one column per row.",
        )
    w = [rational(t) for t in d.initial_weights] if d.initial_weights else [sp.Rational(1, n)] * n
    if len(w) != n or any(v < 0 for v in w) or sum(w) != 1:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "parse_error",
            "Initial weights must be non-negative, one per row, and sum to 1.",
        )
    w1 = list(w)
    rows: list[FieldToolRow] = []
    alphas: list[sp.Basic] = []
    eps_list: list[sp.Rational] = []
    z_list: list[sp.Basic] = []
    for t in range(rounds):
        miss = [i for i in range(n) if h[t, i] != y[i]]
        eps = sum((w[i] for i in miss), sp.Integer(0))
        if eps in (0, 1):
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "degenerate",
                f"Round {t + 1}: the weighted error is {eps}, so alpha is infinite. Use a weak learner that is wrong on some weight and right on some.",
            )
        alpha = _alpha(eps)
        factors = [sp.exp(-alpha * int(y[i] * h[t, i])) for i in range(n)]
        z = sp.simplify(sum(w[i] * factors[i] for i in range(n)))
        new_w = [sp.simplify(w[i] * factors[i] / z) for i in range(n)]
        rows.append(row(f"Round {t + 1}: weighted error epsilon", eps))
        rows.append(
            row(
                f"Round {t + 1}: alpha = (1/2) ln((1 - epsilon) / epsilon)",
                alpha,
                "alpha <= 0: the learner is no better than chance"
                if eps >= sp.Rational(1, 2)
                else None,
            )
        )
        rows.append(row(f"Round {t + 1}: normaliser Z", z))
        rows.append(row(f"Round {t + 1}: new weights", _vec(new_w)))
        alphas.append(alpha)
        eps_list.append(eps)
        z_list.append(z)
        w = new_w
    score = [sum(alphas[t] * h[t, i] for t in range(rounds)) for i in range(n)]
    exp_loss = sum(w1[i] * sp.exp(-y[i] * score[i]) for i in range(n))
    prod_z = sp.Mul(*z_list)
    train_err = sum(
        (w1[i] for i in range(n) if sp.N(y[i] * score[i], 40) <= mp.mpf("1e-35")), sp.Integer(0)
    )
    rows.append(
        row(
            "Exponential loss of the combined classifier sum w_i exp(-y_i F(x_i))",
            _show(sp.simplify(exp_loss)),
        )
    )
    rows.append(row("Product of the normalisers Z_1 ... Z_T", _show(sp.simplify(prod_z))))
    rows.append(
        row("Weighted training error of sign(F) (a tie F = 0 counts as an error)", train_err)
    )
    checks: list[FieldToolCheck] = [
        _zero("Exponential loss equals the product of the normalisers Z_t", exp_loss - prod_z),
        check(
            "Weighted training error <= the product of the Z_t",
            sp.N(train_err - prod_z, 40) <= mp.mpf("1e-35"),
        ),
    ]
    checks.extend(
        _zero(
            f"Z_{t + 1} = 2 sqrt(epsilon (1 - epsilon))",
            z_list[t] - 2 * sp.sqrt(eps_list[t] * (1 - eps_list[t])),
        )
        for t in range(rounds)
    )
    with mp.workdps(DIGITS):
        wm = [_mp(v) for v in w1]
        ok = True
        for t in range(rounds):
            e = sum(wm[i] for i in range(n) if h[t, i] != y[i])
            a = mp.log((1 - e) / e) / 2
            raw = [wm[i] * mp.exp(-a * _mp(y[i] * h[t, i])) for i in range(n)]
            s = sum(raw)
            wm = [v / s for v in raw]
            ok = ok and abs(a - _mp(alphas[t])) <= TOL
        ok = ok and all(abs(wm[i] - _mp(w[i])) <= TOL for i in range(n))
        checks.append(
            check("Rounds recomputed in mpmath at 60 digits (alpha and final weights) agree", ok)
        )
    conditions = [
        "The weak predictions are the ones you gave for each round; Minerva does not search for the best weak learner.",
        "Initial weights uniform 1/n."
        if d.initial_weights is None
        else "Initial weights as given.",
        "After each round the misclassified examples carry exactly half the total weight (a property of this update).",
    ]
    return _finish(action, rows, checks, "AdaBoost rounds.", conditions)


# --- gradient boosting -------------------------------------------------------------------------------


def _loss_expr(kind: str, y: sp.Basic, f: sp.Basic) -> sp.Basic:
    return (y - f) ** 2 / 2 if kind == "squared" else sp.log(1 + sp.exp(f)) - y * f


def _gradient_hessian(kind: str, y: sp.Rational, f: sp.Rational) -> tuple[sp.Basic, sp.Basic]:
    if kind == "squared":
        return f - y, sp.Integer(1)
    p = 1 / (1 + sp.exp(-f))
    return p - y, p * (1 - p)


def _gradient_boosting(d: TreeEnsembleInput) -> TreeEnsembleResult:
    action: Action = "gradient_boosting"
    if d.loss is None:
        return _missing(action, "the loss: squared or logistic")
    if d.targets is None or d.scores is None or d.leaves is None:
        return _need(action, "the targets, the current scores and each row's leaf")
    y = [rational(t) for t in d.targets]
    f = [rational(t) for t in d.scores]
    leaf = [_int(t, "A leaf index") for t in d.leaves]
    n = len(y)
    if len(f) != n or len(leaf) != n:
        return _refuse(
            action, Status.PARSE_ERROR, "shape_mismatch", "One score and one leaf per target."
        )
    if d.loss == "logistic" and any(v not in (0, 1) for v in y):
        return _refuse(
            action, Status.PARSE_ERROR, "parse_error", "Logistic loss needs targets 0 or 1."
        )
    lam = rational(d.reg_lambda) if d.reg_lambda is not None else None
    if lam is not None and lam < 0:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", "lambda must be at least 0.")
    gam = rational(d.gamma_penalty) if d.gamma_penalty is not None else None
    gh = [_gradient_hessian(d.loss, y[i], f[i]) for i in range(n)]
    g = [a for a, _ in gh]
    hh = [b for _, b in gh]
    leaves = sorted(set(leaf))
    big_g = {j: sum((g[i] for i in range(n) if leaf[i] == j), sp.Integer(0)) for j in leaves}
    big_h = {j: sum((hh[i] for i in range(n) if leaf[i] == j), sp.Integer(0)) for j in leaves}
    rows = [
        row("Gradient g_i = dL/dF at the current scores", _vec([sp.simplify(v) for v in g])),
        row("Hessian h_i = d^2 L / dF^2", _vec([sp.simplify(v) for v in hh])),
        row("Pseudo-residuals r_i = -g_i", _vec([sp.simplify(-v) for v in g])),
    ]
    checks: list[FieldToolCheck] = []
    values = {j: sp.simplify(-big_g[j] / big_h[j]) for j in leaves}
    for j in leaves:
        rows.append(
            row(
                f"Leaf {j}: G = sum g, H = sum h",
                f"{_show(sp.simplify(big_g[j]))},\\ {_show(sp.simplify(big_h[j]))}",
            )
        )
        rows.append(
            row(
                f"Leaf {j}: value -G / H (a Newton step; the mean residual for squared loss)",
                _show(values[j]),
            )
        )
        if d.learning_rate is not None:
            rows.append(
                row(
                    f"Leaf {j}: shrunk value (learning rate) x value",
                    _show(sp.simplify(rational(d.learning_rate) * values[j])),
                )
            )
    conditions = [
        "Loss is 1/2 (y - F)^2 for squared (so h = 1)."
        if d.loss == "squared"
        else "Loss is ln(1 + e^F) - y F with F the raw score (log-odds); the leaf value is one Newton step -G/H, not an exact line search.",
    ]
    if d.loss == "squared":
        gamma_sym = sp.Symbol("gamma_", real=True)
        for j in leaves:
            leaf_loss = sum(
                _loss_expr("squared", y[i], f[i] + gamma_sym) for i in range(n) if leaf[i] == j
            )
            checks.append(
                _zero(
                    f"Leaf {j}: the true loss has zero derivative at the leaf value",
                    sp.diff(leaf_loss, gamma_sym).subs(gamma_sym, values[j]),
                )
            )
    with mp.workdps(80):
        step, step2 = mp.mpf("1e-20"), mp.mpf("1e-15")
        ok_g = ok_h = True
        for i in range(n):
            fi, yi = _mp(f[i]), _mp(y[i])
            ok_g = ok_g and abs(
                (_mp_loss(d.loss, yi, fi + step) - _mp_loss(d.loss, yi, fi - step)) / (2 * step)
                - _mp(g[i])
            ) <= mp.mpf("1e-30")
            second = (
                _mp_loss(d.loss, yi, fi + step2)
                - 2 * _mp_loss(d.loss, yi, fi)
                + _mp_loss(d.loss, yi, fi - step2)
            ) / step2**2
            ok_h = ok_h and abs(second - _mp(hh[i])) <= mp.mpf("1e-20")
    checks.append(
        check("Every gradient equals a central difference of the loss at 60 digits", ok_g)
    )
    checks.append(check("Every Hessian equals a second difference of the loss at 60 digits", ok_h))
    if lam is not None:
        w_star = {j: sp.simplify(-big_g[j] / (big_h[j] + lam)) for j in leaves}
        if any(big_h[j] + lam <= 0 for j in leaves):
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "degenerate",
                "H + lambda must be positive in every leaf.",
            )
        w_sym = sp.Symbol("w_", real=True)
        objective = {j: big_g[j] * w_sym + (big_h[j] + lam) * w_sym**2 / 2 for j in leaves}
        for j in leaves:
            rows.append(row(f"Leaf {j}: XGBoost weight w* = -G / (H + lambda)", _show(w_star[j])))
            checks.append(
                _zero(
                    f"Leaf {j}: the second-order objective G w + (H + lambda) w^2 / 2 has zero derivative at w*",
                    sp.diff(objective[j], w_sym).subs(w_sym, w_star[j]),
                )
            )
            with mp.workdps(DIGITS):
                best = _mp(objective[j].subs(w_sym, w_star[j]))
                around = [
                    _mp(objective[j].subs(w_sym, w_star[j] + s * sp.Rational(1, 10**6)))
                    for s in (-1, 1)
                ]
                checks.append(
                    check(
                        f"Leaf {j}: w* is a strict minimum (objective larger at w* +/- 1e-6)",
                        all(v > best for v in around),
                    )
                )
        total = sum(
            (-sp.Rational(1, 2) * big_g[j] ** 2 / (big_h[j] + lam) for j in leaves), sp.Integer(0)
        )
        if gam is not None:
            total += gam * len(leaves)
            conditions.append(
                "Objective sum_j [-G_j^2 / (2 (H_j + lambda))] + gamma T for the leaves shown."
            )
        rows.append(
            row(
                "Second-order objective value of this tree"
                + (" (with gamma per leaf)" if gam is not None else " (without a leaf penalty)"),
                _show(sp.simplify(total)),
            )
        )
        if d.split_pair is not None:
            if gam is None:
                return _missing(action, "gamma for the split gain")
            a, b = (_int(t, "A leaf index") for t in d.split_pair[:2])
            if len(d.split_pair) != 2 or a not in leaves or b not in leaves or a == b:
                return _refuse(
                    action,
                    Status.PARSE_ERROR,
                    "shape_mismatch",
                    "Name two different leaves of the tree as the split's children.",
                )
            gl, hl, gr, hr = big_g[a], big_h[a], big_g[b], big_h[b]
            gain = sp.simplify(
                sp.Rational(1, 2)
                * (gl**2 / (hl + lam) + gr**2 / (hr + lam) - (gl + gr) ** 2 / (hl + hr + lam))
                - gam
            )
            rows.append(
                row(
                    f"Gain of splitting into leaves {a} and {b}: (1/2)[G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - (G_L+G_R)^2/(H_L+H_R+lambda)] - gamma",
                    _show(gain),
                )
            )
            direct = (
                _direct_objective(gl + gr, hl + hr, lam, gam)
                - _direct_objective(gl, hl, lam, gam)
                - _direct_objective(gr, hr, lam, gam)
            )
            checks.append(
                _zero(
                    "Gain equals the objective before minus after, each minimised directly",
                    gain - direct,
                )
            )
            conditions.append(
                "Gain > 0 means the split lowers the regularised objective; the user's gamma is the price of the extra leaf."
            )
    return _finish(action, rows, checks, "Boosting quantities.", conditions)


def _direct_objective(g: sp.Basic, h: sp.Basic, lam: sp.Basic, gam: sp.Basic) -> sp.Basic:
    """Minimum over w of G w + (H + lambda) w^2 / 2 + gamma, by solving the derivative (not the closed form)."""
    w = sp.Symbol("w_", real=True)
    obj = g * w + (h + lam) * w**2 / 2
    root = sp.solve(sp.diff(obj, w), w)[0]
    return sp.simplify(obj.subs(w, root) + gam)


def _mp_loss(kind: str, y: mp.mpf, f: mp.mpf) -> mp.mpf:
    return (y - f) ** 2 / 2 if kind == "squared" else mp.log(1 + mp.exp(f)) - y * f


def tree_ensemble(data: TreeEnsembleInput) -> TreeEnsembleResult:
    runners: dict[str, Callable[[TreeEnsembleInput], TreeEnsembleResult]] = {
        "split": _split,
        "bagging": _bagging,
        "adaboost": _adaboost,
        "gradient_boosting": _gradient_boosting,
    }
    try:
        return runners[data.action](data)
    except InputError as exc:
        return _refuse(data.action, Status.PARSE_ERROR, "parse_error", str(exc))


__all__ = ["TreeEnsembleInput", "TreeEnsembleResult", "tree_ensemble"]
