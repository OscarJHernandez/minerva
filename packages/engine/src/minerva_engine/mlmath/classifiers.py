"""Classifiers on the user's explicit numbers: Bayes decisions, naive Bayes, discriminants, SVM, perceptron, kNN.

Exact rational arithmetic (SymPy) is the main route. A result is shown only if it passes at least two checks,
one of them by a route that shares no code with the main one (enumeration of every decision rule, the
unfactorised joint table, direct Gaussian densities and an eigenproblem in mpmath at 60 digits, an SLSQP
solve of the primal SVM, brute-force distances, a Mann-Whitney count). A failed check withholds every row.
Every convention (loss, smoothing, margin type, metric, tie rule) is the user's; none has a default.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from fractions import Fraction
from typing import Literal

import mpmath as mp
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, latex, matrix, rational, row

Action = Literal[
    "bayes_decision",
    "naive_bayes",
    "discriminant",
    "svm_dual",
    "perceptron",
    "knn",
    "evaluate",
]

MAX_ENUMERATION = 20000
MAX_EPOCHS = 50
TOL = mp.mpf("1e-40")


class ClassifierInput(BaseModel):
    """One action on the user's explicit data. Fill only the fields the action uses."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "bayes_decision: posterior, Bayes-optimal decision and Bayes risk from priors, class-conditional "
            "tables and a loss. naive_bayes: smoothed counts from training rows, posterior of a query. "
            "discriminant: LDA, QDA (2-D, from given means, covariances, priors) or Fisher's direction from data. "
            "svm_dual: exact dual solution of a linear SVM on at most 6 points in 2-D, or a kernel decision "
            "function from given alphas. perceptron: epochs of the update rule in the user's order. "
            "knn: k nearest neighbours of a query. evaluate: confusion-matrix metrics, ROC/AUC, Brier and calibration."
        )
    )
    priors: Vector | None = Field(default=None, description="Class priors (sum 1).")
    likelihoods: Grid | None = Field(
        default=None,
        description="bayes_decision: P(x = column | class = row); each row sums to 1.",
    )
    loss: Grid | None = Field(
        default=None,
        description="bayes_decision: loss[action][true class]. The user's loss matrix.",
    )
    zero_one_loss: bool | None = Field(
        default=None,
        description="bayes_decision: true only if the user chose 0-1 loss (action = class). Ask, never assume.",
    )
    observation: int | None = Field(
        default=None, ge=0, le=7, description="bayes_decision: column index of the observed x."
    )
    data: Grid | None = Field(
        default=None,
        description=(
            "Training rows: naive_bayes (integer category codes), discriminant fisher / svm_dual / perceptron / "
            "knn (coordinates)."
        ),
    )
    labels: Vector | None = Field(
        default=None,
        description=(
            "One label per data row: integer codes (naive_bayes, knn, fisher 0/1), +1/-1 (svm_dual, perceptron), "
            "0/1 (evaluate)."
        ),
    )
    n_values: Vector | None = Field(
        default=None, description="naive_bayes: number of categories K_j of each feature."
    )
    alpha: Entry | None = Field(
        default=None, description="naive_bayes: the user's Laplace smoothing constant (>= 0)."
    )
    query: Vector | None = Field(default=None, description="The point to classify.")
    method: Literal["lda", "qda", "fisher"] | None = Field(
        default=None, description="discriminant: the user's choice."
    )
    means: Grid | None = Field(
        default=None, description="discriminant: class means, one row per class."
    )
    covariances: list[Grid] | None = Field(
        default=None,
        description="discriminant: one 2x2 covariance for LDA (shared), one per class for QDA.",
        max_length=3,
    )
    margin: Literal["hard", "soft"] | None = Field(
        default=None, description="svm_dual: the user's choice."
    )
    c: Entry | None = Field(default=None, description="svm_dual soft margin: the user's C > 0.")
    alphas: Vector | None = Field(
        default=None, description="svm_dual kernel decision function: the given dual coefficients."
    )
    bias: Entry | None = Field(
        default=None, description="svm_dual kernel decision function: the given b."
    )
    kernel: Literal["linear", "polynomial", "rbf"] | None = Field(
        default=None, description="svm_dual with `alphas`: the user's kernel."
    )
    degree: int | None = Field(
        default=None, ge=1, le=6, description="polynomial kernel (x.z + coef0)^degree."
    )
    coef0: Entry | None = Field(default=None, description="polynomial kernel constant.")
    gamma: Entry | None = Field(default=None, description="RBF kernel exp(-gamma |x - z|^2).")
    queries: Grid | None = Field(default=None, description="svm_dual kernel: points to evaluate.")
    w0: Vector | None = Field(default=None, description="perceptron: initial weights.")
    bias0: Entry | None = Field(default=None, description="perceptron: initial bias.")
    learning_rate: Entry | None = Field(default=None, description="perceptron: the user's rate.")
    order: Vector | None = Field(
        default=None,
        description="perceptron: row indices in the order they are presented each epoch.",
    )
    epochs: int | None = Field(default=None, ge=1, le=MAX_EPOCHS, description="perceptron: passes.")
    separator: Vector | None = Field(
        default=None,
        description="perceptron: a separating w* to compute the margin for Novikoff's bound.",
    )
    separator_bias: Entry | None = Field(
        default=None, description="perceptron: b* of that separator."
    )
    k: int | None = Field(default=None, ge=1, le=8, description="knn: number of neighbours.")
    metric: Literal["euclidean", "manhattan", "chebyshev", "minkowski"] | None = Field(
        default=None, description="knn: the user's metric."
    )
    minkowski_p: int | None = Field(default=None, ge=1, le=6, description="knn minkowski exponent.")
    distance_tie: Literal["first_index", "include_all"] | None = Field(
        default=None,
        description="knn: only needed if the k-th and (k+1)-th distances are equal. The user's rule.",
    )
    vote_tie: Literal["smallest_label", "nearest"] | None = Field(
        default=None, description="knn: only needed if the vote ties. The user's rule."
    )
    tp: Entry | None = Field(default=None, description="evaluate: true positives (integer).")
    fp: Entry | None = Field(default=None, description="evaluate: false positives.")
    fn: Entry | None = Field(default=None, description="evaluate: false negatives.")
    tn: Entry | None = Field(default=None, description="evaluate: true negatives.")
    scores: Vector | None = Field(
        default=None, description="evaluate: one score per label (ROC/AUC; in [0,1] for Brier)."
    )
    bins: Vector | None = Field(
        default=None,
        description="evaluate: ascending bin edges for the reliability table, e.g. 0, 1/2, 1.",
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "not_probability",
    "not_positive_definite",
    "singular",
    "not_separable",
    "degenerate",
    "undefined",
    "input_missing",
    "convention_missing",
    "verification_failed",
    "resource_limit",
]


class ClassifierResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: Action, status: Status, reason: Reason, message: str) -> ClassifierResult:
    return ClassifierResult(status=status, action=action, reason=reason, message=message)


def _missing(action: Action, what: str) -> ClassifierResult:
    return _refuse(
        action,
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"This needs {what} from you. Ask for it; there is no default.",
    )


def _need(action: Action, what: str) -> ClassifierResult:
    return _refuse(action, Status.PARSE_ERROR, "input_missing", f"Give {what}.")


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> ClassifierResult:
    if not all_passed(checks):
        return ClassifierResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return ClassifierResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


# --- small helpers -----------------------------------------------------------------------------------


def _mp(x: sp.Basic | Fraction | int) -> mp.mpf:
    if isinstance(x, Fraction):
        return mp.mpf(x.numerator) / x.denominator
    return mp.mpmathify(sp.N(x, DIGITS + 10))


def _show(value: sp.Basic) -> str:
    """Exact when the value is rational or algebraic-simple, otherwise 20 digits with the sign of an approximation."""
    if value.is_Rational or value.is_Integer:
        return latex(value)
    exact = latex(value)
    if len(exact) <= 60:
        return exact
    return "\\approx " + latex(sp.N(value, 20))


def _vec(values: list[sp.Basic] | sp.Matrix) -> str:
    return latex(sp.Matrix(list(values)))


def _int(text: str, name: str, low: int = 0) -> int:
    value = rational(text)
    if value.q != 1 or int(value) < low:
        raise InputError(f"{name} must be an integer of at least {low}.")
    return int(value)


def _probabilities(values: list[sp.Rational], name: str) -> None:
    if any(v < 0 for v in values) or sum(values) != 1:
        raise InputError(f"{name} must be non-negative and sum to exactly 1.")


def _points(grid: Grid, width: int | None, name: str, max_rows: int = 8) -> sp.Matrix:
    m = matrix(grid, name)
    if width is not None and m.cols != width:
        raise InputError(f"Every row of {name} needs {width} numbers.")
    if m.rows > max_rows:
        raise InputError(f"At most {max_rows} rows of {name} are supported.")
    return m


# --- bayes_decision ----------------------------------------------------------------------------------


def _expected_losses(joint: sp.Matrix, loss: sp.Matrix, x: int) -> list[sp.Basic]:
    """sum_c loss[a][c] P(c) P(x | c) for every action a."""
    return [sum(loss[a, c] * joint[c, x] for c in range(joint.rows)) for a in range(loss.rows)]


def _smoothed(count: int, total: int, alpha: sp.Rational, k: int) -> sp.Basic:
    return (sp.Integer(count) + alpha) / (total + alpha * k)


def _bayes_decision(d: ClassifierInput) -> ClassifierResult:
    action: Action = "bayes_decision"
    if d.priors is None or d.likelihoods is None:
        return _need(action, "the class priors and the table P(x | class)")
    if d.loss is None and d.zero_one_loss is not True:
        return _missing(
            action, "the loss: a loss matrix, or an explicit statement that 0-1 loss is intended"
        )
    if d.loss is not None and d.zero_one_loss:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Give a loss matrix or 0-1 loss, not both.",
        )
    pri = [rational(p) for p in d.priors]
    lik = matrix(d.likelihoods, "the likelihood table")
    n_c, n_x = lik.rows, lik.cols
    if len(pri) != n_c:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One prior per row of the likelihood table.",
        )
    _probabilities(pri, "The priors")
    for i in range(n_c):
        _probabilities(list(lik.row(i)), f"Row {i} of the likelihood table")
    loss = (
        matrix(d.loss, "the loss matrix") if d.loss is not None else sp.ones(n_c, n_c) - sp.eye(n_c)
    )
    if loss.cols != n_c:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The loss matrix has one column per class.",
        )
    n_a = loss.rows
    if n_a**n_x > MAX_ENUMERATION:
        return _refuse(
            action, Status.RESOURCE_LIMIT, "too_large", "Too many decision rules to enumerate."
        )
    if d.observation is not None and d.observation >= n_x:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The observation is not a column of the table.",
        )

    joint = sp.Matrix(n_c, n_x, lambda c, x: pri[c] * lik[c, x])
    rows: list[FieldToolRow] = []
    best_actions: list[int] = []
    bayes_risk = sp.Integer(0)
    conditions = [
        "Given the stated priors, class-conditional table and loss; nothing is estimated."
    ]
    for x in range(n_x):
        px = sum(joint[c, x] for c in range(n_c))
        risks = _expected_losses(joint, loss, x)
        lowest = min(risks)
        winners = [a for a in range(n_a) if risks[a] == lowest]
        best_actions.append(winners[0])
        bayes_risk += lowest
        if px == 0:
            rows.append(
                row(
                    f"x = {x}", "P(x) = 0: this observation never occurs, so there is no posterior."
                )
            )
            conditions.append(
                f"x = {x} has probability 0; its decision is arbitrary and contributes 0 to the risk."
            )
            continue
        post = [joint[c, x] / px for c in range(n_c)]
        cond = [r / px for r in risks]
        if d.observation is None or d.observation == x:
            rows.append(row(f"Posterior P(class | x = {x})", _vec(post)))
            rows.append(row(f"Expected loss of each action given x = {x}", _vec(cond)))
            tie = f" (tie among actions {winners})" if len(winners) > 1 else ""
            rows.append(
                row(f"Bayes-optimal action at x = {x}", sp.Integer(winners[0]), tie.strip() or None)
            )
        if len(winners) > 1:
            conditions.append(
                f"At x = {x} actions {winners} have the same expected loss; the first is shown."
            )
    rows.append(
        row("Bayes risk R* = sum over x of min over actions of the joint expected loss", bayes_risk)
    )

    # Check 1: enumerate every deterministic rule d(x); the minimum risk is the Bayes risk.
    def rule_risk(rule: tuple[int, ...]) -> sp.Basic:
        return sum(joint[c, x] * loss[rule[x], c] for c in range(n_c) for x in range(n_x))

    enumerated = min(rule_risk(rule) for rule in itertools.product(range(n_a), repeat=n_x))
    checks = [
        check(
            "Minimum risk over every deterministic decision rule equals the Bayes risk",
            enumerated == bayes_risk,
        ),
        check(
            "The Bayes rule attains the Bayes risk", rule_risk(tuple(best_actions)) == bayes_risk
        ),
    ]
    # Check 2: mpmath recomputation of the risk by classes (R* = sum_c prior_c * conditional risk of the rule).
    with mp.workdps(DIGITS):
        by_class = mp.mpf(0)
        for c in range(n_c):
            cond_risk = sum(_mp(lik[c, x]) * _mp(loss[best_actions[x], c]) for x in range(n_x))
            by_class += _mp(pri[c]) * cond_risk
        checks.append(
            check("Risk by classes at 60 digits agrees", abs(by_class - _mp(bayes_risk)) <= TOL)
        )
    if d.zero_one_loss:
        err = 1 - sum(max(joint[c, x] for c in range(n_c)) for x in range(n_x))
        checks.append(check("With 0-1 loss R* = 1 - sum_x max_c P(c) P(x | c)", err == bayes_risk))
    return _finish(action, rows, checks, "Bayes-optimal decision and Bayes risk.", conditions)


# --- naive_bayes -------------------------------------------------------------------------------------


def _naive_bayes(d: ClassifierInput) -> ClassifierResult:
    action: Action = "naive_bayes"
    if d.data is None or d.labels is None or d.n_values is None or d.query is None:
        return _need(
            action, "the training rows, labels, the number of categories per feature and the query"
        )
    if d.alpha is None:
        return _missing(action, "the smoothing constant alpha (0 means no smoothing)")
    alpha = rational(d.alpha)
    if alpha < 0:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", "alpha must be at least 0.")
    x = _points(d.data, None, "the training rows")
    n, n_f = x.rows, x.cols
    if len(d.labels) != n or len(d.n_values) != n_f or len(d.query) != n_f:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One label per row; one K and one query value per feature.",
        )
    cats = [_int(t, "A category count", 1) for t in d.n_values]
    codes = [[_int(str(x[i, j]), "A category code") for j in range(n_f)] for i in range(n)]
    query = [_int(t, "A query value") for t in d.query]
    labels = [_int(t, "A label") for t in d.labels]
    if any(codes[i][j] >= cats[j] for i in range(n) for j in range(n_f)) or any(
        query[j] >= cats[j] for j in range(n_f)
    ):
        return _refuse(
            action, Status.PARSE_ERROR, "shape_mismatch", "Category codes run from 0 to K_j - 1."
        )
    if math.prod(cats) > 4096:
        return _refuse(
            action,
            Status.RESOURCE_LIMIT,
            "too_large",
            "The full feature space has more than 4096 cells.",
        )
    classes = sorted(set(labels))
    n_c = len(classes)
    count_c = [labels.count(c) for c in classes]
    prior = [sp.Rational(k, n) for k in count_c]
    cond: list[list[list[sp.Rational]]] = []
    for ci, c in enumerate(classes):
        per_feature = []
        for j in range(n_f):
            denominator = count_c[ci] + alpha * cats[j]
            counts = [
                sum(1 for i in range(n) if labels[i] == c and codes[i][j] == v)
                for v in range(cats[j])
            ]
            if denominator == 0:
                return _refuse(
                    action, Status.UNSUPPORTED, "undefined", "A class has no rows and alpha = 0."
                )
            per_feature.append([_smoothed(k, count_c[ci], alpha, cats[j]) for k in counts])
        cond.append(per_feature)
    score = [prior[ci] * sp.Mul(*(cond[ci][j][query[j]] for j in range(n_f))) for ci in range(n_c)]
    total = sum(score)
    if total == 0:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "undefined",
            "Every class gives the query probability 0; with alpha = 0 add smoothing.",
        )
    post = [s / total for s in score]
    rows = [
        row("Class priors n_c / n (empirical)", _vec(prior)),
        *(
            row(f"P(x_{j + 1} = v | class {c}) for v = 0..{cats[j] - 1}", _vec(cond[ci][j]))
            for ci, c in enumerate(classes)
            for j in range(n_f)
        ),
        row("Unnormalised score prior x product of conditionals", _vec(score)),
        row("Posterior P(class | query)", _vec(post)),
        row("Predicted class", sp.Integer(classes[post.index(max(post))])),
    ]
    # Check 1: the unfactorised joint of each class (every cell of the feature space) sums to 1 and its query cell
    # reproduces the product; the posterior from the joint tables equals the factorised posterior.
    cells = list(itertools.product(*(range(k) for k in cats)))
    joint_sum_ok = True
    joint_score: list[sp.Basic] = []
    for ci in range(n_c):
        table = {cell: sp.Mul(*(cond[ci][j][cell[j]] for j in range(n_f))) for cell in cells}
        joint_sum_ok = joint_sum_ok and sum(table.values()) == 1
        joint_score.append(prior[ci] * table[tuple(query)])
    evidence = sum(joint_score)
    unfactored = [s / evidence for s in joint_score]
    checks = [
        check(
            "Each class's full joint table over the feature space sums to exactly 1", joint_sum_ok
        ),
        check(
            "Posterior from the joint tables equals the factorised posterior", unfactored == post
        ),
        check("The posteriors sum to 1", sum(post) == 1),
    ]
    with mp.workdps(DIGITS):
        logs = []
        for ci in range(n_c):
            log_s = mp.log(_mp(prior[ci])) if prior[ci] != 0 else mp.mpf("-inf")
            for j in range(n_f):
                value = _mp(cond[ci][j][query[j]])
                log_s += mp.log(value) if value != 0 else mp.mpf("-inf")
            logs.append(log_s)
        top = max(logs)
        weights = [mp.exp(v - top) for v in logs]
        normaliser = sum(weights)
        checks.append(
            check(
                "Posterior from log-probabilities at 60 digits agrees",
                all(
                    abs(w / normaliser - _mp(p)) <= TOL for w, p in zip(weights, post, strict=True)
                ),
            )
        )
    conditions = [
        "Given that the features are independent within each class: this is the naive Bayes premise, assumed and not checked.",
        f"Conditionals are (count + {alpha}) / (class count + {alpha} K_j); class priors are not smoothed.",
    ]
    return _finish(action, rows, checks, "Naive Bayes posterior.", conditions)


# --- discriminant ------------------------------------------------------------------------------------


def _gaussian_log_term(
    mu: sp.Matrix, sigma: sp.Matrix, prior: sp.Rational, x: sp.Matrix
) -> sp.Basic:
    diff = x - mu
    quad = (diff.T * sigma.inv() * diff)[0, 0]
    return sp.log(prior) - sp.log(sigma.det()) / 2 - quad / 2


def _mp_log_density(
    mu: sp.Matrix, sigma: sp.Matrix, prior: sp.Rational, point: list[mp.mpf]
) -> mp.mpf:
    """ln(prior * N(point | mu, sigma)) from the textbook 2-D density, in mpmath only."""
    m = mp.matrix([[_mp(mu[0]), _mp(mu[1])]]).T
    s = mp.matrix([[_mp(sigma[0, 0]), _mp(sigma[0, 1])], [_mp(sigma[1, 0]), _mp(sigma[1, 1])]])
    diff = mp.matrix(point) - m
    quad = (diff.T * mp.lu_solve(s, diff))[0]
    return mp.log(_mp(prior)) - mp.log(2 * mp.pi) - mp.log(mp.det(s)) / 2 - quad / 2


def _discriminant(d: ClassifierInput) -> ClassifierResult:
    action: Action = "discriminant"
    if d.method is None:
        return _missing(action, "the method: lda, qda or fisher")
    if d.method == "fisher":
        return _fisher(d)
    if d.means is None or d.covariances is None or d.priors is None:
        return _need(action, "the class means, covariance(s) and priors")
    mus = _points(d.means, 2, "the means", 3)
    k = mus.rows
    if k < 2:
        return _refuse(action, Status.PARSE_ERROR, "shape_mismatch", "At least two classes.")
    sigmas = [matrix(g, "a covariance") for g in d.covariances]
    if len(sigmas) != (1 if d.method == "lda" else k) or any(s.shape != (2, 2) for s in sigmas):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "LDA: one 2x2 covariance. QDA: one per class.",
        )
    for s in sigmas:
        if s != s.T or s[0, 0] <= 0 or s.det() <= 0:
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "not_positive_definite",
                "A covariance must be symmetric positive definite.",
            )
    pri = [rational(p) for p in d.priors]
    if len(pri) != k or any(p <= 0 for p in pri) or sum(pri) != 1:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "not_probability",
            "Give one positive prior per class, summing to 1.",
        )
    q = sp.Matrix([rational(t) for t in d.query]) if d.query else None
    if q is not None and q.rows != 2:
        return _refuse(
            action, Status.PARSE_ERROR, "shape_mismatch", "The query has two coordinates."
        )
    x1, x2 = sp.symbols("x_1 x_2", real=True)
    xv = sp.Matrix([x1, x2])
    mu = [sp.Matrix(list(mus.row(i))) for i in range(k)]
    sig = [sigmas[0]] * k if d.method == "lda" else sigmas
    if d.method == "lda":
        inv = sigmas[0].inv()
        delta = [
            sp.expand(
                (xv.T * inv * mu[i])[0, 0] - (mu[i].T * inv * mu[i])[0, 0] / 2 + sp.log(pri[i])
            )
            for i in range(k)
        ]
    else:
        delta = [
            sp.expand(
                -sp.log(sig[i].det()) / 2
                - ((xv - mu[i]).T * sig[i].inv() * (xv - mu[i]))[0, 0] / 2
                + sp.log(pri[i])
            )
            for i in range(k)
        ]
    rows = [row(f"Discriminant delta_{i}(x)", delta[i]) for i in range(k)]
    checks: list[FieldToolCheck] = []
    boundaries: list[tuple[int, int, sp.Basic]] = []
    for i, j in itertools.combinations(range(k), 2):
        diff = sp.expand(delta[i] - delta[j])
        boundaries.append((i, j, diff))
        kind = "line" if sp.Poly(diff, x1, x2).total_degree() <= 1 else "conic"
        rows.append(
            row(
                f"Decision boundary between classes {i} and {j} ({kind}): delta_{i} - delta_{j} = 0",
                sp.Eq(diff, 0),
            )
        )
        # exact: the difference equals the log posterior ratio built from the direct Gaussian log-densities
        direct = sp.expand_log(
            _gaussian_log_term(mu[i], sig[i], pri[i], xv)
            - _gaussian_log_term(mu[j], sig[j], pri[j], xv),
            force=True,
        )
        checks.append(
            check(
                f"delta_{i} - delta_{j} equals the log ratio of prior x Gaussian density (exact, classes {i},{j})",
                sp.simplify(sp.expand(sp.expand_log(direct - diff, force=True))) == 0,
            )
        )
    with mp.workdps(DIGITS):
        samples = [[mp.mpf(0), mp.mpf(0)], [mp.mpf("1.5"), mp.mpf("-0.75")]]
        if q is not None:
            samples.append([_mp(q[0]), _mp(q[1])])
        for i, j, diff in boundaries:
            ok = True
            for pt in samples:
                direct = _mp_log_density(mu[i], sig[i], pri[i], pt) - _mp_log_density(
                    mu[j], sig[j], pri[j], pt
                )
                formula = _mp(
                    diff.subs(
                        {x1: sp.Float(str(pt[0]), DIGITS + 5), x2: sp.Float(str(pt[1]), DIGITS + 5)}
                    )
                )
                ok = ok and abs(direct - formula) <= mp.mpf("1e-35") * (1 + abs(direct))
            checks.append(
                check(
                    f"delta_{i} - delta_{j} agrees with direct Gaussian densities in mpmath at {len(samples)} points",
                    ok,
                )
            )
            on_boundary = _boundary_point(diff, x1, x2, mu, i, j)
            if on_boundary is not None:
                pt = on_boundary
                gap = _mp_log_density(mu[i], sig[i], pri[i], pt) - _mp_log_density(
                    mu[j], sig[j], pri[j], pt
                )
                rows.append(
                    row(
                        f"A point on the boundary of classes {i} and {j} (numerical)",
                        sp.Matrix([sp.Float(str(pt[0]), 15), sp.Float(str(pt[1]), 15)]),
                    )
                )
                checks.append(
                    check(
                        f"Posteriors of classes {i} and {j} are equal at that boundary point (60 digits)",
                        abs(gap) <= mp.mpf("1e-35"),
                    )
                )
    if q is not None:
        values = [_gaussian_log_term(mu[i], sig[i], pri[i], q) for i in range(k)]
        exact_post = [sp.exp(v) / sum(sp.exp(w) for w in values) for v in values]
        rows.append(row("Posterior P(class | query)", _vec([sp.simplify(p) for p in exact_post])))
        rows.append(
            row("Predicted class", sp.Integer(int(np.argmax([float(sp.N(v)) for v in values]))))
        )
        with mp.workdps(DIGITS):
            logs = [
                _mp_log_density(mu[i], sig[i], pri[i], [_mp(q[0]), _mp(q[1])]) for i in range(k)
            ]
            top = max(logs)
            weights = [mp.exp(v - top) for v in logs]
            norm = sum(weights)
            checks.append(
                check(
                    "Posterior agrees with the direct Gaussian density ratio in mpmath at 60 digits",
                    all(
                        abs(w / norm - _mp(p)) <= mp.mpf("1e-35")
                        for w, p in zip(weights, exact_post, strict=True)
                    ),
                )
            )
    conditions = [
        "Given Gaussian class densities with the stated means, covariances and priors.",
        "LDA uses the one shared covariance; QDA one per class." if k else "",
    ]
    return _finish(
        action, rows, checks, f"{d.method.upper()} discriminants and boundaries.", conditions[:2]
    )


def _boundary_point(
    diff: sp.Basic, x1: sp.Symbol, x2: sp.Symbol, mu: list[sp.Matrix], i: int, j: int
) -> list[mp.mpf] | None:
    """A real point where diff = 0, found numerically along a few vertical lines; None if there is none there."""
    mid = (mu[i] + mu[j]) / 2
    for shift in (0, 1, -1, 2, -2):
        x1v = sp.Float(str(_mp(mid[0] + shift)), DIGITS + 5)
        poly = sp.Poly(diff.subs(x1, x1v), x2) if diff.subs(x1, x1v).has(x2) else None
        if poly is None:
            continue
        try:
            roots = [
                r for r in sp.Poly(poly, x2).nroots(n=DIGITS, maxsteps=200) if abs(sp.im(r)) < 1e-30
            ]
        except (sp.PolynomialError, ValueError):
            continue
        if roots:
            return [mp.mpf(str(x1v)), mp.mpf(str(sp.re(roots[0])))]
    return None


def _fisher_direction(s_w: sp.Matrix, delta: sp.Matrix) -> sp.Matrix:
    return s_w.inv() * delta


def _fisher(d: ClassifierInput) -> ClassifierResult:
    action: Action = "discriminant"
    if d.data is None or d.labels is None:
        return _need(action, "the data rows and their 0/1 labels")
    x = _points(d.data, 2, "the data")
    labels = [_int(t, "A label") for t in d.labels]
    if len(labels) != x.rows or set(labels) != {0, 1}:
        return _refuse(
            action, Status.PARSE_ERROR, "shape_mismatch", "One label per row, using both 0 and 1."
        )
    groups = [[sp.Matrix(list(x.row(i))) for i in range(x.rows) if labels[i] == c] for c in (0, 1)]
    means = [sum(g, sp.zeros(2, 1)) / len(g) for g in groups]
    s_w = sum(
        ((v - means[c]) * (v - means[c]).T for c in (0, 1) for v in groups[c]), sp.zeros(2, 2)
    )
    if s_w.det() == 0:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "singular",
            "The within-class scatter matrix is singular; Fisher's direction is not defined.",
        )
    delta = means[1] - means[0]
    s_b = delta * delta.T
    w = _fisher_direction(s_w, delta)
    lam = sp.simplify((w.T * s_b * w)[0, 0] / (w.T * s_w * w)[0, 0])
    rows = [
        row("Class means m_0, m_1", sp.Matrix.hstack(*means)),
        row("Within-class scatter S_w = sum over classes of sum (x - m_c)(x - m_c)^T", s_w),
        row("Between-class scatter S_b = (m_1 - m_0)(m_1 - m_0)^T", s_b),
        row("Fisher direction w = S_w^{-1}(m_1 - m_0) (any positive multiple is equivalent)", w),
        row("Rayleigh quotient J(w) = w^T S_b w / (w^T S_w w)", lam),
    ]
    with mp.workdps(DIGITS):
        sw = mp.matrix([[_mp(s_w[a, b]) for b in range(2)] for a in range(2)])
        sb = mp.matrix([[_mp(s_b[a, b]) for b in range(2)] for a in range(2)])
        values, vectors = mp.eig(mp.inverse(sw) * sb)
        top = max(range(2), key=lambda i: mp.re(values[i]))
        eig_ok = abs(mp.re(values[top]) - _mp(lam)) <= TOL
        v = vectors[:, top]
        cross = v[0] * _mp(w[1]) - v[1] * _mp(w[0])
        dir_ok = abs(cross) <= mp.mpf("1e-35") * (abs(v[0]) + abs(v[1])) * (
            abs(_mp(w[0])) + abs(_mp(w[1]))
        )
        j_ok = True
        for step in range(720):
            t = mp.pi * step / 720
            u = mp.matrix([mp.cos(t), mp.sin(t)])
            j_ok = j_ok and (u.T * sb * u)[0] / (u.T * sw * u)[0] <= _mp(lam) * (
                1 + mp.mpf("1e-40")
            )
    checks = [
        check(
            "J(w) equals the largest eigenvalue of S_w^{-1} S_b (mpmath eigenproblem, 60 digits)",
            eig_ok,
        ),
        check("w is parallel to that eigenvector", dir_ok),
        check("No direction on 720 angles has a larger Rayleigh quotient", j_ok),
        check(
            "J(w) = (m_1 - m_0)^T S_w^{-1} (m_1 - m_0) exactly",
            sp.simplify(lam - (delta.T * s_w.inv() * delta)[0, 0]) == 0,
        ),
    ]
    conditions = [
        "S_w is the unnormalised scatter (not divided by n); the direction is unchanged by such a scale."
    ]
    return _finish(action, rows, checks, "Fisher's linear discriminant direction.", conditions)


# --- svm_dual ----------------------------------------------------------------------------------------


def _kernel_value(
    kind: str, a: sp.Matrix, b: sp.Matrix, degree: int, coef0: sp.Rational, gamma: sp.Rational
) -> sp.Basic:
    dot = (a.T * b)[0, 0]
    if kind == "linear":
        return dot
    if kind == "polynomial":
        return (dot + coef0) ** degree
    diff = a - b
    return sp.exp(-gamma * (diff.T * diff)[0, 0])


def _svm_kernel(d: ClassifierInput) -> ClassifierResult:
    action: Action = "svm_dual"
    if d.kernel is None:
        return _missing(
            action, "the kernel (linear, polynomial with degree and coef0, or rbf with gamma)"
        )
    if (
        d.data is None
        or d.labels is None
        or d.alphas is None
        or d.bias is None
        or d.queries is None
    ):
        return _need(action, "the training points, labels, alphas, bias and the points to evaluate")
    x = _points(d.data, None, "the training points", 6)
    y = [rational(t) for t in d.labels]
    alphas = [rational(t) for t in d.alphas]
    if len(y) != x.rows or len(alphas) != x.rows or any(v not in (1, -1) for v in y):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One +1/-1 label and one alpha per training point.",
        )
    b = rational(d.bias)
    queries = _points(d.queries, x.cols, "the points to evaluate", 6)
    degree = d.degree or 1
    coef0 = rational(d.coef0) if d.coef0 is not None else sp.Integer(0)
    gamma = rational(d.gamma) if d.gamma is not None else sp.Integer(0)
    if d.kernel == "polynomial" and (d.degree is None or d.coef0 is None):
        return _missing(action, "the polynomial kernel's degree and coef0")
    if d.kernel == "rbf" and d.gamma is None:
        return _missing(action, "the RBF kernel's gamma")
    pts = [sp.Matrix(list(x.row(i))) for i in range(x.rows)]
    gram = sp.Matrix(
        x.rows,
        x.rows,
        lambda i, j: _kernel_value(d.kernel or "linear", pts[i], pts[j], degree, coef0, gamma),
    )
    rows = [
        row(
            "Gram matrix K(x_i, x_j)",
            sp.Matrix(
                gram.rows,
                gram.cols,
                lambda i, j: (
                    sp.nsimplify(gram[i, j]) if gram[i, j].is_Rational else sp.N(gram[i, j], 12)
                ),
            ),
        )
    ]
    checks: list[FieldToolCheck] = []
    values = []
    for qi in range(queries.rows):
        q = sp.Matrix(list(queries.row(qi)))
        f = b + sum(
            a * yy * _kernel_value(d.kernel, p, q, degree, coef0, gamma)
            for a, yy, p in zip(alphas, y, pts, strict=True)
        )
        values.append(f)
        rows.append(row(f"Decision value f(q_{qi}) = sum alpha_i y_i K(x_i, q_{qi}) + b", _show(f)))
        rows.append(row(f"Predicted class sign f(q_{qi})", sp.Integer(int(sp.sign(sp.N(f, 30))))))
    with mp.workdps(DIGITS):
        eigs = mp.eigsy(
            mp.matrix([[_mp(gram[i, j]) for j in range(gram.cols)] for i in range(gram.rows)]),
            eigvals_only=True,
        )
        checks.append(
            check(
                "The Gram matrix is positive semidefinite (checked numerically)",
                min(eigs) >= -mp.mpf("1e-30"),
            )
        )
        ok = True
        for qi, f in enumerate(values):
            qv = [_mp(queries[qi, c]) for c in range(queries.cols)]
            total = _mp(b)
            for a, yy, p in zip(alphas, y, pts, strict=True):
                pv = [_mp(p[c]) for c in range(len(qv))]
                if d.kernel == "linear":
                    kv = sum(u * v for u, v in zip(pv, qv, strict=True))
                elif d.kernel == "polynomial":
                    kv = (sum(u * v for u, v in zip(pv, qv, strict=True)) + _mp(coef0)) ** degree
                else:
                    kv = mp.exp(
                        -_mp(gamma) * sum((u - v) ** 2 for u, v in zip(pv, qv, strict=True))
                    )
                total += _mp(a) * _mp(yy) * kv
            ok = ok and abs(total - _mp(f)) <= TOL * (1 + abs(total))
        checks.append(check("Decision values recomputed in mpmath at 60 digits agree", ok))
    conditions = [
        "Given the alphas and b you supplied: this evaluates the decision function, it does not check that they solve the SVM dual.",
        "Polynomial kernel (x.z + coef0)^degree; RBF kernel exp(-gamma |x - z|^2).",
    ]
    return _finish(action, rows, checks, "Kernel SVM decision function.", conditions)


def _svm_dual(d: ClassifierInput) -> ClassifierResult:
    action: Action = "svm_dual"
    if d.alphas is not None:
        return _svm_kernel(d)
    if d.margin is None:
        return _missing(action, "hard or soft margin")
    if d.data is None or d.labels is None:
        return _need(action, "the points and their +1/-1 labels")
    x = _points(d.data, 2, "the points", 6)
    n = x.rows
    y = [rational(t) for t in d.labels]
    if len(y) != n or any(v not in (1, -1) for v in y) or 1 not in y or -1 not in y:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One +1/-1 label per point, with both classes present.",
        )
    soft = d.margin == "soft"
    if soft and d.c is None:
        return _missing(action, "the penalty C for a soft margin")
    cap = rational(d.c) if d.c is not None else None
    if soft and (cap is None or cap <= 0):
        return _refuse(action, Status.PARSE_ERROR, "parse_error", "C must be positive.")
    pts = [sp.Matrix(list(x.row(i))) for i in range(n)]
    gram = sp.Matrix(n, n, lambda i, j: (pts[i].T * pts[j])[0, 0])
    states = ("zero", "free", "bound") if soft else ("zero", "free")
    solutions: list[tuple[list[sp.Rational], sp.Rational]] = []
    for pattern in itertools.product(states, repeat=n):
        free = [i for i in range(n) if pattern[i] == "free"]
        if not free:
            continue
        fixed = {
            i: (cap if pattern[i] == "bound" else sp.Integer(0))
            for i in range(n)
            if pattern[i] != "free"
        }
        m = sp.zeros(len(free) + 1, len(free) + 1)
        r = sp.zeros(len(free) + 1, 1)
        for a, i in enumerate(free):
            for c, j in enumerate(free):
                m[a, c] = y[i] * y[j] * gram[i, j]
            m[a, len(free)] = y[i]
            r[a] = 1 - sum(y[i] * y[j] * fixed[j] * gram[i, j] for j in fixed)
        for c, j in enumerate(free):
            m[len(free), c] = y[j]
        r[len(free)] = -sum(y[j] * fixed[j] for j in fixed)
        if m.det() == 0:
            continue
        sol = m.LUsolve(r)
        alpha = [sp.Integer(0)] * n
        for i, v in fixed.items():
            alpha[i] = v
        for a, i in enumerate(free):
            alpha[i] = sol[a]
        b = sol[len(free)]
        if _kkt_ok(alpha, b, y, gram, cap):
            solutions.append((alpha, b))
    if not solutions:
        if not soft:
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "not_separable",
                "No hard-margin solution: the classes are not linearly separable.",
            )
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "degenerate",
            "No KKT point with a unique bias was found (a degenerate configuration).",
        )
    alpha, b = solutions[0]
    w = sum((alpha[i] * y[i] * pts[i] for i in range(n)), sp.zeros(2, 1))
    if any(
        sum((s[0][i] * y[i] * pts[i] for i in range(n)), sp.zeros(2, 1)) != w for s in solutions
    ):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "degenerate",
            "Several KKT points give different w; the data are degenerate.",
        )
    slack = [max(sp.Integer(0), 1 - y[i] * ((w.T * pts[i])[0, 0] + b)) for i in range(n)]
    dual = (
        sum(alpha)
        - sum(alpha[i] * alpha[j] * y[i] * y[j] * gram[i, j] for i in range(n) for j in range(n))
        / 2
    )
    primal = (w.T * w)[0, 0] / 2 + (cap * sum(slack) if soft and cap is not None else 0)
    norm = sp.sqrt((w.T * w)[0, 0])
    rows = [
        row("Dual coefficients alpha", _vec(alpha)),
        row("Weight vector w = sum alpha_i y_i x_i", w),
        row("Bias b", b),
        row(
            "Geometric margin 1 / ||w|| (distance from the boundary to the margin; full width is twice this)",
            1 / norm,
        ),
        row(
            "Support vectors (row indices with alpha > 0)",
            "\\{" + ", ".join(str(i) for i in range(n) if alpha[i] > 0) + "\\}",
        ),
        row("Slack xi_i = max(0, 1 - y_i f(x_i))", _vec(slack)),
        row("Dual objective sum alpha - (1/2) alpha^T Q alpha", dual),
        row("Primal objective ||w||^2 / 2" + (" + C sum xi" if soft else ""), primal),
    ]
    checks = [
        check(
            "Every KKT condition holds exactly (feasibility, stationarity of b, complementary slackness)",
            _kkt_audit(alpha, b, w, y, pts, cap),
        ),
        check(
            "Primal objective equals dual objective exactly (zero duality gap)",
            sp.simplify(primal - dual) == 0,
        ),
        check(
            "The primal margin constraints y_i (w.x_i + b) >= 1 - xi_i hold",
            all(y[i] * ((w.T * pts[i])[0, 0] + b) >= 1 - slack[i] for i in range(n)),
        ),
    ]
    scipy_ok = _scipy_agrees(
        x,
        y,
        cap,
        w,
        b,
        primal,
        any(alpha[i] > 0 and (cap is None or alpha[i] < cap) for i in range(n)),
    )
    checks.append(
        check(
            "An independent SLSQP solve of the primal agrees with w, b and the objective to 1e-6 (objective 1e-8)",
            scipy_ok,
        )
    )
    conditions = [
        "Given the stated points and labels; hard margin needs the classes to be linearly separable."
    ]
    if len(solutions) > 1:
        conditions.append("Several dual solutions exist (the same w); the first is shown.")
    return _finish(action, rows, checks, "Exact solution of the SVM dual.", conditions)


def _kkt_ok(
    alpha: list[sp.Basic],
    b: sp.Basic,
    y: list[sp.Rational],
    gram: sp.Matrix,
    cap: sp.Rational | None,
) -> bool:
    n = len(alpha)
    if (
        any(a < 0 or (cap is not None and a > cap) for a in alpha)
        or sum(alpha[i] * y[i] for i in range(n)) != 0
    ):
        return False
    for i in range(n):
        margin = y[i] * (sum(alpha[j] * y[j] * gram[i, j] for j in range(n)) + b)
        if alpha[i] == 0 and margin < 1:
            return False
        if alpha[i] > 0 and (cap is None or alpha[i] < cap) and margin != 1:
            return False
        if cap is not None and alpha[i] == cap and margin > 1:
            return False
    return True


def _kkt_audit(
    alpha: list[sp.Basic],
    b: sp.Basic,
    w: sp.Matrix,
    y: list[sp.Rational],
    pts: list[sp.Matrix],
    cap: sp.Rational | None,
) -> bool:
    """The KKT conditions read off w and b directly (no Gram matrix), as a second implementation."""
    if any(a < 0 or (cap is not None and a > cap) for a in alpha):
        return False
    if sum(a * yy for a, yy in zip(alpha, y, strict=True)) != 0:
        return False
    if sum((a * yy * p for a, yy, p in zip(alpha, y, pts, strict=True)), sp.zeros(2, 1)) != w:
        return False
    for a, yy, p in zip(alpha, y, pts, strict=True):
        margin = yy * ((w.T * p)[0, 0] + b)
        at_lower, at_upper = a == 0, cap is not None and a == cap
        if at_lower and margin < 1:
            return False
        if not at_lower and not at_upper and margin != 1:
            return False
        if at_upper and margin > 1:
            return False
    return True


def _scipy_agrees(
    x: sp.Matrix,
    y: list[sp.Rational],
    cap: sp.Rational | None,
    w: sp.Matrix,
    b: sp.Basic,
    primal: sp.Basic,
    b_unique: bool,
) -> bool:
    n = x.rows
    xs = np.array([[float(x[i, 0]), float(x[i, 1])] for i in range(n)])
    ys = np.array([float(v) for v in y])
    soft = cap is not None
    c = float(cap) if cap is not None else 0.0

    def objective(p: np.ndarray) -> float:
        return float(0.5 * (p[0] ** 2 + p[1] ** 2) + (c * p[3:].sum() if soft else 0.0))

    constraints = [
        {
            "type": "ineq",
            "fun": lambda p, i=i: (
                ys[i] * (xs[i, 0] * p[0] + xs[i, 1] * p[1] + p[2]) - 1 + (p[3 + i] if soft else 0.0)
            ),
        }
        for i in range(n)
    ]
    start = np.concatenate(
        [[float(w[0]), float(w[1]), float(b)], np.zeros(n)]
        if soft
        else [[float(w[0]), float(w[1]), float(b)]]
    )
    # start away from the answer so the solver does real work
    start = start * 0.5 + 0.1
    bounds = [(None, None)] * 3 + [(0.0, None)] * n if soft else None
    res = minimize(
        objective,
        start,
        method="SLSQP",
        constraints=constraints,
        bounds=bounds,
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not res.success:
        return False
    ok = (
        abs(res.fun - float(primal)) <= 1e-8
        and abs(res.x[0] - float(w[0])) <= 1e-6
        and abs(res.x[1] - float(w[1])) <= 1e-6
    )
    if b_unique:
        ok = ok and abs(res.x[2] - float(b)) <= 1e-6
    return bool(ok)


# --- perceptron --------------------------------------------------------------------------------------


def _perceptron_step(
    w: sp.Matrix, b: sp.Basic, point: sp.Matrix, label: sp.Basic, eta: sp.Basic
) -> tuple[sp.Matrix, sp.Basic]:
    return w + eta * label * point, b + eta * label


def _perceptron(d: ClassifierInput) -> ClassifierResult:
    action: Action = "perceptron"
    if d.data is None or d.labels is None:
        return _need(action, "the points and their +1/-1 labels")
    if (
        d.w0 is None
        or d.bias0 is None
        or d.learning_rate is None
        or d.order is None
        or d.epochs is None
    ):
        return _missing(
            action,
            "the initial weights and bias, the learning rate, the presentation order and the number of epochs",
        )
    x = _points(d.data, None, "the points", 8)
    y = [rational(t) for t in d.labels]
    n = x.rows
    w0 = [rational(t) for t in d.w0]
    order = [_int(t, "An index") for t in d.order]
    if (
        len(y) != n
        or any(v not in (1, -1) for v in y)
        or len(w0) != x.cols
        or any(i >= n for i in order)
        or not order
    ):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One +1/-1 label per point, one weight per coordinate, indices from 0 to n - 1.",
        )
    eta = rational(d.learning_rate)
    if eta <= 0:
        return _refuse(
            action, Status.PARSE_ERROR, "parse_error", "The learning rate must be positive."
        )
    w = sp.Matrix(w0)
    b = rational(d.bias0)
    pts = [sp.Matrix(list(x.row(i))) for i in range(n)]
    rows: list[FieldToolRow] = []
    mistakes = 0
    converged_epoch: int | None = None
    for epoch in range(1, d.epochs + 1):
        errors = 0
        for i in order:
            m = y[i] * ((w.T * pts[i])[0, 0] + b)
            if m <= 0:
                w, b = _perceptron_step(w, b, pts[i], y[i], eta)
                errors += 1
                mistakes += 1
                if len(rows) < 40:
                    rows.append(
                        row(
                            f"Epoch {epoch}, point {i}: y(w.x + b) = {latex(m)} <= 0, update",
                            sp.Matrix.vstack(w, sp.Matrix([b])),
                        )
                    )
        if errors == 0:
            converged_epoch = epoch
            break
    rows.append(row("Final weights and bias (w; b)", sp.Matrix.vstack(w, sp.Matrix([b]))))
    rows.append(row("Total number of updates", sp.Integer(mistakes)))
    conditions = [
        "A point counts as a mistake when y (w.x + b) <= 0; an update is w += rate y x, b += rate y."
    ]
    conditions.append(
        f"Converged: epoch {converged_epoch} made no mistakes."
        if converged_epoch
        else "Not converged within the epochs given."
    )
    if len(rows) > 42:
        conditions.append("Only the first 40 updates are listed.")
    bound: sp.Basic | None = None
    zero_start = all(v == 0 for v in w0) and rational(d.bias0) == 0
    if d.separator is not None and d.separator_bias is not None:
        ws = sp.Matrix([rational(t) for t in d.separator] + [rational(d.separator_bias)])
        if ws.rows != x.cols + 1:
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "shape_mismatch",
                "The separator has one weight per coordinate.",
            )
        aug = [sp.Matrix.vstack(p, sp.Matrix([1])) for p in pts]
        smallest = min(y[i] * (ws.T * aug[i])[0, 0] for i in range(n))
        if smallest <= 0:
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "not_separable",
                "The separator you gave does not separate the points.",
            )
        r2 = max((a.T * a)[0, 0] for a in aug)
        gamma2 = smallest**2 / (ws.T * ws)[0, 0]
        bound = r2 / gamma2
        rows.append(row("R^2 = max ||(x_i, 1)||^2 (bias as an extra coordinate)", r2))
        rows.append(row("gamma^2 = (min y_i (w*.x_i + b*))^2 / ||(w*, b*)||^2", gamma2))
        rows.append(row("Novikoff bound (R / gamma)^2 on the total number of updates", bound))
        if not zero_start:
            conditions.append(
                "Novikoff's bound is proved for a start at w = 0, b = 0; yours is not, so it is shown but not claimed for this run."
            )
    elif d.separator is not None or d.separator_bias is not None:
        return _need(action, "both the separator weights and its bias")
    # independent recomputation with plain Fractions
    fw = [Fraction(int(v.p), int(v.q)) for v in w0]
    fb = Fraction(int(rational(d.bias0).p), int(rational(d.bias0).q))
    fe = Fraction(int(eta.p), int(eta.q))
    fx = [[Fraction(int(x[i, j].p), int(x[i, j].q)) for j in range(x.cols)] for i in range(n)]
    fy = [int(v) for v in y]
    count = 0
    for _ in range(d.epochs):
        errors = 0
        for i in order:
            if fy[i] * (sum(a * c for a, c in zip(fw, fx[i], strict=True)) + fb) <= 0:
                fw = [a + fe * fy[i] * c for a, c in zip(fw, fx[i], strict=True)]
                fb += fe * fy[i]
                errors += 1
                count += 1
        if errors == 0:
            break
    final_w = [Fraction(int(w[j].p), int(w[j].q)) for j in range(x.cols)]
    checks = [
        check(
            "Recomputation with plain fractions gives the same weights, bias and update count",
            fw == final_w and fb == Fraction(int(b.p), int(b.q)) and count == mistakes,
        )
    ]
    if bound is not None and zero_start:
        checks.append(check("Total updates <= (R / gamma)^2 (Novikoff, exact)", mistakes <= bound))
    return _finish(action, rows, checks, "Perceptron run.", conditions)


# --- knn ---------------------------------------------------------------------------------------------


def _power_distance(diff: list[sp.Rational], metric: str, p: int) -> sp.Basic:
    """The distance, compared in the form that is exact: sum |d|^p (or the maximum for chebyshev)."""
    if metric == "chebyshev":
        return max(abs(v) for v in diff)
    return sum(abs(v) ** p for v in diff)


def _knn(d: ClassifierInput) -> ClassifierResult:
    action: Action = "knn"
    if d.data is None or d.labels is None or d.query is None:
        return _need(action, "the training points, their integer labels and the query")
    if d.k is None or d.metric is None:
        return _missing(action, "k and the distance metric")
    if d.metric == "minkowski" and d.minkowski_p is None:
        return _missing(action, "the Minkowski exponent p")
    p = {"euclidean": 2, "manhattan": 1, "chebyshev": 1}.get(d.metric) or int(d.minkowski_p or 1)
    x = _points(d.data, None, "the training points", 8)
    n = x.rows
    labels = [_int(t, "A label") for t in d.labels]
    query = [rational(t) for t in d.query]
    if len(labels) != n or len(query) != x.cols or d.k > n:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One label per point, a query with the same width, and k at most n.",
        )
    powers = [
        _power_distance([x[i, j] - query[j] for j in range(x.cols)], d.metric, p) for i in range(n)
    ]
    ranked = sorted(range(n), key=lambda i: (powers[i], i))
    kth = powers[ranked[d.k - 1]]
    tie_at_boundary = d.k < n and powers[ranked[d.k]] == kth
    if tie_at_boundary and d.distance_tie is None:
        return _missing(
            action, "the rule for a tie at the k-th distance (first_index or include_all)"
        )
    chosen = sorted((i for i in range(n) if powers[i] < kth), key=lambda i: (powers[i], i))
    ties = [i for i in ranked if powers[i] == kth]
    chosen += ties if d.distance_tie == "include_all" else ties[: d.k - len(chosen)]
    votes: dict[int, int] = {}
    for i in chosen:
        votes[labels[i]] = votes.get(labels[i], 0) + 1
    top = max(votes.values())
    leaders = sorted(c for c, v in votes.items() if v == top)
    if len(leaders) > 1 and d.vote_tie is None:
        return _missing(action, "the rule for a tied vote (smallest_label or nearest)")
    if len(leaders) == 1 or d.vote_tie == "smallest_label":
        winner = leaders[0]
    else:
        winner = labels[
            next(i for i in sorted(chosen, key=lambda i: (powers[i], i)) if labels[i] in leaders)
        ]

    def true_distance(value: sp.Basic) -> sp.Basic:
        if d.metric == "chebyshev":
            return value
        return value ** sp.Rational(1, p) if p != 1 else value

    rows = [
        row("Distances to the query", _vec([true_distance(v) for v in powers])),
        row(
            "Nearest neighbours (row indices, nearest first)",
            "\\{" + ", ".join(str(i) for i in sorted(chosen, key=lambda i: (powers[i], i))) + "\\}",
        ),
        row(
            "Votes per label", "\\{" + ", ".join(f"{c}: {votes[c]}" for c in sorted(votes)) + "\\}"
        ),
        row("Predicted label", sp.Integer(winner)),
    ]
    conditions = [
        f"Given the {d.metric} distance (exponent {p})" + " and your tie rules."
        if (tie_at_boundary or len(leaders) > 1)
        else f"Given the {d.metric} distance (exponent {p}); no tie needed a rule."
    ]
    # independent brute force with mpmath distances
    with mp.workdps(DIGITS):
        dist = []
        for i in range(n):
            diffs = [abs(_mp(x[i, j]) - _mp(query[j])) for j in range(x.cols)]
            dist.append(
                max(diffs)
                if d.metric == "chebyshev"
                else sum(v**p for v in diffs) ** (mp.mpf(1) / p)
            )
        order = sorted(range(n), key=lambda i: (dist[i], i))
        threshold = dist[order[d.k - 1]]
        near = {i for i in range(n) if dist[i] < threshold - mp.mpf("1e-40")}
        tied = [i for i in order if abs(dist[i] - threshold) <= mp.mpf("1e-40")]
        brute = near | (
            set(tied) if d.distance_tie == "include_all" else set(tied[: d.k - len(near)])
        )
        exact_ok = all(
            abs(dist[i] - _mp(true_distance(powers[i]))) <= TOL * (1 + dist[i]) for i in range(n)
        )
    checks = [
        check(
            "Brute-force neighbours from mpmath distances (60 digits) are the same set",
            brute == set(chosen),
        ),
        check("Each exact distance agrees with the mpmath distance", exact_ok),
        check(
            "The votes add up to the number of neighbours taken", sum(votes.values()) == len(chosen)
        ),
    ]
    return _finish(action, rows, checks, "k-nearest-neighbour prediction.", conditions)


# --- evaluate ----------------------------------------------------------------------------------------


def _evaluate(d: ClassifierInput) -> ClassifierResult:
    action: Action = "evaluate"
    have_cm = all(v is not None for v in (d.tp, d.fp, d.fn, d.tn))
    if not have_cm and d.scores is None:
        return _need(action, "tp, fp, fn and tn, or scores with their 0/1 labels")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    conditions: list[str] = []
    if have_cm:
        tp, fp, fn, tn = (_int(str(v), "A count") for v in (d.tp, d.fp, d.fn, d.tn))
        _confusion(tp, fp, fn, tn, rows, checks, conditions)
    if d.scores is not None:
        if d.labels is None:
            return _need(action, "one 0/1 label per score")
        scores = [rational(t) for t in d.scores]
        labels = [_int(t, "A label") for t in d.labels]
        if len(scores) != len(labels) or any(v not in (0, 1) for v in labels):
            return _refuse(action, Status.PARSE_ERROR, "shape_mismatch", "One 0/1 label per score.")
        if len(set(labels)) == 2:
            _roc(scores, labels, rows, checks, conditions)
        else:
            conditions.append("ROC and AUC need both classes among the labels; they were skipped.")
        if all(0 <= s <= 1 for s in scores):
            err = _calibration(scores, labels, d.bins, rows, checks, conditions)
            if err is not None:
                return err
    return _finish(action, rows, checks, "Evaluation of the classifier.", conditions)


def _confusion(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    conditions: list[str],
) -> None:
    n = tp + fp + fn + tn
    metrics: dict[str, sp.Basic | None] = {
        "Precision tp / (tp + fp)": sp.Rational(tp, tp + fp) if tp + fp else None,
        "Recall (sensitivity) tp / (tp + fn)": sp.Rational(tp, tp + fn) if tp + fn else None,
        "Specificity tn / (tn + fp)": sp.Rational(tn, tn + fp) if tn + fp else None,
        "Accuracy (tp + tn) / n": sp.Rational(tp + tn, n) if n else None,
    }
    prec, rec, spec = (
        metrics["Precision tp / (tp + fp)"],
        metrics["Recall (sensitivity) tp / (tp + fn)"],
        metrics["Specificity tn / (tn + fp)"],
    )
    metrics["F1 = 2 P R / (P + R)"] = (
        2 * prec * rec / (prec + rec)
        if prec is not None and rec is not None and prec + rec != 0
        else None
    )
    metrics["Balanced accuracy (recall + specificity) / 2"] = (
        (rec + spec) / 2 if rec is not None and spec is not None else None
    )
    denom2 = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = sp.Rational(tp * tn - fp * fn) / sp.sqrt(denom2) if denom2 else None
    metrics["Matthews correlation (tp tn - fp fn) / sqrt((tp+fp)(tp+fn)(tn+fp)(tn+fn))"] = mcc
    for label, value in metrics.items():
        rows.append(
            row(label, "\\text{undefined (zero denominator)}" if value is None else _show(value))
        )
        if value is None:
            conditions.append(
                f"{label.split(' ')[0]} is undefined here: it is reported as undefined, never as 0."
            )
    f1 = metrics["F1 = 2 P R / (P + R)"]
    if f1 is not None:
        checks.append(
            check(
                "F1 equals 2 tp / (2 tp + fp + fn) (exact)",
                sp.simplify(f1 - sp.Rational(2 * tp, 2 * tp + fp + fn)) == 0,
            )
        )
    if mcc is not None and n:
        observed = [tp, fp, fn, tn]
        # chi-square of the 2x2 table: sum (O - E)^2 / E with E = row total * column total / n
        row_tot = [tp + fp, fn + tn]
        col_tot = [tp + fn, fp + tn]
        chi2 = sum(
            sp.Rational((cell * n - row_tot[i] * col_tot[j]) ** 2, n * row_tot[i] * col_tot[j])
            for (i, j), cell in zip([(0, 0), (0, 1), (1, 0), (1, 1)], observed, strict=True)
        )
        checks.append(
            check(
                "MCC^2 = chi-square / n for the 2 x 2 table (exact)",
                sp.simplify(mcc**2 - chi2 / n) == 0,
            )
        )
    with mp.workdps(DIGITS):
        if prec is not None and rec is not None and f1 is not None:
            harmonic = 2 / (1 / _mp(prec) + 1 / _mp(rec)) if _mp(prec) and _mp(rec) else mp.mpf(0)
            checks.append(
                check(
                    "F1 equals the harmonic mean of precision and recall at 60 digits",
                    abs(harmonic - _mp(f1)) <= TOL,
                )
            )
        if mcc is not None:
            direct = mp.mpf(tp * tn - fp * fn) / mp.sqrt(mp.mpf(denom2))
            checks.append(check("MCC agrees at 60 digits", abs(direct - _mp(mcc)) <= TOL))
    checks.append(check("tp + fp + fn + tn counts every example once", n == tp + fp + fn + tn))


def _trapezoid(points: list[tuple[sp.Basic, sp.Basic]]) -> sp.Basic:
    return sum(
        (points[i + 1][0] - points[i][0]) * (points[i + 1][1] + points[i][1]) / 2
        for i in range(len(points) - 1)
    )


def _roc(
    scores: list[sp.Rational],
    labels: list[int],
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    conditions: list[str],
) -> None:
    pos = sum(labels)
    neg = len(labels) - pos
    thresholds = sorted(set(scores), reverse=True)
    points = [(sp.Integer(0), sp.Integer(0))]
    for t in thresholds:
        tp = sum(1 for s, lab in zip(scores, labels, strict=True) if s >= t and lab == 1)
        fp = sum(1 for s, lab in zip(scores, labels, strict=True) if s >= t and lab == 0)
        points.append((sp.Rational(fp, neg), sp.Rational(tp, pos)))
    area = _trapezoid(points)
    rows.append(
        row(
            "ROC points (FPR, TPR), threshold: predict positive if score >= t, t descending",
            "; ".join(f"({latex(a)}, {latex(b)})" for a, b in points),
        )
    )
    rows.append(row("AUC (trapezoid on the ROC points)", area))
    wins = sum(
        (1 if s_p > s_n else sp.Rational(1, 2) if s_p == s_n else 0)
        for s_p, lp in zip(scores, labels, strict=True)
        if lp == 1
        for s_n, ln in zip(scores, labels, strict=True)
        if ln == 0
    )
    checks.append(
        check(
            "AUC equals the Mann-Whitney probability P(score+ > score-) + P(tie)/2 (exact)",
            sp.simplify(area - sp.Rational(wins) / (pos * neg)) == 0,
        )
    )
    with mp.workdps(DIGITS):
        trap = mp.mpf(0)
        for i in range(len(points) - 1):
            trap += (
                (_mp(points[i + 1][0]) - _mp(points[i][0]))
                * (_mp(points[i + 1][1]) + _mp(points[i][1]))
                / 2
            )
        checks.append(
            check("AUC by trapezoid in mpmath at 60 digits agrees", abs(trap - _mp(area)) <= TOL)
        )
    conditions.append("Tied scores form one ROC step; the Mann-Whitney form counts a tie as 1/2.")


def _calibration(
    scores: list[sp.Rational],
    labels: list[int],
    bins_in: Vector | None,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    conditions: list[str],
) -> ClassifierResult | None:
    n = len(scores)
    brier = sum((s - lab) ** 2 for s, lab in zip(scores, labels, strict=True)) / n
    rows.append(row("Brier score (1/n) sum (p_i - y_i)^2", brier))
    with mp.workdps(DIGITS):
        direct = sum((_mp(s) - lab) ** 2 for s, lab in zip(scores, labels, strict=True)) / n
        checks.append(check("Brier score at 60 digits agrees", abs(direct - _mp(brier)) <= TOL))
    if bins_in is None:
        return None
    edges = [rational(t) for t in bins_in]
    if (
        len(edges) < 2
        or any(a >= b for a, b in itertools.pairwise(edges))
        or min(scores) < edges[0]
        or max(scores) > edges[-1]
    ):
        return _refuse(
            "evaluate",
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Bin edges must increase and cover every score.",
        )
    total_n = 0
    gap_sum = sp.Integer(0)
    sums_p = sp.Integer(0)
    sums_y = sp.Integer(0)
    for b in range(len(edges) - 1):
        last = b == len(edges) - 2
        members = [
            i
            for i, s in enumerate(scores)
            if edges[b] <= s < edges[b + 1] or (last and s == edges[b + 1])
        ]
        if not members:
            rows.append(
                row(
                    f"Bin [{latex(edges[b])}, {latex(edges[b + 1])}{']' if last else ')'}",
                    "\\text{empty}",
                )
            )
            continue
        mean_p = sum(scores[i] for i in members) / len(members)
        freq = sp.Rational(sum(labels[i] for i in members), len(members))
        total_n += len(members)
        gap_sum += len(members) * abs(freq - mean_p)
        sums_p += len(members) * mean_p
        sums_y += len(members) * freq
        rows.append(
            row(
                f"Bin [{latex(edges[b])}, {latex(edges[b + 1])}{']' if last else ')'}: n, mean predicted, fraction positive",
                f"{len(members)},\\ {latex(mean_p)},\\ {latex(freq)}",
            )
        )
    rows.append(
        row("Weighted mean absolute gap over your bins (a calibration-error summary)", gap_sum / n)
    )
    checks.append(check("Every score falls in exactly one bin", total_n == n))
    checks.append(
        check(
            "Bin sums recover the total predicted and observed positives",
            sums_p == sum(scores) and sums_y == sum(labels),
        )
    )
    return None


def classifier(data: ClassifierInput) -> ClassifierResult:
    runners: dict[str, Callable[[ClassifierInput], ClassifierResult]] = {
        "bayes_decision": _bayes_decision,
        "naive_bayes": _naive_bayes,
        "discriminant": _discriminant,
        "svm_dual": _svm_dual,
        "perceptron": _perceptron,
        "knn": _knn,
        "evaluate": _evaluate,
    }
    try:
        return runners[data.action](data)
    except InputError as exc:
        return _refuse(data.action, Status.PARSE_ERROR, "parse_error", str(exc))
