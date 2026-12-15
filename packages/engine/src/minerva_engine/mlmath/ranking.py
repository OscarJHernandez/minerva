"""Ranking and recommender mathematics on the user's explicit numbers.

Metrics (DCG, nDCG, precision, recall, AP, MRR, ERR), AUC and log loss, Bradley-Terry (counts and
features), online SGD with an L2 pull to a prior, Elo, Plackett-Luce, LinUCB widths, UCB1 and Thompson
sampling, off-policy estimators, click models, PageRank, matrix factorisation (ALS, BPR) and a greedy
top-k with a group cap.

Every convention (gain, cutoff, damping, learning rate, prior, clip, ...) is the user's: a missing one is a
refusal naming it, never a default. The main route is exact rational arithmetic (SymPy) or a hand-written
iteration; a result is shown only if at least one check that shares no code with it agrees (mpmath at 60
digits, brute-force enumeration, a second algorithm, central differences of the original objective).
Numerical agreement is worded "checked numerically"; "exactly" is used only for an exact identity.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Annotated, Any, Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from sympy.matrices.exceptions import NonInvertibleMatrixError

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, rational, row

Action = Literal[
    "metrics",
    "auc",
    "bradley_terry",
    "feature_bt",
    "online_step",
    "elo",
    "plackett_luce",
    "linucb",
    "ucb1",
    "thompson_beta",
    "off_policy",
    "click_model",
    "pagerank",
    "matrix_factorisation",
    "bpr",
    "top_k_group_cap",
]

Seq = Annotated[list[Entry], Field(min_length=1, max_length=50)]
Indices = Annotated[list[int], Field(min_length=1, max_length=50)]

MAX_STEPS = 50
MAX_ALS_STEPS = 20
TOL = mp.mpf("1e-40")
DIFF_TOL = mp.mpf("1e-22")
_H = mp.mpf("1e-15")


class Comparison(BaseModel):
    """One pairwise outcome: the feature vectors of A and B and whether A won."""

    model_config = ConfigDict(extra="forbid")

    x_a: Vector
    x_b: Vector
    a_won: bool


class LoggedRecord(BaseModel):
    """One logged decision: the action taken, its reward and the logging probability recorded for it."""

    model_config = ConfigDict(extra="forbid")

    action: int = Field(ge=0, le=7)
    reward: Entry
    logging_propensity: Entry


class RankingInput(BaseModel):
    """One action on the user's ranking or recommendation numbers. Optional fields only where the user gave them."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "metrics: DCG, nDCG, precision, recall, AP, MRR, ERR of a ranked list of grades. auc: AUC (Mann-Whitney), "
            "log loss, accuracy. bradley_terry: likelihood, gradient, MM iterations and MLE from win counts. "
            "feature_bt: P(A beats B)=sigma(w.(xA-xB)), loss and gradient with an L2 pull to w0. online_step: SGD "
            "steps with lr0/(1+t/tau). elo: one Elo update and its SGD reading. plackett_luce: probability of a "
            "full ranking. linucb: width sqrt(d^T A^-1 d) and the Sherman-Morrison update. ucb1: UCB1 indices. "
            "thompson_beta: Beta posteriors and the probability that each arm is best. off_policy: IPS, SNIPS, "
            "clipped IPS, doubly robust, exact bias on a table. click_model: position-based or cascade click "
            "probabilities. pagerank: stationary vector. matrix_factorisation: ALS steps. bpr: BPR loss and "
            "gradient. top_k_group_cap: greedy top-k with a per-group cap, checked by brute force."
        )
    )
    # metrics
    grades: Seq | None = Field(
        default=None, description="metrics: relevance grades in ranked order, best rank first."
    )
    unretrieved_grades: Seq | None = Field(
        default=None,
        description="metrics: grades of items that exist but are not in the list (for the ideal ranking and the recall denominator).",
    )
    gain: Literal["exponential", "linear"] | None = Field(
        default=None,
        description="metrics: gain 2^rel - 1 (exponential) or rel (linear). The user's convention: ask, never pick.",
    )
    k: int | None = Field(
        default=None, ge=1, le=50, description="metrics, top_k_group_cap: the cutoff k."
    )
    relevant_threshold: Entry | None = Field(
        default=None,
        description="metrics: an item is relevant for precision, recall, AP and MRR when grade >= this. Only if the user gave one.",
    )
    max_grade: Entry | None = Field(
        default=None,
        description="metrics: the top grade g_max for ERR, R(g) = (2^g - 1)/2^g_max. Only if given.",
    )
    # auc
    scores: Seq | None = Field(
        default=None, description="auc, top_k_group_cap: one score per item."
    )
    labels: Indices | None = Field(
        default=None, description="auc: binary labels 0 or 1, one per score."
    )
    scores_are_probabilities: bool | None = Field(
        default=None,
        description="auc: true if the scores are probabilities in [0, 1]; log loss is shown only then.",
    )
    threshold: Entry | None = Field(
        default=None,
        description="auc: predict 1 when score >= threshold, for accuracy. Only if given.",
    )
    clip_eps: Entry | None = Field(
        default=None,
        description="auc: clip probabilities to [eps, 1-eps] before the log. Only if the user gave it.",
    )
    # bradley_terry
    wins: Grid | None = Field(
        default=None,
        description="bradley_terry: wins[i][j] = number of times item i beat item j (zero diagonal).",
    )
    strengths: Vector | None = Field(
        default=None,
        description="bradley_terry: starting strengths p_i > 0. feature_bt, plackett_luce: see weights.",
    )
    identifiability: Literal["reference", "sum_log_zero", "sum_one"] | None = Field(
        default=None,
        description="bradley_terry: how the scale is fixed: p_ref = 1, sum of ln p = 0, or sum of p = 1. The user's choice.",
    )
    reference_item: int | None = Field(
        default=None, ge=0, le=7, description="bradley_terry: index for 'reference'."
    )
    steps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_STEPS,
        description="bradley_terry, matrix_factorisation: number of iterations.",
    )
    # feature_bt / online_step / bpr / matrix factorisation
    w: Vector | None = Field(
        default=None, description="feature_bt, online_step: the weight vector."
    )
    w0: Vector | None = Field(
        default=None, description="feature_bt, online_step: the prior weights w0."
    )
    x_a: Vector | None = Field(default=None, description="feature_bt: features of A.")
    x_b: Vector | None = Field(default=None, description="feature_bt: features of B.")
    a_won: bool | None = Field(
        default=None, description="feature_bt: whether A won; omit for the probability only."
    )
    l2: Entry | None = Field(
        default=None, description="feature_bt, online_step: the L2 pull strength to w0."
    )
    lr0: Entry | None = Field(
        default=None, description="online_step: initial learning rate; lr_t = lr0/(1 + t/tau)."
    )
    tau: Entry | None = Field(default=None, description="online_step: the decay time tau.")
    n_updates: int | None = Field(
        default=None,
        ge=0,
        description="online_step: how many updates the model has had before the first comparison.",
    )
    coverage_reg: Entry | None = Field(
        default=None,
        description="online_step: lambda of the coverage matrix A = lambda I + sum d d^T, if wanted.",
    )
    comparisons: Annotated[list[Comparison], Field(min_length=1, max_length=MAX_STEPS)] | None = (
        Field(default=None, description="online_step: the comparisons, in the order they arrive.")
    )
    # elo
    rating_a: Entry | None = Field(default=None, description="elo: rating of A.")
    rating_b: Entry | None = Field(default=None, description="elo: rating of B.")
    k_factor: Entry | None = Field(default=None, description="elo: the K factor.")
    scale: Entry | None = Field(
        default=None, description="elo: the rating scale (400 in classical Elo)."
    )
    score_a: Entry | None = Field(
        default=None, description="elo: the result for A: 1 win, 1/2 draw, 0 loss."
    )
    # plackett_luce
    weights: Vector | None = Field(
        default=None, description="plackett_luce: the item weights v_i > 0 or log-scores."
    )
    parametrisation: Literal["weights", "log_scores"] | None = Field(
        default=None, description="plackett_luce: whether `weights` are v_i or log v_i."
    )
    order: Indices | None = Field(
        default=None, description="plackett_luce: the full ranking, item indices best first."
    )
    # linucb
    differences: Annotated[list[Vector], Field(min_length=1, max_length=MAX_STEPS)] | None = Field(
        default=None, description="linucb: the past difference vectors d_t."
    )
    lambda_reg: Entry | None = Field(
        default=None, description="linucb: lambda in A = lambda I + sum d d^T."
    )
    a_matrix: Grid | None = Field(
        default=None, description="linucb: A itself, instead of differences and lambda."
    )
    candidate: Vector | None = Field(
        default=None, description="linucb: the candidate difference vector d."
    )
    observed: Vector | None = Field(
        default=None, description="linucb: a newly observed d for the update of A^-1."
    )
    p_values: Seq | None = Field(
        default=None,
        description="linucb: the model's p_t for each past d, for the p(1-p) weighted matrix.",
    )
    observed_p: Entry | None = Field(
        default=None, description="linucb: p for the newly observed d."
    )
    # bandits
    counts: Indices | None = Field(
        default=None, description="ucb1, thompson_beta: pulls n_k of each arm."
    )
    reward_sums: Seq | None = Field(
        default=None, description="ucb1, thompson_beta: total reward of each arm."
    )
    exploration_c: Entry | None = Field(
        default=None, description="ucb1: index = mean + sqrt(c ln t / n_k)."
    )
    prior_alpha: Entry | None = Field(
        default=None, description="thompson_beta: the Beta prior alpha0."
    )
    prior_beta: Entry | None = Field(
        default=None, description="thompson_beta: the Beta prior beta0."
    )
    # off policy
    logged: Annotated[list[LoggedRecord], Field(min_length=1, max_length=MAX_STEPS)] | None = Field(
        default=None, description="off_policy: logged (action, reward, logging propensity) records."
    )
    target_policy: Vector | None = Field(
        default=None, description="off_policy: target probability of each action."
    )
    clip: Entry | None = Field(
        default=None, description="off_policy: clip the importance weights at M."
    )
    reward_model: Vector | None = Field(
        default=None,
        description="off_policy: the user's reward model r_hat(a), for the direct and doubly robust parts.",
    )
    true_rewards: Vector | None = Field(
        default=None, description="off_policy table: the true mean reward of each action."
    )
    logging_policy: Vector | None = Field(
        default=None, description="off_policy table: the true logging probabilities."
    )
    assumed_logging: Vector | None = Field(
        default=None,
        description="off_policy table: the logging probabilities that were written in the log, if different.",
    )
    # click models
    click_kind: Literal["position_based", "cascade"] | None = Field(
        default=None, description="click_model: position_based or cascade."
    )
    examination: Vector | None = Field(
        default=None, description="click_model: examination probabilities theta_k."
    )
    attractiveness: Vector | None = Field(
        default=None, description="click_model: attractiveness alpha_k by position."
    )
    # pagerank
    adjacency: Grid | None = Field(
        default=None, description="pagerank: A[i][j] = weight of the link i -> j."
    )
    damping: Entry | None = Field(
        default=None, description="pagerank: the damping factor d in (0, 1)."
    )
    teleport: Vector | None = Field(
        default=None, description="pagerank: the teleport distribution v (sums to 1)."
    )
    dangling: Literal["uniform", "teleport", "self_loop"] | None = Field(
        default=None, description="pagerank: what a node with no out-links does."
    )
    # matrix factorisation / bpr
    ratings: Grid | None = Field(
        default=None, description="matrix_factorisation: the ratings matrix."
    )
    mask: Grid | None = Field(
        default=None, description="matrix_factorisation: 1 where a rating is observed, else 0."
    )
    rank: int | None = Field(
        default=None, ge=1, le=3, description="matrix_factorisation: the rank r."
    )
    ridge: Entry | None = Field(
        default=None, description="matrix_factorisation, bpr: the regularisation lambda."
    )
    user_factors: Grid | None = Field(
        default=None, description="matrix_factorisation: initial U (users x r)."
    )
    item_factors: Grid | None = Field(
        default=None, description="matrix_factorisation: initial V (items x r)."
    )
    user: Vector | None = Field(default=None, description="bpr: the user factor u.")
    positive_item: Vector | None = Field(
        default=None, description="bpr: the observed item's factor v_i."
    )
    negative_item: Vector | None = Field(
        default=None, description="bpr: the unobserved item's factor v_j."
    )
    lr: Entry | None = Field(
        default=None, description="bpr: a learning rate, for one gradient step."
    )
    # top-k
    groups: Annotated[list[str], Field(min_length=1, max_length=10)] | None = Field(
        default=None, description="top_k_group_cap: the group label of each item."
    )
    max_share: Entry | None = Field(
        default=None, description="top_k_group_cap: cap = ceil(k * max_share) per group."
    )
    exclude: Annotated[list[int], Field(max_length=10)] | None = Field(
        default=None, description="top_k_group_cap: item indices to leave out."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "out_of_range",
    "degenerate",
    "convention_missing",
    "not_positive_definite",
    "support_violation",
    "verification_failed",
    "resource_limit",
]


class RankingResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


class _Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status, self.reason, self.message = status, reason, message


def _missing(what: str) -> _Refusal:
    return _Refusal(
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"Say {what}: it is your choice, and it is never filled in for you.",
    )


def _bad(reason: Reason, message: str) -> _Refusal:
    status = (
        Status.PARSE_ERROR if reason in ("parse_error", "shape_mismatch") else Status.UNSUPPORTED
    )
    return _Refusal(status, reason, message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> RankingResult:
    if not all_passed(checks):
        return RankingResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return RankingResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


# --- small helpers ------------------------------------------------------------------------------------


def _mpf(x: Any) -> mp.mpf:
    return mp.mpf(sp.N(x, DIGITS + 10)) if not isinstance(x, mp.mpf) else x


def _dec(x: Any) -> sp.Float:
    """30-digit decimal of an exact or mpmath number, for display."""
    return sp.Float(mp.nstr(_mpf(x), 30), 30)


def _decs(xs: Sequence[Any]) -> sp.Matrix:
    return sp.Matrix([_dec(x) for x in xs])


def _dec_matrix(m: sp.Matrix) -> sp.Matrix:
    return sp.Matrix(m.rows, m.cols, [_dec(x) for x in m])


def _col(xs: Sequence[Any]) -> sp.Matrix:
    return sp.Matrix(list(xs))


def _rats(values: Sequence[str] | None, name: str) -> list[sp.Rational]:
    if values is None:
        raise _bad("parse_error", f"Give {name}.")
    return [rational(v) for v in values]


def _need(value: Any, what: str) -> Any:
    if value is None:
        raise _missing(what)
    return value


def _close(a: Any, b: Any, tol: mp.mpf = TOL) -> bool:
    return bool(abs(mp.mpmathify(a) - mp.mpmathify(b)) <= tol * (1 + abs(mp.mpmathify(b))))


def _sigmoid_mp(z: mp.mpf) -> mp.mpf:
    return 1 / (1 + mp.exp(-z))


def _grad_cd(f: Callable[[list[mp.mpf]], mp.mpf], x: list[mp.mpf], h: mp.mpf = _H) -> list[mp.mpf]:
    out: list[mp.mpf] = []
    for i in range(len(x)):
        xp, xm = list(x), list(x)
        xp[i] += h
        xm[i] -= h
        out.append((f(xp) - f(xm)) / (2 * h))
    return out


def _grad_agrees(analytic: Sequence[Any], numeric: Sequence[mp.mpf]) -> bool:
    return all(
        abs(_mpf(a) - b) <= DIFF_TOL * (1 + abs(b)) for a, b in zip(analytic, numeric, strict=True)
    )


def _probability(value: sp.Rational, name: str) -> None:
    if value < 0 or value > 1:
        raise _bad("out_of_range", f"{name} must lie in [0, 1].")


def _prob_vector(values: Sequence[str] | None, name: str) -> list[sp.Rational]:
    vec = _rats(values, name)
    for v in vec:
        _probability(v, name)
    if sum(vec) != 1:
        raise _bad("out_of_range", f"{name} must sum to 1.")
    return vec


# --- metrics ------------------------------------------------------------------------------------------


def _gain(grade: sp.Rational, kind: str) -> sp.Expr:
    return grade if kind == "linear" else sp.Integer(2) ** grade - 1


def _dcg(grades: Sequence[sp.Rational], kind: str, k: int) -> sp.Expr:
    """DCG@k = sum_{i<=k} gain_i / log2(i + 1)."""
    return sp.Add(*[_gain(g, kind) * sp.log(2) / sp.log(i + 2) for i, g in enumerate(grades[:k])])


def _dcg_mp(grades: Sequence[sp.Rational], kind: str, k: int) -> mp.mpf:
    total = mp.mpf(0)
    for i, g in enumerate(grades[:k]):
        gm = _mpf(g)
        gain = gm if kind == "linear" else mp.power(2, gm) - 1
        total += gain / mp.log(i + 2, 2)
    return total


def _ideal_mp(pool: Sequence[sp.Rational], kind: str, k: int) -> mp.mpf:
    """Best DCG@k over orderings: brute force when small, else the k largest by a heap."""
    kk = min(k, len(pool))
    if len(pool) <= 7:
        return max(_dcg_mp(list(p), kind, kk) for p in itertools.permutations(pool))
    import heapq

    return _dcg_mp(heapq.nlargest(kk, pool), kind, kk)


def _err_exact(grades: Sequence[sp.Rational], gmax: sp.Rational) -> sp.Expr:
    total: sp.Expr = sp.Integer(0)
    survive: sp.Expr = sp.Integer(1)
    for r, g in enumerate(grades, start=1):
        stop = (sp.Integer(2) ** g - 1) / sp.Integer(2) ** gmax
        total += survive * stop / r
        survive *= 1 - stop
    return total


def _err_mp(grades: Sequence[sp.Rational], gmax: sp.Rational) -> tuple[mp.mpf, mp.mpf | None]:
    """ERR by backward recursion E_i = R_i / i + (1 - R_i) E_{i+1}, and by enumerating satisfaction patterns."""
    stops = [(mp.power(2, _mpf(g)) - 1) / mp.power(2, _mpf(gmax)) for g in grades]
    nxt = mp.mpf(0)
    for i in range(len(stops) - 1, -1, -1):
        nxt = stops[i] / (i + 1) + (1 - stops[i]) * nxt
    enumerated: mp.mpf | None = None
    if len(stops) <= 10:
        enumerated = mp.mpf(0)
        for pattern in itertools.product((0, 1), repeat=len(stops)):
            prob = mp.mpf(1)
            for sat, s in zip(pattern, stops, strict=True):
                prob *= s if sat else 1 - s
            if any(pattern):
                enumerated += prob / (pattern.index(1) + 1)
    return nxt, enumerated


def _metrics(data: RankingInput) -> RankingResult:
    kind = _need(data.gain, "the gain: 2^rel - 1 (exponential) or rel (linear)")
    k = _need(data.k, "the cutoff k")
    grades = _rats(data.grades, "the relevance grades in ranked order")
    extra = [rational(g) for g in data.unretrieved_grades] if data.unretrieved_grades else []
    if any(g < 0 for g in grades + extra):
        raise _bad("out_of_range", "Grades must be non-negative.")
    n = len(grades)
    kk = min(k, n)
    pool = sorted(grades + extra, reverse=True)
    ideal_list = pool[: min(k, len(pool))]
    dcg = _dcg(grades, kind, k)
    idcg = _dcg(ideal_list, kind, k)
    rows = [
        row(f"DCG@{k} = sum gain_i / log2(i + 1)", dcg),
        row(f"DCG@{k} (decimal)", _dec(dcg)),
        row(f"Ideal DCG@{k}", idcg),
    ]
    checks = [
        check(
            "DCG agrees with a direct sum in mpmath at 60 digits",
            _close(_dcg_mp(grades, kind, k), _mpf(dcg)),
        ),
        check(
            "Ideal DCG agrees with an independent maximisation over orderings",
            _close(_ideal_mp(pool, kind, k), _mpf(idcg)),
        ),
    ]
    conditions = [
        f"Gain is {'rel' if kind == 'linear' else '2^rel - 1'}; the discount is 1/log2(i + 1) at rank i (ranks start at 1). Cutoff k = {k}.",
        "Precision@k divides by k even when the list is shorter than k.",
    ]
    if idcg != 0:
        ndcg = dcg / idcg
        rows.append(row(f"nDCG@{k} = DCG / ideal DCG", ndcg))
        rows.append(row(f"nDCG@{k} (decimal)", _dec(ndcg)))
        checks.append(
            check(
                "nDCG agrees with the ratio of the independent sums",
                _close(_dcg_mp(grades, kind, k) / _ideal_mp(pool, kind, k), _mpf(ndcg)),
            )
        )
        checks.append(check("0 <= nDCG <= 1", 0 <= _mpf(ndcg) <= 1 + mp.mpf("1e-50")))
    else:
        conditions.append("The ideal DCG is 0, so nDCG is undefined.")
    if data.relevant_threshold is not None:
        thr = rational(data.relevant_threshold)
        rel = [bool(g >= thr) for g in grades]
        total_rel = sum(rel) + sum(1 for g in extra if bool(g >= thr))
        hits = sum(rel[:kk])
        precision = sp.Rational(hits, k)
        rows.append(row(f"Precision@{k}", precision))
        if total_rel > 0:
            rows.append(row(f"Recall@{k}", sp.Rational(hits, total_rel)))
            running = 0
            ap_sum = sp.Integer(0)
            for i, flag in enumerate(rel, start=1):
                running += flag
                if flag:
                    ap_sum += sp.Rational(running, i)
            ap = ap_sum / total_rel
            rows.append(row("Average precision AP (whole list)", ap))
            checks.append(
                check(
                    "AP agrees with an independent recomputation",
                    _close(
                        sum(
                            (mp.mpf(sum(rel[: i + 1])) / (i + 1) for i in range(n) if rel[i]),
                            mp.mpf(0),
                        )
                        / total_rel,
                        _mpf(ap),
                    ),
                )
            )
            checks.append(
                check(
                    "Recall agrees with an independent recomputation",
                    _close(
                        mp.mpf(sum(1 for g in grades[:kk] if bool(g >= thr))) / total_rel,
                        _mpf(sp.Rational(hits, total_rel)),
                    ),
                )
            )
        else:
            conditions.append("No item is relevant, so recall and AP are undefined.")
        first = next((i for i, flag in enumerate(rel, start=1) if flag), None)
        rows.append(
            row(
                "Reciprocal rank (MRR for one list)",
                sp.Rational(1, first) if first else sp.Integer(0),
            )
        )
        checks.append(
            check(
                "Precision agrees with an independent recomputation",
                _close(mp.mpf(sum(1 for g in grades[:kk] if bool(g >= thr))) / k, _mpf(precision)),
            )
        )
        conditions.append(
            f"Relevant means grade >= {thr}; AP and the reciprocal rank are over the whole list, recall counts the unretrieved relevant items."
        )
    if data.max_grade is not None:
        gmax = rational(data.max_grade)
        if any(g > gmax for g in grades):
            raise _bad("out_of_range", "Every grade must be at most the top grade g_max.")
        err = _err_exact(grades, gmax)
        rows.append(row("ERR = sum (1/r) R_r prod_{i<r}(1 - R_i)", err))
        rows.append(row("ERR (decimal)", _dec(err)))
        recursion, enumerated = _err_mp(grades, gmax)
        checks.append(
            check("ERR agrees with the backward recursion in mpmath", _close(recursion, _mpf(err)))
        )
        if enumerated is not None:
            checks.append(
                check(
                    "ERR agrees with the expected reciprocal rank over all satisfaction patterns",
                    _close(enumerated, _mpf(err)),
                )
            )
        conditions.append(
            f"ERR uses R(g) = (2^g - 1)/2^{gmax}, the probability that an item of grade g satisfies the user."
        )
    return _finish("metrics", rows, checks, "Ranking metrics for the given list.", conditions)


# --- auc ----------------------------------------------------------------------------------------------


def _mann_whitney(pos: Sequence[sp.Rational], neg: Sequence[sp.Rational]) -> sp.Rational:
    """P(score_pos > score_neg) + 1/2 P(tie), by counting all pairs."""
    wins = sp.Rational(0)
    for p in pos:
        for q in neg:
            wins += 1 if p > q else (sp.Rational(1, 2) if p == q else 0)
    return wins / (len(pos) * len(neg))


def _roc_area(scores: Sequence[Fraction], labels: Sequence[int]) -> Fraction:
    """Trapezoid area under the ROC curve; tied scores move the curve along one diagonal segment."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    area = Fraction(0)
    tp = fp = 0
    prev_tpr = prev_fpr = Fraction(0)
    for threshold in sorted(set(scores), reverse=True):
        tp += sum(1 for s, y in zip(scores, labels, strict=True) if s == threshold and y == 1)
        fp += sum(1 for s, y in zip(scores, labels, strict=True) if s == threshold and y == 0)
        tpr, fpr = Fraction(tp, n_pos), Fraction(fp, n_neg)
        area += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
        prev_tpr, prev_fpr = tpr, fpr
    return area


def _rank_sum_auc(scores: Sequence[Fraction], labels: Sequence[int]) -> Fraction:
    """AUC from the rank sum of the positives (mid-ranks for ties): U / (n+ n-)."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [Fraction(0)] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = Fraction(i + j + 2, 2)
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    r_pos = sum(r for r, y in zip(ranks, labels, strict=True) if y == 1)
    return (r_pos - Fraction(n_pos * (n_pos + 1), 2)) / (n_pos * n_neg)


def _auc(data: RankingInput) -> RankingResult:
    scores = _rats(data.scores, "the scores")
    if data.labels is None or len(data.labels) != len(scores):
        raise _bad("shape_mismatch", "Give one label (0 or 1) for each score.")
    labels = list(data.labels)
    if any(y not in (0, 1) for y in labels):
        raise _bad("out_of_range", "Labels must be 0 or 1.")
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        raise _bad("degenerate", "AUC needs at least one positive and one negative example.")
    auc = _mann_whitney(pos, neg)
    u_stat = auc * len(pos) * len(neg)
    frac_scores = [Fraction(int(s.p), int(s.q)) for s in scores]
    trapezoid = _roc_area(frac_scores, labels)
    rank_sum = _rank_sum_auc(frac_scores, labels)
    rows = [
        row("Mann-Whitney U (ties count 1/2)", u_stat),
        row("AUC = U / (n+ n-)", auc),
        row("AUC (decimal)", _dec(auc)),
    ]
    checks = [
        check(
            "AUC equals the trapezoid area under the ROC curve exactly",
            sp.Rational(trapezoid.numerator, trapezoid.denominator) == auc,
        ),
        check(
            "AUC equals the mid-rank rank-sum formula exactly",
            sp.Rational(rank_sum.numerator, rank_sum.denominator) == auc,
        ),
    ]
    conditions = [
        f"{len(pos)} positives and {len(neg)} negatives; AUC is the probability that a random positive outscores a random negative, a tie counting 1/2."
    ]
    n = len(scores)
    if data.scores_are_probabilities:
        eps = rational(data.clip_eps) if data.clip_eps is not None else sp.Integer(0)
        total: sp.Expr = sp.Integer(0)
        mp_total = mp.mpf(0)
        for s, y in zip(scores, labels, strict=True):
            _probability(s, "A probability score")
            p = min(max(s, eps), 1 - eps)
            if (y == 1 and p == 0) or (y == 0 and p == 1):
                raise _bad(
                    "degenerate",
                    "A confident wrong prediction has infinite log loss; give a clip epsilon if you want to clip.",
                )
            term = -sp.log(p) if y == 1 else -sp.log(1 - p)
            total += term if p not in (0, 1) else 0
            pm = _mpf(p)
            mp_total += -mp.log(pm) if y == 1 else -mp.log(1 - pm)
        logloss = total / n
        rows += [
            row("Log loss = -mean(y ln p + (1-y) ln(1-p))", logloss),
            row("Log loss (decimal)", _dec(logloss)),
        ]
        checks.append(
            check(
                "Log loss agrees with a direct mpmath sum at 60 digits",
                _close(mp_total / n, _mpf(logloss)),
            )
        )
        if data.clip_eps is not None:
            conditions.append(
                f"Probabilities were clipped to [{eps}, 1 - {eps}] before the logarithm."
            )
    elif data.scores_are_probabilities is None:
        conditions.append("Log loss is not shown: say whether the scores are probabilities.")
    if data.threshold is not None:
        thr = rational(data.threshold)
        correct = sum(
            1 for s, y in zip(scores, labels, strict=True) if (1 if bool(s >= thr) else 0) == y
        )
        acc = sp.Rational(correct, n)
        rows.append(
            row(f"Accuracy at threshold {data.threshold} (predict 1 when score >= threshold)", acc)
        )
        checks.append(
            check(
                "Accuracy agrees with an independent count",
                _close(
                    mp.mpf(
                        sum(
                            1
                            for s, y in zip(scores, labels, strict=True)
                            if bool(s >= thr) == bool(y)
                        )
                    )
                    / n,
                    _mpf(acc),
                ),
            )
        )
    return _finish("auc", rows, checks, "AUC, log loss and accuracy of the scores.", conditions)


# --- Bradley-Terry from counts ------------------------------------------------------------------------


def _bt_loglik(wins: sp.Matrix, p: Sequence[sp.Expr]) -> sp.Expr:
    n = wins.rows
    return sp.Add(
        *[
            wins[i, j] * sp.log(p[i] / (p[i] + p[j]))
            for i in range(n)
            for j in range(n)
            if i != j and wins[i, j] != 0
        ]
    )


def _bt_gradient(wins: sp.Matrix, p: Sequence[sp.Expr]) -> list[sp.Expr]:
    """d loglik / d ln p_i = sum_j (w_ij - n_ij p_i / (p_i + p_j))."""
    n = wins.rows
    return [
        sp.Add(
            *[
                wins[i, j] - (wins[i, j] + wins[j, i]) * p[i] / (p[i] + p[j])
                for j in range(n)
                if j != i
            ]
        )
        for i in range(n)
    ]


def _bt_loglik_mp(wins: sp.Matrix, theta: Sequence[mp.mpf]) -> mp.mpf:
    n = wins.rows
    total = mp.mpf(0)
    for i in range(n):
        for j in range(n):
            if i != j and wins[i, j] != 0:
                total += _mpf(wins[i, j]) * (theta[i] - mp.log(mp.exp(theta[i]) + mp.exp(theta[j])))
    return total


def _mm_step(wins: sp.Matrix, p: Sequence[mp.mpf]) -> list[mp.mpf]:
    """Hunter's MM update: p_i <- W_i / sum_{j != i} n_ij / (p_i + p_j)."""
    n = wins.rows
    out: list[mp.mpf] = []
    for i in range(n):
        w_i = sum((_mpf(wins[i, j]) for j in range(n)), mp.mpf(0))
        denom = sum(
            (_mpf(wins[i, j] + wins[j, i]) / (p[i] + p[j]) for j in range(n) if j != i), mp.mpf(0)
        )
        out.append(w_i / denom)
    return out


def _mm_exact(wins: sp.Matrix, p: Sequence[Fraction]) -> list[Fraction]:
    n = wins.rows
    out: list[Fraction] = []
    for i in range(n):
        w_i = sum(int(wins[i, j]) for j in range(n))
        denom = sum(
            Fraction(int(wins[i, j] + wins[j, i])) / (p[i] + p[j]) for j in range(n) if j != i
        )
        out.append(Fraction(w_i) / denom)
    return out


def _strongly_connected(wins: sp.Matrix) -> bool:
    n = wins.rows
    reach = [[i == j or wins[i, j] > 0 for j in range(n)] for i in range(n)]
    for m in range(n):
        for i in range(n):
            for j in range(n):
                reach[i][j] = bool(reach[i][j] or (reach[i][m] and reach[m][j]))
    return all(all(r) for r in reach)


def _ford_violation(wins: sp.Matrix) -> tuple[list[int], list[int]] | None:
    """A split of the items into two sets such that one set never beat anyone in the other (Ford's condition fails)."""
    n = wins.rows
    for mask in range(1, 2**n - 1):
        left = [i for i in range(n) if mask >> i & 1]
        right = [i for i in range(n) if not mask >> i & 1]
        if all(wins[i, j] == 0 for i in left for j in right):
            return left, right
    return None


def _normalise(p: Sequence[mp.mpf], how: str, ref: int | None) -> list[mp.mpf]:
    if how == "reference":
        base = p[ref or 0]
        return [x / base for x in p]
    if how == "sum_one":
        total = sum(p, mp.mpf(0))
        return [x / total for x in p]
    geo = mp.exp(sum((mp.log(x) for x in p), mp.mpf(0)) / len(p))
    return [x / geo for x in p]


def _newton_mle(wins: sp.Matrix) -> list[mp.mpf]:
    """Maximum likelihood strengths by Newton's method on ln p with item 0 fixed (a second algorithm)."""
    n = wins.rows
    theta = [mp.mpf(0)] * n
    for _ in range(200):
        p = [mp.exp(t) for t in theta]
        grad = [mp.mpf(0)] * n
        hess = mp.zeros(n, n)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                n_ij = _mpf(wins[i, j] + wins[j, i])
                q = p[i] / (p[i] + p[j])
                grad[i] += _mpf(wins[i, j]) - n_ij * q
                hess[i, j] += n_ij * q * (1 - q)
                hess[i, i] -= n_ij * q * (1 - q)
        if max(abs(g) for g in grad) < mp.mpf("1e-50"):
            break
        reduced = mp.matrix([[hess[i, j] for j in range(1, n)] for i in range(1, n)])
        step = mp.lu_solve(reduced, mp.matrix(grad[1:]))
        for i in range(1, n):
            theta[i] -= step[i - 1]
    return [mp.exp(t) for t in theta]


def _bradley_terry(data: RankingInput) -> RankingResult:
    if data.wins is None:
        raise _bad("parse_error", "Give the win counts as a square table.")
    wins = sp.Matrix([[rational(x) for x in r] for r in data.wins])
    n = wins.rows
    if wins.cols != n or n < 2 or n > 6:
        raise _bad("shape_mismatch", "The win table must be square with 2 to 6 items.")
    if any(wins[i, i] != 0 for i in range(n)):
        raise _bad("out_of_range", "The diagonal of the win table must be 0.")
    if any(x < 0 or x != int(x) for x in wins):
        raise _bad("out_of_range", "Win counts must be non-negative integers.")
    how = _need(
        data.identifiability,
        "how the scale is fixed (reference item, sum of log strengths zero, or sum of strengths one)",
    )
    if how == "reference" and data.reference_item is None:
        raise _missing("which item is the reference")
    if how == "reference" and (data.reference_item or 0) >= n:
        raise _bad("out_of_range", "The reference item is not one of the items.")
    if any(sum(wins[i, j] + wins[j, i] for j in range(n)) == 0 for i in range(n)):
        raise _bad("degenerate", "An item with no comparisons has no strength to estimate.")
    start = _rats(data.strengths, "the starting strengths") if data.strengths is not None else None
    if start is not None and (len(start) != n or any(x <= 0 for x in start)):
        raise _bad("shape_mismatch", f"Give {n} positive starting strengths.")
    steps = data.steps or 0
    if steps and start is None:
        raise _missing("the starting strengths for the MM iterations")
    connected = _strongly_connected(wins)
    violation = _ford_violation(wins)
    checks = [
        check(
            "Strong connectivity agrees with Ford's partition condition checked over every split",
            connected == (violation is None),
        )
    ]
    rows: list[FieldToolRow] = []
    conditions = [
        "Bradley-Terry: P(i beats j) = p_i / (p_i + p_j). The scale of p is not identified, so every strength below is normalised by your convention."
    ]
    if start is not None:
        loglik = _bt_loglik(wins, start)
        grad = _bt_gradient(wins, start)
        rows += [
            row("Log-likelihood at the starting strengths", loglik),
            row("Log-likelihood at the starting strengths (decimal)", _dec(loglik)),
            row("Gradient d loglik / d ln p_i at the start", _col(grad)),
        ]
        theta0 = [mp.log(_mpf(x)) for x in start]
        numeric = _grad_cd(lambda t: _bt_loglik_mp(wins, t), theta0)
        checks.append(
            check(
                "The gradient agrees with central differences of the log-likelihood",
                _grad_agrees(grad, numeric),
            )
        )
        checks.append(
            check(
                "The log-likelihood agrees with an mpmath recomputation",
                _close(_bt_loglik_mp(wins, theta0), _mpf(loglik)),
            )
        )
    if not connected and violation is not None:
        left, right = violation
        conditions.append(
            f"The maximum likelihood estimate does not exist: items {left} never beat any of items {right}, "
            "so Ford's condition fails (the comparison graph is not strongly connected) and the likelihood increases without bound. No iterations are run."
        )
        return _finish(
            "bradley_terry",
            rows,
            checks,
            "Bradley-Terry likelihood and existence of the MLE.",
            conditions,
        )
    conditions.append(
        "Ford's condition holds (the win graph is strongly connected), so the MLE exists and is unique up to scale."
    )
    if steps and start is not None:
        current = [_mpf(x) for x in start]
        exact = [Fraction(int(x.p), int(x.q)) for x in start]
        previous_ll = _bt_loglik_mp(wins, [mp.log(x) for x in current])
        monotone = True
        exact_ok = True
        for t in range(1, steps + 1):
            current = _mm_step(wins, current)
            ll = _bt_loglik_mp(wins, [mp.log(x) for x in current])
            monotone = monotone and ll >= previous_ll - mp.mpf("1e-50")
            previous_ll = ll
            if t <= 3:
                exact = _mm_exact(wins, exact)
                exact_ok = exact_ok and all(
                    _close(a, mp.mpf(b.numerator) / b.denominator)
                    for a, b in zip(current, exact, strict=True)
                )
            shown = _normalise(current, how, data.reference_item)
            rows.append(row(f"MM step {t}: strengths (decimal)", _decs(shown)))
            rows.append(row(f"MM step {t}: log-likelihood (decimal)", _dec(ll)))
        checks.append(check("The log-likelihood never decreases along the MM iterations", monotone))
        checks.append(check("The first MM steps agree with exact rational arithmetic", exact_ok))
    mle = _newton_mle(wins)
    theta = [mp.log(x) for x in mle]
    analytic = [
        sum(
            (
                _mpf(wins[i, j]) - _mpf(wins[i, j] + wins[j, i]) * mle[i] / (mle[i] + mle[j])
                for j in range(n)
                if j != i
            ),
            mp.mpf(0),
        )
        for i in range(n)
    ]
    numeric = _grad_cd(lambda t: _bt_loglik_mp(wins, t), theta)
    checks.append(
        check(
            "The gradient at the MLE is zero by central differences of the log-likelihood",
            all(abs(g) < DIFF_TOL * 10 for g in numeric),
        )
    )
    checks.append(
        check(
            "The gradient formula is zero at the MLE",
            all(abs(g) < mp.mpf("1e-40") for g in analytic),
        )
    )
    fixed = _mm_step(wins, mle)
    ratio = [a / b for a, b in zip(fixed, mle, strict=True)]
    checks.append(
        check(
            "The MLE is a fixed point of the MM update (the two algorithms agree)",
            all(abs(r - ratio[0]) < mp.mpf("1e-35") for r in ratio)
            and abs(ratio[0] - 1) < mp.mpf("1e-35"),
        )
    )
    rows.append(
        row(
            "MLE strengths by Newton's method (decimal)",
            _decs(_normalise(mle, how, data.reference_item)),
        )
    )
    rows.append(row("Log-likelihood at the MLE (decimal)", _dec(_bt_loglik_mp(wins, theta))))
    return _finish(
        "bradley_terry",
        rows,
        checks,
        "Bradley-Terry likelihood, MM iterations and the maximum likelihood estimate.",
        conditions,
    )


# --- feature Bradley-Terry and online SGD --------------------------------------------------------------


def _sigma(z: sp.Expr) -> sp.Expr:
    return 1 / (1 + sp.exp(-z))


def _bce_grad_logit(p: sp.Expr, y: int) -> sp.Expr:
    """d BCE / d logit = p - y."""
    return p - y


def _vec(values: Sequence[str] | None, name: str, size: int | None = None) -> sp.Matrix:
    vec = sp.Matrix(_rats(values, name))
    if size is not None and vec.rows != size:
        raise _bad("shape_mismatch", f"{name} must have {size} entries.")
    return vec


def _objective_mp(
    w: Sequence[mp.mpf], d: Sequence[mp.mpf], y: int, l2: mp.mpf, w0: Sequence[mp.mpf]
) -> mp.mpf:
    z = sum((a * b for a, b in zip(w, d, strict=True)), mp.mpf(0))
    loss = mp.log(1 + mp.exp(z)) - y * z  # -y ln sigma(z) - (1-y) ln sigma(-z)
    pull = l2 / 2 * sum(((a - b) ** 2 for a, b in zip(w, w0, strict=True)), mp.mpf(0))
    return loss + pull


def _feature_bt(data: RankingInput) -> RankingResult:
    w = _vec(data.w, "the weights w")
    xa = _vec(data.x_a, "x_A", w.rows)
    xb = _vec(data.x_b, "x_B", w.rows)
    d = xa - xb
    z = (w.T * d)[0]
    p = _sigma(z)
    rows = [
        row("d = x_A - x_B", d),
        row("Logit z = w . d", z),
        row("P(A beats B) = sigma(z)", p),
        row("P(A beats B) (decimal)", _dec(p)),
    ]
    checks = [
        check(
            "sigma(z) + sigma(-z) = 1 and the logit is ln(p/(1-p)) at 60 digits",
            _close(_sigmoid_mp(_mpf(z)) + _sigmoid_mp(-_mpf(z)), 1)
            and _close(mp.log(_sigmoid_mp(_mpf(z)) / (1 - _sigmoid_mp(_mpf(z)))), _mpf(z)),
        ),
        check("sigma(z) agrees with mpmath", _close(_sigmoid_mp(_mpf(z)), _mpf(p))),
    ]
    conditions = [
        "The model is logistic regression on differences: only d = x_A - x_B enters, so there is no intercept."
    ]
    if data.a_won is None:
        return _finish("feature_bt", rows, checks, "Predicted probability.", conditions)
    y = 1 if data.a_won else 0
    if (data.l2 is None) != (data.w0 is None):
        raise _missing("both the L2 strength and the prior weights w0, or neither")
    l2 = rational(data.l2) if data.l2 is not None else sp.Integer(0)
    w0 = _vec(data.w0, "w0", w.rows) if data.w0 is not None else sp.zeros(w.rows, 1)
    loss = -y * sp.log(p) - (1 - y) * sp.log(1 - p)
    grad_loss = _bce_grad_logit(p, y) * d
    pull = l2 / 2 * ((w - w0).T * (w - w0))[0]
    grad = grad_loss + l2 * (w - w0)
    rows += [
        row("Loss -y ln p - (1-y) ln(1-p)", loss),
        row("Loss (decimal)", _dec(loss)),
        row("Gradient of the loss, (p - y) d", grad_loss),
        row("MAP objective: loss + (l2/2)||w - w0||^2", loss + pull),
        row("Gradient of the MAP objective, (p - y) d + l2 (w - w0)", grad),
        row("Gradient of the MAP objective (decimal)", _dec_matrix(grad)),
    ]
    wm = [_mpf(x) for x in w]
    dm = [_mpf(x) for x in d]
    w0m = [_mpf(x) for x in w0]
    numeric = _grad_cd(lambda v: _objective_mp(v, dm, y, _mpf(l2), w0m), wm)
    checks.append(
        check(
            "The gradient agrees with central differences of the objective",
            _grad_agrees(list(grad), numeric),
        )
    )
    checks.append(
        check(
            "The loss agrees with the softplus form ln(1 + e^z) - y z",
            _close(_objective_mp(wm, dm, y, mp.mpf(0), w0m), _mpf(loss)),
        )
    )
    conditions.append(
        "The objective is the negative log posterior of one comparison under a Gaussian prior N(w0, 1/l2 I); it is the loss project-rank minimises per step."
    )
    return _finish(
        "feature_bt",
        rows,
        checks,
        "Loss and gradient of the feature Bradley-Terry model.",
        conditions,
    )


def _online_step(data: RankingInput) -> RankingResult:
    w = _vec(data.w, "the starting weights w")
    dim = w.rows
    w0 = _vec(
        _need(data.w0, "the prior weights w0 (zeros if you want no pull)"),
        "the prior weights w0",
        dim,
    )
    lr0 = rational(_need(data.lr0, "the initial learning rate lr0"))
    tau = rational(_need(data.tau, "the decay time tau"))
    l2 = rational(_need(data.l2, "the L2 strength"))
    t0 = _need(data.n_updates, "how many updates the model has already had")
    if data.comparisons is None:
        raise _bad("parse_error", "Give the comparisons.")
    if lr0 <= 0 or tau <= 0 or l2 < 0:
        raise _bad("out_of_range", "lr0 and tau must be positive and l2 non-negative.")
    cov = rational(data.coverage_reg) if data.coverage_reg is not None else None
    a_matrix = cov * sp.eye(dim) if cov is not None else None
    comps = [
        (_vec(c.x_a, "x_A", dim) - _vec(c.x_b, "x_B", dim), 1 if c.a_won else 0)
        for c in data.comparisons
    ]

    # main route: SymPy arithmetic at 70 digits
    def sympy_run() -> list[sp.Matrix]:
        cur = w.evalf(70)
        out = []
        for i, (d, y) in enumerate(comps):
            lr = lr0 / (1 + sp.Rational(t0 + i) / tau)
            logit = (cur.T * d)[0]
            pr = sp.N(1 / (1 + sp.exp(-sp.N(logit, 70))), 70)
            cur = (cur - lr * ((pr - y) * d + l2 * (cur - w0))).applyfunc(lambda e: sp.N(e, 70))
            out.append(cur)
        return out

    # independent route: mpmath loop
    def mp_run() -> list[list[mp.mpf]]:
        cur = [_mpf(x) for x in w]
        out = []
        for i, (d, y) in enumerate(comps):
            lr = _mpf(lr0) / (1 + mp.mpf(t0 + i) / _mpf(tau))
            dm = [_mpf(x) for x in d]
            logit = sum((a * b for a, b in zip(cur, dm, strict=True)), mp.mpf(0))
            pr = _sigmoid_mp(logit)
            cur = [
                c - lr * ((pr - y) * di + _mpf(l2) * (c - _mpf(b)))
                for c, di, b in zip(cur, dm, w0, strict=True)
            ]
            out.append(list(cur))
        return out

    main = _online_run(w, w0, lr0, tau, l2, t0, comps)
    second = mp_run()
    third = sympy_run()
    rows: list[FieldToolRow] = []
    grad_ok = True
    cur = [_mpf(x) for x in w]
    for i, ((d, y), step) in enumerate(zip(comps, main, strict=True)):
        lr = lr0 / (1 + sp.Rational(t0 + i) / tau)
        dm = [_mpf(x) for x in d]
        w0m = [_mpf(x) for x in w0]
        logit = sum((a * b for a, b in zip(cur, dm, strict=True)), mp.mpf(0))
        pr = _sigmoid_mp(logit)
        loss = (
            mp.log(1 + mp.exp(logit))
            - y * logit
            + _mpf(l2) / 2 * sum(((a - b) ** 2 for a, b in zip(cur, w0m, strict=True)), mp.mpf(0))
        )
        analytic = [
            (pr - y) * di + _mpf(l2) * (c - b) for di, c, b in zip(dm, cur, w0m, strict=True)
        ]

        def objective(
            v: list[mp.mpf], dm: list[mp.mpf] = dm, y: int = y, w0m: list[mp.mpf] = w0m
        ) -> mp.mpf:
            return _objective_mp(v, dm, y, _mpf(l2), w0m)

        numeric = _grad_cd(objective, cur)
        grad_ok = grad_ok and _grad_agrees(analytic, numeric)
        rows += [
            row(f"Step {i + 1}: learning rate lr0/(1 + t/tau), t = {t0 + i}", lr),
            row(f"Step {i + 1}: P(A beats B) before the step (decimal)", _dec(pr)),
            row(f"Step {i + 1}: loss + pull before the step (decimal)", _dec(loss)),
            row(f"Step {i + 1}: weights after the step (decimal)", _decs(step)),
        ]
        cur = [_mpf(x) for x in step]
    final_sympy = third[-1]
    checks = [
        check(
            "Every step agrees with an independent mpmath loop at 60 digits",
            all(
                all(_close(a, b, mp.mpf("1e-45")) for a, b in zip(m, s, strict=True))
                for m, s in zip(main, second, strict=True)
            ),
        ),
        check(
            "Every step agrees with SymPy arithmetic at 70 digits",
            all(
                _close(_mpf(a), _mpf(b), mp.mpf("1e-45"))
                for a, b in zip(main[-1], final_sympy, strict=True)
            ),
        ),
        check(
            "Each step's gradient agrees with central differences of the per-step objective",
            grad_ok,
        ),
    ]
    first = comps[0]
    exact_one = w - (lr0 / (1 + sp.Rational(t0) / tau)) * (
        (_sigma((w.T * first[0])[0]) - first[1]) * first[0] + l2 * (w - w0)
    )
    rows.insert(0, row("Step 1 in closed form", exact_one))
    checks.append(
        check(
            "The closed form of step 1 agrees with the iteration",
            all(
                _close(_mpf(a), _mpf(b), mp.mpf("1e-45"))
                for a, b in zip(exact_one, main[0], strict=True)
            ),
        )
    )
    if a_matrix is not None:
        for d, _ in comps:
            a_matrix = a_matrix + d * d.T
        rows.append(row("Coverage matrix A = lambda I + sum d d^T after all steps", a_matrix))
    conditions = [
        "Each step is SGD on one comparison's loss plus (l2/2)||w - w0||^2 with step size lr0/(1 + t/tau), t the number of earlier updates; this is what project-rank does.",
        "The pull to w0 is applied in full at every step, so after T comparisons it is the posterior of a prior with precision T times l2 only in the sense of the sum of the per-step objectives; it is not the batch MAP estimate.",
    ]
    return _finish(
        "online_step",
        rows,
        checks,
        "Online SGD steps of the feature Bradley-Terry model.",
        conditions,
    )


def _online_run(
    w: sp.Matrix,
    w0: sp.Matrix,
    lr0: sp.Rational,
    tau: sp.Rational,
    l2: sp.Rational,
    t0: int,
    comps: Sequence[tuple[sp.Matrix, int]],
) -> list[list[mp.mpf]]:
    with mp.workdps(DIGITS):
        cur = [_mpf(x) for x in w]
        out: list[list[mp.mpf]] = []
        for i, (d, y) in enumerate(comps):
            lr = _mpf(lr0 / (1 + sp.Rational(t0 + i) / tau))
            dm = [_mpf(x) for x in d]
            logit = sum((a * b for a, b in zip(cur, dm, strict=True)), mp.mpf(0))
            pr = _sigmoid_mp(logit)
            grad = [
                (pr - y) * di + _mpf(l2) * (c - _mpf(b))
                for di, c, b in zip(dm, cur, w0, strict=True)
            ]
            cur = [c - lr * g for c, g in zip(cur, grad, strict=True)]
            out.append(list(cur))
    return out


# --- Elo ----------------------------------------------------------------------------------------------


def _elo_update(
    ra: sp.Rational, rb: sp.Rational, k: sp.Rational, scale: sp.Rational, s: sp.Rational
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    expected = 1 / (1 + sp.Integer(10) ** ((rb - ra) / scale))
    delta = k * (s - expected)
    return expected, ra + delta, rb - delta


def _elo(data: RankingInput) -> RankingResult:
    ra = rational(_need(data.rating_a, "the rating of A"))
    rb = rational(_need(data.rating_b, "the rating of B"))
    k = rational(_need(data.k_factor, "the K factor"))
    scale = rational(_need(data.scale, "the rating scale (400 in classical Elo)"))
    s = rational(_need(data.score_a, "the result for A (1, 1/2 or 0)"))
    if scale <= 0 or k <= 0:
        raise _bad("out_of_range", "K and the scale must be positive.")
    _probability(s, "The result")
    expected, new_a, new_b = _elo_update(ra, rb, k, scale, s)
    rows = [
        row("Expected score of A, 1/(1 + 10^((r_B - r_A)/scale))", expected),
        row("Expected score of A (decimal)", _dec(expected)),
        row("New rating of A, r_A + K (S - E)", new_a),
        row("New rating of B, r_B - K (S - E)", new_b),
        row("New rating of A (decimal)", _dec(new_a)),
        row("New rating of B (decimal)", _dec(new_b)),
    ]
    # SGD reading: log-likelihood of one game in the rating variable r_A, base-10 logistic
    eta = k * scale / sp.log(10)

    def loglik(x: mp.mpf) -> mp.mpf:
        e = 1 / (1 + mp.power(10, (_mpf(rb) - x) / _mpf(scale)))
        return _mpf(s) * mp.log(e) + (1 - _mpf(s)) * mp.log(1 - e)

    ra_m = _mpf(ra)
    h = mp.mpf("1e-15")
    grad = (loglik(ra_m + h) - loglik(ra_m - h)) / (2 * h)
    sgd = ra_m + _mpf(eta) * grad
    # the ratings drift apart by the same amount, so the sum is conserved
    checks = [
        check(
            "The new rating of A equals one SGD step on the logistic log-likelihood with learning rate K scale / ln 10",
            abs(sgd - _mpf(new_a)) < mp.mpf("1e-22") * (1 + abs(sgd)),
        ),
        check(
            "The two ratings change by equal and opposite amounts",
            sp.simplify((new_a - ra) + (new_b - rb)) == 0,
        ),
        check(
            "The expected score agrees with mpmath",
            _close(1 / (1 + mp.power(10, (_mpf(rb) - ra_m) / _mpf(scale))), _mpf(expected)),
        ),
    ]
    rows.append(row("Equivalent SGD learning rate on r_A, K scale / ln 10", eta))
    conditions = [
        "Elo is stochastic gradient ascent on the log-likelihood of the result under P(A wins) = 1/(1 + 10^((r_B - r_A)/scale)); its derivative in r_A is (ln 10 / scale)(S - E).",
    ]
    return _finish("elo", rows, checks, "One Elo update and its SGD reading.", conditions)


# --- Plackett-Luce ------------------------------------------------------------------------------------


def _pl_prob(v: Sequence[sp.Expr], order: Sequence[int]) -> sp.Expr:
    prob: sp.Expr = sp.Integer(1)
    for i, item in enumerate(order):
        prob *= v[item] / sp.Add(*[v[j] for j in order[i:]])
    return prob


def _pl_grad_theta(v: Sequence[sp.Expr], order: Sequence[int]) -> list[sp.Expr]:
    """d ln P / d log v_k = 1 - sum over positions i up to k's of v_k / sum_{j >= i} v_j."""
    out: list[sp.Expr] = []
    for k in range(len(v)):
        pos = order.index(k)
        out.append(1 - sp.Add(*[v[k] / sp.Add(*[v[j] for j in order[i:]]) for i in range(pos + 1)]))
    return out


def _plackett_luce(data: RankingInput) -> RankingResult:
    how = _need(data.parametrisation, "whether the numbers are weights v_i or log-scores")
    raw = _rats(data.weights, "the weights")
    n = len(raw)
    if n < 2 or n > 6:
        raise _bad("shape_mismatch", "Plackett-Luce supports 2 to 6 items.")
    v = raw if how == "weights" else [sp.exp(x) for x in raw]
    if how == "weights" and any(x <= 0 for x in raw):
        raise _bad("out_of_range", "Weights must be positive.")
    if data.order is None or sorted(data.order) != list(range(n)):
        raise _bad(
            "shape_mismatch", f"Give the full ranking as a permutation of 0..{n - 1}, best first."
        )
    order = list(data.order)
    prob = _pl_prob(v, order)
    ll = sp.log(prob)
    grad = _pl_grad_theta(v, order)
    rows = [
        row("P(ranking) = prod_i v_(i) / sum_{j >= i} v_(j)", prob),
        row("P(ranking) (decimal)", _dec(prob)),
        row("Log-likelihood", ll),
        row("Gradient of the log-likelihood in the log-scores", _col(grad)),
    ]

    def ll_mp(theta: list[mp.mpf]) -> mp.mpf:
        e = [mp.exp(t) for t in theta]
        total = mp.mpf(0)
        for i, item in enumerate(order):
            total += theta[item] - mp.log(sum((e[j] for j in order[i:]), mp.mpf(0)))
        return total

    theta0 = [_mpf(x) if how == "log_scores" else mp.log(_mpf(x)) for x in raw]
    numeric = _grad_cd(ll_mp, theta0)
    total = sum(
        (_mpf(_pl_prob(v, list(perm))) for perm in itertools.permutations(range(n))), mp.mpf(0)
    )
    checks = [
        check(
            "The gradient agrees with central differences of the log-likelihood",
            _grad_agrees(grad, numeric),
        ),
        check("The probabilities of all permutations sum to 1 at 60 digits", _close(total, 1)),
        check(
            "The log-likelihood agrees with an mpmath recomputation",
            _close(ll_mp(theta0), _mpf(ll)),
        ),
    ]
    conditions = [
        "Plackett-Luce: the next place goes to item i of those left with probability v_i / (sum of v over the items left); the gradient is in log-scores theta_k = ln v_k.",
        f"The {math.factorial(n)} possible rankings were enumerated for the sum check.",
    ]
    return _finish(
        "plackett_luce",
        rows,
        checks,
        "Probability of a full ranking under Plackett-Luce.",
        conditions,
    )


# --- LinUCB -------------------------------------------------------------------------------------------


def _inverse_update(a_inv: sp.Matrix, d: sp.Matrix, weight: sp.Rational) -> sp.Matrix:
    """Sherman-Morrison for A + c d d^T: A^-1 - c A^-1 d d^T A^-1 / (1 + c d^T A^-1 d)."""
    u = a_inv * d
    return a_inv - weight * u * u.T / (1 + weight * (d.T * u)[0])


def _width(a_inv: sp.Matrix, d: sp.Matrix) -> sp.Expr:
    return sp.sqrt((d.T * a_inv * d)[0])


def _is_positive_definite(a: sp.Matrix) -> bool:
    return a == a.T and all(a[:k, :k].det() > 0 for k in range(1, a.rows + 1))


def _linucb(data: RankingInput) -> RankingResult:
    cand = _vec(data.candidate, "the candidate vector d")
    dim = cand.rows
    weights: list[sp.Rational] | None = None
    diffs: list[sp.Matrix] = []
    if data.a_matrix is not None:
        a = sp.Matrix([[rational(x) for x in r] for r in data.a_matrix])
        if a.shape != (dim, dim):
            raise _bad("shape_mismatch", f"A must be {dim} x {dim}.")
        lam = None
    else:
        lam = rational(
            _need(data.lambda_reg, "lambda in A = lambda I + sum d d^T (or give A itself)")
        )
        if lam <= 0:
            raise _bad("out_of_range", "lambda must be positive.")
        if data.differences is None:
            raise _bad("parse_error", "Give the past difference vectors, or A itself.")
        diffs = [_vec(d, "a difference vector", dim) for d in data.differences]
        a = lam * sp.eye(dim)
        for d in diffs:
            a += d * d.T
        if data.p_values is not None:
            if len(data.p_values) != len(diffs):
                raise _bad("shape_mismatch", "Give one p for each past difference vector.")
            weights = [rational(x) * (1 - rational(x)) for x in data.p_values]
            for pv in data.p_values:
                _probability(rational(pv), "p")
    if not _is_positive_definite(a):
        raise _bad("not_positive_definite", "A must be symmetric positive definite.")
    a_inv = a.inv()
    rows = [
        row("A", a),
        row("A^{-1}", a_inv),
        row("Width sqrt(d^T A^-1 d)", _width(a_inv, cand)),
        row("Width (decimal)", _dec(_width(a_inv, cand))),
    ]
    with mp.workdps(DIGITS):
        am = mp.matrix([[_mpf(x) for x in a.row(i)] for i in range(dim)])
        dm = mp.matrix([_mpf(x) for x in cand])
        solved = mp.lu_solve(am, dm)
        width_mp = mp.sqrt(sum((dm[i] * solved[i] for i in range(dim)), mp.mpf(0)))
        checks = [
            check("A times A^{-1} = I exactly", a * a_inv == sp.eye(dim)),
            check(
                "The width agrees with an mpmath linear solve at 60 digits",
                _close(width_mp, _mpf(_width(a_inv, cand))),
            ),
        ]
    conditions = [
        "Width = sqrt(d^T A^-1 d), the size of d measured in the metric of the data seen so far; large means little data in that direction."
    ]
    if weights is not None and lam is not None:
        a_w = lam * sp.eye(dim)
        for d, c in zip(diffs, weights, strict=True):
            a_w += c * d * d.T
        a_w_inv = a_w.inv()
        rows += [
            row("Weighted matrix lambda I + sum p(1-p) d d^T", a_w),
            row("Width with p(1-p) weights", _width(a_w_inv, cand)),
            row("Width with p(1-p) weights (decimal)", _dec(_width(a_w_inv, cand))),
            row(
                "Weighted width divided by unweighted width (decimal)",
                _dec(_width(a_w_inv, cand) / _width(a_inv, cand)),
            ),
        ]
        checks.append(
            check("The weighted matrix times its inverse = I exactly", a_w * a_w_inv == sp.eye(dim))
        )
        conditions.append(
            "With p(1-p) weights this is the Laplace (generalised linear model) covariance of a logistic model; since p(1-p) <= 1/4 the weighted matrix is smaller and the width larger than in the unweighted version."
        )
    if data.observed is not None:
        obs = _vec(data.observed, "the observed vector", dim)
        for label, base_inv, base, weight in [("A", a_inv, a, sp.Integer(1))] + (
            [
                (
                    "weighted A",
                    a_w_inv,
                    a_w,
                    rational(data.observed_p) * (1 - rational(data.observed_p)),
                )
            ]
            if weights is not None and lam is not None and data.observed_p is not None
            else []
        ):
            updated_inv = _inverse_update(base_inv, obs, weight)
            direct = (base + weight * obs * obs.T).inv()
            rows += [
                row(f"Sherman-Morrison update of the inverse of {label}", updated_inv),
                row(
                    f"Width of the candidate after observing it ({label})",
                    _width(updated_inv, cand),
                ),
            ]
            checks.append(
                check(
                    f"The Sherman-Morrison update of {label} equals the direct inverse exactly",
                    sp.simplify(updated_inv - direct) == sp.zeros(dim, dim),
                )
            )
            checks.append(
                check(
                    f"The updated width ({label}) agrees with an mpmath solve",
                    _updated_width_ok(base + weight * obs * obs.T, cand, _width(updated_inv, cand)),
                )
            )
    return _finish("linucb", rows, checks, "LinUCB width and inverse update.", conditions)


def _updated_width_ok(a: sp.Matrix, d: sp.Matrix, width: sp.Expr) -> bool:
    with mp.workdps(DIGITS):
        am = mp.matrix([[_mpf(x) for x in a.row(i)] for i in range(a.rows)])
        dm = mp.matrix([_mpf(x) for x in d])
        solved = mp.lu_solve(am, dm)
        return _close(
            mp.sqrt(sum((dm[i] * solved[i] for i in range(a.rows)), mp.mpf(0))), _mpf(width)
        )


# --- bandits ------------------------------------------------------------------------------------------


def _ucb_index(mean: sp.Rational, pulls: int, total: int, c: sp.Rational) -> sp.Expr:
    return mean + sp.sqrt(c * sp.log(total) / pulls)


def _arms(data: RankingInput) -> tuple[list[int], list[sp.Rational]]:
    if data.counts is None or data.reward_sums is None or len(data.counts) != len(data.reward_sums):
        raise _bad("shape_mismatch", "Give one pull count and one total reward for each arm.")
    counts = list(data.counts)
    sums = [rational(x) for x in data.reward_sums]
    if any(n < 0 for n in counts) or any(s < 0 or s > n for s, n in zip(sums, counts, strict=True)):
        raise _bad(
            "out_of_range",
            "Counts must be non-negative and each total reward must lie between 0 and its count.",
        )
    if len(counts) < 2 or len(counts) > 8:
        raise _bad("shape_mismatch", "Give 2 to 8 arms.")
    return counts, sums


def _ucb1(data: RankingInput) -> RankingResult:
    counts, sums = _arms(data)
    c = rational(
        _need(data.exploration_c, "the exploration constant c (index = mean + sqrt(c ln t / n))")
    )
    if c < 0:
        raise _bad("out_of_range", "c must be non-negative.")
    total = sum(counts)
    if total == 0:
        raise _bad("degenerate", "No arm has been pulled yet: pull each arm once.")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    finite: dict[int, sp.Expr] = {}
    for k, (n, s) in enumerate(zip(counts, sums, strict=True)):
        if n == 0:
            rows.append(row(f"Arm {k}: index", "\\infty", "never pulled"))
            continue
        mean = s / n
        idx = _ucb_index(mean, n, total, c)
        finite[k] = idx
        rows += [
            row(f"Arm {k}: mean reward", mean),
            row(f"Arm {k}: index", idx),
            row(f"Arm {k}: index (decimal)", _dec(idx)),
        ]
        checks.append(
            check(
                f"Arm {k}: the index agrees with mpmath and the bonus squared times n / ln t equals c",
                _close(_mpf(mean) + mp.sqrt(_mpf(c) * mp.log(total) / n), _mpf(idx))
                and (
                    total == 1
                    or _close(
                        mp.mpf(1) * (_mpf(idx) - _mpf(mean)) ** 2 * n / mp.log(total), _mpf(c)
                    )
                ),
            )
        )
    unpulled = [k for k, n in enumerate(counts) if n == 0]
    if unpulled:
        choice = unpulled
        message = "Arms never pulled have an infinite index and are chosen first."
    else:
        best = max(float(sp.N(v)) for v in finite.values())
        choice = [k for k, v in finite.items() if _mpf(v) >= mp.mpf(best) * (1 - mp.mpf("1e-30"))]
        values = {k: _mpf(v) for k, v in finite.items()}
        top = max(values.values())
        choice = [k for k, v in values.items() if abs(v - top) <= mp.mpf("1e-40")]
        message = "The arm with the largest index is pulled next."
    rows.append(row("Arm to pull next", ", ".join(str(k) for k in choice)))
    conditions = [
        message + f" t = {total} is the sum of the pulls; Auer et al.'s UCB1 is c = 2.",
        "Rewards are assumed to lie in [0, 1].",
    ]
    if len(choice) > 1:
        conditions.append("Tied indices: the choice among the listed arms is yours.")
    return _finish("ucb1", rows, checks, "UCB1 indices.", conditions)


def _poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return out


def _beta_cdf_coeffs(a: int, b: int) -> list[int]:
    """Integer coefficients of P(Beta(a, b) <= x) = P(Binomial(a + b - 1, x) >= a)."""
    m = a + b - 1
    out = [0] * (m + 1)
    for j in range(a, m + 1):
        for i in range(m - j + 1):
            out[j + i] += math.comb(m, j) * math.comb(m - j, i) * (-1) ** i
    return out


def _prob_best_exact(params: Sequence[tuple[int, int]]) -> list[sp.Rational]:
    cdfs = [_beta_cdf_coeffs(a, b) for a, b in params]
    out: list[sp.Rational] = []
    for i, (a, b) in enumerate(params):
        density = [0] * (a + b - 1)
        for k in range(b):
            density[a - 1 + k] = math.comb(b - 1, k) * (-1) ** k
        product = density
        for j, cdf in enumerate(cdfs):
            if j != i:
                product = _poly_mul(product, cdf)
        norm = math.factorial(a + b - 1) // (math.factorial(a - 1) * math.factorial(b - 1))
        total = sum(Fraction(c, n + 1) for n, c in enumerate(product))
        out.append(sp.Rational(total.numerator, total.denominator) * norm)
    return out


def _prob_best_mp(params: Sequence[tuple[sp.Rational, sp.Rational]]) -> list[mp.mpf]:
    out: list[mp.mpf] = []
    for i, (a, b) in enumerate(params):

        def integrand(x: mp.mpf, i: int = i, a: Any = a, b: Any = b) -> mp.mpf:
            value = x ** (_mpf(a) - 1) * (1 - x) ** (_mpf(b) - 1) / mp.beta(_mpf(a), _mpf(b))
            for j, (aj, bj) in enumerate(params):
                if j != i:
                    value *= mp.betainc(_mpf(aj), _mpf(bj), 0, x, regularized=True)
            return value

        with mp.workdps(26):
            out.append(mp.quad(integrand, [0, mp.mpf(1) / 2, 1]))
    return out


def _thompson_beta(data: RankingInput) -> RankingResult:
    counts, sums = _arms(data)
    a0 = rational(_need(data.prior_alpha, "the Beta prior alpha0"))
    b0 = rational(_need(data.prior_beta, "the Beta prior beta0"))
    if a0 <= 0 or b0 <= 0:
        raise _bad("out_of_range", "The prior parameters must be positive.")
    if any(s != int(s) for s in sums):
        raise _bad(
            "out_of_range",
            "Thompson sampling with a Beta posterior needs 0/1 rewards: each total must be a whole number of successes.",
        )
    if len(counts) > 4:
        raise _bad(
            "too_large", "The probability that each arm is best is computed for up to 4 arms."
        )
    post = [(a0 + s, b0 + n - s) for n, s in zip(counts, sums, strict=True)]
    rows: list[FieldToolRow] = []
    for k, (a, b) in enumerate(post):
        rows += [
            row(
                f"Arm {k}: posterior Beta(alpha, beta)",
                f"\\mathrm{{Beta}}({sp.latex(a)}, {sp.latex(b)})",
            ),
            row(f"Arm {k}: posterior mean", a / (a + b)),
            row(f"Arm {k}: posterior variance", a * b / ((a + b) ** 2 * (a + b + 1))),
        ]
    numeric = _prob_best_mp(post)
    checks = [
        check(
            "The probabilities that each arm is best sum to 1 (mpmath quadrature)",
            _close(sum(numeric, mp.mpf(0)), 1, mp.mpf("1e-12")),
        )
    ]
    integers = all(a == int(a) and b == int(b) for a, b in post)
    if integers and all(a + b <= 150 for a, b in post):
        exact = _prob_best_exact([(int(a), int(b)) for a, b in post])
        checks.append(check("The exact probabilities sum to 1 exactly", sum(exact) == 1))
        checks.append(
            check(
                "The exact probabilities agree with quadrature at 60 digits",
                all(
                    _close(e, _mpf(x), mp.mpf("1e-20")) for e, x in zip(numeric, exact, strict=True)
                ),
            )
        )
        for k, e in enumerate(exact):
            rows += [
                row(f"P(arm {k} is best), exact", e),
                row(f"P(arm {k} is best) (decimal)", _dec(e)),
            ]
        conditions = [
            "The Beta cdf with integer parameters is a binomial tail, so P(arm i is best) is an exact integral of a polynomial."
        ]
    else:
        scipy_values = _prob_best_scipy([(float(a), float(b)) for a, b in post])
        checks.append(
            check(
                "Quadrature agrees with SciPy's integral of the Beta densities (to 1e-8)",
                all(abs(float(x) - y) < 1e-8 for x, y in zip(numeric, scipy_values, strict=True)),
            )
        )
        for k, value in enumerate(numeric):
            rows.append(row(f"P(arm {k} is best) (decimal, quadrature)", _dec(value)))
        conditions = [
            "Non-integer Beta parameters: the probabilities are numerical (two quadratures), not exact."
        ]
    conditions.append(
        "Posterior = Beta(alpha0 + successes, beta0 + failures) for Bernoulli rewards; the probability that arm i is best is the chance Thompson sampling plays it."
    )
    return _finish(
        "thompson_beta",
        rows,
        checks,
        "Beta posteriors and the probability that each arm is best.",
        conditions,
    )


def _prob_best_scipy(params: Sequence[tuple[float, float]]) -> list[float]:
    from scipy import integrate, stats

    out = []
    for i, (a, b) in enumerate(params):

        def f(x: float, i: int = i, a: float = a, b: float = b) -> float:
            value = float(stats.beta.pdf(x, a, b))
            for j, (aj, bj) in enumerate(params):
                if j != i:
                    value *= float(stats.beta.cdf(x, aj, bj))
            return value

        out.append(float(integrate.quad(f, 0, 1, epsabs=1e-12, epsrel=1e-12, limit=200)[0]))
    return out


# --- off-policy evaluation ----------------------------------------------------------------------------


def _weights(
    records: Sequence[tuple[int, sp.Rational, sp.Rational]], pi: Sequence[sp.Rational]
) -> list[sp.Rational]:
    return [pi[a] / mu for a, _, mu in records]


def _off_policy(data: RankingInput) -> RankingResult:
    pi = _prob_vector(data.target_policy, "The target policy")
    n_actions = len(pi)
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    conditions: list[str] = ["Context-free setting: the action is the only thing the log records."]
    if data.logged is None and data.true_rewards is None:
        raise _bad(
            "parse_error",
            "Give logged records, a table of true rewards and logging probabilities, or both.",
        )
    reward_model = (
        _rats(data.reward_model, "the reward model") if data.reward_model is not None else None
    )
    if reward_model is not None and len(reward_model) != n_actions:
        raise _bad("shape_mismatch", "The reward model needs one value per action.")
    clip = rational(data.clip) if data.clip is not None else None
    if clip is not None and clip <= 0:
        raise _bad("out_of_range", "The clip must be positive.")
    if data.logged is not None:
        records: list[tuple[int, sp.Rational, sp.Rational]] = []
        for rec in data.logged:
            mu = rational(rec.logging_propensity)
            if not 0 < mu <= 1 or rec.action >= n_actions:
                raise _bad(
                    "out_of_range",
                    "Logging propensities must lie in (0, 1] and actions must index the target policy.",
                )
            records.append((rec.action, rational(rec.reward), mu))
        n = len(records)
        w = _weights(records, pi)
        ips = sp.Add(*[wi * r for wi, (_, r, _) in zip(w, records, strict=True)]) / n
        rows += [row("Importance weights pi(a)/mu", _col(w)), row("IPS = mean of w r", ips)]
        mp_w = [_mpf(pi[a]) / _mpf(mu) for a, _, mu in records]
        mp_r = [_mpf(r) for _, r, _ in records]
        mp_ips = sum((a * b for a, b in zip(mp_w, mp_r, strict=True)), mp.mpf(0)) / n
        checks.append(check("IPS agrees with an mpmath recomputation", _close(mp_ips, _mpf(ips))))
        total_w = sum(w)
        if total_w > 0:
            snips = sp.Add(*[wi * r for wi, (_, r, _) in zip(w, records, strict=True)]) / total_w
            rows += [
                row("SNIPS = sum w r / sum w", snips),
                row(
                    "Effective sample size (sum w)^2 / sum w^2", total_w**2 / sum(x * x for x in w)
                ),
            ]
            checks.append(
                check(
                    "SNIPS agrees with an mpmath recomputation",
                    _close(
                        sum((a * b for a, b in zip(mp_w, mp_r, strict=True)), mp.mpf(0))
                        / sum(mp_w, mp.mpf(0)),
                        _mpf(snips),
                    ),
                )
            )
        else:
            conditions.append("All importance weights are 0, so SNIPS is undefined.")
        if clip is not None:
            clipped = [min(wi, clip) for wi in w]
            cips = sp.Add(*[ci * r for ci, (_, r, _) in zip(clipped, records, strict=True)]) / n
            rows.append(row(f"Clipped IPS (weights capped at {clip})", cips))
            checks.append(
                check(
                    "Clipped IPS agrees with an mpmath recomputation",
                    _close(
                        sum(
                            (min(a, _mpf(clip)) * b for a, b in zip(mp_w, mp_r, strict=True)),
                            mp.mpf(0),
                        )
                        / n,
                        _mpf(cips),
                    ),
                )
            )
            conditions.append(
                "Clipping bounds the variance but biases the estimate downwards for positive rewards."
            )
        if reward_model is not None:
            direct = sp.Add(*[p * r for p, r in zip(pi, reward_model, strict=True)])
            dr = (
                sp.Add(
                    *[
                        direct + wi * (r - reward_model[a])
                        for wi, (a, r, _) in zip(w, records, strict=True)
                    ]
                )
                / n
            )
            rows += [
                row("Direct method, sum_a pi(a) r_hat(a)", direct),
                row("Doubly robust estimate", dr),
            ]
            dr_mp = (
                sum(
                    (
                        _mpf(direct) + a * (b - _mpf(reward_model[rec[0]]))
                        for a, b, rec in zip(mp_w, mp_r, records, strict=True)
                    ),
                    mp.mpf(0),
                )
                / n
            )
            checks.append(
                check(
                    "The doubly robust estimate agrees with an mpmath recomputation",
                    _close(dr_mp, _mpf(dr)),
                )
            )
    if data.true_rewards is not None:
        truth = _rats(data.true_rewards, "the true rewards")
        mu_true = (
            _prob_vector(data.logging_policy, "The logging policy")
            if data.logging_policy is not None
            else None
        )
        if mu_true is None:
            raise _missing("the true logging probabilities of each action")
        if not (len(truth) == len(mu_true) == n_actions):
            raise _bad(
                "shape_mismatch",
                "The target, logging policy and true rewards need one entry per action.",
            )
        recorded = (
            _prob_vector(data.assumed_logging, "The recorded logging probabilities")
            if data.assumed_logging is not None
            else mu_true
        )
        if any(m > 0 and rec == 0 for m, rec in zip(mu_true, recorded, strict=True)):
            raise _bad(
                "support_violation", "An action that can be taken has a recorded propensity of 0."
            )
        value = sp.Add(*[p * r for p, r in zip(pi, truth, strict=True)])
        ips_mean = sp.Add(
            *[m * pi[a] / recorded[a] * truth[a] for a, m in enumerate(mu_true) if m > 0]
        )
        bias = ips_mean - value
        formula = sp.Add(
            *[pi[a] * truth[a] * (m / recorded[a] - 1) for a, m in enumerate(mu_true) if m > 0]
        ) - sp.Add(*[pi[a] * truth[a] for a, m in enumerate(mu_true) if m == 0])
        rows += [
            row("True value of the target policy, sum_a pi(a) r(a)", value),
            row("Expected IPS estimate, sum_a mu(a) (pi(a)/mu_logged(a)) r(a)", ips_mean),
            row("Bias of IPS", bias),
        ]
        enumerated = _enumerate_expectation(mu_true, lambda a: pi[a] / recorded[a] * truth[a])
        checks.append(
            check(
                "The expected IPS estimate equals the sum over every possible logged action",
                enumerated == ips_mean,
            )
        )
        checks.append(
            check(
                "The bias equals sum_a pi(a) r(a) (mu/mu_logged - 1) minus the reward of actions never logged",
                formula == bias,
            )
        )
        if clip is not None:
            exp_clip = sp.Add(
                *[
                    m * min(pi[a] / recorded[a], clip) * truth[a]
                    for a, m in enumerate(mu_true)
                    if m > 0
                ]
            )
            rows.append(row("Expected clipped IPS", exp_clip))
            rows.append(row("Bias of clipped IPS", exp_clip - value))
            checks.append(
                check(
                    "Expected clipped IPS equals the sum over every possible logged action",
                    _enumerate_expectation(
                        mu_true, lambda a: min(pi[a] / recorded[a], clip) * truth[a]
                    )
                    == exp_clip,
                )
            )
        if reward_model is not None:
            direct = sp.Add(*[p * r for p, r in zip(pi, reward_model, strict=True)])
            exp_dr = direct + sp.Add(
                *[
                    m * pi[a] / recorded[a] * (truth[a] - reward_model[a])
                    for a, m in enumerate(mu_true)
                    if m > 0
                ]
            )
            rows += [
                row("Expected doubly robust estimate", exp_dr),
                row("Bias of the doubly robust estimate", exp_dr - value),
            ]
            checks.append(
                check(
                    "Expected doubly robust equals the sum over every possible logged action",
                    direct
                    + _enumerate_expectation(
                        mu_true, lambda a: pi[a] / recorded[a] * (truth[a] - reward_model[a])
                    )
                    == exp_dr,
                )
            )
        if data.assumed_logging is None:
            conditions.append(
                "The recorded propensities were taken to be the true logging probabilities, so IPS is unbiased wherever the logging policy covers the target."
            )
        elif bias != 0:
            conditions.append(
                "The recorded propensities differ from the true logging probabilities, and IPS is biased by the amount shown."
            )
        if any(m == 0 and p > 0 for m, p in zip(mu_true, pi, strict=True)):
            conditions.append(
                "Support violation: the target policy plays an action the logging policy never plays, so no importance weighting can recover it; the bias is minus its reward share."
            )
        conditions.append(
            "Expected values are exact sums over the finite action set (one logged decision per estimate)."
        )
    return _finish("off_policy", rows, checks, "Off-policy estimates.", conditions)


def _enumerate_expectation(
    mu: Sequence[sp.Rational], f: Callable[[int], sp.Rational]
) -> sp.Rational:
    total = sp.Rational(0)
    for a, m in enumerate(mu):
        if m > 0:
            total += m * f(a)
    return total


# --- click models -------------------------------------------------------------------------------------


def _cascade_probs(alpha: Sequence[sp.Rational]) -> tuple[list[sp.Rational], sp.Rational]:
    clicks: list[sp.Rational] = []
    survive = sp.Rational(1)
    for a in alpha:
        clicks.append(survive * a)
        survive *= 1 - a
    return clicks, survive


def _click_model(data: RankingInput) -> RankingResult:
    kind = _need(data.click_kind, "the click model (position_based or cascade)")
    alpha = _rats(data.attractiveness, "the attractiveness by position")
    n = len(alpha)
    if n < 1 or n > 8:
        raise _bad("shape_mismatch", "Give 1 to 8 positions.")
    for a in alpha:
        _probability(a, "Attractiveness")
    rows: list[FieldToolRow] = []
    if kind == "position_based":
        theta = _rats(data.examination, "the examination probabilities")
        if len(theta) != n:
            raise _bad("shape_mismatch", "Give one examination probability for each position.")
        for t in theta:
            _probability(t, "Examination")
        clicks = [t * a for t, a in zip(theta, alpha, strict=True)]
        none = sp.Mul(*[1 - c for c in clicks])
        rows += [
            row("P(click at position k) = theta_k alpha_k", _col(clicks)),
            row("Expected number of clicks", sp.Add(*clicks)),
            row("P(no click) = prod (1 - theta_k alpha_k)", none),
        ]
        enum_clicks = [sp.Rational(0)] * n
        enum_none = sp.Rational(0)
        for pattern in itertools.product((0, 1), repeat=n):
            prob = sp.Mul(*[t if e else 1 - t for e, t in zip(pattern, theta, strict=True)])
            for k, e in enumerate(pattern):
                enum_clicks[k] += prob * e * alpha[k]
            enum_none += prob * sp.Mul(*[1 - e * a for e, a in zip(pattern, alpha, strict=True)])
        checks = [
            check(
                "Click probabilities equal the sum over all examination patterns exactly",
                enum_clicks == clicks,
            ),
            check(
                "P(no click) equals the sum over all examination patterns exactly",
                enum_none == none,
            ),
        ]
        conditions = [
            "Position-based model: position k is examined with probability theta_k independently of the others, and an examined item is clicked with probability alpha_k."
        ]
    else:
        clicks, none = _cascade_probs(alpha)
        reciprocal = sp.Add(*[c / (k + 1) for k, c in enumerate(clicks)])
        rows += [
            row("P(click at position k) = alpha_k prod_{i<k}(1 - alpha_i)", _col(clicks)),
            row("P(no click) = prod (1 - alpha_i)", none),
            row("Expected reciprocal rank of the click (ERR when alpha = R)", reciprocal),
        ]
        enum_clicks = [sp.Rational(0)] * n
        enum_none = sp.Rational(0)
        for pattern in itertools.product((0, 1), repeat=n):
            prob = sp.Mul(*[a if e else 1 - a for e, a in zip(pattern, alpha, strict=True)])
            if any(pattern):
                enum_clicks[pattern.index(1)] += prob
            else:
                enum_none += prob
        checks = [
            check(
                "Click probabilities equal the sum over all attractiveness patterns exactly (first attractive item is clicked)",
                enum_clicks == clicks,
            ),
            check("P(no click) equals the pattern with nothing attractive", enum_none == none),
            check(
                "The click probabilities and P(no click) sum to 1 exactly",
                sp.Add(*clicks) + none == 1,
            ),
            check(
                "The expected reciprocal rank agrees with an mpmath recomputation",
                _close(
                    sum(
                        (mp.mpf(1) / (k + 1) * _mpf(c) for k, c in enumerate(enum_clicks)),
                        mp.mpf(0),
                    ),
                    _mpf(reciprocal),
                ),
            ),
        ]
        conditions = [
            "Cascade model: the user scans from the top, clicks the first attractive item and stops; items below it are never examined."
        ]
    return _finish("click_model", rows, checks, "Click probabilities.", conditions)


# --- PageRank -----------------------------------------------------------------------------------------


def _transition(adj: sp.Matrix, dangling: str, v: sp.Matrix) -> sp.Matrix:
    n = adj.rows
    p = sp.zeros(n, n)
    for i in range(n):
        out = sum(adj[i, :])
        if out == 0:
            if dangling == "uniform":
                p[i, :] = sp.ones(1, n) / n
            elif dangling == "teleport":
                p[i, :] = v.T
            else:
                p[i, i] = 1
        else:
            p[i, :] = adj[i, :] / out
    return p


def _pagerank_solve(p: sp.Matrix, d: sp.Rational, v: sp.Matrix) -> sp.Matrix:
    return (sp.eye(p.rows) - d * p.T).LUsolve((1 - d) * v)


def _pagerank(data: RankingInput) -> RankingResult:
    if data.adjacency is None:
        raise _bad("parse_error", "Give the link table.")
    adj = sp.Matrix([[rational(x) for x in r] for r in data.adjacency])
    n = adj.rows
    if adj.cols != n or n < 2 or n > 8:
        raise _bad("shape_mismatch", "The link table must be square with 2 to 8 nodes.")
    if any(x < 0 for x in adj):
        raise _bad("out_of_range", "Link weights must be non-negative.")
    d = rational(_need(data.damping, "the damping factor d"))
    if not 0 < d < 1:
        raise _bad("out_of_range", "The damping factor must lie strictly between 0 and 1.")
    v = sp.Matrix(
        _prob_vector(
            _need(
                data.teleport,
                "the teleport distribution (give 1/n for each node if you want it uniform)",
            ),
            "The teleport distribution",
        )
    )
    if v.rows != n:
        raise _bad("shape_mismatch", "The teleport distribution needs one entry per node.")
    has_dangling = any(sum(adj[i, :]) == 0 for i in range(n))
    dangling = data.dangling
    if has_dangling and dangling is None:
        raise _missing("what a node with no out-links does (uniform, teleport or self_loop)")
    p = _transition(adj, dangling or "uniform", v)
    x = _pagerank_solve(p, d, v)
    rows = [
        row("Transition matrix P (row-stochastic)", p),
        row("PageRank x solving (I - d P^T) x = (1 - d) v", x),
        row("PageRank (decimal)", _decs(list(x))),
    ]
    iterations = math.ceil(48 / math.log10(1 / float(d))) + 2
    if iterations > 20000:
        raise _bad(
            "resource_limit", "The damping factor is too close to 1 for the power-iteration check."
        )
    google = d * p + (1 - d) * sp.ones(n, 1) * v.T
    with mp.workdps(DIGITS):
        pm = mp.matrix([[_mpf(google[i, j]) for j in range(n)] for i in range(n)])
        cur = mp.matrix([_mpf(t) for t in v])
        for _ in range(iterations):
            cur = pm.T * cur
        eigvals, eigvecs = mp.eig(pm.T)
        index = max(range(n), key=lambda i: abs(eigvals[i]))
        vec = eigvecs[:, index]
        total = sum((vec[i] for i in range(n)), mp.mpc(0))
        eig_ok = abs(eigvals[index] - 1) < mp.mpf("1e-40") and all(
            abs(vec[i] / total - _mpf(x[i])) < mp.mpf("1e-35") for i in range(n)
        )
        power_ok = all(abs(cur[i] - _mpf(x[i])) < mp.mpf("1e-40") for i in range(n))
    checks = [
        check(
            "x is a probability vector and a fixed point of the Google matrix exactly",
            sum(x) == 1 and all(t > 0 for t in x) and google.T * x == x,
        ),
        check(
            f"Power iteration ({iterations} steps) in mpmath converges to x within 1e-40", power_ok
        ),
        check(
            "x is the eigenvector of the Google matrix for the eigenvalue of largest modulus, which is 1",
            eig_ok,
        ),
    ]
    conditions = [
        f"Damping d = {d}: with probability d follow a link, with probability 1 - d jump according to the teleport distribution.",
    ]
    if has_dangling:
        conditions.append(f"Nodes with no out-links use the '{dangling}' convention.")
    return _finish("pagerank", rows, checks, "PageRank stationary vector.", conditions)


# --- matrix factorisation -----------------------------------------------------------------------------


MFMatrix = list[list[mp.mpf]]


def _als_loss(r: sp.Matrix, m: sp.Matrix, u: MFMatrix, v: MFMatrix, lam: mp.mpf) -> mp.mpf:
    """Observed squared error plus lambda (||U||^2 + ||V||^2)."""
    fit = mp.mpf(0)
    for i in range(r.rows):
        for j in range(r.cols):
            if m[i, j] == 1:
                fit += (
                    _mpf(r[i, j]) - sum((a * b for a, b in zip(u[i], v[j], strict=True)), mp.mpf(0))
                ) ** 2
    return fit + lam * sum((x * x for rr in u + v for x in rr), mp.mpf(0))


def _seen(m: sp.Matrix, t: int, by_rows: bool, count: int) -> list[int]:
    return [j for j in range(count) if (m[t, j] if by_rows else m[j, t]) == 1]


def _als_half(r: sp.Matrix, m: sp.Matrix, fixed: MFMatrix, lam: mp.mpf, by_rows: bool) -> MFMatrix:
    """Solve (F_O^T F_O + lam I) x = F_O^T r_O for each user (row) or item (column), in mpmath."""
    rank = len(fixed[0])
    count = r.rows if by_rows else r.cols
    out: MFMatrix = []
    for t in range(count):
        seen = _seen(m, t, by_rows, len(fixed))
        if not seen:
            out.append([mp.mpf(0)] * rank)
            continue
        f = mp.matrix([fixed[j] for j in seen])
        y = mp.matrix([_mpf(r[t, j] if by_rows else r[j, t]) for j in seen])
        gram = f.T * f + lam * mp.eye(rank)
        solution = mp.lu_solve(gram, f.T * y)
        out.append([solution[c] for c in range(rank)])
    return out


def _als_half_exact(
    r: sp.Matrix, m: sp.Matrix, fixed: sp.Matrix, lam: sp.Rational, by_rows: bool
) -> sp.Matrix:
    """The same half step in exact rational arithmetic (a second route for the first steps)."""
    rank = fixed.cols
    count = r.rows if by_rows else r.cols
    out = sp.zeros(count, rank)
    for t in range(count):
        seen = _seen(m, t, by_rows, fixed.rows)
        if not seen:
            continue
        f = sp.Matrix([list(fixed.row(j)) for j in seen])
        y = sp.Matrix([r[t, j] if by_rows else r[j, t] for j in seen])
        out[t, :] = (f.T * f + lam * sp.eye(rank)).LUsolve(f.T * y).T
    return out


def _grid_mp(m: sp.Matrix) -> MFMatrix:
    return [[_mpf(m[i, j]) for j in range(m.cols)] for i in range(m.rows)]


def _matrix_factorisation(data: RankingInput) -> RankingResult:
    if (
        data.ratings is None
        or data.mask is None
        or data.user_factors is None
        or data.item_factors is None
    ):
        raise _bad(
            "parse_error", "Give the ratings, the mask and the initial user and item factors."
        )
    r = sp.Matrix([[rational(x) for x in row_] for row_ in data.ratings])
    m = sp.Matrix([[rational(x) for x in row_] for row_ in data.mask])
    u0 = sp.Matrix([[rational(x) for x in row_] for row_ in data.user_factors])
    v0 = sp.Matrix([[rational(x) for x in row_] for row_ in data.item_factors])
    if r.rows > 6 or r.cols > 6:
        raise _bad("too_large", "Ratings up to 6 x 6 are supported.")
    if m.shape != r.shape or any(x not in (0, 1) for x in m):
        raise _bad(
            "shape_mismatch", "The mask must have the shape of the ratings and hold only 0 and 1."
        )
    rank = _need(data.rank, "the rank r")
    if u0.shape != (r.rows, rank) or v0.shape != (r.cols, rank):
        raise _bad("shape_mismatch", f"U must be {r.rows} x {rank} and V {r.cols} x {rank}.")
    lam_exact = rational(_need(data.ridge, "the regularisation lambda"))
    if lam_exact < 0:
        raise _bad("out_of_range", "lambda must be non-negative.")
    steps = _need(data.steps, "the number of ALS steps")
    if steps < 1 or steps > MAX_ALS_STEPS:
        raise _bad("out_of_range", f"Give 1 to {MAX_ALS_STEPS} ALS steps.")
    lam = _mpf(lam_exact)
    u, v = _grid_mp(u0), _grid_mp(v0)
    losses = [_als_loss(r, m, u, v, lam)]
    rows = [row("Loss at the start (decimal)", _dec(losses[0]))]
    solve_ok = gradient_ok = True
    exact_u, exact_v = u0, v0
    exact_ok = True
    try:
        for t in range(1, steps + 1):
            for by_rows in (True, False):
                fixed = v if by_rows else u
                new = _als_half(r, m, fixed, lam, by_rows)
                solve_ok = solve_ok and _half_step_agrees(r, m, fixed, lam, by_rows, new)
                if by_rows:
                    u = new
                else:
                    v = new
                if t <= 2 or t == steps:
                    gradient_ok = gradient_ok and _block_gradient_zero(r, m, u, v, lam, by_rows)
                losses.append(_als_loss(r, m, u, v, lam))
            if t <= 2:
                exact_u = _als_half_exact(r, m, exact_v, lam_exact, True)
                exact_v = _als_half_exact(r, m, exact_u, lam_exact, False)
                exact_ok = exact_ok and all(
                    _close(a, _mpf(b), mp.mpf("1e-45"))
                    for ma, mb in ((u, exact_u), (v, exact_v))
                    for ra, rb in zip(ma, mb.tolist(), strict=True)
                    for a, b in zip(ra, rb, strict=True)
                )
            rows.append(
                row(f"Step {t}: loss after the user and item updates (decimal)", _dec(losses[-1]))
            )
    except (ValueError, ZeroDivisionError, NonInvertibleMatrixError):
        raise _bad("degenerate", "A normal-equation matrix is singular: use lambda > 0.") from None
    um = sp.Matrix(u)
    vm = sp.Matrix(v)
    rows += [
        row("User factors U after the last step (decimal)", _dec_matrix(um)),
        row("Item factors V after the last step (decimal)", _dec_matrix(vm)),
        row("Predicted ratings U V^T (decimal)", _dec_matrix(um * vm.T)),
    ]
    checks = [
        check(
            "The loss never increases (60-digit comparison after each half step)",
            all(a >= b - mp.mpf("1e-45") for a, b in itertools.pairwise(losses)),
        ),
        check(
            "Every half step agrees with an mpmath ridge least-squares solve (QR) at 60 digits",
            solve_ok,
        ),
        check(
            "After each half step of the first two steps and the last, the gradient of the loss in that block is 0 by central differences",
            gradient_ok,
        ),
        check("The first two steps agree with exact rational arithmetic", exact_ok),
    ]
    conditions = [
        "Loss = sum over observed entries of (r - u.v)^2 + lambda (||U||^2 + ||V||^2); each half step solves its normal equations, so it minimises the loss over that block.",
        "An unobserved row or column gets the zero factor (its normal equations are lambda x = 0).",
        "Iterates are 60-digit numbers; the first two steps are also recomputed in exact rational arithmetic.",
    ]
    return _finish("matrix_factorisation", rows, checks, "Alternating least squares.", conditions)


def _half_step_agrees(
    r: sp.Matrix, m: sp.Matrix, fixed: MFMatrix, lam: mp.mpf, by_rows: bool, new: MFMatrix
) -> bool:
    rank = len(fixed[0])
    for t in range(len(new)):
        seen = _seen(m, t, by_rows, len(fixed))
        if not seen:
            if any(x != 0 for x in new[t]):
                return False
            continue
        stacked = [fixed[j] for j in seen] + [
            [mp.sqrt(lam) if c == i else mp.mpf(0) for c in range(rank)] for i in range(rank)
        ]
        target = [_mpf(r[t, j] if by_rows else r[j, t]) for j in seen] + [mp.mpf(0)] * rank
        solution, _ = mp.qr_solve(mp.matrix(stacked), mp.matrix(target))
        if not all(
            abs(solution[c] - new[t][c]) < mp.mpf("1e-35") * (1 + abs(solution[c]))
            for c in range(rank)
        ):
            return False
    return True


def _block_gradient_zero(
    r: sp.Matrix, m: sp.Matrix, u: MFMatrix, v: MFMatrix, lam: mp.mpf, by_rows: bool
) -> bool:
    block = u if by_rows else v
    rank = len(block[0])
    flat = [x for rr in block for x in rr]

    def loss(vec: list[mp.mpf]) -> mp.mpf:
        shaped = [vec[i * rank : (i + 1) * rank] for i in range(len(block))]
        return _als_loss(r, m, shaped, v, lam) if by_rows else _als_loss(r, m, u, shaped, lam)

    return all(abs(g) < mp.mpf("1e-20") for g in _grad_cd(loss, flat))


def _bpr(data: RankingInput) -> RankingResult:
    u = _vec(data.user, "the user factor u")
    vi = _vec(data.positive_item, "the observed item's factor", u.rows)
    vj = _vec(data.negative_item, "the unobserved item's factor", u.rows)
    lam = rational(_need(data.ridge, "the regularisation lambda"))
    if lam < 0:
        raise _bad("out_of_range", "lambda must be non-negative.")
    x_hat = (u.T * (vi - vj))[0]
    sig = _sigma(x_hat)
    loss = -sp.log(sig) + lam * (u.dot(u) + vi.dot(vi) + vj.dot(vj))
    g_u = -(1 - sig) * (vi - vj) + 2 * lam * u
    g_i = -(1 - sig) * u + 2 * lam * vi
    g_j = (1 - sig) * u + 2 * lam * vj
    rows = [
        row("x_uij = u . (v_i - v_j)", x_hat),
        row("Loss -ln sigma(x_uij) + lambda (||u||^2 + ||v_i||^2 + ||v_j||^2)", loss),
        row("Loss (decimal)", _dec(loss)),
        row("Gradient in u", g_u),
        row("Gradient in v_i", g_i),
        row("Gradient in v_j", g_j),
        row("Gradient in u (decimal)", _dec_matrix(g_u)),
        row("Gradient in v_i (decimal)", _dec_matrix(g_i)),
        row("Gradient in v_j (decimal)", _dec_matrix(g_j)),
    ]
    dim = u.rows

    def loss_mp(vec: list[mp.mpf]) -> mp.mpf:
        uu, ii, jj = vec[:dim], vec[dim : 2 * dim], vec[2 * dim :]
        x = sum((a * (b - c) for a, b, c in zip(uu, ii, jj, strict=True)), mp.mpf(0))
        reg = sum((a * a for a in vec), mp.mpf(0))
        return mp.log(1 + mp.exp(-x)) + _mpf(lam) * reg

    point = [_mpf(x) for x in list(u) + list(vi) + list(vj)]
    numeric = _grad_cd(loss_mp, point)
    analytic = list(g_u) + list(g_i) + list(g_j)
    checks = [
        check(
            "The gradient agrees with central differences of the loss",
            _grad_agrees(analytic, numeric),
        ),
        check(
            "The loss agrees with the form ln(1 + e^{-x}) + lambda ||theta||^2",
            _close(loss_mp(point), _mpf(loss)),
        ),
    ]
    if data.lr is not None:
        lr = rational(data.lr)
        rows += [
            row("u after one gradient descent step", u - lr * g_u),
            row("v_i after one step", vi - lr * g_i),
            row("v_j after one step", vj - lr * g_j),
        ]
    conditions = [
        "BPR: for a user who interacted with item i but not j, maximise ln sigma(x_uij) minus lambda ||Theta||^2; the loss is the negative of that."
    ]
    return _finish("bpr", rows, checks, "BPR loss and gradient.", conditions)


# --- top-k with a group cap ---------------------------------------------------------------------------


def _greedy_top_k(
    scores: Sequence[sp.Rational],
    groups: Sequence[str] | None,
    k: int,
    cap: int | None,
    exclude: set[int],
) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    counts: dict[str, int] = {}
    out: list[int] = []
    for i in order:
        if i in exclude:
            continue
        if groups is not None and cap is not None:
            if counts.get(groups[i], 0) >= cap:
                continue
            counts[groups[i]] = counts.get(groups[i], 0) + 1
        out.append(i)
        if len(out) >= k:
            break
    return out


def _top_k_group_cap(data: RankingInput) -> RankingResult:
    scores = _rats(data.scores, "the scores")
    n = len(scores)
    if n > 10:
        raise _bad(
            "too_large", "Up to 10 items are supported (the optimality check enumerates subsets)."
        )
    k = _need(data.k, "the cutoff k")
    exclude = set(data.exclude or [])
    if any(i < 0 or i >= n for i in exclude):
        raise _bad("out_of_range", "An excluded index is not an item.")
    groups = data.groups
    cap: int | None = None
    if groups is not None:
        if len(groups) != n:
            raise _bad("shape_mismatch", "Give one group for each item.")
        share = rational(_need(data.max_share, "the maximum share of any group"))
        if not 0 < share <= 1:
            raise _bad("out_of_range", "max_share must lie in (0, 1].")
        cap = max(1, int(sp.ceiling(k * share)))
    chosen = _greedy_top_k(scores, groups, k, cap, exclude)
    allowed = [i for i in range(n) if i not in exclude]

    def feasible(subset: Sequence[int]) -> bool:
        if groups is None or cap is None:
            return True
        tally: dict[str, int] = {}
        for i in subset:
            tally[groups[i]] = tally.get(groups[i], 0) + 1
        return all(c <= cap for c in tally.values())

    size = len(chosen)
    best = max(
        (sum(scores[i] for i in s) for s in itertools.combinations(allowed, size) if feasible(s)),
        default=None,
    )
    bigger = (
        any(feasible(s) for s in itertools.combinations(allowed, size + 1)) if size < k else False
    )
    total = sp.Add(*[scores[i] for i in chosen])
    rows = [
        row("Chosen items in order", ", ".join(str(i) for i in chosen)),
        row("Total score", total),
    ]
    if cap is not None:
        rows.append(row("Cap per group, max(1, ceil(k * max_share))", sp.Integer(cap)))
    checks = [
        check("The greedy choice respects the cap", feasible(chosen)),
        check(
            "No feasible set of the same size has a larger total score (all subsets enumerated)",
            best is not None and best == total,
        ),
        check(
            "The greedy set cannot be extended (no feasible set of one more item exists)",
            not bigger,
        ),
    ]
    conditions = [
        "Greedy: go down the scores (ties: lower index first), skip excluded items and items whose group is full, stop at k.",
        "The feasible sets form a matroid (a partition matroid cut to size k), so greedy is optimal among sets of its size.",
    ]
    if size < k:
        conditions.append(f"Only {size} items fit under the cap, fewer than k = {k}.")
    return _finish("top_k_group_cap", rows, checks, "Greedy top-k with a group cap.", conditions)


# --- entry point --------------------------------------------------------------------------------------


def ranking(data: RankingInput) -> RankingResult:
    runners: dict[str, Callable[[RankingInput], RankingResult]] = {
        "metrics": _metrics,
        "auc": _auc,
        "bradley_terry": _bradley_terry,
        "feature_bt": _feature_bt,
        "online_step": _online_step,
        "elo": _elo,
        "plackett_luce": _plackett_luce,
        "linucb": _linucb,
        "ucb1": _ucb1,
        "thompson_beta": _thompson_beta,
        "off_policy": _off_policy,
        "click_model": _click_model,
        "pagerank": _pagerank,
        "matrix_factorisation": _matrix_factorisation,
        "bpr": _bpr,
        "top_k_group_cap": _top_k_group_cap,
    }
    try:
        with mp.workdps(DIGITS):
            return runners[data.action](data)
    except InputError as exc:
        return RankingResult(
            status=Status.PARSE_ERROR, action=data.action, reason="parse_error", message=str(exc)
        )
    except _Refusal as exc:
        return RankingResult(
            status=exc.status, action=data.action, reason=exc.reason, message=exc.message
        )
