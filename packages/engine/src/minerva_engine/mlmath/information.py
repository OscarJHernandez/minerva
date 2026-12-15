"""Information theory on the user's explicit discrete distributions: entropy, cross-entropy, KL, JS, mutual information.

Probabilities are exact rationals that must sum to exactly 1, and the logarithm base is the user's
(2, e or 10): neither has a default. Every quantity is an exact expression in logarithms of rationals. It
is shown only if an independent summation by mpmath at 60 digits (terms with probability 0 contribute 0)
agrees and the defining identities hold (chain rule, H(p, q) = H(p) + KL(p || q), I = KL of the joint from
the product of its marginals, Gibbs' inequality, bounds). An identity is called exact only when SymPy
reduces its difference to a symbolic zero; otherwise it is "checked numerically".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Grid, Vector
from .common import DIGITS, InputError, all_passed, check, matrix, rational, row

Action = Literal[
    "entropy",
    "cross_entropy",
    "kl",
    "js",
    "mutual_information",
    "relations",
]

Base = Literal["2", "e", "10"]

TOL = mp.mpf("1e-45")


class InformationInput(BaseModel):
    """One action on the user's distributions (exact probabilities) with the user's logarithm base."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "entropy: H(p). cross_entropy: H(p, q). kl: KL(p || q). js: Jensen-Shannon divergence of p and q. "
            "mutual_information: from a joint table, with both marginal and conditional entropies and the chain "
            "rule. relations: H(p, q) = H(p) + KL(p || q) and Gibbs' inequality on p and q, and/or I(X;Y) = "
            "KL(joint || product of marginals) on a joint."
        )
    )
    base: Base | None = Field(
        default=None,
        description="Logarithm base: '2' (bits), 'e' (nats) or '10'. The user's choice: ask, never pick.",
    )
    p: Vector | None = Field(
        default=None,
        description="Probabilities of p, exact (fractions or decimals), summing to exactly 1.",
    )
    q: Vector | None = Field(
        default=None, description="Probabilities of q on the same outcomes, summing to exactly 1."
    )
    joint: Grid | None = Field(
        default=None,
        description="Joint table P(X = row, Y = column), exact, all entries summing to exactly 1.",
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "not_normalised",
    "negative_probability",
    "convention_missing",
    "infinite_divergence",
    "verification_failed",
]


class InformationResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: str, status: Status, reason: Reason, message: str) -> InformationResult:
    return InformationResult(status=status, action=action, reason=reason, message=message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> InformationResult:
    if not all_passed(checks):
        return InformationResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=list(checks),
        )
    return InformationResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=list(checks),
        conditions=conditions or [],
    )


class _Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


# --- reading ---------------------------------------------------------------------------------------------


def _distribution(values: Sequence[str] | None, name: str) -> list[sp.Rational]:
    if values is None:
        raise _Refusal(Status.PARSE_ERROR, "shape_mismatch", f"Give {name}.")
    try:
        probs = [rational(v) for v in values]
    except InputError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    if any(x < 0 for x in probs):
        raise _Refusal(
            Status.PARSE_ERROR, "negative_probability", f"{name} has a negative probability."
        )
    if sum(probs) != 1:
        raise _Refusal(
            Status.PARSE_ERROR,
            "not_normalised",
            f"The entries of {name} sum to {sp.nsimplify(sum(probs))}, not exactly 1.",
        )
    return probs


def _base(base: str | None) -> sp.Expr:
    if base is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Say which logarithm base to use: 2 (bits), e (nats) or 10.",
        )
    return {"2": sp.Integer(2), "e": sp.E, "10": sp.Integer(10)}[base]


def _prime_log(x: sp.Expr) -> sp.Expr:
    """log of a positive rational as a sum of integer multiples of logs of primes (a canonical exact form)."""
    r = sp.Rational(x)
    total = sp.Integer(0)
    for number, sign in ((r.p, 1), (r.q, -1)):
        for prime, power in sp.factorint(number).items():
            total += sign * power * sp.log(prime)
    return total


def _log(base: sp.Expr, x: sp.Expr) -> sp.Expr:
    return _prime_log(x) / sp.log(base)


def _tidy(expr: sp.Expr) -> sp.Expr:
    """Expand logs of rationals and collect them: a sum of rational multiples of logs of primes (over log b)."""
    return sp.expand(expr)


# --- exact quantities ---------------------------------------------------------------------------------


def _entropy(base: sp.Expr, p: Sequence[sp.Rational]) -> sp.Expr:
    return _tidy(-sum((x * _log(base, x) for x in p if x != 0), sp.Integer(0)))


def _cross(base: sp.Expr, p: Sequence[sp.Rational], q: Sequence[sp.Rational]) -> sp.Expr:
    return _tidy(
        -sum((x * _log(base, y) for x, y in zip(p, q, strict=True) if x != 0), sp.Integer(0))
    )


def _kl(base: sp.Expr, p: Sequence[sp.Rational], q: Sequence[sp.Rational]) -> sp.Expr:
    return _tidy(
        sum((x * _log(base, x / y) for x, y in zip(p, q, strict=True) if x != 0), sp.Integer(0))
    )


def _require_finite(p: Sequence[sp.Rational], q: Sequence[sp.Rational], what: str) -> None:
    if any(x > 0 and y == 0 for x, y in zip(p, q, strict=True)):
        raise _Refusal(
            Status.UNSUPPORTED,
            "infinite_divergence",
            f"{what} is +infinity: q is 0 at an outcome where p is positive (p is not absolutely continuous with respect to q).",
        )


def _pair(data: InformationInput) -> tuple[list[sp.Rational], list[sp.Rational]]:
    p = _distribution(data.p, "p")
    q = _distribution(data.q, "q")
    if len(p) != len(q):
        raise _Refusal(
            Status.PARSE_ERROR, "shape_mismatch", "p and q must have the same number of outcomes."
        )
    return p, q


# --- independent mpmath at 60 digits ----------------------------------------------------------------


def _mpf(x: sp.Expr) -> mp.mpf:
    return mp.mpf(str(sp.N(x, DIGITS + 15)))


def _mp_log(base: str, x: mp.mpf) -> mp.mpf:
    if base == "e":
        return mp.log(x)
    return mp.log(x) / mp.log(mp.mpf(10 if base == "10" else 2))


def _mp_probs(p: Sequence[sp.Rational]) -> list[mp.mpf]:
    return [mp.mpf(x.p) / mp.mpf(x.q) for x in p]


def _mp_entropy(base: str, p: Sequence[mp.mpf]) -> mp.mpf:
    return -mp.fsum(x * _mp_log(base, x) for x in p if x != 0)


def _mp_cross(base: str, p: Sequence[mp.mpf], q: Sequence[mp.mpf]) -> mp.mpf:
    return -mp.fsum(x * _mp_log(base, y) for x, y in zip(p, q, strict=True) if x != 0)


def _mp_kl(base: str, p: Sequence[mp.mpf], q: Sequence[mp.mpf]) -> mp.mpf:
    return mp.fsum(x * _mp_log(base, x / y) for x, y in zip(p, q, strict=True) if x != 0)


def _mp_cond_entropy(base: str, table: Sequence[Sequence[mp.mpf]], by_row: bool) -> mp.mpf:
    """H(second | first) summed from the conditional distributions, rows (X given) or columns (Y given)."""
    lines = [list(r_) for r_ in table] if by_row else [list(c) for c in zip(*table, strict=True)]
    total = mp.mpf(0)
    for line in lines:
        weight = mp.fsum(line)
        if weight != 0:
            total += weight * _mp_entropy(base, [v / weight for v in line])
    return total


def _agree(exact: sp.Expr, numeric: mp.mpf) -> bool:
    return bool(abs(_mpf(exact) - numeric) <= TOL * (1 + abs(numeric)))


def _identity(
    name: str, left: sp.Expr, right: sp.Expr, numeric_left: mp.mpf, numeric_right: mp.mpf
) -> FieldToolCheck:
    """An identity: 'exactly' when SymPy reduces the difference to zero, else 'checked numerically'."""
    exact = _tidy(left - right) == 0
    numeric = (
        abs(numeric_left - numeric_right) <= TOL * (1 + abs(numeric_left))
        and _agree(left, numeric_left)
        and _agree(right, numeric_right)
    )
    return check(
        f"{name} ({'exactly' if exact else 'checked numerically at 60 digits'})", bool(numeric)
    )


# --- actions ------------------------------------------------------------------------------------------


def _entropy_action(base_name: str, base: sp.Expr, p: list[sp.Rational]) -> InformationResult:
    with mp.workdps(DIGITS + 20):
        h = _entropy(base, p)
        probs = _mp_probs(p)
        numeric = _mp_entropy(base_name, probs)
        upper = _mp_log(base_name, mp.mpf(len(p)))
        uniform = all(x == sp.Rational(1, len(p)) for x in p)
        checks = [
            check(
                "Independent mpmath summation of -sum p log p at 60 digits agrees",
                _agree(h, numeric),
            ),
            check("0 <= H(p) <= log n (checked numerically)", bool(-TOL <= numeric <= upper + TOL)),
            check(
                "H(p) = log n exactly for the uniform distribution and is strictly smaller otherwise",
                bool((abs(numeric - upper) <= TOL) == uniform),
            ),
        ]
        rows = [
            row(f"Entropy H(p) in base {base_name}", h),
            row("H(p) as a decimal", sp.N(h, 30)),
            row("Maximum possible, log n", _log(base, sp.Integer(len(p)))),
        ]
    conditions = [
        "Terms with p_i = 0 contribute 0 (the limit of x log x)."
        + (
            " p is uniform, so H(p) = log n, the maximum."
            if uniform
            else " p is not uniform, so H(p) < log n."
        )
    ]
    return _finish("entropy", rows, checks, "Shannon entropy of p.", conditions)


def _cross_action(
    base_name: str, base: sp.Expr, p: list[sp.Rational], q: list[sp.Rational]
) -> InformationResult:
    _require_finite(p, q, "The cross-entropy H(p, q)")
    with mp.workdps(DIGITS + 20):
        hpq = _cross(base, p, q)
        hp = _entropy(base, p)
        kl = _kl(base, p, q)
        mpp, mpq = _mp_probs(p), _mp_probs(q)
        n_cross = _mp_cross(base_name, mpp, mpq)
        checks = [
            check(
                "Independent mpmath summation of -sum p log q at 60 digits agrees",
                _agree(hpq, n_cross),
            ),
            _identity(
                "H(p, q) = H(p) + KL(p || q)",
                hpq,
                hp + kl,
                n_cross,
                _mp_entropy(base_name, mpp) + _mp_kl(base_name, mpp, mpq),
            ),
            check(
                "H(p, q) >= H(p) (Gibbs' inequality, checked numerically)",
                bool(n_cross >= _mp_entropy(base_name, mpp) - TOL),
            ),
        ]
        rows = [
            row(f"Cross-entropy H(p, q) in base {base_name}", hpq),
            row("H(p, q) as a decimal", sp.N(hpq, 30)),
            row("Entropy H(p)", hp),
            row("Excess KL(p || q) = H(p, q) - H(p)", kl),
        ]
    return _finish(
        "cross_entropy",
        rows,
        checks,
        "Cross-entropy of q relative to p.",
        [
            "Cross-entropy is not symmetric: H(p, q) is the expected code length when outcomes follow p and the code is built for q."
        ],
    )


def _kl_action(
    base_name: str, base: sp.Expr, p: list[sp.Rational], q: list[sp.Rational]
) -> InformationResult:
    _require_finite(p, q, "KL(p || q)")
    with mp.workdps(DIGITS + 20):
        kl = _kl(base, p, q)
        mpp, mpq = _mp_probs(p), _mp_probs(q)
        numeric = _mp_kl(base_name, mpp, mpq)
        same = p == q
        l1 = mp.fsum(abs(x - y) for x, y in zip(mpp, mpq, strict=True))
        nats = numeric * (mp.log(mp.mpf(10 if base_name == "10" else 2)) if base_name != "e" else 1)
        checks = [
            check(
                "Independent mpmath summation of sum p log(p/q) at 60 digits agrees",
                _agree(kl, numeric),
            ),
            check(
                "Gibbs' inequality KL >= 0, with equality exactly when p = q (checked numerically)",
                bool(numeric >= -TOL and (abs(numeric) <= TOL) == same),
            ),
            check(
                "Pinsker's inequality KL (in nats) >= half of the squared L1 distance holds (checked numerically)",
                bool(nats + TOL >= l1 * l1 / 2),
            ),
            _identity(
                "KL(p || q) = H(p, q) - H(p)",
                kl,
                _cross(base, p, q) - _entropy(base, p),
                numeric,
                _mp_cross(base_name, mpp, mpq) - _mp_entropy(base_name, mpp),
            ),
        ]
        rows = [row(f"KL(p || q) in base {base_name}", kl), row("KL as a decimal", sp.N(kl, 30))]
        reverse_infinite = any(y > 0 and x == 0 for x, y in zip(p, q, strict=True))
        if not reverse_infinite:
            reverse = _kl(base, q, p)
            checks.append(
                check(
                    "The reverse divergence KL(q || p) agrees with an independent mpmath sum at 60 digits",
                    _agree(reverse, _mp_kl(base_name, mpq, mpp)),
                )
            )
            rows.append(row("KL(q || p), the other direction", reverse))
        else:
            rows.append(row("KL(q || p), the other direction", "+\\infty"))
    return _finish(
        "kl",
        rows,
        checks,
        "Kullback-Leibler divergence of p from q.",
        ["KL is not symmetric and is not a distance."]
        + (
            ["KL(q || p) is +infinity because p is 0 where q is positive."]
            if reverse_infinite
            else []
        ),
    )


def _js_action(
    base_name: str, base: sp.Expr, p: list[sp.Rational], q: list[sp.Rational]
) -> InformationResult:
    m = [(x + y) / 2 for x, y in zip(p, q, strict=True)]
    with mp.workdps(DIGITS + 20):
        js = _tidy((_kl(base, p, m) + _kl(base, q, m)) / 2)
        mpp, mpq, mpm = _mp_probs(p), _mp_probs(q), _mp_probs(m)
        numeric = (_mp_kl(base_name, mpp, mpm) + _mp_kl(base_name, mpq, mpm)) / 2
        swapped = (_mp_kl(base_name, mpq, mpm) + _mp_kl(base_name, mpp, mpm)) / 2
        bound = _mp_log(base_name, mp.mpf(2))
        checks = [
            check(
                "Independent mpmath evaluation of (KL(p||m) + KL(q||m))/2 at 60 digits agrees",
                _agree(js, numeric),
            ),
            _identity(
                "JS(p, q) = H(m) - (H(p) + H(q))/2 for the mixture m",
                js,
                _entropy(base, m) - (_entropy(base, p) + _entropy(base, q)) / 2,
                numeric,
                _mp_entropy(base_name, mpm)
                - (_mp_entropy(base_name, mpp) + _mp_entropy(base_name, mpq)) / 2,
            ),
            check(
                "JS is symmetric: swapping p and q gives the same value",
                bool(abs(numeric - swapped) <= TOL),
            ),
            check("0 <= JS <= log 2 (checked numerically)", bool(-TOL <= numeric <= bound + TOL)),
        ]
        rows = [
            row("Mixture m = (p + q)/2", sp.Matrix([m])),
            row(f"Jensen-Shannon divergence in base {base_name}", js),
            row("JS as a decimal", sp.N(js, 30)),
            row("Upper bound log 2", _log(base, sp.Integer(2))),
        ]
    return _finish(
        "js",
        rows,
        checks,
        "Jensen-Shannon divergence of p and q.",
        [
            "JS is symmetric and always finite; its square root is a metric (a theorem, not checked here)."
        ],
    )


def _joint(data: InformationInput) -> sp.Matrix:
    if data.joint is None:
        raise _Refusal(Status.PARSE_ERROR, "shape_mismatch", "Give the joint table.")
    try:
        table = matrix(data.joint, "the joint table")
    except InputError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    if any(x < 0 for x in table):
        raise _Refusal(
            Status.PARSE_ERROR,
            "negative_probability",
            "The joint table has a negative probability.",
        )
    if sum(table) != 1:
        raise _Refusal(
            Status.PARSE_ERROR,
            "not_normalised",
            f"The entries of the joint table sum to {sp.nsimplify(sum(table))}, not exactly 1.",
        )
    return table


def _joint_quantities(
    base: sp.Expr, table: sp.Matrix
) -> tuple[list[sp.Rational], list[sp.Rational], sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    px = [sum(table[i, :]) for i in range(table.rows)]
    py = [sum(table[:, j]) for j in range(table.cols)]
    hx = _entropy(base, px)
    hy = _entropy(base, py)
    hxy = _entropy(base, list(table))
    # conditional entropies computed directly from the conditional distributions, not by subtraction
    hy_given_x = _tidy(
        sum(
            (
                px[i] * _entropy(base, [table[i, j] / px[i] for j in range(table.cols)])
                for i in range(table.rows)
                if px[i] != 0
            ),
            sp.Integer(0),
        )
    )
    hx_given_y = _tidy(
        sum(
            (
                py[j] * _entropy(base, [table[i, j] / py[j] for i in range(table.rows)])
                for j in range(table.cols)
                if py[j] != 0
            ),
            sp.Integer(0),
        )
    )
    return px, py, hx, hy, hxy, hy_given_x, hx_given_y


def _mi_action(base_name: str, base: sp.Expr, table: sp.Matrix) -> InformationResult:
    px, py, hx, hy, hxy, hy_x, hx_y = _joint_quantities(base, table)
    mi = _tidy(hx + hy - hxy)
    with mp.workdps(DIGITS + 20):
        mt = [
            [mp.mpf(table[i, j].p) / mp.mpf(table[i, j].q) for j in range(table.cols)]
            for i in range(table.rows)
        ]
        mpx, mpy = _mp_probs(px), _mp_probs(py)
        flat = [v for r_ in mt for v in r_]
        n_hx, n_hy, n_hxy = (
            _mp_entropy(base_name, mpx),
            _mp_entropy(base_name, mpy),
            _mp_entropy(base_name, flat),
        )
        n_mi_kl = mp.fsum(
            mt[i][j] * _mp_log(base_name, mt[i][j] / (mpx[i] * mpy[j]))
            for i in range(table.rows)
            for j in range(table.cols)
            if mt[i][j] != 0
        )
        n_hy_x = _mp_cond_entropy(base_name, mt, True)
        n_hx_y = _mp_cond_entropy(base_name, mt, False)
        checks = [
            check(
                "Independent mpmath summation of sum p(x,y) log(p(x,y)/(p(x) p(y))) at 60 digits equals I(X;Y)",
                _agree(mi, n_mi_kl),
            ),
            _identity(
                "Chain rule H(X, Y) = H(X) + H(Y | X), with H(Y | X) computed from the conditional distributions",
                hxy,
                hx + hy_x,
                n_hxy,
                n_hx + n_hy_x,
            ),
            _identity("Chain rule H(X, Y) = H(Y) + H(X | Y)", hxy, hy + hx_y, n_hxy, n_hy + n_hx_y),
            _identity("I(X;Y) = H(X) - H(X | Y)", mi, hx - hx_y, n_mi_kl, n_hx - n_hx_y),
            _identity("I(X;Y) = H(Y) - H(Y | X)", mi, hy - hy_x, n_mi_kl, n_hy - n_hy_x),
            check(
                "0 <= I(X;Y) <= min(H(X), H(Y)) (checked numerically)",
                bool(-TOL <= n_mi_kl <= min(n_hx, n_hy) + TOL),
            ),
            check(
                "Conditioning cannot increase entropy: H(Y | X) <= H(Y) and H(X | Y) <= H(X) (checked numerically)",
                bool(n_hy_x <= n_hy + TOL and n_hx_y <= n_hx + TOL),
            ),
        ]
        independent = all(
            table[i, j] == px[i] * py[j] for i in range(table.rows) for j in range(table.cols)
        )
        checks.append(
            check(
                "I(X;Y) = 0 exactly when X and Y are independent (the table is the product of its marginals)",
                bool((abs(n_mi_kl) <= TOL) == independent),
            )
        )
        rows = [
            row("Marginal P(X)", sp.Matrix([px])),
            row("Marginal P(Y)", sp.Matrix([py])),
            row(f"H(X) in base {base_name}", hx),
            row(f"H(Y) in base {base_name}", hy),
            row("Joint entropy H(X, Y)", hxy),
            row("Conditional entropy H(Y | X)", hy_x),
            row("Conditional entropy H(X | Y)", hx_y),
            row("Mutual information I(X;Y) = H(X) + H(Y) - H(X, Y)", mi),
            row("I(X;Y) as a decimal", sp.N(mi, 30)),
        ]
    return _finish(
        "mutual_information",
        rows,
        checks,
        "Mutual information and the entropies of a joint table.",
        ["X and Y are independent." if independent else "X and Y are dependent: I(X;Y) > 0."],
    )


def _relations_action(data: InformationInput, base_name: str, base: sp.Expr) -> InformationResult:
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    conditions: list[str] = []
    if data.p is None and data.q is None and data.joint is None:
        raise _Refusal(
            Status.PARSE_ERROR, "shape_mismatch", "Give p and q, a joint table, or both."
        )
    with mp.workdps(DIGITS + 20):
        if data.p is not None or data.q is not None:
            p, q = _pair(data)
            _require_finite(p, q, "KL(p || q)")
            hpq, hp, kl = _cross(base, p, q), _entropy(base, p), _kl(base, p, q)
            mpp, mpq = _mp_probs(p), _mp_probs(q)
            n_hpq, n_hp, n_kl = (
                _mp_cross(base_name, mpp, mpq),
                _mp_entropy(base_name, mpp),
                _mp_kl(base_name, mpp, mpq),
            )
            rows += [
                row("H(p, q)", hpq),
                row("H(p)", hp),
                row("KL(p || q)", kl),
                row("H(p) + KL(p || q)", _tidy(hp + kl)),
            ]
            checks += [
                _identity("H(p, q) = H(p) + KL(p || q)", hpq, hp + kl, n_hpq, n_hp + n_kl),
                check(
                    "Gibbs' inequality KL(p || q) >= 0, equal to 0 exactly when p = q (checked numerically)",
                    bool(n_kl >= -TOL and (abs(n_kl) <= TOL) == (p == q)),
                ),
                check(
                    "Independent mpmath sums reproduce H(p, q), H(p) and KL at 60 digits",
                    _agree(hpq, n_hpq) and _agree(hp, n_hp) and _agree(kl, n_kl),
                ),
            ]
            conditions.append(
                "Minimising the cross-entropy over q is the same as minimising KL(p || q), because H(p) does not depend on q."
            )
        if data.joint is not None:
            table = _joint(data)
            px, py, hx, hy, hxy, hy_x, _ = _joint_quantities(base, table)
            mi = _tidy(hx + hy - hxy)
            kl_joint = _tidy(
                sum(
                    (
                        table[i, j] * _log(base, table[i, j] / (px[i] * py[j]))
                        for i in range(table.rows)
                        for j in range(table.cols)
                        if table[i, j] != 0
                    ),
                    sp.Integer(0),
                )
            )
            mt = [
                [mp.mpf(table[i, j].p) / mp.mpf(table[i, j].q) for j in range(table.cols)]
                for i in range(table.rows)
            ]
            mpx, mpy = _mp_probs(px), _mp_probs(py)
            n_kl_joint = mp.fsum(
                mt[i][j] * _mp_log(base_name, mt[i][j] / (mpx[i] * mpy[j]))
                for i in range(table.rows)
                for j in range(table.cols)
                if mt[i][j] != 0
            )
            n_mi = (
                _mp_entropy(base_name, mpx)
                + _mp_entropy(base_name, mpy)
                - _mp_entropy(base_name, [v for r_ in mt for v in r_])
            )
            rows += [
                row("I(X;Y) = H(X) + H(Y) - H(X, Y)", mi),
                row("KL(P(X, Y) || P(X) P(Y))", kl_joint),
                row("Chain rule: H(X) + H(Y | X)", _tidy(hx + hy_x)),
                row("H(X, Y)", hxy),
            ]
            checks += [
                _identity("I(X;Y) = KL(P(X, Y) || P(X) P(Y))", mi, kl_joint, n_mi, n_kl_joint),
                _identity(
                    "Chain rule H(X, Y) = H(X) + H(Y | X)",
                    hxy,
                    hx + hy_x,
                    _mp_entropy(base_name, [v for r_ in mt for v in r_]),
                    _mp_entropy(base_name, mpx) + _mp_cond_entropy(base_name, mt, True),
                ),
                check("I(X;Y) >= 0 (checked numerically)", bool(n_kl_joint >= -TOL)),
            ]
    return _finish(
        "relations",
        rows,
        checks,
        "Relations between the information quantities on the given numbers.",
        conditions,
    )


def information_theory(data: InformationInput) -> InformationResult:
    action = data.action
    try:
        base = _base(data.base)
        base_name = str(data.base)
        if action == "entropy":
            return _entropy_action(base_name, base, _distribution(data.p, "p"))
        if action == "cross_entropy":
            p, q = _pair(data)
            return _cross_action(base_name, base, p, q)
        if action == "kl":
            p, q = _pair(data)
            return _kl_action(base_name, base, p, q)
        if action == "js":
            p, q = _pair(data)
            return _js_action(base_name, base, p, q)
        if action == "mutual_information":
            return _mi_action(base_name, base, _joint(data))
        return _relations_action(data, base_name, base)
    except _Refusal as refusal:
        return _refuse(action, refusal.status, refusal.reason, refusal.message)
