"""Optimisation on the user's explicit objective and numbers: convexity, stationary points, Lagrange and KKT, duality, gradient descent and Newton.

The objective is text syntax in at most four declared real variables, read by the engine's own parser
(never evaluated as code). Every number (point, box, step size, quadratic-program data) is the user's and
is read exactly. The main route is exact (SymPy). A result is shown only if checks that do not reuse it
agree: central differences of the ORIGINAL objective at 100 working digits (mpmath, after lambdify), exact
residuals, a second algorithm where one exists (Sturm root counting, a matrix power, an SLSQP solve), and
the defining identities. A check that fails withholds every row.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Sequence
from typing import Literal

import mpmath as mp
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize

from ..errors import MinervaMathError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Limits, Status
from ..stats.finite_numeric import Entry, Grid, Vector
from ..textparse import parse_text
from .common import InputError, all_passed, check, matrix, rational, row

Action = Literal[
    "convexity",
    "stationary",
    "lagrange",
    "kkt",
    "dual",
    "gradient_descent",
    "newton",
]

MAX_VARS = 4
MAX_CONSTRAINTS = 3
MAX_STEPS = 50
MAX_QP_CONSTRAINTS = 6
MAX_GRADIENT_DEGREE = 6
RATIONAL_DIGIT_CAP = 1500
WORK_DIGITS = 100
REL_TOL = mp.mpf("1e-25")

LOG_MERGE = (
    20  # with a larger number in it, an expression keeps its logarithms apart (`_simplified`)
)
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,11}$")
_RESERVED = frozenset(
    {"E", "I", "pi", "oo", "nan", "zoo", "sin", "cos", "tan", "exp", "log", "ln", "sqrt", "Abs"}
)


class OptimisationInput(BaseModel):
    """One action on the user's objective (text syntax) or on the user's quadratic program."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "convexity: Hessian of the objective and whether it is positive semidefinite at the user's point or on "
            "the user's box. stationary: solve grad f = 0 and classify each point by the Hessian. lagrange: "
            "equality-constrained stationarity with multipliers. kkt: equalities and inequalities g <= 0, every "
            "active set, primal and dual feasibility, complementary slackness. dual: quadratic program "
            "min 1/2 x^T Q x + c^T x subject to A x <= b (or = b): dual function, both optima, duality gap. "
            "gradient_descent / newton: the iterates from the user's start for the user's number of steps."
        )
    )
    objective: str | None = Field(
        default=None,
        max_length=500,
        description="f(x) in text syntax with * for products and ** or ^ for powers, e.g. x**2 + 3*x*y + exp(y). Not for dual.",
    )
    variables: list[str] | None = Field(
        default=None,
        max_length=MAX_VARS,
        description="The names of the real variables, in the order of `point` and of the answers.",
    )
    point: Vector | None = Field(
        default=None,
        description="The point (one number per variable): where convexity is read, or the start of the iteration.",
    )
    box: Grid | None = Field(
        default=None,
        description="convexity on a box: one row [lower, upper] per variable. The user's box; never invented.",
    )
    sense: Literal["min", "max"] | None = Field(
        default=None, description="lagrange, kkt: minimise or maximise f. The user's choice: ask."
    )
    equalities: list[str] | None = Field(
        default=None,
        max_length=MAX_CONSTRAINTS,
        description="Constraints h(x) = 0: the expression h, or 'lhs = rhs'.",
    )
    inequalities: list[str] | None = Field(
        default=None,
        max_length=MAX_CONSTRAINTS,
        description="Constraints g(x) <= 0: the expression g, or 'lhs <= rhs' or 'lhs >= rhs'.",
    )
    steps: int | None = Field(
        default=None,
        ge=1,
        le=MAX_STEPS,
        description="gradient_descent / newton: how many iterations (at most 50). The user's number.",
    )
    step_size: Entry | None = Field(
        default=None, description="gradient_descent: the step size eta. The user's number: ask."
    )
    q: Grid | None = Field(default=None, description="dual: the symmetric positive definite Q.")
    c: Vector | None = Field(default=None, description="dual: the linear term c.")
    a: Grid | None = Field(default=None, description="dual: the constraint matrix A.")
    b: Vector | None = Field(default=None, description="dual: the right-hand side b.")
    constraint_kind: Literal["inequality", "equality"] | None = Field(
        default=None, description="dual: A x <= b or A x = b. The user's problem: ask."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "convention_missing",
    "undefined_at_point",
    "not_isolated",
    "no_closed_form",
    "not_positive_definite",
    "not_symmetric",
    "infeasible",
    "singular_hessian",
    "rank_deficient",
    "degenerate",
    "unsupported_expression",
    "verification_failed",
    "resource_limit",
]


class OptimisationResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _some[T](value: T | None) -> T:
    if value is None:  # pragma: no cover - guards a branch the caller already established
        raise _Refusal(Status.INTERNAL_ERROR, "degenerate", "An internal value was missing.")
    return value


class _Undefined(Exception):
    """An expression has no finite real value where it was evaluated."""


class _Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


def _refuse(action: str, status: Status, reason: Reason, message: str) -> OptimisationResult:
    return OptimisationResult(status=status, action=action, reason=reason, message=message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> OptimisationResult:
    if not all_passed(checks):
        return OptimisationResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=list(checks),
        )
    return OptimisationResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=list(checks),
        conditions=conditions or [],
    )


# --- reading the user's text -------------------------------------------------------------------------


def _symbols(names: list[str] | None) -> list[sp.Symbol]:
    if not names:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Name the variables (at most four), in the order the point and the answers use.",
        )
    if len(set(names)) != len(names):
        raise _Refusal(Status.PARSE_ERROR, "parse_error", "A variable name is repeated.")
    for name in names:
        if not _NAME.fullmatch(name) or name in _RESERVED or name.startswith(("lambda_", "mu_")):
            raise _Refusal(
                Status.PARSE_ERROR,
                "parse_error",
                f"'{name}' cannot be a variable name (use letters, digits and underscores, starting with a letter; not a constant or function name).",
            )
    return [sp.Symbol(name, real=True) for name in names]


def _read(text: str, syms: list[sp.Symbol], what: str) -> sp.Expr:
    try:
        expr = parse_text(text, {s.name: ["real"] for s in syms}, Limits())
    except MinervaMathError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", f"{what}: {exc}") from exc
    by_name = {s.name: s for s in syms}
    extra = sorted({s.name for s in expr.free_symbols} - set(by_name))
    if extra:
        raise _Refusal(
            Status.PARSE_ERROR,
            "parse_error",
            f"{what} uses {', '.join(extra)}, which is not among the declared variables. Every constant must be a number.",
        )
    if expr.has(sp.DiracDelta, sp.Heaviside, sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise _Refusal(
            Status.UNSUPPORTED, "unsupported_expression", f"{what} is not an ordinary function."
        )
    expr = expr.xreplace({s: by_name[s.name] for s in expr.free_symbols})
    if not isinstance(expr, sp.Expr):  # pragma: no cover
        raise _Refusal(Status.PARSE_ERROR, "parse_error", f"{what} is not an expression.")
    return expr


def _relation(text: str, kind: Literal["eq", "le"]) -> tuple[str, str] | None:
    """Split 'lhs = rhs' / 'lhs <= rhs' / 'lhs >= rhs' into (left, right) of `left - right`."""
    if kind == "le":
        if "<=" in text:
            left, right = text.split("<=", 1)
            return left, right
        if ">=" in text:
            left, right = text.split(">=", 1)
            return right, left
        return None
    if "=" in text and not any(op in text for op in ("<=", ">=", "==")):
        left, right = text.split("=", 1)
        return left, right
    return None


def _constraint(text: str, kind: Literal["eq", "le"], syms: list[sp.Symbol], what: str) -> sp.Expr:
    parts = _relation(text, kind)
    if parts is None:
        return _read(text, syms, what)
    return _read(parts[0], syms, what) - _read(parts[1], syms, what)


def _point(
    values: Sequence[str] | None, syms: list[sp.Symbol], what: str = "the point"
) -> dict[sp.Symbol, sp.Rational]:
    if values is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            f"Give {what} (one number per variable).",
        )
    if len(values) != len(syms):
        raise _Refusal(
            Status.PARSE_ERROR,
            "shape_mismatch",
            f"{what} needs {len(syms)} numbers, one per variable.",
        )
    try:
        return {s: rational(v) for s, v in zip(syms, values, strict=True)}
    except InputError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc


# --- exact helpers -------------------------------------------------------------------------------------


def _sign(value: sp.Expr) -> int | None:
    """-1, 0 or 1 when decidable (exact zero, or nonzero at 80 digits), else None."""
    if value == 0:
        return 0
    approx = sp.N(value, 80)
    if not approx.is_number or approx.has(sp.nan, sp.zoo):
        return None
    re_part = sp.re(approx)
    if abs(sp.im(approx)) > sp.Float("1e-60"):
        return None
    if abs(re_part) > sp.Float("1e-40"):
        return 1 if re_part > 0 else -1
    return 0 if sp.simplify(value) == 0 else None


def _definiteness(h: sp.Matrix) -> str | None:
    """pd, nd, psd, nsd, zero or indef from the signs of the principal minors; None when one is undecided."""
    n = h.rows
    minors: dict[int, list[int]] = {}
    for k in range(1, n + 1):
        signs: list[int] = []
        for idx in itertools.combinations(range(n), k):
            s = _sign(sp.simplify(h.extract(list(idx), list(idx)).det()))
            if s is None:
                return None
            signs.append(s)
        minors[k] = signs
    leading = [_sign(sp.simplify(h[:k, :k].det())) for k in range(1, n + 1)]
    if all(s == 1 for s in leading):
        return "pd"
    if all(s == (1 if k % 2 == 0 else -1) for k, s in zip(range(1, n + 1), leading, strict=True)):
        return "nd"
    psd = all(s >= 0 for signs in minors.values() for s in signs)
    nsd = all(s * (-1) ** k >= 0 for k, signs in minors.items() for s in signs)
    if psd and nsd:
        return "zero"
    if psd:
        return "psd"
    if nsd:
        return "nsd"
    return "indef"


_CLASS_WORDS = {
    "pd": "positive definite",
    "nd": "negative definite",
    "psd": "positive semidefinite and singular",
    "nsd": "negative semidefinite and singular",
    "zero": "the zero matrix",
    "indef": "indefinite",
}


def _is_real_number(v: sp.Expr) -> bool:
    if not v.is_number:
        return False
    approx = sp.N(v, 80)
    return bool(not approx.has(sp.nan, sp.zoo) and abs(sp.im(approx)) < sp.Float("1e-60"))


def _gradient(f: sp.Expr, syms: list[sp.Symbol]) -> list[sp.Expr]:
    return [sp.diff(f, s) for s in syms]


def _hessian(f: sp.Expr, syms: list[sp.Symbol]) -> sp.Matrix:
    return sp.hessian(f, syms)


def _at(expr: sp.Basic, point: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    value = expr.subs(point)
    if value.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or not _is_real_number(value):
        raise _Undefined
    return value if value.is_Rational else _simplified(value)


def _simplified(value: sp.Expr) -> sp.Expr:
    """`simplify` without its merging of logarithms when a number in the expression is large: it writes
    `7000 log(p)` as `log(p**7000)`, whose integer has thousands of digits and cannot be printed."""
    logs = value.atoms(sp.log)
    if not logs or max((abs(int(n.p)) for n in value.atoms(sp.Rational)), default=0) <= LOG_MERGE:
        return sp.simplify(value)
    names = {term: sp.Dummy(real=True) for term in logs}
    back = {name: sp.log(sp.simplify(term.args[0])) for term, name in names.items()}
    return sp.simplify(value.xreplace(names)).xreplace(back)


def _matrix_at(m: sp.Matrix, point: dict[sp.Symbol, sp.Expr]) -> sp.Matrix:
    return sp.Matrix(
        m.rows, m.cols, [_at(m[i, j], point) for i in range(m.rows) for j in range(m.cols)]
    )


# --- independent numerics (mpmath at 100 digits) -----------------------------------------------------


class _Num:
    """A SymPy expression compiled to mpmath, evaluated at mpf points; raises _Undefined off its domain."""

    def __init__(self, expr: sp.Expr, syms: list[sp.Symbol]) -> None:
        self._fn = sp.lambdify(syms, expr, modules="mpmath")

    def __call__(self, xs: Sequence[mp.mpf]) -> mp.mpf:
        try:
            value = mp.mpmathify(self._fn(*xs))
        except (ZeroDivisionError, ValueError, TypeError, OverflowError) as exc:
            raise _Undefined from exc
        if isinstance(value, mp.mpc):
            if abs(value.imag) > mp.mpf("1e-60") * (1 + abs(value.real)):
                raise _Undefined
            value = value.real
        if not mp.isfinite(value):
            raise _Undefined
        return mp.mpf(value)


def _mpv(x: sp.Expr) -> mp.mpf:
    return mp.mpf(str(sp.N(sp.re(x), WORK_DIGITS + 10)))


def _step() -> mp.mpf:
    return mp.mpf("1e-20")


def _num_grad(fn: Callable[[Sequence[mp.mpf]], mp.mpf], xs: Sequence[mp.mpf]) -> list[mp.mpf]:
    h = _step()
    out = []
    for i in range(len(xs)):
        plus, minus = list(xs), list(xs)
        plus[i] += h
        minus[i] -= h
        out.append((fn(plus) - fn(minus)) / (2 * h))
    return out


def _num_hess(fn: Callable[[Sequence[mp.mpf]], mp.mpf], xs: Sequence[mp.mpf]) -> mp.matrix:
    h = _step()
    n = len(xs)
    result = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            pp, pm, mp_, mm = list(xs), list(xs), list(xs), list(xs)
            pp[i] += h
            pp[j] += h
            pm[i] += h
            pm[j] -= h
            mp_[i] -= h
            mp_[j] += h
            mm[i] -= h
            mm[j] -= h
            result[i, j] = (fn(pp) - fn(pm) - fn(mp_) + fn(mm)) / (4 * h * h)
    return result


def _close(a: mp.mpf, b: mp.mpf) -> bool:
    return bool(abs(a - b) <= REL_TOL * (1 + max(abs(a), abs(b))))


def _numeric_class(hess: mp.matrix) -> str:
    n = hess.rows
    sym = (hess + hess.T) / 2
    values = mp.eigsy(sym, eigvals_only=True)
    tol = mp.mpf("1e-20") * (1 + max(abs(v) for v in values))
    pos = sum(1 for v in values if v > tol)
    neg = sum(1 for v in values if v < -tol)
    zero = n - pos - neg
    if pos == n:
        return "pd"
    if neg == n:
        return "nd"
    if zero == n:
        return "zero"
    if pos and neg:
        return "indef"
    return "psd" if pos else "nsd"


def _point_mp(point: dict[sp.Symbol, sp.Expr], syms: list[sp.Symbol]) -> list[mp.mpf]:
    return [_mpv(point[s]) for s in syms]


# --- convexity -------------------------------------------------------------------------------------------


def _convexity(f: sp.Expr, syms: list[sp.Symbol], data: OptimisationInput) -> OptimisationResult:
    hess = _hessian(f, syms)
    constant = not hess.free_symbols
    rows = [row("Hessian of f", hess)]
    conditions: list[str] = []
    checks: list[FieldToolCheck] = []
    witness: dict[sp.Symbol, sp.Expr]
    if data.box is not None:
        if len(data.box) != len(syms) or any(len(r) != 2 for r in data.box):
            raise _Refusal(
                Status.PARSE_ERROR,
                "shape_mismatch",
                f"The box needs one row [lower, upper] for each of the {len(syms)} variables.",
            )
        try:
            bounds = [(rational(r[0]), rational(r[1])) for r in data.box]
        except InputError as exc:
            raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
        if any(lo >= hi for lo, hi in bounds):
            raise _Refusal(Status.PARSE_ERROR, "parse_error", "Each box row needs lower < upper.")
        centre = {s: (lo + hi) / 2 for s, (lo, hi) in zip(syms, bounds, strict=True)}
        samples = [
            dict(zip(syms, corner, strict=True))
            for corner in itertools.product(*[(lo, hi) for lo, hi in bounds])
        ]
        samples.append(centre)
        witness = centre
        verdicts: list[tuple[dict[sp.Symbol, sp.Expr], str | None]] = []
        for pt in samples:
            try:
                verdicts.append((pt, _definiteness(_matrix_at(hess, pt))))
            except _Undefined:
                raise _Refusal(
                    Status.UNSUPPORTED,
                    "undefined_at_point",
                    "The Hessian is not defined at a corner or the centre of the box.",
                ) from None
        if any(v is None for _, v in verdicts):
            raise _Refusal(
                Status.UNSUPPORTED,
                "no_closed_form",
                "A sign of the Hessian could not be decided exactly.",
            )
        bad = [(pt, v) for pt, v in verdicts if v in ("nd", "nsd", "indef")]
        if constant:
            klass = verdicts[0][1]
            klass = _some(klass)
            if bad:
                conditions.append(
                    f"The Hessian is constant and {_CLASS_WORDS[klass]}: it has a negative eigenvalue, so f is not convex on any box with nonempty interior."
                )
            else:
                conditions.append(
                    f"The Hessian is constant and {_CLASS_WORDS[klass]}: f is convex on the box (indeed on all of R^n), by the second-order condition."
                )
        elif bad:
            pt, v = bad[0]
            where = ", ".join(f"{s.name} = {sp.latex(pt[s])}" for s in syms)
            conditions.append(
                f"Not convex on the box: the Hessian is {_CLASS_WORDS[str(v)]} at ({where}), so it has a strictly negative eigenvalue there and, by continuity, nearby inside the box."
            )
            rows.append(row("Hessian where convexity fails", _matrix_at(hess, pt)))
            witness = pt
        else:
            conditions.append(
                f"Undecided on the box: the Hessian is positive semidefinite at all {len(samples)} corners and the centre, but it is not constant, and this tool does not prove positive semidefiniteness over a whole box. That is evidence, not proof."
            )
        point = witness
        klass_here = _definiteness(_matrix_at(hess, point))
    else:
        point = _point(data.point, syms)
        try:
            h_at = _matrix_at(hess, point)
        except _Undefined:
            raise _Refusal(
                Status.UNSUPPORTED,
                "undefined_at_point",
                "f or its Hessian is not defined at this point.",
            ) from None
        klass_here = _definiteness(h_at)
        if klass_here is None:
            raise _Refusal(
                Status.UNSUPPORTED,
                "no_closed_form",
                "A sign of the Hessian could not be decided exactly.",
            )
        rows.append(row("Hessian at the point", h_at))
        if klass_here in ("pd", "psd", "zero"):
            word = _CLASS_WORDS[klass_here]
            conditions.append(
                f"At this point the Hessian is {word}, so it is positive semidefinite here."
                + (
                    " It is constant, so f is convex on all of R^n by the second-order condition."
                    if constant
                    else " This is a statement about this point only (and, if positive definite, a small neighbourhood), not about the whole domain."
                )
            )
        else:
            conditions.append(
                f"At this point the Hessian is {_CLASS_WORDS[klass_here]}: it has a negative eigenvalue, so f is not convex on any neighbourhood of the point."
            )
    klass_here = _some(klass_here)
    rows.append(
        row(
            "Definiteness of the Hessian at the point used for the checks", _CLASS_WORDS[klass_here]
        )
    )
    h_exact = _matrix_at(hess, point)
    rows.append(
        row(
            "Principal minors of that Hessian (leading first)",
            sp.Matrix([[sp.simplify(h_exact[:k, :k].det()) for k in range(1, h_exact.rows + 1)]]),
        )
    )
    checks.append(
        check(
            "Mixed second derivatives agree: the Hessian is symmetric exactly",
            sp.simplify(hess - hess.T) == sp.zeros(*hess.shape),
        )
    )
    with mp.workdps(WORK_DIGITS):
        fn = _Num(f, syms)
        xs = _point_mp(point, syms)
        try:
            numeric_h = _num_hess(fn, xs)
        except _Undefined:
            raise _Refusal(
                Status.UNSUPPORTED, "undefined_at_point", "f is not defined near the point."
            ) from None
        exact_vals = mp.matrix(h_exact.rows, h_exact.cols)
        for i in range(h_exact.rows):
            for j in range(h_exact.cols):
                exact_vals[i, j] = _mpv(h_exact[i, j])
        agree = all(
            _close(exact_vals[i, j], numeric_h[i, j])
            for i in range(h_exact.rows)
            for j in range(h_exact.cols)
        )
        checks.append(
            check(
                "The Hessian equals central differences of f at 100 digits (checked numerically)",
                agree,
            )
        )
        checks.append(
            check(
                "The signs of the eigenvalues of the differenced Hessian (mpmath) give the same definiteness",
                _numeric_class(numeric_h) == klass_here,
            )
        )
    return _finish("convexity", rows, checks, "Hessian and convexity of f.", conditions)


# --- stationary points --------------------------------------------------------------------------------


def _solve(equations: list[sp.Expr], unknowns: list[sp.Symbol]) -> list[dict[sp.Symbol, sp.Expr]]:
    try:
        solutions = sp.solve(equations, unknowns, dict=True)
    except (NotImplementedError, sp.PolynomialError, ValueError, TypeError, RecursionError) as exc:
        raise _Refusal(
            Status.UNSUPPORTED,
            "no_closed_form",
            "The exact solver found no closed form for this system.",
        ) from exc
    out: list[dict[sp.Symbol, sp.Expr]] = []
    for sol in solutions:
        if set(sol) != set(unknowns) or any(v.free_symbols for v in sol.values()):
            raise _Refusal(
                Status.UNSUPPORTED,
                "not_isolated",
                "The solutions are not isolated points (a free parameter remains, for example a non-unique multiplier or a line of stationary points), which this tool does not list.",
            )
        if all(_is_real_number(v) for v in sol.values()):
            out.append(
                {
                    k: (v if v.is_Rational else sp.simplify(sp.re(v)) if v.is_real else v)
                    for k, v in sol.items()
                }
            )
    return out


def _decimals(label: str, m: sp.Matrix) -> list[FieldToolRow]:
    """The entries to eight digits, when an exact one is not a short fraction; a reader (and the model) would
    otherwise work them out by hand."""
    if all(x.is_Rational and x.q <= 100 for x in m):
        return []
    shown = m.applyfunc(lambda x: x if x.is_Integer else sp.N(x, 8))
    return [row(f"{label}, rounded", shown[0] if m.rows * m.cols == 1 else shown)]


def _dedupe(solutions: list[dict[sp.Symbol, sp.Expr]]) -> list[dict[sp.Symbol, sp.Expr]]:
    seen: set[tuple[str, ...]] = set()
    out = []
    for sol in solutions:
        key = tuple(str(sp.N(sol[s], 40)) for s in sorted(sol, key=lambda s: s.name))
        if key not in seen:
            seen.add(key)
            out.append(sol)
    return out


def _stationary(f: sp.Expr, syms: list[sp.Symbol]) -> OptimisationResult:
    grad = _gradient(f, syms)
    hess = _hessian(f, syms)
    polynomial = f.is_polynomial(*syms)
    if polynomial:
        degree = max(sp.Poly(g, *syms).total_degree() if g != 0 else 0 for g in grad)
        if degree > MAX_GRADIENT_DEGREE:
            raise _Refusal(
                Status.UNSUPPORTED,
                "resource_limit",
                f"The gradient has degree {degree}; at most {MAX_GRADIENT_DEGREE} is supported.",
            )
    elif len(syms) > 2:
        raise _Refusal(
            Status.UNSUPPORTED,
            "no_closed_form",
            "A non-polynomial objective is supported in at most two variables.",
        )
    solutions = _dedupe(_solve(grad, syms))
    solutions.sort(key=lambda s: tuple(float(sp.N(s[v], 30)) for v in syms))
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    conditions: list[str] = []
    grad_zero = True
    class_ok = True
    num_grad_ok = True
    value_ok = True
    kept = 0
    with mp.workdps(WORK_DIGITS):
        fn = _Num(f, syms)
        for sol in solutions:
            try:
                value = _at(f, sol)
                h_at = _matrix_at(hess, sol)
            except _Undefined:
                continue
            kept += 1
            klass = _definiteness(h_at)
            if klass is None:
                raise _Refusal(
                    Status.UNSUPPORTED,
                    "no_closed_form",
                    "A sign of the Hessian could not be decided exactly.",
                )
            verdict = {
                "pd": "strict local minimum (Hessian positive definite)",
                "nd": "strict local maximum (Hessian negative definite)",
                "indef": "saddle point (Hessian indefinite)",
                "psd": "second-order test inconclusive (Hessian semidefinite and singular)",
                "nsd": "second-order test inconclusive (Hessian semidefinite and singular)",
                "zero": "second-order test inconclusive (Hessian is zero)",
            }[klass]
            rows.append(row(f"Stationary point {kept}", sp.Matrix([sol[s] for s in syms]), verdict))
            rows.append(row(f"f at stationary point {kept}", value))
            rows.append(row(f"Hessian at stationary point {kept}", h_at))
            at = sp.Matrix([sol[s] for s in syms])
            rows += _decimals(f"Stationary point {kept}", at)
            rows += _decimals(f"f at stationary point {kept}", sp.Matrix([value]))
            rows += _decimals(f"Hessian at stationary point {kept}", h_at)
            grad_zero &= all(sp.simplify(g.subs(sol)) == 0 for g in grad)
            xs = _point_mp(sol, syms)
            try:
                ng = _num_grad(fn, xs)
                nh = _num_hess(fn, xs)
            except _Undefined:
                raise _Refusal(
                    Status.UNSUPPORTED,
                    "undefined_at_point",
                    "f is not defined near a stationary point.",
                ) from None
            num_grad_ok &= all(abs(g) <= REL_TOL * (1 + abs(_mpv(value))) for g in ng)
            value_ok &= _close(fn(xs), _mpv(value))
            class_ok &= _numeric_class(nh) == klass
    if kept == 0:
        message = "No real stationary point was returned by the exact solver."
    else:
        message = f"{kept} real stationary point(s) of f."
    checks.append(check("The gradient is exactly zero at every listed point", grad_zero))
    checks.append(
        check(
            "Central differences of f at 100 digits give a gradient below 1e-25 at every point (checked numerically)",
            num_grad_ok,
        )
    )
    checks.append(
        check(
            "The eigenvalue signs of the differenced Hessian (mpmath) match the classification",
            class_ok,
        )
    )
    checks.append(
        check("f at every listed point agrees with an independent mpmath evaluation", value_ok)
    )
    if polynomial and len(syms) == 1:
        poly = sp.Poly(grad[0], syms[0])
        found = len({str(sp.N(s[syms[0]], 40)) for s in solutions})
        total = 0 if poly.is_zero else poly.sqf_part().count_roots()
        checks.append(
            check(
                "Second algorithm: Sturm's theorem counts the distinct real roots of f' and the count equals the points listed",
                total == found,
            )
        )
        conditions.append(
            "The list is complete: Sturm's theorem counted every distinct real root of f'."
        )
    elif polynomial:
        conditions.append(
            "The list is what SymPy's exact polynomial solver returned; completeness is not certified independently for several variables."
        )
    else:
        conditions.append(
            "These are the stationary points the exact solver found; a non-polynomial f may have others."
        )
    if not hess.free_symbols:
        klass_all = _definiteness(hess)
        if klass_all in ("pd", "psd"):
            conditions.append(
                "The Hessian is constant and positive semidefinite, so f is convex and every stationary point is a global minimiser."
            )
        elif klass_all in ("nd", "nsd"):
            conditions.append(
                "The Hessian is constant and negative semidefinite, so f is concave and every stationary point is a global maximiser."
            )
    return _finish("stationary", rows, checks, message, conditions)


# --- constraints: Lagrange and KKT -------------------------------------------------------------------


def _reduced_verdict(hl: sp.Matrix, active_grads: list[sp.Matrix], sense: str) -> str:
    """Second-order verdict of the Lagrangian Hessian on the null space of the active constraint gradients."""
    n = hl.rows
    extreme = "minimum of f" if sense == "min" else "maximum of f (a minimum of -f)"
    if not active_grads:
        z = sp.eye(n)
    else:
        jac = sp.Matrix.vstack(*[g.T for g in active_grads])
        basis = jac.nullspace()
        if not basis:
            return "isolated feasible point: no feasible direction, so it is a strict local minimiser and maximiser"
        z = sp.Matrix.hstack(*basis)
    reduced = sp.simplify(z.T * hl * z)
    klass = _definiteness(reduced)
    return {
        "pd": f"second-order sufficient condition holds: the Lagrangian Hessian is positive definite on the tangent space, a strict local {extreme}",
        "nd": f"the Lagrangian Hessian is negative definite on the tangent space: not a local {extreme}",
        "indef": f"the Lagrangian Hessian is indefinite on the tangent space: not a local {extreme}",
        "psd": "second-order test inconclusive (semidefinite on the tangent space)",
        "nsd": "second-order test inconclusive (semidefinite on the tangent space)",
        "zero": "second-order test inconclusive (zero on the tangent space)",
        None: "second-order test undecided",
    }[klass]


def _constrained(
    action: Literal["lagrange", "kkt"], f: sp.Expr, syms: list[sp.Symbol], data: OptimisationInput
) -> OptimisationResult:
    if data.sense is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Say whether to minimise or maximise f.",
        )
    eq_texts = data.equalities or []
    le_texts = data.inequalities or []
    if action == "lagrange" and (not eq_texts or le_texts):
        raise _Refusal(
            Status.PARSE_ERROR,
            "parse_error",
            "lagrange takes equality constraints only (and at least one); use kkt for inequalities.",
        )
    if action == "kkt" and not (eq_texts or le_texts):
        raise _Refusal(Status.PARSE_ERROR, "parse_error", "Give at least one constraint.")
    hs = [_constraint(t, "eq", syms, f"Equality {i + 1}") for i, t in enumerate(eq_texts)]
    gs = [_constraint(t, "le", syms, f"Inequality {i + 1}") for i, t in enumerate(le_texts)]
    lam = [sp.Symbol(f"lambda_{i + 1}", real=True) for i in range(len(hs))]
    mu = [sp.Symbol(f"mu_{j + 1}", real=True) for j in range(len(gs))]
    f_eff = f if data.sense == "min" else -f
    rows: list[FieldToolRow] = []
    conditions = [
        "Convention: f is minimised"
        + (
            " (for max, the function minimised is -f and the multipliers belong to it)"
            if data.sense == "max"
            else ""
        )
        + "; stationarity is grad f + sum lambda_i grad h_i + sum mu_j grad g_j = 0 with h_i = 0, g_j <= 0, mu_j >= 0, mu_j g_j = 0."
    ]
    lagrangian = (
        f_eff
        + sum((l_ * h for l_, h in zip(lam, hs, strict=True)), sp.Integer(0))
        + sum((m_ * g for m_, g in zip(mu, gs, strict=True)), sp.Integer(0))
    )
    grad_l = _gradient(lagrangian, syms)
    candidates: list[tuple[dict[sp.Symbol, sp.Expr], tuple[int, ...]]] = []
    tried = 0
    for r in range(len(gs) + 1):
        for active in itertools.combinations(range(len(gs)), r):
            tried += 1
            sub_mu = {mu[j]: sp.Integer(0) for j in range(len(gs)) if j not in active}
            equations = [g.subs(sub_mu) for g in grad_l] + list(hs) + [gs[j] for j in active]
            unknowns = [*syms, *lam, *[mu[j] for j in active]]
            for sol in _solve(equations, unknowns):
                full = {**sol, **sub_mu}
                if all(_is_real_number(v) for v in full.values()):
                    candidates.append((full, active))
    unique: list[tuple[dict[sp.Symbol, sp.Expr], tuple[int, ...]]] = []
    seen: set[tuple[str, ...]] = set()
    for sol, active in candidates:
        key = tuple(str(sp.N(sol[s], 40)) for s in [*syms, *lam, *mu])
        if key not in seen:
            seen.add(key)
            unique.append((sol, active))
    kept: list[tuple[dict[sp.Symbol, sp.Expr], tuple[int, ...]]] = []
    rejected = 0
    for sol, active in unique:
        try:
            g_vals = [_at(g, sol) for g in gs]
            _at(f, sol)
        except _Undefined:
            rejected += 1
            continue
        dual_ok = all((_sign(sol[m_]) or 0) >= 0 for m_ in mu)
        primal_ok = all((_sign(v) or 0) <= 0 for v in g_vals)
        if dual_ok and primal_ok:
            kept.append((sol, active))
        else:
            rejected += 1
    kept.sort(key=lambda item: tuple(float(sp.N(item[0][v], 30)) for v in syms))
    exact_ok = True
    numeric_ok = True
    with mp.workdps(WORK_DIGITS):
        f_plain = _Num(f, syms)
        for idx, (sol, active) in enumerate(kept, start=1):
            point = {s: sol[s] for s in syms}
            xs = _point_mp(sol, syms)
            f_val = _at(f, point)
            try:
                numeric_ok &= _close(f_plain(xs), _mpv(f_val))
            except _Undefined:
                numeric_ok = False
            h_vals = [_at(h, point) for h in hs]
            g_vals = [_at(g, point) for g in gs]
            lam_vals = [sol[x] for x in lam]
            mu_vals = [sol[x] for x in mu]
            rows.append(row(f"Candidate {idx}: x", sp.Matrix([sol[s] for s in syms])))
            if lam_vals:
                rows.append(
                    row(f"Candidate {idx}: lambda (equality multipliers)", sp.Matrix(lam_vals))
                )
            if mu_vals:
                rows.append(
                    row(
                        f"Candidate {idx}: mu (inequality multipliers)",
                        sp.Matrix(mu_vals),
                        "active set "
                        + (", ".join(f"g_{j + 1}" for j in active) if active else "(none)"),
                    )
                )
            rows.append(row(f"Candidate {idx}: f(x)", f_val))
            if g_vals:
                rows.append(row(f"Candidate {idx}: g(x) (each <= 0)", sp.Matrix(g_vals)))
            # exact verification
            stationarity = [sp.simplify(g.subs(sol)) for g in grad_l]
            exact_ok &= all(s_ == 0 for s_ in stationarity)
            exact_ok &= all(sp.simplify(v) == 0 for v in h_vals)
            exact_ok &= all((_sign(v) or 0) <= 0 for v in g_vals)
            exact_ok &= all((_sign(v) or 0) >= 0 for v in mu_vals)
            exact_ok &= all(sp.simplify(m_ * g) == 0 for m_, g in zip(mu_vals, g_vals, strict=True))
            # independent numerics: compiled functions, central differences of the Lagrangian
            f_n = _Num(f_eff, syms)
            h_n = [_Num(h, syms) for h in hs]
            g_n = [_Num(g, syms) for g in gs]
            lam_n = [_mpv(v) for v in lam_vals]
            mu_n = [_mpv(v) for v in mu_vals]

            def lag_fn(
                pt: Sequence[mp.mpf],
                f_n: _Num = f_n,
                h_n: list[_Num] = h_n,
                g_n: list[_Num] = g_n,
                lam_n: list[mp.mpf] = lam_n,
                mu_n: list[mp.mpf] = mu_n,
            ) -> mp.mpf:
                total = f_n(pt)
                for c_, h_ in zip(lam_n, h_n, strict=True):
                    total += c_ * h_(pt)
                for c_, g_ in zip(mu_n, g_n, strict=True):
                    total += c_ * g_(pt)
                return total

            try:
                ng = _num_grad(lag_fn, xs)
                numeric_ok &= all(abs(v) <= REL_TOL * (1 + abs(_mpv(f_val))) for v in ng)
                numeric_ok &= all(abs(h_([*xs])) <= mp.mpf("1e-40") for h_ in h_n)
                numeric_ok &= all(g_([*xs]) <= mp.mpf("1e-40") for g_ in g_n)
                numeric_ok &= all(c_ >= -mp.mpf("1e-40") for c_ in mu_n)
            except _Undefined:
                numeric_ok = False
            # constraint qualification and second-order information
            active_grads = [sp.Matrix(_gradient(h, syms)).subs(point) for h in hs] + [
                sp.Matrix(_gradient(gs[j], syms)).subs(point) for j in active
            ]
            licq = (
                True
                if not active_grads
                else sp.Matrix.vstack(*[g.T for g in active_grads]).rank() == len(active_grads)
            )
            cons = (
                "LICQ holds (the gradients of the active constraints are independent)."
                if licq
                else "LICQ fails here (the active gradients are dependent): the KKT conditions are not guaranteed necessary at this point."
            )
            strict = all(sp.simplify(sol[mu[j]]) != 0 for j in active)
            if strict:
                hl = _matrix_at(
                    _hessian(lagrangian, syms).subs(
                        {**{x: sol[x] for x in lam}, **{x: sol[x] for x in mu}}
                    ),
                    point,
                )
                second = _reduced_verdict(hl, active_grads, data.sense)
            else:
                second = "second-order test not applied: a multiplier of an active inequality is zero (no strict complementarity)"
            conditions.append(f"Candidate {idx}: {cons} {second[0].upper() + second[1:]}.")
    checks = [
        check(
            "Each candidate satisfies stationarity, primal feasibility, dual feasibility and complementary slackness exactly",
            exact_ok,
        ),
        check(
            "Independent recomputation at 100 digits: the Lagrangian's central-difference gradient vanishes and every constraint is satisfied (checked numerically)",
            numeric_ok,
        ),
    ]
    conditions.append(
        f"{tried} active set(s) were tried; {len(kept)} candidate(s) are feasible with nonnegative multipliers, {rejected} solution(s) of the active-set equations were rejected for a wrong sign or an undefined value."
    )
    # convexity of the whole problem
    try:
        h_f = _hessian(f_eff, syms)
        convex = (
            not h_f.free_symbols
            and _definiteness(h_f) in ("pd", "psd", "zero")
            and all(
                not _hessian(g, syms).free_symbols
                and _definiteness(_hessian(g, syms)) in ("pd", "psd", "zero")
                for g in gs
            )
            and all(_hessian(h, syms) == sp.zeros(len(syms), len(syms)) for h in hs)
        )
    except (TypeError, ValueError):  # pragma: no cover
        convex = False
    if convex:
        conditions.append(
            "The problem is convex (constant positive semidefinite Hessians, affine equalities), so every candidate listed is a global minimiser of the function minimised, and all of them have the same f."
        )
    else:
        conditions.append(
            "The problem is not shown convex here, so the KKT points are candidates only: compare their f values; a minimiser at the boundary or at infinity is not excluded."
        )
    message = (
        f"{len(kept)} KKT point(s)."
        if action == "kkt"
        else f"{len(kept)} stationary point(s) of the Lagrangian."
    )
    return _finish(action, rows, checks, message, conditions)


# --- quadratic programs and duality ------------------------------------------------------------------


def _qp_kkt(
    q: sp.Matrix, c_vec: sp.Matrix, a: sp.Matrix, b_vec: sp.Matrix, rows_idx: tuple[int, ...]
) -> tuple[sp.Matrix, sp.Matrix] | None:
    """Solve Q x + c + A_S^T mu = 0, A_S x = b_S exactly; None when the rows of A_S are dependent."""
    n = q.rows
    k = len(rows_idx)
    a_s = a.extract(list(rows_idx), list(range(n))) if rows_idx else sp.zeros(0, n)
    if k and a_s.rank() < k:
        return None
    top = sp.Matrix.hstack(q, a_s.T)
    if k:
        system = sp.Matrix.vstack(top, sp.Matrix.hstack(a_s, sp.zeros(k, k)))
        rhs = sp.Matrix.vstack(-c_vec, sp.Matrix([b_vec[i] for i in rows_idx]))
    else:
        system, rhs = top, -c_vec
    sol = system.LUsolve(rhs)
    return sol[:n, :], sol[n:, :]


def _dual(data: OptimisationInput) -> OptimisationResult:
    if data.constraint_kind is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Say whether the constraints are A x <= b or A x = b.",
        )
    if data.q is None or data.c is None or data.a is None or data.b is None:
        raise _Refusal(Status.PARSE_ERROR, "shape_mismatch", "Give Q, c, A and b.")
    try:
        q = matrix(data.q, "Q")
        a = matrix(data.a, "A")
        c_vec = sp.Matrix([rational(v) for v in data.c])
        b_vec = sp.Matrix([rational(v) for v in data.b])
    except InputError as exc:
        raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    n, m = q.rows, a.rows
    if q.cols != n or c_vec.rows != n or a.cols != n or b_vec.rows != m:
        raise _Refusal(
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Shapes must fit: Q is n x n, c has n entries, A is m x n, b has m entries.",
        )
    if q != q.T:
        raise _Refusal(Status.UNSUPPORTED, "not_symmetric", "Q must be symmetric.")
    if not all(q[:k, :k].det() > 0 for k in range(1, n + 1)):
        raise _Refusal(
            Status.UNSUPPORTED,
            "not_positive_definite",
            "Q must be positive definite (a leading principal minor is not positive), so that the primal has a unique minimiser.",
        )
    ineq = data.constraint_kind == "inequality"
    if ineq and m > MAX_QP_CONSTRAINTS:
        raise _Refusal(
            Status.UNSUPPORTED,
            "too_large",
            f"At most {MAX_QP_CONSTRAINTS} inequality constraints are supported (every active set is enumerated).",
        )
    qi = q.inv()
    mu_sym = sp.Matrix(sp.symbols(f"mu1:{m + 1}" if ineq else f"nu1:{m + 1}", real=True))

    def primal(x: sp.Matrix) -> sp.Expr:
        return sp.Rational(1, 2) * (x.T * q * x)[0] + (c_vec.T * x)[0]

    def dual_fn(y: sp.Matrix) -> sp.Expr:
        w = c_vec + a.T * y
        return -sp.Rational(1, 2) * (w.T * qi * w)[0] - (b_vec.T * y)[0]

    def kkt_solve(rows_idx: tuple[int, ...]) -> tuple[sp.Matrix, sp.Matrix] | None:
        return _qp_kkt(q, c_vec, a, b_vec, rows_idx)

    x_star: sp.Matrix
    mu_star = sp.zeros(m, 1)
    active: tuple[int, ...]
    if ineq:
        found: tuple[sp.Matrix, sp.Matrix, tuple[int, ...]] | None = None
        for r in range(m + 1):
            for subset in itertools.combinations(range(m), r):
                solved = kkt_solve(subset)
                if solved is None:
                    continue
                x_c, mu_c = solved
                if any(v < 0 for v in mu_c):
                    continue
                if any(((a * x_c)[i] - b_vec[i]) > 0 for i in range(m)):
                    continue
                found = (x_c, mu_c, subset)
                break
            if found:
                break
        if found is None:
            from_scipy = optimize.linprog(
                np.zeros(n),
                A_ub=np.array(a.tolist(), dtype=float),
                b_ub=np.array(b_vec.tolist(), dtype=float).ravel(),
                bounds=[(None, None)] * n,
                method="highs",
            )
            if from_scipy.status == 0:
                return _refuse(
                    "dual",
                    Status.NOT_VERIFIED,
                    "verification_failed",
                    "No KKT point was found although a linear program finds a feasible point, so no result is shown.",
                )
            return _refuse(
                "dual",
                Status.UNSUPPORTED,
                "infeasible",
                "The constraints A x <= b have no solution (no active set gives a feasible KKT point, and a linear program confirms infeasibility). The primal has no value and the dual function is unbounded above (weak duality: p* >= g(mu) for every mu >= 0).",
            )
        x_star, mu_active, active = found
        for pos, i in enumerate(active):
            mu_star[i, 0] = mu_active[pos, 0]
    else:
        if m == 0 or a.rank() < m:
            raise _Refusal(
                Status.UNSUPPORTED,
                "rank_deficient",
                "For equality constraints A needs full row rank (and at least one row) so that the multipliers are unique.",
            )
        solved = kkt_solve(tuple(range(m)))
        solved = _some(solved)
        x_star, mu_star = solved
        active = tuple(range(m))
    p_star = sp.simplify(primal(x_star))
    # dual optimum, enumerated independently of the primal active set
    dual_best: sp.Matrix | None = None
    if ineq:
        for r in range(m + 1):
            for subset in itertools.combinations(range(m), r):
                if subset:
                    a_s = a.extract(list(subset), list(range(n)))
                    m_s = a_s * qi * a_s.T
                    if m_s.det() == 0:
                        continue
                    rhs = -(a_s * qi * c_vec) - sp.Matrix([b_vec[i] for i in subset])
                    mu_s = m_s.LUsolve(rhs)
                    if any(v < 0 for v in mu_s):
                        continue
                    y = sp.zeros(m, 1)
                    for pos, i in enumerate(subset):
                        y[i, 0] = mu_s[pos, 0]
                else:
                    y = sp.zeros(m, 1)
                grad_d = -a * qi * (c_vec + a.T * y) - b_vec
                if all(grad_d[i] <= 0 for i in range(m) if i not in subset):
                    dual_best = y
                    break
            if dual_best is not None:
                break
    else:
        m_all = a * qi * a.T
        dual_best = m_all.LUsolve(-(a * qi * c_vec) - b_vec)
    if dual_best is None:
        raise _Refusal(
            Status.UNSUPPORTED,
            "degenerate",
            "The dual optimum is not attained at a point with independent active constraints (degenerate constraints), which this tool does not enumerate.",
        )
    d_star = sp.simplify(dual_fn(dual_best))
    g_closed = sp.expand(dual_fn(mu_sym))
    rows = [
        row("Primal minimiser x*", sp.simplify(x_star)),
        row("Primal optimal value p* = 1/2 x*^T Q x* + c^T x*", p_star),
        row(
            "Dual function g(mu) = min over x of the Lagrangian = -1/2 (c + A^T mu)^T Q^{-1} (c + A^T mu) - b^T mu"
            if ineq
            else "Dual function g(nu) = -1/2 (c + A^T nu)^T Q^{-1} (c + A^T nu) - b^T nu",
            g_closed,
            "mu >= 0" if ineq else "nu free",
        ),
        row(
            "Dual maximiser (multipliers)",
            sp.simplify(dual_best),
            "active constraints: " + (", ".join(str(i + 1) for i in active) if active else "none")
            if ineq
            else None,
        ),
        row("Dual optimal value d* = max g", d_star),
        row("Duality gap p* - d*", sp.simplify(p_star - d_star)),
    ]
    exact_kkt = sp.simplify(q * x_star + c_vec + a.T * dual_best) == sp.zeros(n, 1) and sp.simplify(
        x_star + qi * (c_vec + a.T * dual_best)
    ) == sp.zeros(n, 1)
    slack = a * x_star - b_vec
    if ineq:
        feasible = all(v <= 0 for v in slack) and all(v >= 0 for v in dual_best)
        complementary = all(dual_best[i] * slack[i] == 0 for i in range(m))
    else:
        feasible = slack == sp.zeros(m, 1)
        complementary = True
    test_duals = [sp.zeros(m, 1)]
    for i in range(m):
        unit = sp.zeros(m, 1)
        unit[i, 0] = 1
        test_duals.append(unit)
        test_duals.append(dual_best + unit * sp.Rational(1, 3) if ineq else dual_best - unit)
    weak = (
        all(dual_fn(y) <= p_star for y in test_duals if (not ineq) or all(v >= 0 for v in y))
        and primal(x_star) >= d_star
    )
    with mp.workdps(WORK_DIGITS):
        q_mp = mp.matrix([[_mpv(q[i, j]) for j in range(n)] for i in range(n)])
        c_mp = mp.matrix([_mpv(v) for v in c_vec])
        a_mp = (
            mp.matrix([[_mpv(a[i, j]) for j in range(n)] for i in range(m)])
            if m
            else mp.matrix(0, n)
        )
        b_mp = mp.matrix([_mpv(v) for v in b_vec]) if m else mp.matrix(0, 1)
        y_mp = mp.matrix([_mpv(v) for v in dual_best]) if m else mp.matrix(0, 1)
        w = c_mp + a_mp.T * y_mp if m else c_mp
        minimiser = mp.lu_solve(q_mp, -w)
        lagr = (
            (minimiser.T * q_mp * minimiser)[0] / 2
            + (c_mp.T * minimiser)[0]
            + ((y_mp.T * (a_mp * minimiser - b_mp))[0] if m else 0)
        )
        mp_ok = abs(lagr - _mpv(d_star)) <= mp.mpf("1e-40") * (1 + abs(lagr))
        mp_ok &= abs(
            ((minimiser.T * q_mp * minimiser)[0] / 2 + (c_mp.T * minimiser)[0]) - _mpv(p_star)
        ) <= mp.mpf("1e-40") * (1 + abs(_mpv(p_star)))
    cons: list[dict[str, object]] = []
    if m:
        a_np = np.array(a.tolist(), dtype=float)
        b_np = np.array(b_vec.tolist(), dtype=float).ravel()
        if ineq:
            cons.append({"type": "ineq", "fun": lambda x: b_np - a_np @ x})
        else:
            cons.append({"type": "eq", "fun": lambda x: a_np @ x - b_np})
    q_np = np.array(q.tolist(), dtype=float)
    c_np = np.array(c_vec.tolist(), dtype=float).ravel()
    res = optimize.minimize(
        lambda x: 0.5 * x @ q_np @ x + c_np @ x,
        np.zeros(n),
        jac=lambda x: q_np @ x + c_np,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    scipy_ok = bool(res.success) and abs(float(res.fun) - float(sp.N(p_star))) <= 1e-6 * (
        1 + abs(float(sp.N(p_star)))
    )
    checks = [
        check(
            "Stationarity Q x + c + A^T mu = 0 holds exactly and x* = -Q^{-1}(c + A^T mu*)",
            exact_kkt,
        ),
        check(
            "x* is primal feasible, mu* is dual feasible, and complementary slackness mu_i (a_i x* - b_i) = 0 holds exactly",
            feasible and complementary,
        ),
        check(
            "Strong duality: p* = d* exactly (the primal and the dual were solved separately)",
            sp.simplify(p_star - d_star) == 0,
        ),
        check(
            "Weak duality at test points: g(mu) <= p* for dual-feasible mu, and f(x*) >= d*, exactly",
            weak,
        ),
        check(
            "Independent mpmath at 60+ digits: minimising the Lagrangian at mu* gives d*, and f(x*) = p* (checked numerically)",
            bool(mp_ok),
        ),
        check(
            "A second algorithm (SLSQP on the primal) reaches p* within 1e-6 (checked numerically)",
            scipy_ok,
        ),
    ]
    conditions = [
        "Q is positive definite, so the primal is strictly convex with a unique minimiser."
        + (
            " The constraints are affine and the problem is feasible, so Slater's condition (in its refined form for affine constraints) gives strong duality; here it was also confirmed by solving both problems exactly."
            if ineq
            else " The constraints are affine equalities with A of full row rank; strong duality holds and was confirmed by solving both problems exactly."
        )
    ]
    return _finish(
        "dual", rows, checks, "Dual function, both optima and the duality gap.", conditions
    )


# --- gradient descent and Newton ---------------------------------------------------------------------


def _show(v: sp.Expr) -> sp.Expr:
    if v.is_Rational and len(str(v)) <= 40:
        return v
    return sp.N(v, 30)


def _entry_value(expr: sp.Expr, subs: dict[sp.Symbol, sp.Expr], exact: bool) -> sp.Expr:
    value = expr.subs(subs) if exact else expr.evalf(WORK_DIGITS, subs=subs)
    if value.is_Rational:
        return value
    value = sp.N(value, WORK_DIGITS)
    if (
        not value.is_number
        or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
        or abs(sp.im(value)) > sp.Float("1e-60")
    ):
        raise _Undefined
    return sp.re(value)


def _iterate(
    action: Literal["gradient_descent", "newton"],
    f: sp.Expr,
    syms: list[sp.Symbol],
    data: OptimisationInput,
) -> OptimisationResult:
    if data.steps is None:
        raise _Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Say how many steps to run (at most 50).",
        )
    start = _point(data.point, syms, "the starting point")
    eta: sp.Rational | None = None
    if action == "gradient_descent":
        if data.step_size is None:
            raise _Refusal(
                Status.CONDITIONS_NOT_SATISFIED, "convention_missing", "Give the step size eta."
            )
        try:
            eta = rational(data.step_size)
        except InputError as exc:
            raise _Refusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
        if eta <= 0:
            raise _Refusal(Status.PARSE_ERROR, "parse_error", "The step size must be positive.")
    elif data.step_size is not None:
        raise _Refusal(
            Status.PARSE_ERROR,
            "parse_error",
            "Newton's method here takes the pure step: leave the step size out.",
        )
    n = len(syms)
    grad = _gradient(f, syms)
    hess = _hessian(f, syms)
    x = sp.Matrix([start[s] for s in syms])
    iterates = [x]
    values: list[sp.Expr] = []
    switched_at: int | None = None
    exact = True

    def subs_of(vec: sp.Matrix) -> dict[sp.Symbol, sp.Expr]:
        return dict(zip(syms, list(vec), strict=True))

    try:
        values.append(_entry_value(f, subs_of(x), True))
        for k in range(1, data.steps + 1):
            sub = subs_of(x)
            g = sp.Matrix([_entry_value(e, sub, exact) for e in grad])
            if action == "gradient_descent":
                eta = _some(eta)
                x = x - eta * g
            else:
                h = sp.Matrix(
                    n, n, [_entry_value(hess[i, j], sub, exact) for i in range(n) for j in range(n)]
                )
                if exact:
                    if h.det() == 0:
                        raise _Refusal(
                            Status.UNSUPPORTED,
                            "singular_hessian",
                            f"The Hessian is singular at iterate {k - 1}; Newton's step is not defined.",
                        )
                    x = x - h.LUsolve(g)
                else:
                    if abs(sp.N(h.det(), WORK_DIGITS)) < sp.Float("1e-60"):
                        raise _Refusal(
                            Status.UNSUPPORTED,
                            "singular_hessian",
                            f"The Hessian is singular at iterate {k - 1}; Newton's step is not defined.",
                        )
                    x = x - h.LUsolve(g)
            if exact and any(
                v.is_Rational and len(str(v.p)) + len(str(v.q)) > RATIONAL_DIGIT_CAP for v in x
            ):
                x = x.applyfunc(lambda v: sp.N(v, WORK_DIGITS))
                exact = False
                switched_at = k
            if not exact:
                x = x.applyfunc(lambda v: sp.N(v, WORK_DIGITS))
            iterates.append(x)
            values.append(_entry_value(f, subs_of(x), exact))
    except _Undefined:
        raise _Refusal(
            Status.UNSUPPORTED,
            "undefined_at_point",
            f"f or its derivatives are not defined (or not real) at iterate {len(iterates) - 1}.",
        ) from None
    # also float-evaluate f when the start was exact: exactness only matters for rationals
    if exact is False:
        # `exact` is the state at the end; the first iterates may still have been rational
        pass
    rows = []
    for k, (xk, fk) in enumerate(zip(iterates, values, strict=True)):
        rows.append(row(f"Step {k}: x", sp.Matrix([_show(v) for v in xk])))
        rows.append(row(f"Step {k}: f(x)", _show(fk)))
    conditions: list[str] = []
    if switched_at is not None:
        conditions.append(
            f"From step {switched_at} the exact rationals exceeded {RATIONAL_DIGIT_CAP} digits, so the iterates are 100-digit decimals from there on."
        )
    if any(not (v.is_Rational and len(str(v)) <= 40) for xk in iterates for v in xk):
        conditions.append(
            "Long exact numbers are shown as 30-digit decimals; the iteration itself is exact until the digit cap."
        )
    checks: list[FieldToolCheck] = []
    # quadratic structure
    quadratic = f.is_polynomial(*syms) and sp.Poly(f, *syms).total_degree() <= 2
    h_const: sp.Matrix | None = hess if quadratic else None
    h_class = _definiteness(h_const) if h_const is not None else None
    if quadratic and h_const is not None:
        c0 = sp.Matrix([sp.diff(f, s).subs({t: 0 for t in syms}) for s in syms])
        if h_class == "pd":
            x_min = sp.simplify(-h_const.LUsolve(c0))
            lam_vals = [sp.simplify(v) for v in h_const.eigenvals(multiple=True)]
            lam_max = max(lam_vals, key=lambda v: float(sp.N(v, 30)))
            lam_min = min(lam_vals, key=lambda v: float(sp.N(v, 30)))
            rows.append(row("Minimiser x* of the quadratic (H x* = -c)", x_min))
            rows.append(row("Eigenvalues of the Hessian H", sp.Matrix([lam_vals])))
            if action == "gradient_descent":
                eta = _some(eta)
                rho = sp.simplify(sp.Max(*[sp.Abs(1 - eta * v) for v in lam_vals]))
                rows.append(row("Contraction factor rho = max |1 - eta lambda_i|", rho))
                kappa = sp.simplify(lam_max / lam_min)
                rows.append(
                    row(
                        "Best step size 2/(lambda_min + lambda_max), for reference",
                        sp.simplify(2 / (lam_min + lam_max)),
                    )
                )
                rows.append(
                    row(
                        "Best contraction factor (kappa - 1)/(kappa + 1), for reference",
                        sp.simplify((kappa - 1) / (kappa + 1)),
                    )
                )
                converges = bool(_sign(sp.simplify(1 - rho)) == 1)
                conditions.append(
                    "Because the objective is quadratic with positive definite H, x_k - x* = (I - eta H)^k (x_0 - x*), so the distance to the minimiser shrinks at least by the factor rho each step, with equality in the worst direction; it converges exactly when 0 < eta < 2/lambda_max"
                    + (
                        " (it does for this eta)."
                        if converges
                        else " (it does NOT for this eta: the iteration does not converge)."
                    )
                )
                # check: matrix power versus the iteration; and distance bound
                m_step = sp.eye(n) - eta * h_const
                ok_power = True
                ok_bound = True
                d0 = iterates[0] - x_min
                d0_norm = sp.sqrt(sp.simplify((d0.T * d0)[0]))
                for k, xk in enumerate(iterates):
                    pred = x_min + (m_step**k) * d0
                    if exact:
                        ok_power &= sp.simplify(pred - xk) == sp.zeros(n, 1)
                    else:
                        ok_power &= all(
                            abs(sp.N(v, 60)) < sp.Float("1e-40") * (1 + abs(sp.N(xk[i], 60)))
                            for i, v in enumerate(pred - xk)
                        )
                    dk = xk - x_min
                    dk_norm = sp.sqrt(sp.N(sp.simplify((dk.T * dk)[0]), 60))
                    bound = sp.N(rho**k * d0_norm, 60)
                    ok_bound &= bool(dk_norm <= bound * (1 + sp.Float("1e-40")) + sp.Float("1e-50"))
                checks.append(
                    check(
                        "Second route: x_k = x* + (I - eta H)^k (x_0 - x*) reproduces every iterate (matrix power, "
                        + ("exactly" if exact else "checked numerically")
                        + ")",
                        bool(ok_power),
                    )
                )
                checks.append(
                    check(
                        "The distance |x_k - x*| never exceeds rho^k |x_0 - x*| (checked numerically at 60 digits)",
                        bool(ok_bound),
                    )
                )
            else:
                one_step = iterates[1]
                rows.append(
                    row(
                        "Newton lands on x* in one step for a quadratic",
                        sp.simplify(one_step - x_min),
                    )
                )
                checks.append(
                    check(
                        "One Newton step from the start gives exactly x* (the gradient is zero there)",
                        sp.simplify(one_step - x_min) == sp.zeros(n, 1),
                    )
                )
                conditions.append(
                    "For a quadratic with positive definite Hessian, a single Newton step reaches the minimiser, whatever the start: the model is exact."
                )
        elif action == "gradient_descent":
            conditions.append(
                "The Hessian is not positive definite, so there is no single contraction factor or linear rate to report."
            )
    # independent per-step recomputation in mpmath
    with mp.workdps(WORK_DIGITS):
        fn = _Num(f, syms)
        step_ok = True
        value_ok = True
        try:
            for k in range(1, len(iterates)):
                prev = [_mpv(v) for v in iterates[k - 1]]
                g_num = mp.matrix(_num_grad(fn, prev))
                if action == "gradient_descent":
                    eta = _some(eta)
                    nxt = mp.matrix(prev) - _mpv(eta) * g_num
                else:
                    h_num = _num_hess(fn, prev)
                    nxt = mp.matrix(prev) - mp.lu_solve(h_num, g_num)
                got = [_mpv(v) for v in iterates[k]]
                step_ok &= all(_close(nxt[i], got[i]) for i in range(n))
                value_ok &= _close(fn(got), _mpv(values[k]))
        except (_Undefined, ZeroDivisionError):
            step_ok = False
    checks.append(
        check(
            "Every step recomputed independently at 100 digits (gradient"
            + (" and Hessian" if action == "newton" else "")
            + " by central differences of f, one step from the previous iterate) agrees (checked numerically)",
            step_ok,
        )
    )
    checks.append(
        check(
            "f at every iterate agrees with an independent mpmath evaluation of the original objective",
            value_ok,
        )
    )
    name = "Gradient descent" if action == "gradient_descent" else "Newton's method"
    return _finish(
        action, rows, checks, f"{name}: {data.steps} step(s) from the given start.", conditions
    )


# --- entry point -------------------------------------------------------------------------------------


def optimisation(data: OptimisationInput) -> OptimisationResult:
    action = data.action
    try:
        if action == "dual":
            return _dual(data)
        if data.objective is None:
            raise _Refusal(
                Status.CONDITIONS_NOT_SATISFIED, "convention_missing", "Give the objective f(x)."
            )
        syms = _symbols(data.variables)
        f = _read(data.objective, syms, "The objective")
        if action == "convexity":
            return _convexity(f, syms, data)
        if action == "stationary":
            return _stationary(f, syms)
        if action == "lagrange" or action == "kkt":
            return _constrained(action, f, syms, data)
        if action == "gradient_descent" or action == "newton":
            return _iterate(action, f, syms, data)
        raise _Refusal(Status.UNSUPPORTED, "unsupported_expression", "Unknown action.")
    except _Refusal as refusal:
        return _refuse(action, refusal.status, refusal.reason, refusal.message)
