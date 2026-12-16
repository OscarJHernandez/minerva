"""The ``hamiltonian_mechanics`` tool: Hamilton's equations, Legendre transforms, Poisson brackets,
canonical transformations and action-angle variables for systems of at most four degrees of freedom.

Nothing is shown unless a second route that shares no code with the first agrees (see
``docs/hamiltonian-mechanics.md``): finite differences of the user's function, a numerical solution of the
defining equation with mpmath, a finite-difference Jacobian for the symplectic condition, two integrators for
a transformed flow, quadrature of the period against the action. Every convention, name and number is the
user's; none has a default except the conventional time symbol ``t``.
"""

from __future__ import annotations

import math
import random
import time as time_module
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal

import mpmath
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy import integrate as sci_integrate

from .clock import TimeUp, stop_at
from .errors import MinervaMathError, ParseError
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .flow import hamilton_check
from .lagrangian import DerivationError, _bounded_simplify, reject_equation, verify_zero_derivative
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status
from .notation.derivatives import resolve_derivatives
from .notation.names import clean_name
from .notation.time_symbol import time_clash, time_clash_message
from .report_numbers import small_error
from .textparse import parse_text

MAX_PAIRS = 4
DPS = 40
SYMBOLIC_ZERO = "[symbolic zero]"

Text = Annotated[str, Field(min_length=1, max_length=400)]
Name = Annotated[str, Field(min_length=1, max_length=24)]


class HamiltonianInput(BaseModel):
    """Arguments of ``hamiltonian_mechanics``. Names and numbers are the user's."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["equations", "legendre", "poisson_bracket", "canonical_check", "action_angle"]
    coordinates: list[Name] = Field(min_length=1, max_length=MAX_PAIRS)
    momenta: list[Name] = Field(
        min_length=1,
        max_length=MAX_PAIRS,
        description="One canonical momentum name per coordinate, in the same order (for example p_x for x).",
    )
    time: Name = "t"
    format: Literal["latex", "text"] = "latex"
    assumptions: dict[str, list[str]] = Field(default_factory=dict)
    values: dict[str, Text] = Field(
        default_factory=dict,
        description="Numbers (exact: 1/2, 0.3) of parameters or of the energy symbol, used for numerical results and checks.",
    )
    hamiltonian: Text | None = Field(
        default=None,
        description="H(q, p, t) as a LaTeX expression (text syntax when format is text).",
    )
    lagrangian: Text | None = Field(
        default=None,
        description="L(q, \\dot{q}, t) as a LaTeX expression; a velocity is \\dot{q} (text: q_dot).",
    )
    direction: Literal["lagrangian_to_hamiltonian", "hamiltonian_to_lagrangian"] | None = None
    # poisson_bracket
    f: Text | None = Field(
        default=None,
        description="F(q, p, t) as a LaTeX expression (text syntax when format is text).",
    )
    g: Text | None = Field(
        default=None,
        description="G(q, p, t) as a LaTeX expression (text syntax when format is text).",
    )
    check_conserved: bool = Field(
        default=False,
        description="poisson_bracket: also decide whether f is conserved under the given hamiltonian.",
    )
    # canonical_check
    new_coordinates_map: list[Text] | None = Field(
        default=None, description="Q_i(q, p, t) as LaTeX expressions, one per coordinate."
    )
    new_momenta_map: list[Text] | None = Field(
        default=None, description="P_i(q, p, t) as LaTeX expressions, one per coordinate."
    )
    generating_type: Literal["F1", "F2", "F3", "F4"] | None = None
    generating_function: Text | None = Field(
        default=None,
        description="F1(q, Q, t), F2(q, P, t), F3(p, Q, t) or F4(p, P, t) as a LaTeX expression, as the type says.",
    )
    new_coordinates: list[Name] | None = Field(
        default=None, description="Names of the new coordinates Q_i (generating function)."
    )
    new_momenta: list[Name] | None = Field(
        default=None, description="Names of the new momenta P_i (generating function)."
    )
    # action_angle
    energy: Text | None = Field(
        default=None,
        description="The energy E as a LaTeX expression: a number, or a symbol whose number is in values.",
    )
    coordinate_is_angle: bool = Field(
        default=False,
        description="The user states the coordinate is an angle with period 2 pi (allows rotation orbits).",
    )


class _Refuse(Exception):
    def __init__(self, status: Status, reason: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = f"{message} (reason: {reason})"


def _refuse(reason: str, message: str, status: Status = Status.UNSUPPORTED) -> _Refuse:
    return _Refuse(status, reason, message)


def _check(name: str, passed: bool) -> FieldToolCheck:
    return FieldToolCheck(name=name, passed=bool(passed))


def _tex(expr: sp.Expr) -> str:
    return str(to_latex(expr))


# ------------------------------------------------------------------------------------------- parsing


class _Names:
    """The declared names, read once and checked."""

    def __init__(self, req: HamiltonianInput, *, source: str = "") -> None:
        self.q_names = [clean_name(c) for c in req.coordinates]
        self.p_names = [clean_name(c) for c in req.momenta]
        self.time = clean_name(req.time)
        n = len(self.q_names)
        if len(self.p_names) != n:
            raise _refuse(
                "pair_count",
                "Give one momentum name per coordinate (equal-length lists).",
                Status.PARSE_ERROR,
            )
        allnames = [*self.q_names, *self.p_names]
        if len(set(allnames)) != 2 * n:
            raise _refuse(
                "names_not_distinct",
                "Coordinates and momenta must all have distinct names.",
                Status.PARSE_ERROR,
            )
        clash = time_clash(self.q_names, self.time, also_used=self.p_names, source=source)
        if clash is not None:
            raise _Refuse(
                Status.PARSE_ERROR, "time_symbol_is_coordinate", time_clash_message(clash)
            )
        self.n = n


def _parse(
    source: str, req: HamiltonianInput, limits: Limits, label: str, *, velocities: bool = False
) -> sp.Expr:
    try:
        reject_equation(source, label)
        if req.format == "text":
            expr = parse_text(source, req.assumptions, limits)
        else:
            expr = parse_latex(source, req.assumptions, limits, reject_bare_symbol_calls=True)
        if velocities:
            expr = resolve_derivatives(
                expr,
                [clean_name(c) for c in req.coordinates],
                clean_name(req.time),
                req.assumptions,
            ).expr
    except DerivationError as exc:
        raise _Refuse(exc.status, "not_an_expression", exc.message) from exc
    except ParseError as exc:
        raise _Refuse(Status.PARSE_ERROR, "parse_error", f"{label}: {exc}") from exc
    except MinervaMathError as exc:
        raise _Refuse(Status.PARSE_ERROR, "parse_error", f"{label}: {exc}") from exc
    return expr


class _System:
    """Symbols of one request, shared by every expression so assumptions agree."""

    def __init__(self, names: _Names, exprs: Sequence[sp.Expr]) -> None:
        by_name: dict[str, sp.Symbol] = {}
        for e in exprs:
            for s in e.free_symbols:
                if isinstance(s, sp.Symbol):
                    by_name.setdefault(s.name, s)
        self.by_name = by_name
        self.q = [by_name.get(c) or sp.Symbol(c) for c in names.q_names]
        self.p = [by_name.get(c) or sp.Symbol(c) for c in names.p_names]
        self.t = by_name.get(names.time) or sp.Symbol(names.time)
        self.qd = [by_name.get(f"{c}_dot") or sp.Symbol(f"{c}_dot") for c in names.q_names]
        self.n = names.n

    def params(self, exprs: Sequence[sp.Expr], extra: Sequence[sp.Symbol] = ()) -> list[sp.Symbol]:
        used: set[sp.Basic] = set()
        for e in exprs:
            used |= e.free_symbols
        fixed = {*self.q, *self.p, self.t, *extra}
        return sorted((s for s in used if s not in fixed), key=lambda s: s.name)


def _number(text: str, limits: Limits) -> sp.Expr:
    try:
        value = parse_text(text, {}, limits)
    except (ParseError, MinervaMathError) as exc:
        raise _Refuse(Status.PARSE_ERROR, "value_unreadable", f"value {text!r}: {exc}") from exc
    if not value.is_number or value.has(sp.I):
        raise _refuse("value_not_real_number", f"The value {text!r} must be a real number.")
    return value


# ------------------------------------------------------------------------------------- numerics


def _real(value: Any) -> mpmath.mpf:
    v = mpmath.mpmathify(value)
    if isinstance(v, mpmath.mpc):
        if abs(v.imag) > mpmath.mpf(10) ** -25 * max(1, abs(v.real)):
            raise ValueError("complex value")
        return v.real
    return v


def _pd(f: Callable[..., Any], point: list[mpmath.mpf], i: int) -> mpmath.mpf:
    """Central 4th-order difference of f in argument i (the finite-difference route of every check)."""
    h = mpmath.mpf(10) ** -8
    x0 = point[i]

    def at(x: mpmath.mpf) -> mpmath.mpf:
        s = list(point)
        s[i] = x
        return _real(f(*s))

    return (-at(x0 + 2 * h) + 8 * at(x0 + h) - 8 * at(x0 - h) + at(x0 - 2 * h)) / (12 * h)


def _close(a: mpmath.mpf, b: mpmath.mpf, tol: float = 1e-12) -> bool:
    return bool(abs(a - b) <= mpmath.mpf(tol) * max(1, abs(a), abs(b)))


def _points(
    args: list[sp.Symbol],
    values: dict[str, mpmath.mpf],
    *,
    seed: int = 20260110,
    tries: int = 60,
) -> Any:
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    for _ in range(tries):
        yield [
            values[a.name] if a.name in values else mpmath.mpf(rng.uniform(0.6, 1.9)) for a in args
        ]


def _each_point(
    args: list[sp.Symbol],
    values: dict[str, mpmath.mpf],
    body: Callable[[list[mpmath.mpf]], bool],
    *,
    want: int = 8,
) -> tuple[int, int]:
    """Run `body` at sample points; (points where it could be evaluated, points where it agreed)."""
    checked = agreed = 0
    with mpmath.workdps(DPS):
        for point in _points(args, values):
            try:
                ok = body(point)
            except (
                ArithmeticError,
                ValueError,
                TypeError,
                ZeroDivisionError,
                mpmath.libmp.NoConvergence,
            ):
                continue
            checked += 1
            agreed += int(ok)
            if checked >= want:
                break
    return checked, agreed


def _lam(args: list[sp.Symbol], expr: sp.Expr) -> Callable[..., Any]:
    fn: Callable[..., Any] = sp.lambdify(args, expr, "mpmath")
    return fn


def _values(req: HamiltonianInput, limits: Limits) -> dict[str, mpmath.mpf]:
    out: dict[str, mpmath.mpf] = {}
    with mpmath.workdps(DPS):
        for name, text in req.values.items():
            out[clean_name(name)] = _real(sp.N(_number(text, limits), 50))
    return out


# --------------------------------------------------------------------------------- Poisson brackets


def poisson_bracket(F: sp.Expr, G: sp.Expr, q: list[sp.Symbol], p: list[sp.Symbol]) -> sp.Expr:
    """{F, G} = sum_i dF/dq_i dG/dp_i - dF/dp_i dG/dq_i (the convention with {q, p} = 1)."""
    return sum(
        (
            sp.diff(F, qi) * sp.diff(G, pi) - sp.diff(F, pi) * sp.diff(G, qi)
            for qi, pi in zip(q, p, strict=True)
        ),
        sp.Integer(0),
    )


def check_bracket(
    F: sp.Expr,
    G: sp.Expr,
    B: sp.Expr,
    q: list[sp.Symbol],
    p: list[sp.Symbol],
    t: sp.Symbol,
    values: dict[str, mpmath.mpf] | None = None,
) -> tuple[int, int]:
    """Is B the Poisson bracket of F and G? Finite differences of F and G at sample points; shares no code
    with `poisson_bracket`."""
    params = sorted(
        (F.free_symbols | G.free_symbols | B.free_symbols) - {*q, *p, t}, key=lambda s: s.name
    )
    args = [*q, *p, t, *params]
    f, g, b = _lam(args, F), _lam(args, G), _lam(args, B)
    n = len(q)

    def body(point: list[mpmath.mpf]) -> bool:
        total = mpmath.mpf(0)
        for i in range(n):
            total += _pd(f, point, i) * _pd(g, point, n + i) - _pd(f, point, n + i) * _pd(
                g, point, i
            )
        return _close(total, _real(b(*point)))

    return _each_point(args, values or {}, body)


# ------------------------------------------------------------------------------- Legendre transform


def _nonsingular(matrix: sp.Matrix) -> bool:
    return bool(_bounded_simplify(matrix.det()) != 0)


def _solve_unique(
    equations: list[sp.Expr], unknowns: list[sp.Symbol]
) -> dict[sp.Symbol, sp.Expr] | None:
    try:
        solutions = sp.solve(equations, unknowns, dict=True)
    except (NotImplementedError, ValueError, TypeError):
        return None
    if len(solutions) != 1 or set(solutions[0]) != set(unknowns):
        return None
    return {k: v for k, v in solutions[0].items()}


def check_legendre(
    L: sp.Expr,
    H: sp.Expr,
    q: list[sp.Symbol],
    qd: list[sp.Symbol],
    p: list[sp.Symbol],
    t: sp.Symbol,
    values: dict[str, mpmath.mpf] | None = None,
) -> tuple[int, int]:
    """Does H(q, p, t) = sum p qdot - L at the qdot that solves p = dL/dqdot? The qdot is found numerically
    (mpmath.findroot on finite differences of L), not from the symbolic solution that produced H."""
    params = sorted((L.free_symbols | H.free_symbols) - {*q, *qd, *p, t}, key=lambda s: s.name)
    largs = [*q, *qd, t, *params]
    hargs = [*q, *p, t, *params]
    fl, fh = _lam(largs, L), _lam(hargs, H)
    n = len(q)

    def body(point: list[mpmath.mpf]) -> bool:
        tail = point[2 * n :]
        qv, qd0 = point[:n], point[n : 2 * n]
        full = [*qv, *qd0, *tail]
        pv = [_pd(fl, full, n + i) for i in range(n)]

        def residual(*v: mpmath.mpf) -> list[mpmath.mpf]:
            trial = [*qv, *v, *tail]
            return [pv[i] - _pd(fl, trial, n + i) for i in range(n)]

        start = [mpmath.mpf("0.37") + mpmath.mpf(i) / 7 for i in range(n)]
        if n == 1:
            root = mpmath.findroot(lambda v: residual(v)[0], start[0], tol=1e-25, maxsteps=40)
            solved = [root]
        else:
            root = mpmath.findroot(residual, start, tol=1e-25, maxsteps=40)
            solved = [root[i] for i in range(n)]
        solved = [_real(v) for v in solved]
        if any(abs(r) > 1e-18 for r in residual(*solved)):
            raise ValueError("no convergence")
        h_num = sum((pv[i] * solved[i] for i in range(n)), mpmath.mpf(0)) - _real(
            fl(*qv, *solved, *tail)
        )
        return _close(h_num, _real(fh(*qv, *pv, *tail)))

    return _each_point(largs, values or {}, body)


def _legendre(
    req: HamiltonianInput,
    names: _Names,
    limits: Limits,
    values: dict[str, mpmath.mpf],
) -> FieldToolReport:
    if req.direction is None:
        raise _refuse(
            "direction_missing",
            "Say which way: lagrangian_to_hamiltonian or hamiltonian_to_lagrangian.",
            Status.PARSE_ERROR,
        )
    if req.direction == "lagrangian_to_hamiltonian":
        if req.lagrangian is None:
            raise _refuse("input_incomplete", "Give the lagrangian.", Status.PARSE_ERROR)
        L = _parse(req.lagrangian, req, limits, "Lagrangian", velocities=True)
        S = _System(names, [L])
        W = sp.Matrix(S.n, S.n, lambda i, j: sp.diff(L, S.qd[i], S.qd[j]))
        if not _nonsingular(W):
            raise _refuse(
                "singular_legendre",
                "The Hessian d^2L/d(qdot)^2 is singular, so p = dL/dqdot cannot be solved for the "
                "velocities (a constrained system); no Hamiltonian was formed",
            )
        eqs = [S.p[i] - sp.diff(L, S.qd[i]) for i in range(S.n)]
        sol = _solve_unique(eqs, list(S.qd))
        if sol is None:
            raise _refuse(
                "legendre_not_unique",
                "p = dL/dqdot does not have exactly one solution for the velocities, so the "
                "Legendre transform is not defined here",
            )
        H = _bounded_simplify(
            sum((S.p[i] * sol[S.qd[i]] for i in range(S.n)), sp.Integer(0)) - L.subs(sol)
        )
        checked, agreed = check_legendre(L, H, S.q, S.qd, S.p, S.t, values)
        # the inverse transform must return L (round trip)
        back_eqs = [S.qd[i] - sp.diff(H, S.p[i]) for i in range(S.n)]
        back = _solve_unique(back_eqs, list(S.p))
        round_trip = False
        if back is not None:
            L2 = sum((back[S.p[i]] * S.qd[i] for i in range(S.n)), sp.Integer(0)) - H.subs(back)
            round_trip = bool(_bounded_simplify(L2 - L) == 0)
        if checked < 4 or agreed != checked or not round_trip:
            return FieldToolReport(
                status=Status.NOT_VERIFIED,
                message="The Hamiltonian could not be confirmed against the numerical Legendre solution "
                "and the round trip, so it is not shown.",
                checks=[
                    _check(
                        f"H = p qdot - L at the numerically solved qdot ({agreed}/{checked})", False
                    ),
                    _check("round trip H -> L returns L", round_trip),
                ],
            )
        rows = [
            FieldToolRow(
                label=f"p_{i + 1} = dL/d(qdot) for {names.q_names[i]}",
                latex=rf"{_tex(S.p[i])} = {_tex(sp.diff(L, S.qd[i]))}",
            )
            for i in range(S.n)
        ]
        rows.append(FieldToolRow(label="Hamiltonian", latex=rf"H = {_tex(H)}"))
        conditions = [
            "Convention: H = sum p qdot - L with p = dL/dqdot; velocities solved uniquely.",
        ]
        det = _bounded_simplify(W.det())
        if det.free_symbols:
            conditions.append(f"Valid where det(d^2L/dqdot^2) = {_tex(det)} is nonzero.")
        return FieldToolReport(
            status=Status.OK,
            message="Legendre transform L -> H, checked.",
            rows=rows,
            checks=[
                _check(
                    "numerical: H = p qdot - L at the qdot found by mpmath.findroot "
                    f"from p = dL/dqdot, finite differences of L ({agreed}/{checked} points)",
                    True,
                ),
                _check("round trip: transforming H back gives exactly L", True),
            ],
            conditions=conditions,
        )
    # hamiltonian_to_lagrangian
    if req.hamiltonian is None:
        raise _refuse("input_incomplete", "Give the hamiltonian.", Status.PARSE_ERROR)
    H = _parse(req.hamiltonian, req, limits, "Hamiltonian")
    S = _System(names, [H])
    Wp = sp.Matrix(S.n, S.n, lambda i, j: sp.diff(H, S.p[i], S.p[j]))
    if not _nonsingular(Wp):
        raise _refuse(
            "singular_legendre",
            "The Hessian d^2H/dp^2 is singular, so qdot = dH/dp cannot be solved for the momenta",
        )
    eqs = [S.qd[i] - sp.diff(H, S.p[i]) for i in range(S.n)]
    sol = _solve_unique(eqs, list(S.p))
    if sol is None:
        raise _refuse(
            "legendre_not_unique",
            "qdot = dH/dp does not have exactly one solution for the momenta, so the Legendre "
            "transform is not defined here",
        )
    L = _bounded_simplify(
        sum((sol[S.p[i]] * S.qd[i] for i in range(S.n)), sp.Integer(0)) - H.subs(sol)
    )
    # independent route: L is a Lagrangian of H iff the transform of L gives H back, with qdot solved
    # numerically; and p = dL/dqdot must reproduce the momenta that solve qdot = dH/dp.
    checked, agreed = check_legendre(L, H, S.q, S.qd, S.p, S.t, values)
    momenta_ok = _momenta_match(L, H, S, values)
    if checked < 4 or agreed != checked or not momenta_ok:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The Lagrangian could not be confirmed against the numerical Legendre solution.",
            checks=[
                _check(
                    f"H = p qdot - L at the numerically solved qdot ({agreed}/{checked})", False
                ),
                _check("dL/dqdot returns the momenta", momenta_ok),
            ],
        )
    return FieldToolReport(
        status=Status.OK,
        message="Legendre transform H -> L, checked.",
        rows=[FieldToolRow(label="Lagrangian", latex=rf"L = {_tex(L)}")],
        checks=[
            _check(
                "numerical: the Hamiltonian is recovered from L at the qdot found by mpmath.findroot "
                f"({agreed}/{checked} points)",
                True,
            ),
            _check("numerical: dL/dqdot (finite differences) equals the momentum p", True),
        ],
        conditions=["Convention: L = sum p qdot - H with qdot = dH/dp solved uniquely for p."],
    )


def _momenta_match(L: sp.Expr, H: sp.Expr, S: _System, values: dict[str, mpmath.mpf]) -> bool:
    params = sorted(
        (L.free_symbols | H.free_symbols) - {*S.q, *S.qd, *S.p, S.t}, key=lambda s: s.name
    )
    hargs = [*S.q, *S.p, S.t, *params]
    largs = [*S.q, *S.qd, S.t, *params]
    fh, fl = _lam(hargs, H), _lam(largs, L)
    n = S.n

    def body(point: list[mpmath.mpf]) -> bool:
        tail = point[2 * n :]
        qv, pv = point[:n], point[n : 2 * n]
        qd = [_pd(fh, point, n + i) for i in range(n)]
        full = [*qv, *qd, *tail]
        return all(_close(_pd(fl, full, n + i), pv[i]) for i in range(n))

    checked, agreed = _each_point(hargs, values, body)
    return checked >= 4 and agreed == checked


# ------------------------------------------------------------------------------------ equations


def _equations(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    if req.hamiltonian is None:
        raise _refuse("input_incomplete", "Give the hamiltonian.", Status.PARSE_ERROR)
    H = _parse(req.hamiltonian, req, limits, "Hamiltonian")
    S = _System(names, [H])
    q_rate = [sp.diff(H, pi) for pi in S.p]
    p_rate = [-sp.diff(H, qi) for qi in S.q]
    verdict = hamilton_check(H, S.q, S.p, S.t, q_rate, p_rate)
    if not verdict.passed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="Hamilton's equations could not be confirmed by numerical differentiation of H.",
            checks=[
                _check(
                    "finite differences of H agree with dH/dp and -dH/dq "
                    f"({verdict.numeric_points_agreed}/{verdict.numeric_points_checked})",
                    False,
                )
            ],
        )
    rows = []
    for i in range(S.n):
        rows.append(
            FieldToolRow(
                label=f"dq/dt for {names.q_names[i]}",
                latex=rf"\dot{{{_tex(S.q[i])}}} = {_tex(q_rate[i])}",
            )
        )
        rows.append(
            FieldToolRow(
                label=f"dp/dt for {names.p_names[i]}",
                latex=rf"\dot{{{_tex(S.p[i])}}} = {_tex(p_rate[i])}",
            )
        )
    conditions = ["Convention: dq/dt = dH/dp and dp/dt = -dH/dq (so {q, p} = 1)."]
    dH = sum(
        (sp.diff(H, S.q[i]) * q_rate[i] + sp.diff(H, S.p[i]) * p_rate[i] for i in range(S.n)),
        sp.Integer(0),
    )
    explicit = sp.diff(H, S.t)
    if sp.simplify(explicit) == 0:
        if sp.simplify(dH) == 0:
            rows.append(
                FieldToolRow(
                    label="Energy",
                    latex=r"\frac{dH}{dt} = 0",
                    condition="H has no explicit time dependence",
                )
            )
    else:
        rows.append(FieldToolRow(label="Energy", latex=rf"\frac{{dH}}{{dt}} = {_tex(explicit)}"))
    return FieldToolReport(
        status=Status.OK,
        message="Hamilton's equations, checked.",
        rows=rows,
        checks=[
            _check(
                "numerical: central differences of H at sample points agree with dH/dp and -dH/dq "
                f"({verdict.numeric_points_agreed}/{verdict.numeric_points_checked} points)",
                True,
            )
        ],
        conditions=conditions,
    )


# ----------------------------------------------------------------------------- poisson_bracket


def _bracket_action(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    if req.f is None or req.g is None:
        raise _refuse("input_incomplete", "Give f and g.", Status.PARSE_ERROR)
    F = _parse(req.f, req, limits, "f")
    G = _parse(req.g, req, limits, "g")
    exprs = [F, G]
    H = None
    if req.check_conserved:
        if req.hamiltonian is None:
            raise _refuse(
                "input_incomplete", "check_conserved needs the hamiltonian.", Status.PARSE_ERROR
            )
        H = _parse(req.hamiltonian, req, limits, "Hamiltonian")
        exprs.append(H)
    S = _System(names, exprs)
    B = _bounded_simplify(poisson_bracket(F, G, S.q, S.p))
    checked, agreed = check_bracket(F, G, B, S.q, S.p, S.t, values)
    checks: list[FieldToolCheck] = []
    ok = checked >= 4 and agreed == checked
    checks.append(
        _check(
            "numerical: finite-difference Poisson bracket of f and g at sample points "
            f"({agreed}/{checked} points)",
            ok,
        )
    )
    if not ok:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The bracket could not be confirmed by finite differences, so it is not shown.",
            checks=checks,
        )
    rows = [FieldToolRow(label="Poisson bracket", latex=rf"\{{ f, g \}} = {_tex(B)}")]
    conditions = ["Convention: {f, g} = sum dF/dq dG/dp - dF/dp dG/dq, so {q, p} = 1."]
    message = "Poisson bracket, checked."
    if H is not None:
        flow_b = _bounded_simplify(poisson_bracket(F, H, S.q, S.p))
        cb, ab = check_bracket(F, H, flow_b, S.q, S.p, S.t, values)
        total = _bounded_simplify(flow_b + sp.diff(F, S.t))
        passed, ver = verify_zero_derivative(total)
        checks.append(
            _check(
                f"numerical: finite-difference {{f, H}} ({ab}/{cb} points)", cb >= 4 and ab == cb
            )
        )
        rows.append(
            FieldToolRow(
                label="Time derivative along H",
                latex=rf"\frac{{df}}{{dt}} = \{{ f, H \}} + \frac{{\partial f}}{{\partial t}} = {_tex(total)}",
            )
        )
        if cb < 4 or ab != cb:
            return FieldToolReport(
                status=Status.NOT_VERIFIED,
                message="{f, H} could not be confirmed by finite differences.",
                checks=checks,
            )
        if passed and ver is not None and ver.symbolic_zero:
            rows.append(
                FieldToolRow(
                    label="Conserved", latex=r"\text{f is conserved along the motion of } H"
                )
            )
            checks.append(
                _check(f"d f/dt is exactly zero {SYMBOLIC_ZERO} and zero at sample points", True)
            )
            if cb >= 4 and ab == cb and ok:
                pass
        elif passed:
            rows.append(
                FieldToolRow(
                    label="Conserved",
                    latex=r"\text{zero at every sample point; a symbolic zero was not established}",
                )
            )
            checks.append(
                _check("d f/dt is zero at the sample points (numerical evidence only)", True)
            )
        else:
            rows.append(
                FieldToolRow(label="Conserved", latex=r"\text{f is not conserved: } df/dt \ne 0")
            )
            checks.append(
                _check(
                    "d f/dt is nonzero at "
                    f"{(ver.numeric_points_checked - ver.numeric_points_agreed) if ver else '?'} "
                    "sample points",
                    True,
                )
            )
        conditions.append("df/dt = {f, H} + partial f / partial t along Hamilton's flow.")
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=checks, conditions=conditions
    )


# ----------------------------------------------------------------------------- canonical_check


def symplectic_matrix(
    Qs: list[sp.Expr],
    Ps: list[sp.Expr],
    q: list[sp.Symbol],
    p: list[sp.Symbol],
    t: sp.Symbol,
    values: dict[str, mpmath.mpf] | None = None,
) -> tuple[int, list[mpmath.matrix]]:
    """M^T J M at sample points from a finite-difference Jacobian of the map (q, p) -> (Q, P); shares no code
    with the symbolic brackets. Returns the matrices at the points where the map could be evaluated."""
    n = len(q)
    params = sorted(
        set().union(*(e.free_symbols for e in [*Qs, *Ps])) - {*q, *p, t},
        key=lambda s: s.name,
    )
    args = [*q, *p, t, *params]
    funcs = [_lam(args, e) for e in [*Qs, *Ps]]
    out: list[mpmath.matrix] = []

    def body(point: list[mpmath.mpf]) -> bool:
        M = mpmath.matrix(2 * n, 2 * n)
        for r, f in enumerate(funcs):
            for c in range(2 * n):
                M[r, c] = _pd(f, point, c)
        J = mpmath.matrix(2 * n, 2 * n)
        for i in range(n):
            J[i, n + i] = 1
            J[n + i, i] = -1
        out.append(M.T * J * M)
        return True

    _each_point(args, values or {}, body, want=6)
    return n, out


def _is_symplectic(n: int, mats: list[mpmath.matrix], scale: mpmath.mpf | None = None) -> bool:
    scale = mpmath.mpf(1) if scale is None else scale
    J = mpmath.matrix(2 * n, 2 * n)
    for i in range(n):
        J[i, n + i] = 1
        J[n + i, i] = -1
    with mpmath.workdps(DPS):
        for A in mats:
            size = max(1, max(abs(A[i, j]) for i in range(2 * n) for j in range(2 * n)))
            if any(
                abs(A[i, j] - scale * J[i, j]) > size * mpmath.mpf(10) ** -12
                for i in range(2 * n)
                for j in range(2 * n)
            ):
                return False
    return True


def _symplectic_scale(n: int, mats: list[mpmath.matrix]) -> mpmath.mpf | None:
    """The c with M^T J M = c J at every point, if there is one."""
    if not mats:
        return None
    c = mats[0][0, n]
    return c if c != 0 and _is_symplectic(n, mats, c) else None


def _canonical_from_maps(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    if req.new_coordinates_map is None or req.new_momenta_map is None:
        raise _refuse("input_incomplete", "A map needs new_coordinates_map and new_momenta_map.")
    n = names.n
    if len(req.new_coordinates_map) != n or len(req.new_momenta_map) != n:
        raise _refuse(
            "map_length",
            "Give one new coordinate Q_i and one new momentum P_i per degree of freedom.",
            Status.PARSE_ERROR,
        )
    Qs = [_parse(s, req, limits, f"Q_{i + 1}") for i, s in enumerate(req.new_coordinates_map)]
    Ps = [_parse(s, req, limits, f"P_{i + 1}") for i, s in enumerate(req.new_momenta_map)]
    S = _System(names, [*Qs, *Ps])
    return _canonical_report(Qs, Ps, S, values, names)


def _canonical_report(
    Qs: list[sp.Expr],
    Ps: list[sp.Expr],
    S: _System,
    values: dict[str, mpmath.mpf],
    names: _Names,
    *,
    extra_rows: list[FieldToolRow] | None = None,
    extra_checks: list[FieldToolCheck] | None = None,
    extra_conditions: list[str] | None = None,
    by_construction: bool = False,
) -> FieldToolReport:
    n = S.n
    qq = [
        [_bounded_simplify(poisson_bracket(Qs[i], Qs[j], S.q, S.p)) for j in range(n)]
        for i in range(n)
    ]
    pp = [
        [_bounded_simplify(poisson_bracket(Ps[i], Ps[j], S.q, S.p)) for j in range(n)]
        for i in range(n)
    ]
    qp = [
        [_bounded_simplify(poisson_bracket(Qs[i], Ps[j], S.q, S.p)) for j in range(n)]
        for i in range(n)
    ]

    def delta(i: int, j: int) -> Any:
        return sp.Integer(1 if i == j else 0)

    exact_canonical = all(
        qq[i][j] == 0 and pp[i][j] == 0 and qp[i][j] == delta(i, j)
        for i in range(n)
        for j in range(n)
    )
    scale: sp.Expr | None = None
    if not exact_canonical:
        c = qp[0][0]
        if (
            c.is_number
            and c != 0
            and all(qq[i][j] == 0 and pp[i][j] == 0 for i in range(n) for j in range(n))
            and all(qp[i][j] == c * delta(i, j) for i in range(n) for j in range(n))
        ):
            scale = c
    _, mats = symplectic_matrix(Qs, Ps, S.q, S.p, S.t, values)
    if len(mats) < 3:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The map could not be evaluated at enough sample points for the numerical symplectic check.",
        )
    numeric_canonical = _is_symplectic(n, mats)
    numeric_scale = _symplectic_scale(n, mats)
    checks = list(extra_checks or [])
    if exact_canonical != numeric_canonical:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The exact brackets and the finite-difference symplectic check disagree, so no verdict is given.",
            checks=[
                _check("exact fundamental brackets", exact_canonical),
                _check("numerical M^T J M = J", numeric_canonical),
            ],
        )
    rows = list(extra_rows or [])
    conditions = [
        "Convention: {q, p} = 1; the map is tested at fixed time (a time-dependent map is canonical at each t).",
        *(extra_conditions or []),
    ]
    entries = [
        FieldToolRow(
            label=f"{{Q_{i + 1}, P_{j + 1}}}",
            latex=rf"\{{ Q_{i + 1}, P_{j + 1} \}} = {_tex(qp[i][j])}",
        )
        for i in range(n)
        for j in range(n)
    ]
    nonzero = [
        FieldToolRow(
            label=f"{{Q_{i + 1}, Q_{j + 1}}}",
            latex=rf"\{{ Q_{i + 1}, Q_{j + 1} \}} = {_tex(qq[i][j])}",
        )
        for i in range(n)
        for j in range(i + 1, n)
        if qq[i][j] != 0
    ] + [
        FieldToolRow(
            label=f"{{P_{i + 1}, P_{j + 1}}}",
            latex=rf"\{{ P_{i + 1}, P_{j + 1} \}} = {_tex(pp[i][j])}",
        )
        for i in range(n)
        for j in range(i + 1, n)
        if pp[i][j] != 0
    ]
    if exact_canonical:
        checks.append(
            _check(
                f"fundamental brackets {{Q,Q}} = {{P,P}} = 0 and {{Q,P}} = identity are exact {SYMBOLIC_ZERO}",
                True,
            )
        )
        checks.append(
            _check(
                "numerical: M^T J M = J for the finite-difference Jacobian M of (Q, P) "
                f"with respect to (q, p) at {len(mats)} points",
                True,
            )
        )
        rows.insert(
            0, FieldToolRow(label="Verdict", latex=r"\text{the map is canonical (symplectic)}")
        )
        rows.extend(entries)
        message = "The transformation is canonical, checked."
    else:
        checks.append(
            _check(
                f"fundamental brackets computed exactly ({len(mats)} numerical points confirm the failure)",
                True,
            )
        )
        checks.append(_check("numerical: M^T J M differs from J at the sample points", True))
        if scale is not None and numeric_scale is not None:
            rows.insert(
                0,
                FieldToolRow(
                    label="Verdict",
                    latex=rf"\text{{not canonical: the map scales the symplectic form by }} {_tex(scale)}",
                ),
            )
            conditions.append(
                "A constant scale of the brackets is an extended canonical transformation (valence "
                f"{scale}); it does not preserve Hamilton's equations without rescaling the Hamiltonian."
            )
        else:
            rows.insert(0, FieldToolRow(label="Verdict", latex=r"\text{the map is not canonical}"))
        rows.extend(entries)
        rows.extend(nonzero)
        message = "The transformation is not canonical, checked."
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=checks, conditions=conditions
    )


# ----------------------------------------------------------------------- generating functions


def transformed_flow_check(
    H: sp.Expr,
    K: sp.Expr,
    Qs: list[sp.Expr],
    Ps: list[sp.Expr],
    S: _System,
    newQ: list[sp.Symbol],
    newP: list[sp.Symbol],
    values: dict[str, mpmath.mpf],
) -> tuple[int, int]:
    """Integrate Hamilton's equations of H in (q, p) and of K in (Q, P) for a short time with scipy
    (DOP853) and compare the old flow mapped forward with the new flow."""
    n = S.n
    params = sorted(
        (H.free_symbols | K.free_symbols | set().union(*(e.free_symbols for e in [*Qs, *Ps])))
        - {*S.q, *S.p, S.t, *newQ, *newP},
        key=lambda s: s.name,
    )
    old_args = [*S.q, *S.p, S.t, *params]
    new_args = [*newQ, *newP, S.t, *params]
    old_rhs = sp.lambdify(
        old_args, [*(sp.diff(H, pi) for pi in S.p), *(-sp.diff(H, qi) for qi in S.q)], "numpy"
    )
    new_rhs = sp.lambdify(
        new_args, [*(sp.diff(K, Pi) for Pi in newP), *(-sp.diff(K, Qi) for Qi in newQ)], "numpy"
    )
    fmap = sp.lambdify(old_args, [*Qs, *Ps], "numpy")
    rng = random.Random(20260111)  # noqa: S311
    checked = agreed = 0
    for _ in range(30):
        pars = [
            float(values[x.name]) if x.name in values else rng.uniform(0.6, 1.9) for x in params
        ]
        y0 = [rng.uniform(0.6, 1.4) for _ in range(2 * n)]
        t0 = rng.uniform(0.3, 1.0)
        tau = 0.05
        try:
            new0 = [float(v) for v in fmap(*y0, t0, *pars)]
            old = sci_integrate.solve_ivp(
                lambda tt, y, pars=pars: old_rhs(*y, tt, *pars),
                (t0, t0 + tau),
                y0,
                method="DOP853",
                rtol=1e-12,
                atol=1e-14,
            )
            new = sci_integrate.solve_ivp(
                lambda tt, y, pars=pars: new_rhs(*y, tt, *pars),
                (t0, t0 + tau),
                new0,
                method="DOP853",
                rtol=1e-12,
                atol=1e-14,
            )
            if not (old.success and new.success):
                continue
            mapped = np.array([float(v) for v in fmap(*old.y[:, -1], t0 + tau, *pars)])
            final = new.y[:, -1]
            if not (np.all(np.isfinite(mapped)) and np.all(np.isfinite(final))):
                continue
        except (ArithmeticError, ValueError, TypeError, ZeroDivisionError, FloatingPointError):
            continue
        checked += 1
        agreed += int(
            bool(np.max(np.abs(mapped - final)) < 1e-7 * max(1.0, float(np.max(np.abs(final)))))
        )
        if checked >= 4:
            break
    return checked, agreed


_GENERATING_VARS = {
    "F1": ("q", "Q"),
    "F2": ("q", "P"),
    "F3": ("p", "Q"),
    "F4": ("p", "P"),
}


def _canonical_from_generating(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    if req.generating_type is None:
        raise _refuse("input_incomplete", "A generating function needs generating_type.")
    if req.generating_function is None or req.new_coordinates is None or req.new_momenta is None:
        raise _refuse(
            "input_incomplete",
            "A generating function needs generating_function, new_coordinates and new_momenta.",
            Status.PARSE_ERROR,
        )
    n = names.n
    qn = [clean_name(c) for c in req.new_coordinates]
    pn = [clean_name(c) for c in req.new_momenta]
    if len(qn) != n or len(pn) != n or len({*qn, *pn, *names.q_names, *names.p_names}) != 4 * n:
        raise _refuse(
            "names_not_distinct",
            "Give n distinct new coordinate names and n distinct new momentum names, none equal to an old name.",
            Status.PARSE_ERROR,
        )
    F = _parse(req.generating_function, req, limits, "Generating function")
    exprs = [F]
    H = None
    if req.hamiltonian is not None:
        H = _parse(req.hamiltonian, req, limits, "Hamiltonian")
        exprs.append(H)
    S = _System(names, exprs)
    newQ = [S.by_name.get(c) or sp.Symbol(c) for c in qn]
    newP = [S.by_name.get(c) or sp.Symbol(c) for c in pn]
    kind = req.generating_type
    old_kind, new_kind = _GENERATING_VARS[kind]
    old = S.q if old_kind == "q" else S.p
    new = newQ if new_kind == "Q" else newP
    allowed = {*old, *new, S.t}
    stray = sorted(
        s.name for s in F.free_symbols if s in {*S.q, *S.p, *newQ, *newP} and s not in allowed
    )
    if stray:
        raise _refuse(
            "generating_variables",
            f"{kind} may depend only on the {'old coordinates' if old_kind == 'q' else 'old momenta'} and the "
            f"{'new coordinates' if new_kind == 'Q' else 'new momenta'} (and t); it contains {', '.join(stray)}",
        )
    dold = [sp.diff(F, v) for v in old]
    dnew = [sp.diff(F, v) for v in new]
    if kind == "F1":
        eqs = [S.p[i] - dold[i] for i in range(n)] + [newP[i] + dnew[i] for i in range(n)]
    elif kind == "F2":
        eqs = [S.p[i] - dold[i] for i in range(n)] + [newQ[i] - dnew[i] for i in range(n)]
    elif kind == "F3":
        eqs = [S.q[i] + dold[i] for i in range(n)] + [newP[i] + dnew[i] for i in range(n)]
    else:
        eqs = [S.q[i] + dold[i] for i in range(n)] + [newQ[i] - dnew[i] for i in range(n)]
    forward = _solve_unique(eqs, [*newQ, *newP])
    backward = _solve_unique(eqs, [*S.q, *S.p])
    if forward is None or backward is None:
        raise _refuse(
            "generating_not_invertible",
            f"The relations of {kind} cannot be solved uniquely for the new variables in terms of the old "
            "ones (and back): the generating function is degenerate or its derivatives cannot be inverted "
            "uniquely, so no transformation is formed",
        )
    Qs = [_bounded_simplify(forward[v]) for v in newQ]
    Ps = [_bounded_simplify(forward[v]) for v in newP]
    rows = [
        FieldToolRow(label=f"Q_{i + 1} = {names_q}", latex=rf"{_tex(newQ[i])} = {_tex(Qs[i])}")
        for i, names_q in enumerate(qn)
    ] + [
        FieldToolRow(label=f"P_{i + 1} = {names_p}", latex=rf"{_tex(newP[i])} = {_tex(Ps[i])}")
        for i, names_p in enumerate(pn)
    ]
    checks: list[FieldToolCheck] = []
    conditions = [
        f"Generating function type {kind}: "
        + {
            "F1": "p = dF/dq, P = -dF/dQ",
            "F2": "p = dF/dq, Q = dF/dP",
            "F3": "q = -dF/dp, P = -dF/dQ",
            "F4": "q = -dF/dp, Q = dF/dP",
        }[kind]
        + "; K = H + dF/dt.",
    ]
    if H is not None:
        explicit = sp.diff(F, S.t)
        to_new: dict[sp.Symbol, sp.Expr] = {v: backward[v] for v in [*S.q, *S.p]}
        K = _bounded_simplify(H.subs(to_new) + explicit.subs(to_new).subs(to_new))
        # F's explicit variables may mix old and new symbols; substitute old ones by their new expressions
        K = _bounded_simplify(K.subs(to_new))
        rows.append(FieldToolRow(label="New Hamiltonian", latex=rf"K = {_tex(K)}"))
        cflow, aflow = transformed_flow_check(H, K, Qs, Ps, S, newQ, newP, values)
        flow_ok = cflow >= 3 and aflow == cflow
        checks.append(
            _check(
                "numerical: Hamilton's equations of H (old variables) and of K (new variables) integrated "
                f"with scipy DOP853 agree after mapping ({aflow}/{cflow} initial states)",
                flow_ok,
            )
        )
        if not flow_ok:
            return FieldToolReport(
                status=Status.NOT_VERIFIED,
                message="K could not be confirmed against the transformed flow, so the new Hamiltonian is not shown.",
                checks=checks,
            )
    report = _canonical_report(
        Qs,
        Ps,
        S,
        values,
        names,
        extra_rows=rows,
        extra_checks=checks,
        extra_conditions=conditions,
        by_construction=True,
    )
    return report


def _canonical(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    has_map = req.new_coordinates_map is not None or req.new_momenta_map is not None
    has_gen = req.generating_type is not None
    if has_map == has_gen:
        raise _refuse(
            "input_incomplete",
            "Give either the map (new_coordinates_map and new_momenta_map) or a generating function "
            "(generating_type, generating_function, new_coordinates, new_momenta), not both and not neither.",
            Status.PARSE_ERROR,
        )
    if has_map:
        if req.new_coordinates_map is None or req.new_momenta_map is None:
            raise _refuse("input_incomplete", "Give both Q_i and P_i maps.", Status.PARSE_ERROR)
        return _canonical_from_maps(req, names, limits, values)
    return _canonical_from_generating(req, names, limits, values)


# ------------------------------------------------------------------------------- action-angle


def _real_roots_of(expr: sp.Expr, q: sp.Symbol) -> list[mpmath.mpf]:
    """Real turning points of expr(q) = 0: exact for polynomials (a repeated root is refused), else solve."""
    roots: list[sp.Expr] = []
    try:
        poly = sp.Poly(sp.together(expr).as_numer_denom()[0], q)
    except sp.PolynomialError:
        poly = None
    if poly is not None:
        if poly.degree() <= 0:
            return []
        if any(m > 1 for _, m in poly.sqf_list()[1]):
            raise _refuse(
                "separatrix_or_equilibrium",
                "E touches the potential at a turning point of higher order (an equilibrium or a "
                "separatrix), where the orbit is not a periodic libration",
            )
        roots = list(sp.real_roots(poly))
    else:
        try:
            solved = sp.solve(expr, q)
        except (NotImplementedError, ValueError, TypeError) as exc:
            raise _refuse(
                "turning_points_not_found", "The turning points V(q) = E could not be found."
            ) from exc
        for r in solved:
            v = sp.N(r, 50)
            if v.is_number and abs(sp.im(v)) < 1e-30:
                roots.append(sp.re(r))
    return sorted(mpmath.mpf(sp.N(r, 50)) for r in roots)


class Orbit:
    """A one-degree-of-freedom orbit at numbers: turning points, momentum branch, action and period."""

    def __init__(
        self,
        H: sp.Expr,
        q: sp.Symbol,
        p: sp.Symbol,
        E: sp.Expr,
        *,
        angle: bool,
    ) -> None:
        self.q, self.p, self.angle = q, p, angle
        self.Hn = H
        self.E = E
        self.V = H.subs(p, 0)
        self.kind: Literal["libration", "rotation"]
        self.a = self.b = mpmath.mpf(0)
        self._classify()
        self._branch()

    # ---- classification: the sign of E - V decides
    def _classify(self) -> None:
        q, E, V = self.q, self.E, self.V
        f = _lam([q], V - E)
        if self.angle:
            period = 2 * mpmath.pi
            grid = [period * mpmath.mpf(k) / 4000 for k in range(4001)]
            vals = [_real(f(x)) + 0 for x in grid]  # V - E
            if all(v < 0 for v in vals):
                if max(vals) > -(mpmath.mpf(10) ** -12):
                    raise _refuse(
                        "separatrix_or_equilibrium",
                        "E is at the top of the potential: a separatrix.",
                    )
                self.kind = "rotation"
                self.a, self.b = mpmath.mpf(0), period
                return
            if all(v > 0 for v in vals):
                raise _refuse(
                    "forbidden_energy",
                    "E is below the potential everywhere: no motion at this energy.",
                )
            top = max(range(len(vals) - 1), key=lambda k: vals[k])
            start = grid[top]
            shifted = [start + period * mpmath.mpf(k) / 4000 for k in range(4001)]
            sv = [_real(f(x)) for x in shifted]
            changes = [k for k in range(4000) if (sv[k] < 0) != (sv[k + 1] < 0)]
            if len(changes) != 2:
                raise _refuse(
                    "multiple_wells",
                    "More than one classically allowed region in a period: the orbit is not one libration.",
                )
            roots = [
                mpmath.findroot(f, (shifted[k], shifted[k + 1]), solver="anderson", tol=1e-30)
                for k in changes
            ]
            self.kind = "libration"
            self.a, self.b = sorted(_real(r) for r in roots)
            if not (_real(f((self.a + self.b) / 2)) < 0):
                raise _refuse("multiple_wells", "The allowed region is not one interval.")
            return
        roots = _real_roots_of(V - E, q)
        if len(roots) != 2:
            raise _refuse(
                "not_a_libration" if len(roots) < 2 else "multiple_wells",
                "E - V(q) does not change sign at exactly two real turning points, so the orbit is not a "
                "single bounded libration; for a rotation the user must say the coordinate is an angle "
                "with period 2 pi",
            )
        a, b = roots
        mid = _real(f((a + b) / 2))
        far = 1000 * (1 + (b - a))
        if not (mid < 0 and _real(f(a - far)) > 0 and _real(f(b + far)) > 0):
            raise _refuse(
                "unbounded_orbit",
                "E - V(q) is not positive between the two turning points and negative beyond both, so the "
                "orbit is not a closed libration",
            )
        self.kind = "libration"
        self.a, self.b = a, b

    def _branch(self) -> None:
        q, p = self.q, self.p
        if sp.simplify(self.Hn.subs(p, -p) - self.Hn) != 0:
            raise _refuse(
                "not_even_in_momentum",
                "H is not even in p, so the orbit is not symmetric about p = 0 and the action integral is not "
                "of the form 2 * integral of p dq",
            )
        sols = sp.solve(self.Hn - self.E, p)
        mid = (self.a + self.b) / 2 if self.kind == "libration" else mpmath.mpf(1) / 3
        positive = []
        for s in sols:
            try:
                v = mpmath.mpmathify(sp.N(s.subs(q, sp.Float(str(mid), 40)), 30))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if abs(mpmath.im(v)) < 1e-20 and mpmath.re(v) > 0:
                positive.append(s)
        if len(positive) != 1:
            raise _refuse(
                "momentum_branches",
                "H(q, p) = E does not give exactly one positive momentum branch p(q) at the orbit.",
            )
        self.s_expr = positive[0]
        self.s = _lam([q], self.s_expr)
        self.qdot = _lam([q], sp.diff(self.Hn, p).subs(p, self.s_expr))

    def _theta(self) -> tuple[Callable[..., Any], mpmath.mpf, mpmath.mpf]:
        if self.kind == "libration":
            a, b = self.a, self.b
            return (
                lambda th: (a + (b - a) * (1 - mpmath.cos(th)) / 2, (b - a) * mpmath.sin(th) / 2),
                mpmath.mpf(0),
                mpmath.pi,
            )
        return (lambda x: (x, mpmath.mpf(1)), mpmath.mpf(0), 2 * mpmath.pi)

    def action(self) -> mpmath.mpf:
        """J = (1/2 pi) closed integral of p dq."""
        sub, lo, hi = self._theta()

        def g(th: mpmath.mpf) -> mpmath.mpf:
            x, dx = sub(th)
            return _real(self.s(x)) * dx

        integral = mpmath.quad(g, [lo, hi], method="gauss-legendre")
        return integral / mpmath.pi if self.kind == "libration" else integral / (2 * mpmath.pi)

    def period(self) -> mpmath.mpf:
        """T = closed integral of dq / qdot over the orbit."""
        sub, lo, hi = self._theta()

        def g(th: mpmath.mpf) -> mpmath.mpf:
            x, dx = sub(th)
            return dx / _real(self.qdot(x))

        integral = mpmath.quad(g, [lo, hi], method="gauss-legendre")
        return 2 * integral if self.kind == "libration" else integral

    def action_double(self) -> float:
        """The same action by a double-precision quadrature (scipy), the second route."""
        s = sp.lambdify([self.q], self.s_expr, "numpy")
        if self.kind == "libration":
            a, b = float(self.a), float(self.b)

            def g(th: float) -> float:
                return (
                    float(np.real(s(a + (b - a) * (1 - math.cos(th)) / 2)))
                    * (b - a)
                    * math.sin(th)
                    / 2
                )

            return float(
                sci_integrate.quad(g, 0.0, math.pi, epsabs=1e-13, epsrel=1e-13)[0] / math.pi
            )

        def g2(x: float) -> float:
            return float(np.real(s(x)))

        return float(
            sci_integrate.quad(g2, 0.0, 2 * math.pi, epsabs=1e-13, epsrel=1e-13)[0] / (2 * math.pi)
        )

    def with_energy(self, E: sp.Expr) -> Orbit:
        return Orbit(self.Hn, self.q, self.p, E, angle=self.angle)

    def omega_numeric(self) -> mpmath.mpf:
        """omega = dE/dJ from a fourth-order difference of J over neighbouring energies."""
        q = self.q
        scale = (
            abs(_real(sp.N(self.E - self.V.subs(q, sp.Float(str((self.a + self.b) / 2), 40)), 30)))
            if self.kind == "libration"
            else self._rotation_gap()
        )
        h = scale * mpmath.mpf(10) ** -5
        js = []
        for k in (-2, -1, 1, 2):
            js.append(self.with_energy(self.E + sp.Float(str(k * h), 40)).action())
        dj = (-js[3] + 8 * js[2] - 8 * js[1] + js[0]) / (12 * h)
        return 1 / dj

    def _rotation_gap(self) -> mpmath.mpf:
        f = _lam([self.q], self.E - self.V)
        return min(_real(f(2 * mpmath.pi * mpmath.mpf(k) / 400)) for k in range(401))


def check_frequency(
    orbit: Orbit, omega: mpmath.mpf | float, *, tol: float = 1e-10
) -> tuple[bool, mpmath.mpf]:
    """Does the candidate omega satisfy T = 2 pi / omega for the period T of the orbit by quadrature of
    dq/qdot? Returns the verdict and the relative difference."""
    with mpmath.workdps(DPS):
        T = orbit.period()
        w = mpmath.mpmathify(omega)
        rel = abs(T * w / (2 * mpmath.pi) - 1)
        return bool(rel < tol), rel


def check_action(orbit: Orbit, J: mpmath.mpf | float, *, tol: float = 1e-9) -> tuple[bool, float]:
    """Does the candidate J equal the double-precision quadrature of (1/2 pi) closed integral p dq?"""
    ref = orbit.action_double()
    rel = abs(float(J) - ref) / max(abs(ref), 1e-300)
    return bool(rel < tol), rel


def _bounded(fn: Callable[[], Any], seconds: float = 4.0) -> Any:
    try:
        with stop_at(time_module.monotonic() + seconds):
            return fn()
    except TimeUp:
        return None


def _closed_form_action(
    orbit: Orbit, Es: sp.Symbol, H: sp.Expr, q: sp.Symbol, p: sp.Symbol
) -> sp.Expr | None:
    """A symbolic J(E) for a libration, or None. SymPy only proposes: the caller checks it numerically."""
    if orbit.kind != "libration":
        return None

    def attempt() -> sp.Expr | None:
        V = H.subs(p, 0)
        roots = sp.solve(V - Es, q)
        if len(roots) != 2:
            return None
        sol = sp.solve(H - Es, p)
        branch = None
        for s in sol:
            for r in (orbit.s_expr,):
                if sp.simplify(s - r.subs(orbit.E, Es)) == 0:
                    branch = s
        if branch is None and sol:
            branch = sol[-1] if len(sol) == 2 else None
        if branch is None:
            return None
        lo, hi = roots
        val = sp.integrate(branch, (q, lo, hi))
        if val.has(sp.Integral) or val.has(sp.Piecewise):
            return None
        return sp.simplify(val / sp.pi)

    out = _bounded(attempt)
    return out if isinstance(out, sp.Expr) else None


def _action_angle(
    req: HamiltonianInput, names: _Names, limits: Limits, values: dict[str, mpmath.mpf]
) -> FieldToolReport:
    if names.n != 1:
        raise _refuse(
            "one_degree_of_freedom", "action_angle supports exactly one degree of freedom."
        )
    if req.hamiltonian is None or req.energy is None:
        raise _refuse(
            "input_incomplete", "Give the hamiltonian and the energy.", Status.PARSE_ERROR
        )
    H = _parse(req.hamiltonian, req, limits, "Hamiltonian")
    E_expr = _parse(req.energy, req, limits, "Energy")
    S = _System(names, [H, E_expr])
    q, p = S.q[0], S.p[0]
    if S.t in H.free_symbols:
        raise _refuse(
            "time_dependent",
            "H depends on time explicitly, so the energy is not conserved and the action is not defined by E",
        )
    energy_symbols = sorted(
        (s for s in E_expr.free_symbols if isinstance(s, sp.Symbol)), key=lambda s: s.name
    )
    params = S.params([H, E_expr])
    need = {s.name for s in params}
    missing = sorted(n for n in need if n not in values)
    if missing:
        raise _refuse(
            "values_missing",
            "Give numbers in values for: " + ", ".join(missing) + " (never assumed)",
            Status.PARSE_ERROR,
        )
    exact: dict[sp.Symbol, sp.Expr] = {}
    for s in params:
        exact[s] = _number(
            req.values[s.name]
            if s.name in req.values
            else next(v for k, v in req.values.items() if clean_name(k) == s.name),
            limits,
        )
    En = E_expr.subs(exact)
    if not En.is_number:
        raise _refuse("energy_not_numeric", "The energy must be a number or a symbol with a value.")
    Hn = H.subs(exact)
    with mpmath.workdps(DPS):
        try:
            orbit = Orbit(Hn, q, p, En, angle=req.coordinate_is_angle)
        except (ArithmeticError, ValueError, TypeError, mpmath.libmp.NoConvergence) as exc:
            raise _refuse(
                "orbit_not_found", "The orbit could not be analysed at these numbers."
            ) from exc
        if req.coordinate_is_angle:
            shifted = sp.simplify(Hn.subs(q, q + 2 * sp.pi) - Hn)
            if shifted != 0:
                raise _refuse(
                    "not_periodic",
                    "H(q + 2 pi, p) differs from H(q, p): q is not an angle with period 2 pi.",
                )
        J = orbit.action()
        T = orbit.period()
        omega = orbit.omega_numeric()
        ok_freq, rel_freq = check_frequency(orbit, omega, tol=1e-9)
        ok_action, rel_action = check_action(orbit, J, tol=1e-9)
        closed_J: sp.Expr | None = None
        closed_omega: sp.Expr | None = None
        closed_ok = False
        closed_note: str | None = None
        if len(energy_symbols) == 1 and E_expr == energy_symbols[0] and orbit.kind == "libration":
            Es = energy_symbols[0]
            closed_J = _closed_form_action(orbit, Es, H, q, p)
            if closed_J is not None:
                dJ = sp.diff(closed_J, Es)
                if dJ != 0:
                    closed_omega = sp.simplify(1 / dJ)
                checks_points = []
                for scale in (1, sp.Rational(6, 5), sp.Rational(3, 2)):
                    sub = {**exact, Es: En * scale}
                    try:
                        o2 = Orbit(
                            H.subs({k: v for k, v in sub.items() if k != Es}),
                            q,
                            p,
                            En * scale,
                            angle=False,
                        )
                        j_num = o2.action()
                        j_sym = mpmath.mpmathify(sp.N(closed_J.subs(sub), 30))
                        w_ok = True
                        if closed_omega is not None:
                            w_sym = mpmath.mpmathify(sp.N(closed_omega.subs(sub), 30))
                            w_ok = check_frequency(o2, w_sym, tol=1e-9)[0]
                        checks_points.append(
                            bool(abs(j_num - mpmath.re(j_sym)) < 1e-12 * max(1, abs(j_num)))
                            and w_ok
                        )
                    except (ArithmeticError, ValueError, TypeError, _Refuse):
                        continue
                closed_ok = len(checks_points) >= 2 and all(checks_points)
                if not closed_ok:
                    closed_J = closed_omega = None
                    closed_note = (
                        "SymPy's closed form did not agree with quadrature and is not shown"
                    )
    if not (ok_freq and ok_action):
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The action and frequency could not be confirmed by the independent quadratures.",
            checks=[
                _check(
                    f"T = 2 pi / omega, relative difference {mpmath.nstr(rel_freq, 3)}", ok_freq
                ),
                _check(
                    f"J against double-precision quadrature, relative difference {small_error(rel_action)}",
                    ok_action,
                ),
            ],
        )

    def nstr(x: Any) -> str:
        return str(mpmath.nstr(x, 15))

    rows = [
        FieldToolRow(
            label="Orbit",
            latex=r"\text{"
            + orbit.kind
            + r"}"
            + (
                rf",\ q \in [{nstr(orbit.a)},\ {nstr(orbit.b)}]"
                if orbit.kind == "libration"
                else r",\ q \in [0, 2\pi)"
            ),
        )
    ]
    if closed_J is not None:
        rows.append(
            FieldToolRow(
                label="Action", latex=rf"J(E) = \frac{{1}}{{2\pi}}\oint p\,dq = {_tex(closed_J)}"
            )
        )
        if closed_omega is not None:
            rows.append(
                FieldToolRow(
                    label="Frequency", latex=rf"\omega = \frac{{dE}}{{dJ}} = {_tex(closed_omega)}"
                )
            )
    rows.append(
        FieldToolRow(
            label="Action at your numbers", latex=rf"J \approx {nstr(J)}", condition="numerical"
        )
    )
    rows.append(
        FieldToolRow(
            label="Frequency at your numbers",
            latex=rf"\omega = dE/dJ \approx {nstr(omega)}",
            condition="numerical",
        )
    )
    rows.append(
        FieldToolRow(
            label="Period", latex=rf"T = 2\pi/\omega \approx {nstr(T)}", condition="numerical"
        )
    )
    checks: list[FieldToolCheck] = [
        _check(
            "numerical: the period T = closed integral of dq/qdot (mpmath Gauss-Legendre) equals 2 pi / omega, "
            f"relative difference {mpmath.nstr(rel_freq, 3)}; omega was checked numerically",
            True,
        ),
        _check(
            f"numerical: J agrees with a double-precision scipy quadrature (relative difference {small_error(rel_action)})",
            True,
        ),
    ]
    if closed_J is not None:
        checks.append(
            _check(
                "numerical: the closed form J(E) and omega(E) agree with quadrature at three energies",
                True,
            )
        )
    conditions = [
        "Convention: J = (1/2 pi) closed integral p dq; omega = dE/dJ; for a libration p = +-sqrt branch between "
        "the turning points, for a rotation the angle runs over one period 2 pi.",
        "The orbit kind was decided from the sign of E - V(q) with V(q) = H(q, 0) at the turning points and a "
        "finite probe outside them, not proved globally.",
    ]
    if closed_note:
        conditions.append(closed_note)
    if closed_J is None:
        conditions.append(
            "No closed form was established: the values are numerical at the numbers given."
        )
    return FieldToolReport(
        status=Status.OK,
        message="Action variable and frequency, checked numerically.",
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


# ------------------------------------------------------------------------------------ entry point


def hamiltonian_mechanics(req: HamiltonianInput, limits: Limits) -> FieldToolReport:
    started = time_module.monotonic()
    try:
        names = _Names(
            req, source=" ".join(filter(None, [req.hamiltonian, req.lagrangian, req.f, req.g]))
        )
        values = _values(req, limits)
        report = {
            "equations": _equations,
            "legendre": _legendre,
            "poisson_bracket": _bracket_action,
            "canonical_check": _canonical,
            "action_angle": _action_angle,
        }[req.action](req, names, limits, values)
    except _Refuse as exc:
        report = FieldToolReport(status=exc.status, message=exc.message)
    except (ArithmeticError, ValueError, TypeError, mpmath.libmp.NoConvergence):
        report = FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="The computation could not be completed numerically, so nothing is shown.",
        )
    report.duration_ms = round((time_module.monotonic() - started) * 1000)
    return report


def op_hamiltonian_mechanics(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = HamiltonianInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the hamiltonian_mechanics arguments (check the action and the field names).",
        ).model_dump(mode="json")
    limits = Limits.model_validate(payload["limits"]) if "limits" in payload else Limits()
    return hamiltonian_mechanics(request, limits).model_dump(mode="json")


__all__ = [
    "HamiltonianInput",
    "Orbit",
    "check_action",
    "check_bracket",
    "check_frequency",
    "check_legendre",
    "hamiltonian_mechanics",
    "op_hamiltonian_mechanics",
    "poisson_bracket",
    "symplectic_matrix",
    "transformed_flow_check",
]
