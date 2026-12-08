"""A point mass released from rest on a frictionless curve the USER proposes, in a conservative potential and a
metric the USER gives.

Nothing here knows a named problem. The speed along the curve is fixed by energy conservation,
`v = sqrt(2 (V(q_start) - V(q)))`, and the length element by the metric, `ds^2 = g_ij dq^i dq^j`. With
`G(p) = g(q', q')` and `U(p) = V(q(p))` the descent time from rest at `p_start` to `p_end` is

    T = integral of sqrt(G(p)) / sqrt(2 (U(p_start) - U(p))) dp.

Actions: `arc_length`, `time_integral` (the formulation only, never evaluated), `time`, `isochrony`, `compare`.

SymPy only builds the formulation (derivatives, the contraction with the metric, a candidate antiderivative).
A number is shown only if two legs that do not share the route agree to 1e-8 (relative):

1. mpmath tanh-sinh quadrature of the formulation, with a substitution that regularises both endpoints and the
   integrand evaluated at 100 digits;
2. integration of the equation of motion `G p'' + G'/2 p'^2 + U' = 0` from rest (scipy `solve_ivp`, tight
   tolerances, arrival time by event detection), which never evaluates the energy integral.

The shown `G` and `U` are also compared with a numerical reading of the ORIGINAL input (central differences of
the curve with mpmath, the metric and the potential evaluated at the curve's points).

The curve, the potential, the metric, the endpoints and every number are the user's: nothing is defaulted
(without a metric the coordinates are Cartesian and Euclidean, and the result says so). The result states facts
about the proposed curve; it never says that a curve is optimal ("the fastest of these candidates") and it
never says that a curve is isochronous in general ("consistent with isochrony on these starts").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .clock import TimeUp, stop_at
from .errors import (
    LimitError,
    MinervaMathError,
    ParseError,
    UnsupportedInput,
    diagnostic_of,
)
from .latexprint import to_latex
from .models import ExpressionInput, Limits, Status
from .notation.models import InputAware

# --- constants of the checks ------------------------------------------------------------------
QUAD_DPS = 30  # precision of the quadrature's nodes
EVAL_DPS = 100  # precision at which the integrand is evaluated (the cancellation U0 - U lives here)
AGREE_TOL = 1e-8  # the two legs of a time agree to this relative difference
QUAD_ERROR_MAX = 1e-12  # relative error estimate of the quadrature
ADMISSIBILITY_SAMPLES = 240
ISOCHRONOUS_BELOW = 1e-9  # relative spread of the times: consistent with isochrony below this
NOT_ISOCHRONOUS_ABOVE = 1e-6  # ... and clearly not above this
TIME_SHARE = 0.85
START_OFFSET = 1e-3  # the equation of motion starts this share of the first-order time after rest
MAX_STARTS = 12
MAX_CURVES = 4

Action = Literal["arc_length", "time_integral", "time", "isochrony", "compare"]
ResultKind = Literal["closed_form", "representation", "numeric", "verdict"]
Verdict = Literal[
    "consistent_with_isochrony", "not_isochronous", "undecided", "fastest_of_these_candidates"
]
Reason = Literal[
    "value_missing",
    "input_incomplete",
    "curve_incomplete",
    "unreadable_input",
    "unsupported_form",
    "too_many_coordinates",
    "start_is_equilibrium",
    "energy_not_sufficient",
    "curve_misses_endpoint",
    "curves_do_not_share_endpoints",
    "metric_not_symmetric",
    "metric_degenerate",
    "metric_not_positive_on_curve",
    "speed_not_real",
    "quadrature_failed",
    "legs_disagree",
    "form_check_failed",
    "end_not_reached",
    "resource_limit",
]


# --- models ------------------------------------------------------------------------------------
class CurveSpec(BaseModel):
    """One candidate for `compare`: its own parameter and range, the shared coordinates, metric and potential."""

    label: str = Field(min_length=1, max_length=60)
    parameter: str | None = Field(default=None, max_length=40)
    curve: dict[str, str] = Field(max_length=3)
    start: str = Field(max_length=200)
    end: str = Field(max_length=200)


class CurveMotionInput(BaseModel):
    """Every field is the user's. `values` gives numbers to the remaining symbols of numeric actions."""

    action: Action
    coordinates: list[str] = Field(min_length=1, max_length=8)
    metric: list[list[str]] | None = None
    parameter: str | None = Field(default=None, max_length=40)
    curve: dict[str, str] | None = None
    potential: str | None = Field(default=None, max_length=4000)
    start: str | None = Field(default=None, max_length=200)
    end: str | None = Field(default=None, max_length=200)
    starts: list[str] = Field(default_factory=list, max_length=MAX_STARTS)
    start_range: list[str] = Field(default_factory=list, max_length=2)
    count: int | None = Field(default=None, ge=2, le=MAX_STARTS)
    curves: list[CurveSpec] = Field(default_factory=list, max_length=MAX_CURVES)
    start_point: dict[str, str] | None = None
    end_point: dict[str, str] | None = None
    assumptions: dict[str, list[str]] = Field(default_factory=dict)
    format: Literal["latex", "text"] = "latex"
    values: dict[str, str | int | float] = Field(default_factory=dict, max_length=32)


class CurveMotionCheck(BaseModel):
    """One named leg. `passed` is None when the leg was not run (and `detail` says why)."""

    name: str
    passed: bool | None
    relative_difference: float | None = None
    detail: str = ""


class TimeEntry(BaseModel):
    label: str = ""
    start: str
    value: str  # decimal digits, the quadrature value
    verified: bool = True


class CurveMotionResult(InputAware):
    status: Status
    action: Action | None = None
    result_kind: ResultKind | None = None
    result_latex: str | None = None
    representation_latex: str | None = None
    metric_note: str = ""
    notes: list[str] = Field(default_factory=list)  # e.g. "parameter read as t"
    times: list[TimeEntry] = Field(default_factory=list)
    length: str | None = None
    verdict: Verdict | None = None
    spread_relative: float | None = None
    symbolic_leg: Literal["zero", "not_decided", "not_run"] | None = None
    conditions: list[str] = Field(default_factory=list)
    checks: list[CurveMotionCheck] = Field(default_factory=list)
    reason: Reason | None = None
    message: str = ""
    duration_ms: int = 0


PARAMETER_NOTE = "parameter read as "
EUCLIDEAN_NOTE = "Euclidean metric in Cartesian coordinates (no metric given)"


class _Stop(Exception):
    """A refusal with its status and closed reason; the message is safe to show."""

    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


class _OutOfTime(Exception):
    pass


# --- reading the input -------------------------------------------------------------------------
@dataclass
class _Context:
    data: CurveMotionInput
    limits: Limits
    deadline: float
    assumptions: dict[str, list[str]]
    coords: list[str]
    metric: list[list[sp.Expr]] | None
    potential: sp.Expr | None
    values: dict[str, sp.Expr]
    notes: list[str] = field(default_factory=list)


@dataclass
class _Curve:
    p: sp.Symbol
    q: list[sp.Expr]
    raw_q: list[sp.Expr]
    G: sp.Expr  # as shown
    U: sp.Expr | None
    free: list[sp.Symbol]  # symbols left that are not given a value
    parameter: str
    ctx: _Context


def _read(ctx: _Context, text: str, assumptions: dict[str, list[str]] | None = None) -> sp.Expr:
    from .ops import parse_expression

    return parse_expression(
        ExpressionInput(
            input=text, format=ctx.data.format, assumptions=assumptions or ctx.assumptions
        ),
        ctx.limits,
    )


def _check_time(ctx: _Context) -> None:
    if time.monotonic() > ctx.deadline:
        raise _OutOfTime


def _by_name(expr: sp.Expr, mapping: dict[str, sp.Expr]) -> sp.Expr:
    return expr.xreplace({s: mapping[s.name] for s in expr.free_symbols if s.name in mapping})


def _value(ctx: _Context, text: str, what: str) -> sp.Expr:
    """A number the user gave (an expression free of symbols once `values` are put in)."""
    expr = _by_name(_read(ctx, text), ctx.values)
    if expr.free_symbols or not expr.is_real:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            f"the {what} must be a real number; give a value for every symbol it contains under `values`",
        )
    return expr


def _bare(name: str) -> str:
    """`\\theta`, `θ`, `\\theta_{1}` mean the symbol the parser reads, `theta`, `theta_1`."""
    from .notation.names import read_command_name

    return read_command_name(name) or name


def _normalised(data: CurveMotionInput) -> CurveMotionInput:
    """The declared names (coordinates, parameters, assumption and value keys) in their bare spelling."""

    def keys(d: dict[str, Any] | None) -> Any:
        return None if d is None else {_bare(k): v for k, v in d.items()}

    return data.model_copy(
        update={
            "coordinates": [_bare(n) for n in data.coordinates],
            "parameter": _bare(data.parameter) if data.parameter else data.parameter,
            "curve": keys(data.curve),
            "start_point": keys(data.start_point),
            "end_point": keys(data.end_point),
            "assumptions": keys(data.assumptions),
            "values": keys(data.values),
            "curves": [
                spec.model_copy(
                    update={
                        "parameter": _bare(spec.parameter) if spec.parameter else spec.parameter,
                        "curve": keys(spec.curve),
                    }
                )
                for spec in data.curves
            ],
        }
    )


def _context(data: CurveMotionInput, limits: Limits, deadline: float) -> _Context:
    data = _normalised(data)
    if len(data.coordinates) > 3:
        raise _Stop(
            Status.UNSUPPORTED,
            "too_many_coordinates",
            "at most 3 coordinates are supported (more than three would need a larger search "
            "than this operation does)",
        )
    if len(set(data.coordinates)) != len(data.coordinates):
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the coordinate names must differ")
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    for name in data.coordinates:
        assumptions.setdefault(name, ["real"])
    if data.parameter:
        assumptions.setdefault(data.parameter, ["real"])
    for spec in data.curves:
        if spec.parameter:
            assumptions.setdefault(spec.parameter, ["real"])
    ctx = _Context(data, limits, deadline, assumptions, list(data.coordinates), None, None, {})
    for name, raw in data.values.items():
        try:
            number: sp.Expr = sp.Rational(str(raw))
        except (TypeError, ValueError):
            try:
                number = _read(ctx, str(raw))
            except MinervaMathError as exc:
                raise _Stop(
                    Status.PARSE_ERROR,
                    "unreadable_input",
                    f"the value given for {name} could not be read as a number",
                ) from exc
        if number.free_symbols or not number.is_real:
            raise _Stop(
                Status.PARSE_ERROR,
                "unreadable_input",
                f"the value given for {name} must be a real number",
            )
        ctx.values[name] = number
    n = len(ctx.coords)
    if data.metric is not None:
        if len(data.metric) != n or any(len(row) != n for row in data.metric):
            raise _Stop(
                Status.PARSE_ERROR,
                "input_incomplete",
                f"the metric must be a {n} x {n} list of expressions",
            )
        ctx.metric = [[_read(ctx, entry) for entry in row] for row in data.metric]
    if data.potential is not None:
        ctx.potential = _read(ctx, data.potential)
    return ctx


def _infer_parameter(ctx: _Context, curve: dict[str, str]) -> str:
    """The curve's parameter when the caller left it out: only if exactly one symbol can be it.

    Candidates are the free symbols of the curve expressions that are not a coordinate, not a name
    given under `values`, and not a symbol the potential or the metric uses (those are constants of
    the problem: g, m, R...). Zero or several candidates are refused, naming them: never a guess.
    """
    if set(curve) != set(ctx.coords):
        return ""  # reported as curve_incomplete by the caller
    used: set[str] = set(ctx.values) | set(ctx.coords)
    if ctx.potential is not None:
        used |= {s.name for s in ctx.potential.free_symbols}
    if ctx.metric is not None:
        used |= {s.name for row in ctx.metric for e in row for s in e.free_symbols}
    found: set[str] = set()
    for text in curve.values():
        found |= {s.name for s in _read(ctx, text).free_symbols}
    candidates = sorted(found - used)
    if len(candidates) == 1:
        name = candidates[0]
        ctx.assumptions.setdefault(name, ["real"])
        ctx.notes.append(
            f"{PARAMETER_NOTE}{name} (the only free symbol of the curve that is not a coordinate, "
            "a given value, or a symbol of the potential or metric)"
        )
        return name
    if not candidates:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "no parameter was given and the curve has no free symbol that could be one; "
            "pass `parameter`",
        )
    raise _Stop(
        Status.PARSE_ERROR,
        "input_incomplete",
        "no parameter was given and several symbols of the curve could be it ("
        + ", ".join(candidates)
        + "); pass `parameter`",
    )


def _build(
    ctx: _Context, parameter: str | None, curve: dict[str, str] | None, need_potential: bool
) -> _Curve:
    if not curve:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "a curve (each coordinate as an expression in the parameter) is needed",
        )
    missing = [n for n in ctx.coords if n not in curve]
    if set(curve) - set(ctx.coords):
        raise _Stop(
            Status.PARSE_ERROR,
            "curve_incomplete",
            "the curve must give every coordinate, and only the declared coordinates",
        )
    if not parameter:
        if len(missing) == 1:
            parameter = missing[0]
            ctx.notes.append(
                f"{PARAMETER_NOTE}{parameter} (the curve is given as a graph over {parameter})"
            )
        elif not missing:
            parameter = _infer_parameter(ctx, curve)
    graph = parameter in ctx.coords if parameter else False
    if graph:
        if missing not in ([], [parameter]):
            raise _Stop(
                Status.PARSE_ERROR,
                "curve_incomplete",
                "the curve must give every coordinate except the one that is the parameter",
            )
    elif missing or not parameter:
        raise _Stop(
            Status.PARSE_ERROR,
            "curve_incomplete",
            "the curve must give every coordinate, and only the declared coordinates",
        )
    if parameter is None:  # unreachable: the branches above refuse it
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "a parameter is needed")
    if need_potential and ctx.potential is None:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "the potential V (per unit mass) is the user's and has no default",
        )
    p = sp.Symbol(parameter, **{a: True for a in ctx.assumptions.get(parameter, ["real"])})
    # assumptions given as lists of names; rebuild the symbol the parser makes for the parameter
    raw_opt: list[sp.Expr | None] = []
    for name in ctx.coords:
        if name not in curve:
            raw_opt.append(None)  # the graph's own coordinate: the parameter itself
            continue
        expr = _by_name(_read(ctx, curve[name]), ctx.values)
        syms = {s.name: s for s in expr.free_symbols}
        if parameter in syms:
            p = syms[parameter]
        raw_opt.append(expr)
    filled: list[sp.Expr] = [p if e is None else e for e in raw_opt]
    if graph and parameter in curve and filled[ctx.coords.index(parameter)] != p:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            f"the parameter {parameter} is also a coordinate: its own curve entry must be omitted "
            f"or be exactly {parameter}",
        )
    raw_q = filled
    q = [e.xreplace({s: p for s in e.free_symbols if s.name == parameter}) for e in filled]
    sub = dict(zip(ctx.coords, q, strict=True))
    dq = [sp.diff(e, p) for e in q]
    if ctx.metric is None:
        ctx.notes.append(EUCLIDEAN_NOTE)
        G_raw: sp.Expr = sum((d * d for d in dq), sp.Integer(0))
    else:
        g = [[_by_name(entry, {**ctx.values, **sub}) for entry in row] for row in ctx.metric]
        G_raw = sum(
            (g[i][j] * dq[i] * dq[j] for i in range(len(q)) for j in range(len(q))), sp.Integer(0)
        )
    G = G_raw
    try:
        with stop_at(min(ctx.deadline, time.monotonic() + 4.0)):
            simplified = sp.simplify(G_raw)
        if simplified.count_ops() <= G_raw.count_ops():
            G = simplified
    except (TimeUp, RecursionError):
        pass
    U = None
    if ctx.potential is not None:
        U = _by_name(ctx.potential, {**ctx.values, **sub})
    free = sorted(
        {s for s in (G.free_symbols | (U.free_symbols if U is not None else set())) if s != p}
        | {s for e in q for s in e.free_symbols if s != p},
        key=lambda s: s.name,
    )
    return _Curve(p, q, raw_q, G, U, free, parameter, ctx)


# --- numeric helpers -----------------------------------------------------------------------------
def _fn(expr: sp.Expr, *symbols: sp.Symbol) -> Any:
    return sp.lambdify(symbols, expr, modules="mpmath")


def _call(f: Any, *args: Any) -> Any:
    try:
        out = f(*args)
    except (ZeroDivisionError, ValueError, TypeError, OverflowError, ArithmeticError):
        return None
    return out


def _real(x: Any) -> Any:
    """A real mpmath number, or None for an undefined, infinite, NaN or non-real value."""
    if x is None:
        return None
    try:
        if isinstance(x, mpmath.mpc):
            if abs(x.imag) > mpmath.mpf(10) ** -30 * (1 + abs(x.real)):
                return None
            x = x.real
        x = mpmath.mpf(x)
    except (TypeError, ValueError):
        return None
    if not mpmath.isfinite(x):
        return None
    return x


def _mpf(x: sp.Expr) -> Any:
    return mpmath.mpmathify(str(sp.N(x, EVAL_DPS + 10)))


def times_agree(a: float | Any, b: float | Any, tol: float = AGREE_TOL) -> tuple[bool, float]:
    """The agreement check of the two legs: relative difference and whether it is within `tol`."""
    a = mpmath.mpf(a)
    b = mpmath.mpf(b)
    scale = max(abs(a), abs(b))
    if scale == 0:
        return True, 0.0
    rel = float(abs(a - b) / scale)
    return rel <= tol, rel


def _digits(x: Any, n: int = 15) -> str:
    return str(mpmath.nstr(x, n))


# --- checks of the shown forms against the original input --------------------------------------
def _sample_points(lo: Any, hi: Any, count: int = 7) -> list[Any]:
    return [lo + (hi - lo) * mpmath.mpf(k) / (count + 1) for k in range(1, count + 1)]


def _check_forms(c: _Curve, lo: sp.Expr, hi: sp.Expr, checks: list[CurveMotionCheck]) -> None:
    """The shown G (and U) against a numerical reading of the original curve, metric and potential."""
    ctx = c.ctx
    n = len(c.q)
    q_fn = [_fn(e, c.p) for e in c.raw_q]
    coord_syms = [sp.Symbol(name, real=True) for name in ctx.coords]

    # the metric entries and potential read by name, so their symbols match `coord_syms`
    def named(expr: sp.Expr) -> sp.Expr:
        return expr.xreplace({s: sp.Symbol(s.name, real=True) for s in expr.free_symbols})

    g_fn = None
    if ctx.metric is not None:
        entries = [[named(_by_name(e, ctx.values)) for e in row] for row in ctx.metric]
        g_fn = [[_fn(e, *coord_syms) for e in row] for row in entries]
    v_fn = None
    if c.U is not None and ctx.potential is not None:
        v_fn = _fn(named(_by_name(ctx.potential, ctx.values)), *coord_syms)
    G_fn = _fn(c.G, c.p)
    U_fn = _fn(c.U, c.p) if c.U is not None else None
    worst = mpmath.mpf(0)
    with mpmath.workdps(50):
        lo_m, hi_m = _mpf(lo), _mpf(hi)
        for pt in _sample_points(lo_m, hi_m):
            q = [f(pt) for f in q_fn]
            dq = [mpmath.diff(f, pt) for f in q_fn]
            if g_fn is None:
                ref = sum((d * d for d in dq), mpmath.mpf(0))
            else:
                ref = mpmath.mpf(0)
                for i in range(n):
                    for j in range(n):
                        ref += g_fn[i][j](*q) * dq[i] * dq[j]
            shown = _call(G_fn, pt)
            ref_r, shown_r = _real(ref), _real(shown)
            if ref_r is None or shown_r is None:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "speed_not_real",
                    "the curve, the metric or the speed form is not real at a sample point of the interval",
                )
            worst = max(worst, abs(ref_r - shown_r) / (1 + abs(ref_r)))
            if v_fn is not None and U_fn is not None:
                vr, ur = _real(_call(v_fn, *q)), _real(_call(U_fn, pt))
                if vr is None or ur is None:
                    raise _Stop(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "speed_not_real",
                        "the potential is not real at a sample point of the curve",
                    )
                worst = max(worst, abs(vr - ur) / (1 + abs(vr)))
    passed = worst < mpmath.mpf(10) ** -20
    checks.append(
        CurveMotionCheck(
            name="forms_against_original_input",
            passed=passed,
            relative_difference=float(worst),
            detail="the speed form g(q', q') and the potential along the curve against central "
            "differences of the original curve, metric and potential at 7 sample points",
        )
    )
    if not passed:
        raise _Stop(
            Status.NOT_VERIFIED,
            "form_check_failed",
            "the formulation did not agree with a numerical reading of the input, so nothing is shown",
        )


def _check_metric(c: _Curve, lo: sp.Expr, hi: sp.Expr) -> None:
    """Symmetry and non-degeneracy of the metric, and a real positive speed form, at interior points."""
    ctx = c.ctx
    if ctx.metric is None:
        return
    n = len(c.q)
    sub = dict(zip(ctx.coords, c.q, strict=True))
    g = [[_by_name(e, {**ctx.values, **sub}) for e in row] for row in ctx.metric]
    g_fn = [[_fn(e, c.p) for e in row] for row in g]
    with mpmath.workdps(40):
        lo_m, hi_m = _mpf(lo), _mpf(hi)
        for pt in _sample_points(lo_m, hi_m, 11):
            m = mpmath.matrix(n, n)
            scale = mpmath.mpf(1)
            for i in range(n):
                for j in range(n):
                    v = _real(_call(g_fn[i][j], pt))
                    if v is None:
                        raise _Stop(
                            Status.CONDITIONS_NOT_SATISFIED,
                            "speed_not_real",
                            "a metric entry is not real or not defined at a sample point of the curve",
                        )
                    m[i, j] = v
                    scale = max(scale, abs(v))
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(m[i, j] - m[j, i]) > mpmath.mpf(10) ** -25 * scale:
                        raise _Stop(
                            Status.PARSE_ERROR,
                            "metric_not_symmetric",
                            "the metric is not symmetric on the curve (it is never symmetrised)",
                        )
            if abs(mpmath.det(m)) < mpmath.mpf(10) ** -25 * scale**n:
                raise _Stop(
                    Status.UNSUPPORTED,
                    "metric_degenerate",
                    "the metric is degenerate at a sample point of the curve (det g = 0)",
                )


def _speed_samples_positive(c: _Curve, lo: Any, hi: Any) -> None:
    G_fn = _fn(c.G, c.p)
    for pt in _sample_points(lo, hi, 25):
        v = _real(_call(G_fn, pt))
        if v is None:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "g(q', q') is not real or not defined at a sample point of the curve",
            )
        if v <= 0:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "metric_not_positive_on_curve",
                "g(q', q') is not positive at a sample point: the curve has no real length element there",
            )


# --- the descent time ------------------------------------------------------------------------
@dataclass
class _Timed:
    value: Any  # mpf, the quadrature value
    quad_error: float
    motion: Any | None
    rel: float | None
    turning: bool


def _check_endpoints(c: _Curve, lo: sp.Expr, hi: sp.Expr, ends: tuple[sp.Expr, sp.Expr]) -> None:
    ctx = c.ctx
    for given, at in ((ctx.data.start_point, ends[0]), (ctx.data.end_point, ends[1])):
        if not given:
            continue
        if set(given) != set(ctx.coords):
            raise _Stop(
                Status.PARSE_ERROR,
                "input_incomplete",
                "an endpoint must give every coordinate",
            )
        for name, text in given.items():
            want = _value(ctx, text, "endpoint coordinate")
            got = c.q[ctx.coords.index(name)].xreplace({c.p: at})
            with mpmath.workdps(40):
                diff = abs(_mpf(sp.N(got - want, 60)))
                if diff > mpmath.mpf(10) ** -25:
                    raise _Stop(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "curve_misses_endpoint",
                        "the curve does not pass through the given endpoint at the given parameter value",
                    )


def _time(c: _Curve, p0: sp.Expr, p1: sp.Expr, checks: list[CurveMotionCheck]) -> _Timed:
    """The verified descent time from rest at p0 to p1 (both legs), or a refusal."""
    U = _need_potential(c)
    ctx = c.ctx
    if c.free:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            "a numeric action needs a value for every remaining symbol (" + _names(c.free) + ")",
        )
    if p0 == p1:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the start and end values are equal")
    lo_e, hi_e = (p0, p1) if bool(p0 < p1) else (p1, p0)
    with mpmath.workdps(EVAL_DPS):
        p0m, p1m = _mpf(p0), _mpf(p1)
        lo, hi = min(p0m, p1m), max(p0m, p1m)
        delta = p1m - p0m
        _check_metric(c, lo_e, hi_e)
        _check_forms(c, lo_e, hi_e, checks)
        _speed_samples_positive(c, lo, hi)
        U_fn = _fn(U, c.p)
        G_fn = _fn(c.G, c.p)
        U0 = _real(_call(U_fn, p0m))
        if U0 is None:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at the start",
            )
        # equilibrium at the start: the force along the arc, dV/ds = U'(p)/sqrt(G), is zero
        dU = sp.diff(U, c.p)
        dU_fn = _fn(dU, c.p)
        dU0 = _real(_call(dU_fn, p0m))
        scale = 1 + abs(U0)
        G0 = _real(_call(G_fn, p0m))
        g_ref = _real(_call(G_fn, (p0m + p1m) / 2))
        singular = (
            G0 is not None
            and g_ref is not None
            and abs(G0) <= mpmath.mpf(10) ** -30 * (1 + abs(g_ref))
        )
        if singular:
            # g(q', q') = 0 at the start (a cusp of the parametrisation): U'(p) = 0 there tells nothing
            # about the force along the arc, so the limit of U'/sqrt(G) towards the end decides it
            _decide_cusp_force(dU_fn, G_fn, p0m, delta, scale)
        elif dU0 is None or abs(dU0) <= mpmath.mpf(10) ** -30 * scale:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "start_is_equilibrium",
                "the force along the curve is zero at the start: released from rest the mass does not move",
            )
        # admissibility: the speed must be real between the ends (U < U0 strictly), U(end) <= U0
        fractions = [mpmath.mpf(k) / ADMISSIBILITY_SAMPLES for k in range(1, ADMISSIBILITY_SAMPLES)]
        fractions += [mpmath.mpf(10) ** -e for e in (2, 4, 6)]
        fractions += [1 - mpmath.mpf(10) ** -e for e in (2, 4, 6)]
        worst_margin = None
        for t in fractions:
            u = _real(_call(U_fn, p0m + delta * t))
            if u is None:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "speed_not_real",
                    "the potential is not real at a sample point of the curve",
                )
            margin = U0 - u
            worst_margin = margin if worst_margin is None else min(worst_margin, margin)
            if margin <= 0:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "energy_not_sufficient",
                    "released from rest at the start the mass cannot reach every point of the interval: "
                    "V(q(p)) is not below V(q(start)) there",
                )
        ue = _real(_call(U_fn, p1m))
        if ue is None:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at the end",
            )
        end_margin = U0 - ue
        tol = mpmath.mpf(10) ** -40 * scale
        if end_margin < -tol:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "energy_not_sufficient",
                "the end is higher than the start in the potential: the mass cannot get there from rest",
            )
        turning = abs(end_margin) <= tol
        checks.append(
            CurveMotionCheck(
                name="energy_admissible",
                passed=True,
                detail="V(q(p)) is below V(q(start)) at every sampled interior point"
                + ("; the end is a turning point (zero speed)" if turning else ""),
            )
        )
        # leg 1: tanh-sinh quadrature of the formulation, ends regularised by p = p0 + delta sin^2(pi u / 2)
        sqrtG_fn = G_fn

        # at a cusp U0 - U(p) vanishes like (p - p0)^2: the nodes next to the start need more digits
        dps = 3 * EVAL_DPS if singular else EVAL_DPS
        with mpmath.workdps(dps):
            U0_hi = _call_real(U_fn, p0m)

        def integrand(u: Any) -> Any:
            with mpmath.workdps(dps):
                s = mpmath.sin(mpmath.pi * u / 2)
                p = p0m + delta * s * s
                dUv = U0_hi - _call_real(U_fn, p)
                g = _call_real(sqrtG_fn, p)
                if dUv <= 0 or g <= 0:
                    raise _QuadFail
                jac = abs(delta) * mpmath.pi / 2 * mpmath.sin(mpmath.pi * u)
                return mpmath.sqrt(g) / mpmath.sqrt(2 * dUv) * jac

        try:
            with mpmath.workdps(QUAD_DPS):
                value, err = mpmath.quad(integrand, [0, 1], error=True, maxdegree=10)
        except (_QuadFail, ZeroDivisionError, ValueError, TypeError):
            raise _Stop(
                Status.NOT_VERIFIED,
                "quadrature_failed",
                "the quadrature of the time integral did not run (the integrand is not real or not "
                "defined somewhere on the interval)",
            ) from None
        value = _real(value)
        if value is None or value <= 0 or err > QUAD_ERROR_MAX * abs(value):
            raise _Stop(
                Status.NOT_VERIFIED,
                "quadrature_failed",
                "the quadrature of the time integral did not converge to its tolerance, so no time is shown",
            )
        checks.append(
            CurveMotionCheck(
                name="quadrature_of_formulation",
                passed=True,
                relative_difference=float(err / abs(value)),
                detail="tanh-sinh quadrature at 100 digits; the number is its error estimate relative to T",
            )
        )
    # leg 2: the equation of motion
    t_motion = _integrate_motion(c, p0, p1, float(value), turning, float(delta), singular)
    if t_motion is None:
        raise _Stop(
            Status.NOT_VERIFIED,
            "end_not_reached",
            "the integration of the equation of motion did not reach the end, so no time is shown",
        )
    ok, rel = times_agree(value, t_motion)
    checks.append(
        CurveMotionCheck(
            name="equation_of_motion",
            passed=ok,
            relative_difference=rel,
            detail="arrival time of the integrated equation of motion from rest, against the quadrature",
        )
    )
    if not ok:
        raise _Stop(
            Status.NOT_VERIFIED,
            "legs_disagree",
            "the quadrature and the integrated equation of motion disagree, so no time is shown",
        )
    _check_time(ctx)
    return _Timed(value, float(err / abs(value)), t_motion, rel, turning)


def _decide_cusp_force(dU_fn: Any, G_fn: Any, p0m: Any, delta: Any, scale: Any) -> None:
    """At a start where g(q', q') = 0 the tangential force U'/sqrt(G) is its limit towards the end.

    Evaluated at p0 + delta 10^-k for several k: the values must be stable (successive ones within 1e-3)
    and nonzero; values that shrink towards zero are an equilibrium, anything else is undecided. Both are
    refused: nothing is guessed.
    """
    vals: list[Any] = []
    for k in (4, 6, 8, 10, 12):
        p = p0m + delta * mpmath.mpf(10) ** -k
        d, g = _real(_call(dU_fn, p)), _real(_call(G_fn, p))
        if d is None or g is None or g <= 0:
            vals = []
            break
        vals.append(d / mpmath.sqrt(g))
    floor = mpmath.mpf(10) ** -20 * scale
    if vals and all(abs(v) <= floor for v in vals):
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "start_is_equilibrium",
            "the force along the curve is zero at the start: released from rest the mass does not move",
        )
    stable = len(vals) == 5 and all(
        v * vals[0] > 0 and abs(v - vals[0]) <= mpmath.mpf(10) ** -3 * abs(vals[0]) for v in vals
    )
    if not stable or abs(vals[0]) <= floor:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "start_is_equilibrium",
            "g(q', q') is zero at the start and the force along the curve there could not be decided "
            "from its limit, so nothing is shown",
        )


def _need_potential(c: _Curve) -> sp.Expr:
    if c.U is None:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the potential is needed")
    return c.U


class _QuadFail(Exception):
    pass


def _call_real(f: Any, *args: Any) -> Any:
    out = _real(_call(f, *args))
    if out is None:
        raise _QuadFail
    return out


def _names(symbols: list[sp.Symbol]) -> str:
    return ", ".join(s.name for s in symbols)


def _float_fn(expr: sp.Expr, p: sp.Symbol, at: float) -> Any:
    """A float function of p: numpy when it evaluates there, else mpmath wrapped."""
    import numpy as np

    try:
        f = sp.lambdify(p, expr, modules="numpy")
        with np.errstate(all="ignore"):
            v = f(at)
        if np.isfinite(float(v)):

            def g(x: float) -> float:
                with np.errstate(all="ignore"):
                    return float(f(x))

            return g
    except (TypeError, ValueError, NameError, ArithmeticError):
        pass
    h = sp.lambdify(p, expr, modules="mpmath")

    def m(x: float) -> float:
        with mpmath.workdps(30):
            out = _real(_call(h, mpmath.mpf(x)))
        return float("nan") if out is None else float(out)

    return m


CUSP_OFFSET = 1e-4  # share of the span at which the motion is started from a cusp (g(q', q') = 0)


def _integrate_motion(
    c: _Curve,
    p0: sp.Expr,
    p1: sp.Expr,
    t_hint: float,
    turning: bool,
    delta: float,
    singular: bool = False,
) -> float | None:
    """Arrival time of the equation of motion `G p'' + G'/2 p'^2 + U' = 0` released from rest at p0."""
    import numpy as np
    from scipy.integrate import solve_ivp

    U = _need_potential(c)
    P0, P1 = float(sp.N(p0, 30)), float(sp.N(p1, 30))
    G = _float_fn(c.G, c.p, P0)
    dG = _float_fn(sp.diff(c.G, c.p), c.p, P0)
    dU = _float_fn(sp.diff(U, c.p), c.p, P0)
    span = abs(P1 - P0)
    if singular:
        start = _cusp_start(c, p0, p1)
        if start is None:
            return None
        t0, pe, ve = start
        direction = 1.0 if P1 > P0 else -1.0
        y0 = [pe, ve]
    else:
        a = -dU(P0) / G(P0)
        if not np.isfinite(a) or a == 0:
            return None
        direction = 1.0 if a > 0 else -1.0
        t0 = START_OFFSET * float(np.sqrt(2 * span / abs(a)))
        y0 = [P0 + a * t0 * t0 / 2, a * t0]

    def rhs(_t: float, y: list[float]) -> list[float]:
        g = G(y[0])
        return [y[1], -(0.5 * dG(y[0]) * y[1] * y[1] + dU(y[0])) / g]

    if turning:

        def event(_t: float, y: list[float]) -> float:
            return y[1]

        event.direction = -direction  # type: ignore[attr-defined]
    else:

        def event(_t: float, y: list[float]) -> float:
            return direction * (y[0] - P1)

        event.direction = 1.0  # type: ignore[attr-defined]
    event.terminal = True  # type: ignore[attr-defined]
    with np.errstate(all="ignore"):
        sol = solve_ivp(
            rhs,
            (t0, t0 + 4 * t_hint + 1e-9),
            y0,
            method="DOP853",
            rtol=1e-13,
            atol=1e-16 * max(1.0, abs(P0), abs(P1)),
            events=event,
        )
    if sol.status != 1 or len(sol.t_events[0]) == 0:
        return None
    if turning:
        reached = float(sol.y_events[0][0][0])
        if abs(reached - P1) > 1e-6 * max(span, 1e-300):
            return None
    return float(sol.t_events[0][0])


def _cusp_start(c: _Curve, p0: sp.Expr, p1: sp.Expr) -> tuple[float, float, float] | None:
    """Where and how fast to start the equation of motion when g(q', q') = 0 at the start.

    At the cusp the acceleration -U'/G is infinite, so the motion is started at p_e a small share of the span
    from it: the speed there is `sqrt(2 (U0 - U(p_e)) / G(p_e))` (energy conservation) and the time to get
    there is the quadrature of the formulation over [p0, p_e] (same regularising substitution).
    """
    U = _need_potential(c)
    with mpmath.workdps(EVAL_DPS):
        p0m, p1m = _mpf(p0), _mpf(p1)
        de = (p1m - p0m) * mpmath.mpf(CUSP_OFFSET)
        pe = p0m + de
        U_fn, G_fn = _fn(U, c.p), _fn(c.G, c.p)
        U0 = _call_real(U_fn, p0m)
        du_e, g_e = U0 - _call_real(U_fn, pe), _call_real(G_fn, pe)
        if du_e <= 0 or g_e <= 0:
            return None
        v = mpmath.sqrt(2 * du_e / g_e)
        v = v if de > 0 else -v

        dps = 3 * EVAL_DPS
        with mpmath.workdps(dps):
            U0_hi = _call_real(U_fn, p0m)

        def integrand(u: Any) -> Any:
            with mpmath.workdps(dps):
                s = mpmath.sin(mpmath.pi * u / 2)
                dUv = U0_hi - _call_real(U_fn, p0m + de * s * s)
                g = _call_real(G_fn, p0m + de * s * s)
                if dUv <= 0 or g <= 0:
                    raise _QuadFail
                return (
                    mpmath.sqrt(g)
                    / mpmath.sqrt(2 * dUv)
                    * abs(de)
                    * mpmath.pi
                    / 2
                    * mpmath.sin(mpmath.pi * u)
                )

        try:
            with mpmath.workdps(QUAD_DPS):
                t0, err = mpmath.quad(integrand, [0, 1], error=True, maxdegree=10)
        except (_QuadFail, ZeroDivisionError, ValueError, TypeError):
            return None
        t0 = _real(t0)
        if t0 is None or t0 <= 0 or err > QUAD_ERROR_MAX * abs(t0):
            return None
        return float(t0), float(pe), float(v)


# --- actions -------------------------------------------------------------------------------------
def _ends(ctx: _Context, start: str | None, end: str | None) -> tuple[sp.Expr, sp.Expr]:
    if start is None or end is None:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "the start and end values of the parameter are the user's: give both",
        )
    return _value(ctx, start, "start value"), _value(ctx, end, "end value")


def _energy_difference(c: _Curve, u0: sp.Expr, U: sp.Expr) -> str:
    """`2 (V(start) - V(q(p)))` simplified for display (never for the checks); the raw form if that fails."""
    raw = 2 * (u0 - U)
    shown = raw
    try:
        with stop_at(min(c.ctx.deadline, time.monotonic() + 3.0)):
            simplified = sp.simplify(raw)
        if simplified.count_ops() <= raw.count_ops():
            shown = simplified
    except (TimeUp, RecursionError, ValueError, TypeError, ArithmeticError):
        shown = raw
    if shown is raw:
        return "2\\left(" + to_latex(u0) + " - \\left(" + to_latex(U) + "\\right)\\right)"
    return to_latex(shown)


def _symbolic_end(ctx: _Context, text: str, what: str) -> sp.Expr:
    """An end of a FORMULATION: it may keep the user's symbols (b, R...), but must not be known non-real."""
    expr = _by_name(_read(ctx, text), ctx.values)
    if expr.is_real is False:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            f"the {what} must be real",
        )
    return expr


def _ordered(p0: sp.Expr, p1: sp.Expr) -> tuple[sp.Expr, sp.Expr, bool]:
    """(lower, upper, decided): the written order is kept when the assumptions do not decide it."""
    less = sp.Lt(p0, p1)
    if less is sp.true:
        return p0, p1, True
    if less is sp.false:
        return p1, p0, True
    return p0, p1, False


def _formulation(c: _Curve, p0: sp.Expr, p1: sp.Expr) -> str:
    U = _need_potential(c)
    lo, hi, _decided = _ordered(p0, p1)
    u0 = U.xreplace({c.p: p0})
    p = to_latex(c.p)
    return (
        "T = \\int_{" + to_latex(lo) + "}^{" + to_latex(hi) + "} "
        "\\frac{\\sqrt{" + to_latex(c.G) + "}}"
        "{\\sqrt{" + _energy_difference(c, u0, U) + "}}\\,d" + p
    )


def _action_time_integral(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, True)
    if data.start is None or data.end is None:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "the start and end values of the parameter are the user's: give both",
        )
    p0 = _symbolic_end(ctx, data.start, "start value")
    p1 = _symbolic_end(ctx, data.end, "end value")
    end_symbols = sorted(
        (p0.free_symbols | p1.free_symbols) - set(c.free) - {c.p}, key=lambda s: s.name
    )
    if end_symbols:
        c.free = sorted(set(c.free) | set(end_symbols), key=lambda s: s.name)
    checks: list[CurveMotionCheck] = []
    conditions = [
        "the integrand is real on the interval: V(q(p)) < V(q(p_start)) for p strictly between "
        "the start and the end (the mass starts from rest); at the end V(q(p_end)) <= V(q(p_start))",
        "g(q', q') > 0 on the interval (a real length element)",
        "the start is not an equilibrium of the motion along the curve (U'(p_start) != 0)",
    ]
    if not _ordered(p0, p1)[2]:
        conditions.append(
            "the bounds are written start to end; the declared assumptions do not decide which is "
            "smaller, and the integral is over the interval between them"
        )
    if c.free:
        conditions.append("not checked numerically: no value was given for " + _names(c.free))
        checks.append(
            CurveMotionCheck(
                name="forms_against_original_input",
                passed=None,
                detail="not run: symbols without values remain",
            )
        )
    else:
        _check_endpoints(c, p0, p1, (p0, p1))
        lo, hi = (p0, p1) if bool(p0 < p1) else (p1, p0)
        _check_metric(c, lo, hi)
        _check_forms(c, lo, hi, checks)
        _admissibility_only(c, p0, p1, checks)
    return CurveMotionResult(
        status=Status.OK,
        action="time_integral",
        result_kind="representation",
        representation_latex=_formulation(c, p0, p1),
        metric_note=_metric_note(ctx),
        conditions=conditions,
        checks=checks,
        message="The time integral is formulated and not evaluated. It is the user's to evaluate or "
        "to ask for a numerical value (action `time`).",
    )


def _admissibility_only(
    c: _Curve, p0: sp.Expr, p1: sp.Expr, checks: list[CurveMotionCheck]
) -> None:
    U = _need_potential(c)
    with mpmath.workdps(60):
        p0m, p1m = _mpf(p0), _mpf(p1)
        U_fn = _fn(U, c.p)
        U0 = _real(_call(U_fn, p0m))
        if U0 is None:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at the start",
            )
        for k in range(1, ADMISSIBILITY_SAMPLES):
            u = _real(_call(U_fn, p0m + (p1m - p0m) * k / ADMISSIBILITY_SAMPLES))
            if u is None or U0 - u <= 0:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "energy_not_sufficient",
                    "released from rest at the start the mass cannot reach every point of the interval: "
                    "V(q(p)) is not below V(q(start)) there",
                )
        ue = _real(_call(U_fn, p1m))
        if ue is None or U0 - ue < -(mpmath.mpf(10) ** -40) * (1 + abs(U0)):
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "energy_not_sufficient",
                "the end is higher than the start in the potential: the mass cannot get there from rest",
            )
    checks.append(
        CurveMotionCheck(
            name="energy_admissible",
            passed=True,
            detail="V(q(p)) is below V(q(start)) at every sampled interior point",
        )
    )


def _metric_note(ctx: _Context) -> str:
    return EUCLIDEAN_NOTE if ctx.metric is None else "metric as given"


def _action_time(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, True)
    p0, p1 = _ends(ctx, data.start, data.end)
    _check_endpoints(c, p0, p1, (p0, p1))
    checks: list[CurveMotionCheck] = []
    t = _time(c, p0, p1, checks)
    return CurveMotionResult(
        status=Status.OK,
        action="time",
        result_kind="numeric",
        result_latex="T \\approx " + _digits(t.value, 12),
        metric_note=_metric_note(ctx),
        times=[TimeEntry(start=to_latex(p0), value=_digits(t.value, 20))],
        checks=checks,
        message="Descent time from rest, checked numerically by two legs "
        "(quadrature of the formulation and the integrated equation of motion).",
    )


def _action_isochrony(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, True)
    if data.end is None:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the end value (the user's) is needed")
    end = _value(ctx, data.end, "end value")
    if data.starts:
        starts = [_value(ctx, s, "start value") for s in data.starts]
    elif len(data.start_range) == 2 and data.count:
        lo = _value(ctx, data.start_range[0], "start range limit")
        hi = _value(ctx, data.start_range[1], "start range limit")
        starts = [lo + (hi - lo) * sp.Rational(k, data.count - 1) for k in range(data.count)]
    else:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "give the start values (`starts`) or a range `start_range` with a `count`",
        )
    if len(starts) < 2:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "at least two start values are needed")
    entries: list[TimeEntry] = []
    checks: list[CurveMotionCheck] = []
    values: list[Any] = []
    for s in starts:
        _check_time(ctx)
        if data.start_point or data.end_point:
            _check_endpoints(c, s, end, (s, end))
        local: list[CurveMotionCheck] = []
        t = _time(c, s, end, local)
        values.append(t.value)
        entries.append(TimeEntry(start=to_latex(s), value=_digits(t.value, 20)))
        checks.append(
            CurveMotionCheck(
                name=f"legs_agree_start_{len(entries)}",
                passed=True,
                relative_difference=t.rel,
                detail="quadrature and equation of motion agree for this start",
            )
        )
    tmin, tmax = min(values), max(values)
    with mpmath.workdps(30):
        spread = float((tmax - tmin) / tmax)
    if spread < ISOCHRONOUS_BELOW:
        verdict: Verdict = "consistent_with_isochrony"
        message = (
            f"The descent times from the {len(starts)} sampled starts agree to a relative spread of "
            f"{spread:.2e}: consistent with isochrony on these starts, which is evidence and not a proof."
        )
    elif spread > NOT_ISOCHRONOUS_ABOVE:
        verdict = "not_isochronous"
        message = (
            f"The times differ: relative spread {spread:.3e}, from {_digits(tmin, 10)} to "
            f"{_digits(tmax, 10)}. This curve is not isochronous for these starts and this end."
        )
    else:
        verdict = "undecided"
        message = (
            f"The relative spread {spread:.3e} is between the two thresholds "
            f"({ISOCHRONOUS_BELOW:.0e} and {NOT_ISOCHRONOUS_ABOVE:.0e}): undecided."
        )
    symbolic = _symbolic_isochrony(c, end, starts)
    return CurveMotionResult(
        status=Status.OK,
        action="isochrony",
        result_kind="verdict",
        verdict=verdict,
        spread_relative=spread,
        symbolic_leg=symbolic,
        metric_note=_metric_note(ctx),
        times=entries,
        checks=checks,
        message=message,
    )


def _symbolic_isochrony(
    c: _Curve, end: sp.Expr, starts: list[sp.Expr]
) -> Literal["zero", "not_decided", "not_run"]:
    """Whether SymPy finds T(p_start) in closed form with d/dp_start a symbolic zero. Never required."""
    U = _need_potential(c)
    a = sp.Symbol("a_start", positive=True)
    try:
        with stop_at(min(c.ctx.deadline, time.monotonic() + 6.0)):
            u0 = U.xreplace({c.p: a})
            integrand = sp.sqrt(c.G) / sp.sqrt(2 * (u0 - U))
            lo, hi = (end, a) if bool(end < min(starts)) else (a, end)
            result = sp.integrate(integrand, (c.p, lo, hi))
            if result.has(sp.Integral) or result.has(sp.zoo, sp.nan, sp.oo):
                return "not_decided"
            if sp.simplify(sp.diff(result, a)) == 0:
                return "zero"
    except (TimeUp, RecursionError, ValueError, TypeError, NotImplementedError, ArithmeticError):
        return "not_decided"
    return "not_decided"


def _action_compare(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    if len(data.curves) < 2:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "give at least two candidate curves")
    built: list[tuple[CurveSpec, _Curve, sp.Expr, sp.Expr]] = []
    for spec in data.curves:
        c = _build(ctx, spec.parameter or data.parameter, spec.curve, True)
        p0, p1 = _value(ctx, spec.start, "start value"), _value(ctx, spec.end, "end value")
        built.append((spec, c, p0, p1))
    # shared endpoints
    first = built[0]
    with mpmath.workdps(40):
        for spec, c, p0, p1 in built[1:]:
            for ref, mine in (((first[1], first[2]), (c, p0)), ((first[1], first[3]), (c, p1))):
                for i in range(len(ctx.coords)):
                    a = ref[0].q[i].xreplace({ref[0].p: ref[1]})
                    b = mine[0].q[i].xreplace({mine[0].p: mine[1]})
                    if abs(_mpf(sp.N(a - b, 60))) > mpmath.mpf(10) ** -25:
                        raise _Stop(
                            Status.CONDITIONS_NOT_SATISFIED,
                            "curves_do_not_share_endpoints",
                            f"the curve {spec.label!r} does not join the same two points as "
                            f"{first[0].label!r}",
                        )
    entries: list[tuple[Any, TimeEntry]] = []
    checks: list[CurveMotionCheck] = []
    for spec, c, p0, p1 in built:
        _check_time(ctx)
        local: list[CurveMotionCheck] = []
        t = _time(c, p0, p1, local)
        entries.append(
            (t.value, TimeEntry(label=spec.label, start=to_latex(p0), value=_digits(t.value, 20)))
        )
        checks.append(
            CurveMotionCheck(
                name=f"legs_agree_{spec.label}",
                passed=True,
                relative_difference=t.rel,
                detail="quadrature and equation of motion agree for this curve",
            )
        )
    entries.sort(key=lambda e: e[0])
    return CurveMotionResult(
        status=Status.OK,
        action="compare",
        result_kind="verdict",
        verdict="fastest_of_these_candidates",
        metric_note=_metric_note(ctx),
        times=[e for _, e in entries],
        checks=checks,
        message=f"{entries[0][1].label!r} is the fastest of these candidates. This says nothing about "
        "curves that were not compared.",
    )


def _action_arc_length(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, False)
    p0, p1 = _ends(ctx, data.start, data.end)
    _check_endpoints(c, p0, p1, (p0, p1))
    lo, hi = (p0, p1) if bool(p0 < p1) else (p1, p0)
    checks: list[CurveMotionCheck] = []
    p = to_latex(c.p)
    representation = (
        "s("
        + p
        + ") = \\int_{"
        + to_latex(p0)
        + "}^{"
        + p
        + "} \\sqrt{"
        + to_latex(c.G)
        + "}\\,d"
        + p
    )
    if c.free:
        return CurveMotionResult(
            status=Status.OK,
            action="arc_length",
            result_kind="representation",
            representation_latex=representation,
            metric_note=_metric_note(ctx),
            conditions=["not evaluated: no value was given for " + _names(c.free)],
            message="The arc length is formulated and not evaluated.",
        )
    _check_metric(c, lo, hi)
    _check_forms(c, lo, hi, checks)
    _speed_samples_positive(c, _mpf(lo), _mpf(hi))
    # numerical length: two readings of the speed (shown form, and the numerical derivative of the input)
    with mpmath.workdps(QUAD_DPS):
        G_fn = _fn(c.G, c.p)

        def speed(x: Any) -> Any:
            return mpmath.sqrt(_call_real(G_fn, x))

        try:
            length, err = mpmath.quad(speed, [_mpf(lo), _mpf(hi)], error=True)
        except (_QuadFail, ZeroDivisionError, ValueError, TypeError):
            raise _Stop(
                Status.NOT_VERIFIED, "quadrature_failed", "the quadrature of the length did not run"
            ) from None
        length = _real(length)
    if length is None or err > QUAD_ERROR_MAX * abs(length):
        raise _Stop(
            Status.NOT_VERIFIED,
            "quadrature_failed",
            "the quadrature of the length did not converge",
        )
    checks.append(
        CurveMotionCheck(
            name="quadrature_of_formulation",
            passed=True,
            relative_difference=float(err / abs(length)),
            detail="tanh-sinh quadrature of the length element",
        )
    )
    kind: ResultKind = "representation"
    result_latex: str | None = None
    # a closed form is proposed by SymPy and shown only if quadrature of the original agrees
    candidate: sp.Expr | None = None
    try:
        with stop_at(min(ctx.deadline, time.monotonic() + 8.0)):
            anti = sp.integrate(sp.sqrt(c.G), c.p)
            if not anti.has(sp.Integral):
                candidate = anti - anti.xreplace({c.p: p0})
    except (TimeUp, RecursionError, ValueError, TypeError, NotImplementedError, ArithmeticError):
        candidate = None
    if candidate is not None:
        ok, worst = _verify_antiderivative(c, candidate, p0, lo, hi)
        checks.append(
            CurveMotionCheck(
                name="closed_form_against_quadrature",
                passed=ok,
                relative_difference=worst,
                detail="SymPy's candidate against quadrature of the length element at sampled "
                "parameter values",
            )
        )
        if ok:
            kind = "closed_form"
            result_latex = "s(" + p + ") = " + to_latex(candidate)
    return CurveMotionResult(
        status=Status.OK,
        action="arc_length",
        result_kind=kind,
        result_latex=result_latex,
        representation_latex=representation if kind == "representation" else None,
        metric_note=_metric_note(ctx),
        length=_digits(length, 20),
        checks=checks,
        message=(
            "Closed form proposed by SymPy and checked numerically against quadrature."
            if kind == "closed_form"
            else "No closed form was verified, so the integral is given unevaluated."
        )
        + " Total length checked numerically.",
    )


def _verify_antiderivative(
    c: _Curve, candidate: sp.Expr, p0: sp.Expr, lo: sp.Expr, hi: sp.Expr
) -> tuple[bool, float]:
    worst = mpmath.mpf(0)
    good = 0
    with mpmath.workdps(40):
        f = _fn(candidate, c.p)
        G_fn = _fn(c.G, c.p)
        p0m = _mpf(p0)
        for pt in _sample_points(_mpf(lo), _mpf(hi), 6):
            ref, _err = mpmath.quad(
                lambda x: mpmath.sqrt(_call_real(G_fn, x)), [p0m, pt], error=True
            )
            got = _real(_call(f, pt))
            if got is None:
                return False, 1.0
            worst = max(worst, abs(got - abs(ref)) / (1 + abs(ref)))
            good += 1
        # the sign: s grows with p when p goes up from the start; compare by magnitude and sign
    passed = good >= 2 and worst < mpmath.mpf(10) ** -15
    return bool(passed), float(worst)


# --- the operation -----------------------------------------------------------------------------
_ACTIONS = {
    "arc_length": _action_arc_length,
    "time_integral": _action_time_integral,
    "time": _action_time,
    "isochrony": _action_isochrony,
    "compare": _action_compare,
}


def curve_motion(data: CurveMotionInput, limits: Limits) -> CurveMotionResult:
    started = time.monotonic()
    deadline = started + TIME_SHARE * limits.timeout_seconds
    ctx: _Context | None = None
    try:
        ctx = _context(data, limits, deadline)
        result = _ACTIONS[data.action](ctx)
    except _Stop as stop:
        result = CurveMotionResult(
            status=stop.status, action=data.action, reason=stop.reason, message=stop.message
        )
    except _OutOfTime:
        result = CurveMotionResult(
            status=Status.RESOURCE_LIMIT,
            action=data.action,
            reason="resource_limit",
            message="The numerical checks ran out of time, so nothing is shown.",
        )
    except TimeUp:
        result = CurveMotionResult(
            status=Status.RESOURCE_LIMIT,
            action=data.action,
            reason="resource_limit",
            message="The computation ran out of time, so nothing is shown.",
        )
    except LimitError as exc:
        result = CurveMotionResult(
            status=Status.RESOURCE_LIMIT,
            action=data.action,
            reason="resource_limit",
            message=str(exc),
        )
    except UnsupportedInput as exc:
        result = CurveMotionResult(
            status=Status.UNSUPPORTED,
            action=data.action,
            reason="unsupported_form",
            message=str(exc),
        )
    except ParseError as exc:
        result = CurveMotionResult(
            status=Status.PARSE_ERROR,
            action=data.action,
            reason="unreadable_input",
            message=str(exc),
            diagnostic=diagnostic_of(exc, data.format),
        )
    except MinervaMathError as exc:
        result = CurveMotionResult(
            status=Status.PARSE_ERROR,
            action=data.action,
            reason="unreadable_input",
            message=str(exc),
        )
    if ctx is not None:
        result.notes = [n for n in ctx.notes if n.startswith(PARAMETER_NOTE)]
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result
