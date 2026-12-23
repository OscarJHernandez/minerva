"""A point mass released from rest on a frictionless curve the USER proposes, in a conservative potential and a
metric the USER gives. The potential is the potential energy PER UNIT MASS, unless the user also gives the mass.

Nothing here knows a named problem. The speed along the curve is fixed by energy conservation,
`v = sqrt(2 (V(q_start) - V(q)))`, and the length element by the metric, `ds^2 = g_ij dq^i dq^j`. With
`G(p) = g(q', q')` and `U(p) = V(q(p))` the descent time from rest at `p_start` to `p_end` is

    T = integral of sqrt(G(p)) / sqrt(2 (U(p_start) - U(p))) dp.

Actions: `arc_length`, `time_integral` (the formulation only, never evaluated), `time`, `isochrony`, `compare`.

SymPy only builds the formulation (derivatives, the contraction with the metric, a candidate antiderivative).
A number is shown only if two legs that do not share the route agree to 1e-8 (relative):

1. mpmath tanh-sinh quadrature of the formulation, the integrand evaluated at 100 digits or more;
2. integration of the equation of motion along the curve, `dv/dt = -U'(p)/sqrt(G)`, `dp/dt = v/sqrt(G)`, from rest
   (scipy `solve_ivp`, tight tolerances, arrival time by event detection), which never uses energy conservation.

The curve may have corners (`Piecewise`, `|u|`, `min`, `max`), cusps (`G = 0`) and vertical tangents of a graph
(`G` infinite). It is cut into smooth pieces at those points (`nonsmooth.split`, zeros of `G`), and each piece
is measured from its singular end by a coordinate `w` in which the length grows at a finite rate
(`p = p_end + L w^(1/a)` where the length grows like `|p - p_end|^a`), so neither leg ever steps over a
singular point. A narrow feature (a thin bump, a fast wiggle) is found from the exact integrand (`panels`) and both
legs stop at the ends of the panels that resolve it; what cannot be resolved is refused. Through a corner the speed is kept: that is a premise about the bead, and the result states it.

The shown `G` and `U` are also compared with a numerical reading of the ORIGINAL input (central differences of
the curve with mpmath, the metric and the potential evaluated at the curve's points).

The curve, the potential, the metric, the endpoints and every number are the user's: nothing is defaulted
(without a metric the coordinates are Cartesian and Euclidean, and the result says so). The result states facts
about the proposed curve; it never says that a curve is optimal ("the fastest of these candidates") and it
never says that a curve is isochronous in general ("consistent with isochrony on these starts").
"""

from __future__ import annotations

import itertools
import math
import re
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from .clock import TimeUp, stop_at
from .errors import (
    LimitError,
    MinervaMathError,
    ParseError,
    UnsupportedInput,
    diagnostic_of,
    refuse_value_for_euler,
)
from .latexprint import to_latex
from .models import ExpressionInput, Limits, Status
from .nonsmooth import (
    PathGap,
    PathNotReal,
    agrees_with_original,
    distinct,
    is_nonsmooth,
    jumps,
    limit_at,
    narrow_points,
    shown,
    split,
    uncovered_breaks,
    zeros_inside,
)
from .notation.models import InputAware
from .panels import Unresolved, panels
from .variational.quadrature import PanelsExhausted, adaptive_gauss

# --- constants of the checks ------------------------------------------------------------------
QUAD_DPS = 30  # precision of the quadrature's nodes
EVAL_DPS = 100  # precision at which the integrand is evaluated (the cancellation U0 - U lives here)
AGREE_TOL = 1e-8  # the two legs of a time agree to this relative difference
QUAD_ERROR_MAX = 1e-12  # relative error estimate of the quadrature
ADMISSIBILITY_SAMPLES = 240
ISOCHRONOUS_BELOW = 1e-9  # relative spread of the times: consistent with isochrony below this
NOT_ISOCHRONOUS_ABOVE = (
    10 * AGREE_TOL
)  # ... and clearly not above ten times what each time is checked to
TIME_SHARE = 0.85
SINGULAR_DPS = 150  # ... and next to a cusp or a vertical tangent
W_FLOOR = mpmath.mpf(10) ** -30  # nearest approach to a singular end, in the coordinate w
MAX_STARTS = 12
MAX_CURVES = 6
SYMBOLIC_SECONDS = 2.0  # the optional closed form of an isochrony question

Action = Literal["arc_length", "time_integral", "time", "isochrony", "compare"]
ResultKind = Literal["closed_form", "representation", "numeric", "verdict"]
Verdict = Literal[
    "consistent_with_isochrony",
    "not_isochronous",
    "undecided",
    "fastest_of_these_candidates",
    "equal_within_the_check",
]
Reason = Literal[
    "value_missing",
    "value_unused",
    "input_incomplete",
    "curve_incomplete",
    "unreadable_input",
    "unsupported_form",
    "too_many_coordinates",
    "start_is_equilibrium",
    "energy_not_sufficient",
    "time_diverges",
    "length_infinite",
    "path_not_continuous",
    "path_not_defined",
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

    model_config = ConfigDict(extra="forbid")  # a dropped field would be a dropped condition

    label: str = Field(default="", max_length=60)  # left out: "curve 1", "curve 2", ...
    parameter: str | None = Field(default=None, max_length=40)
    curve: dict[str, str] = Field(max_length=3)
    start: str = Field(max_length=200)
    end: str = Field(max_length=200)


class CurveMotionInput(BaseModel):
    """Every field is the user's. `values` gives numbers to the remaining symbols of numeric actions."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    coordinates: list[str] = Field(min_length=1, max_length=8)
    metric: list[list[str]] | None = None
    parameter: str | None = Field(default=None, max_length=40)
    curve: dict[str, str] | None = None
    # Potential energy per unit mass, or the potential energy itself when `mass` is given.
    potential: str | None = Field(default=None, max_length=4000)
    mass: str | None = Field(default=None, max_length=200)
    # Speed at the start, along the direction of travel; left out: released from rest.
    start_speed: str | None = Field(default=None, max_length=200)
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
MASS_NOTE = "potential read as "
ENDS_NOTE = "ends equal within the rounding of the typed decimals: "
READ_NOTE = "read "  # "9,81" read as 9.81
MASS_NAMES = ("m", "M", "mass")
SPEED_NAMES = re.compile(
    r"v_?(0|i|start|init|initial)|(initial|start|starting|launch)_?(speed|velocity)|speed|velocity"
)
FRICTION_NAMES = re.compile(
    r"mu(_?[a-z]+)?|friction\w*|(friction|drag|damping)_?\w*|air_?resistance"
)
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
    mass: sp.Expr | None = None  # as given; `potential` is already divided by it
    start_speed: sp.Expr = sp.S.Zero
    seen: set[str] = field(default_factory=set)  # every name some field of the input contains
    notes: list[str] = field(default_factory=list)
    label: str = ""  # the candidate being read, for its notes
    premises: list[str] = field(default_factory=list)  # e.g. the speed kept through a corner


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


def _read(ctx: _Context, text: str, *, path: bool = False) -> sp.Expr:
    """One field of the input; only the curve itself (`path`) may be piecewise.

    A field its own syntax cannot read is read by the other strict parser when that one can (`2gy` beside `g*y`)."""
    from .ops import parse_expression

    def parse(syntax: Literal["latex", "text"], source: str) -> sp.Expr:
        source = source.replace("π", "\\pi " if syntax == "latex" else "pi")
        return parse_expression(
            ExpressionInput(input=source, format=syntax, assumptions=ctx.assumptions),
            ctx.limits,
            allow_piecewise=path,
        )

    form = ctx.data.format
    try:
        expr = parse(form, text)
    except ParseError:
        other: Literal["latex", "text"] = "text" if form == "latex" else "latex"
        # in LaTeX `x1` is x times 1 and `speed` is five letters: neither is what a text field means
        if other == "latex" and re.search(r"[A-Za-z]\d|(?<!\\)\b[A-Za-z]{3,}", text):
            raise
        try:
            expr = parse(other, text)
        except MinervaMathError:
            pass
        else:
            ctx.seen |= {s.name for s in expr.free_symbols}
            _note(
                ctx, f"{READ_NOTE}{text} as {'LaTeX' if other == 'latex' else 'plain text'}: {expr}"
            )
            return expr
        raise
    ctx.seen |= {s.name for s in expr.free_symbols}
    return expr


def _note(ctx: _Context, note: str) -> None:
    if note not in ctx.notes:
        ctx.notes.append(note)


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_DEGREES = re.compile(rf"({_NUMBER})\s*(?:°|\^\s*\{{?\s*\\circ\s*\}}?|\\degree|deg(?:rees?)?)")
_COMMA = re.compile(r"[-+]?\d+,\d+")
_WITH_UNIT = re.compile(rf"({_NUMBER}(?:[eE][-+]?\d+)?)(.+)")
_COHERENT = {"m", "kg", "s", "rad", "J", "J/kg", "m/s", "m/s2", "ms-1", "ms-2"}
_OTHER_UNITS = re.compile(
    r"(?:cm|mm|km|dm|g|mg|t|ms|min|h|ft|in|lb|yd|inch(?:es)?|gauss|erg|kJ|eV)(?:/(?:s|ms|h|min)2?)?"
)


def _plain_number(ctx: _Context, text: str, names: set[str]) -> str:
    """A number as people write it, rewritten so that the parser reads it: a decimal comma, degrees, an SI unit.

    Only a text that is one such number as a whole is touched, and a unit only if it is not one of `names`."""
    raw = text.strip().strip("$").strip()
    as_pi = "\\pi" if ctx.data.format == "latex" else "pi"
    if _COMMA.fullmatch(raw):
        whole, digits = raw.lstrip("+-").split(",")
        if len(digits) == 3 and whole != "0":
            raise _Stop(
                Status.PARSE_ERROR,
                "unreadable_input",
                f"{raw} can be a decimal comma or a thousands separator: write {raw.replace(',', '.')} or "
                f"{raw.replace(',', '')}",
            )
        _note(ctx, f"{READ_NOTE}{raw} as {raw.replace(',', '.')} (a decimal comma)")
        return raw.replace(",", ".")
    if m := _DEGREES.fullmatch(raw):
        _note(ctx, f"{READ_NOTE}{raw} as {m[1]} degrees, that is {m[1]}*pi/180")
        return f"({m[1]})*{as_pi}/180" if as_pi == "pi" else f"({m[1]})\\cdot\\pi/180"
    if m := _WITH_UNIT.fullmatch(raw):
        unit = re.sub(r"\\(?:text|mathrm)|\\[ ,;]|\*\*|[\s{}^~]", "", m[2].replace("²", "2"))
        if unit in names:
            return text
        if unit in _COHERENT:
            _note(
                ctx,
                f"{READ_NOTE}{raw} as {m[1]} in SI units: every other number must be in SI units too",
            )
            return m[1]
        if _OTHER_UNITS.fullmatch(unit):
            raise _Stop(
                Status.PARSE_ERROR,
                "unreadable_input",
                f"{raw}: units are not converted here; give every number in SI units (metres, kilograms, seconds)",
            )
    return text


def _check_time(ctx: _Context) -> None:
    if time.monotonic() > ctx.deadline:
        raise _OutOfTime


def _by_name(expr: sp.Expr, mapping: dict[str, sp.Expr]) -> sp.Expr:
    return expr.xreplace({s: mapping[s.name] for s in expr.free_symbols if s.name in mapping})


def _value(ctx: _Context, text: str, what: str) -> sp.Expr:
    """A number the user gave (an expression free of symbols once `values` are put in)."""
    expr = _by_name(_read(ctx, _plain_number(ctx, text, set(ctx.values))), ctx.values)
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
    refuse_value_for_euler(data.values)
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
                number = _read(ctx, _plain_number(ctx, str(raw), set()))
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
        _per_unit_mass(ctx)
    if data.start_speed is not None:
        _read_start_speed(ctx, data.start_speed)
    return ctx


def _read_start_speed(ctx: _Context, text: str) -> None:
    data = ctx.data
    if data.action == "arc_length":
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "an arc length does not depend on a speed: leave `start_speed` out, or ask for the time",
        )
    speed = _by_name(_read(ctx, _plain_number(ctx, text, set(ctx.values))), ctx.values)
    moving = {*ctx.coords, data.parameter, *(c.parameter for c in data.curves)}
    if any(s.name in moving for s in speed.free_symbols) or speed.is_real is False:
        raise _Stop(
            Status.PARSE_ERROR, "unreadable_input", "the starting speed must be one real number"
        )
    if speed.free_symbols and data.action != "time_integral":
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            f"the starting speed needs a value for {_names(sorted(speed.free_symbols, key=str))}",
        )
    if speed.is_negative:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "unsupported_form",
            "the starting speed is taken along the curve towards the end, so it cannot be negative: a mass that "
            "first moves away from the end is not supported",
        )
    if data.action == "isochrony" and speed != 0:
        raise _Stop(
            Status.UNSUPPORTED,
            "unsupported_form",
            "isochrony compares releases from rest: with a starting speed the times from different starts are not "
            "that question. Leave the speed out, or ask for the time from one start (action `time`)",
        )
    ctx.start_speed = speed


def argument_hint(names: Iterable[str]) -> str:
    """What to do with names that nothing here uses: a starting speed has its own field, friction has none."""
    names = list(names)
    said = []
    if found := [n for n in names if FRICTION_NAMES.fullmatch(n.lower())]:
        said.append(
            f"{', '.join(found)}: friction and drag are not supported (the mass slides without friction), so no time "
            "with friction can be given"
        )
    if speeds := [n for n in names if n not in found and SPEED_NAMES.fullmatch(n.lower())]:
        said.append(f"{', '.join(speeds)}: a starting speed is given as `start_speed`")
    if rest := [n for n in names if n not in found and n not in speeds]:
        said.append(f"{', '.join(rest)}: nothing here uses {'it' if len(rest) == 1 else 'them'}")
    return "; ".join(said)


def _per_unit_mass(ctx: _Context) -> None:
    """`ctx.potential` brought to a potential per unit mass: `v = sqrt(2 (V0 - V)/mass)`.

    Without a mass the documented reading stands, and a potential that seems to hold one (`m g y`) says so: that
    reading would otherwise give a time that is wrong by a factor sqrt(m) with nothing to see."""
    data = ctx.data
    if ctx.potential is None:
        return
    if data.mass is None:
        inside = [s for s in ctx.potential.free_symbols if s.name in MASS_NAMES]
        for symbol in inside:
            # V = m g y: proportional to m, which a potential per unit mass never is (M in -G M/r is another mass)
            if symbol.name != "M" and not sp.cancel(ctx.potential / symbol).has(symbol):
                raise _Stop(
                    Status.PARSE_ERROR,
                    "input_incomplete",
                    f"V is proportional to {symbol.name}, so it looks like the potential energy of a mass {symbol.name}: "
                    f'then give mass = "{symbol.name}". If V is already per unit mass, give mass = "1"',
                )
        if inside:
            ctx.notes.append(
                f"{MASS_NOTE}potential energy per unit mass, and {inside[0].name} appears: if V is the potential "
                "energy itself (such as m g y), divide it by the mass or give `mass`"
            )
        return
    name = _bare(data.mass.strip())
    if name.isidentifier() and name not in ctx.coords:
        # A mass is positive by what the word means; the potential was read before this was known.
        ctx.assumptions.setdefault(name, ["positive"])
        ctx.potential = _read(ctx, data.potential or "")
    mass = _read(ctx, _plain_number(ctx, data.mass, set(ctx.values)))
    moving = {*ctx.coords, data.parameter, *(c.parameter for c in data.curves)}
    if any(s.name in moving for s in mass.free_symbols):
        raise _Stop(
            Status.PARSE_ERROR,
            "unreadable_input",
            "the mass must be a constant: it may not contain a coordinate or the curve's parameter",
        )
    if _by_name(mass, ctx.values).is_positive is not True:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            "the mass must be positive: give a positive number, or declare its symbols positive",
        )
    ctx.mass = mass
    ctx.potential = ctx.potential / mass
    ctx.notes.append(
        f"{MASS_NOTE}the potential energy of the mass {to_latex(mass)}: the speed is "
        "sqrt(2 (V(start) - V)/mass)"
    )


def _of(ctx: _Context) -> str:
    return f"{ctx.label!r}: " if ctx.label else ""


def _infer_parameter(ctx: _Context, curve: dict[str, str]) -> str:
    """The curve's parameter when the caller left it out: only if exactly one symbol can be it.

    Candidates are the free symbols of the curve expressions that are not a coordinate, not a name
    given under `values`, and not a symbol the potential or the metric uses (those are constants of
    the problem: g, m, R...). Zero or several candidates are refused, naming them: never a guess.
    """
    if set(curve) != set(ctx.coords):
        return ""  # reported as curve_incomplete by the caller
    used: set[str] = set(ctx.values) | set(ctx.coords)
    if ctx.mass is not None:
        used |= {s.name for s in ctx.mass.free_symbols}
    if ctx.potential is not None:
        used |= {s.name for s in ctx.potential.free_symbols}
    if ctx.metric is not None:
        used |= {s.name for row in ctx.metric for e in row for s in e.free_symbols}
    found: set[str] = set()
    for text in curve.values():
        found |= {s.name for s in _read(ctx, text, path=True).free_symbols}
    candidates = sorted(found - used)
    if len(candidates) == 1:
        name = candidates[0]
        ctx.assumptions.setdefault(name, ["real"])
        ctx.notes.append(
            f"{_of(ctx)}{PARAMETER_NOTE}{name} (the only free symbol of the curve that is not a coordinate, "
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


def _forms(ctx: _Context, p: sp.Symbol, q: list[sp.Expr]) -> tuple[sp.Expr, sp.Expr | None]:
    """`G = g(q', q')` and `U = V(q)` along a curve, G simplified when that makes it shorter."""
    sub = dict(zip(ctx.coords, q, strict=True))
    dq = [sp.diff(e, p) for e in q]
    if ctx.metric is None:
        G_raw: sp.Expr = sum((d * d for d in dq), sp.Integer(0))
    else:
        g = [[_by_name(entry, {**ctx.values, **sub}) for entry in row] for row in ctx.metric]
        G_raw = sum(
            (g[i][j] * dq[i] * dq[j] for i in range(len(q)) for j in range(len(q))), sp.Integer(0)
        )
    G = G_raw
    try:
        with stop_at(min(ctx.deadline, time.monotonic() + (1.0 if is_nonsmooth(q) else 4.0))):
            simplified = sp.simplify(G_raw)
        if simplified.count_ops() <= G_raw.count_ops():
            G = simplified
    except (TimeUp, RecursionError):
        pass
    U = None
    if ctx.potential is not None:
        U = _by_name(ctx.potential, {**ctx.values, **sub})
    return G, U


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
                f"{_of(ctx)}{PARAMETER_NOTE}{parameter} (the curve is given as a graph over {parameter})"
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
            "the potential V (per unit mass, or the potential energy together with `mass`) is the "
            "user's and has no default",
        )
    p = sp.Symbol(parameter, **{a: True for a in ctx.assumptions.get(parameter, ["real"])})
    # assumptions given as lists of names; rebuild the symbol the parser makes for the parameter
    raw_opt: list[sp.Expr | None] = []
    for name in ctx.coords:
        if name not in curve:
            raw_opt.append(None)  # the graph's own coordinate: the parameter itself
            continue
        expr = _by_name(_read(ctx, curve[name], path=True), ctx.values)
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
    if ctx.metric is None:
        ctx.notes.append(EUCLIDEAN_NOTE)
    G, U = _forms(ctx, p, q)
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
    except (ValueError, TypeError, ArithmeticError, NameError, AttributeError):
        return None  # a NameError is a function mpmath does not have (`exp_polar` of an antiderivative)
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
            q = [_real(_call(f, pt)) for f in q_fn]
            if None in q:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "speed_not_real",
                    f"the curve is not real or not defined at {c.p} = {mpmath.nstr(pt, 8)}",
                )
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


def _point(c: _Curve, i: int, at: sp.Expr, inside: sp.Expr) -> Any:
    """Coordinate i of the curve at one end of its range (its one-sided limit there if need be)."""
    lo, hi = (at, inside) if bool(at < inside) else (inside, at)
    pieces = split([c.q[i]], c.p, lo, hi)
    piece = pieces[0] if lo is at else pieces[-1]
    return limit_at(piece.exprs[0], c.p, at, piece.upper if lo is at else piece.lower)


def _check_endpoints(c: _Curve, lo: sp.Expr, hi: sp.Expr, ends: tuple[sp.Expr, sp.Expr]) -> None:
    ctx = c.ctx
    for side, given in enumerate((ctx.data.start_point, ctx.data.end_point)):
        if not given:
            continue
        if set(given) != set(ctx.coords):
            raise _Stop(
                Status.PARSE_ERROR,
                "input_incomplete",
                "an endpoint must give every coordinate",
            )
        points = _end_points(c, ends)
        with mpmath.workdps(40):
            wants = [_mpf(_value(ctx, given[name], "endpoint coordinate")) for name in ctx.coords]
            gap = _gap(points[side], wants)
            if gap is None or gap > EXACT_END:
                data = ctx.data
                spec = None
                if len(data.starts) + len(data.start_range) == 0 and data.curve:
                    spec = CurveSpec(
                        label="curve", curve=data.curve, start=data.start or "", end=data.end or ""
                    )
                slack = _rounding(c, spec, ends, points)[side] if spec and gap is not None else 0
                most = ROUNDING_SHARE * (_gap(points[0], points[1]) or 0)
                allowed = [slack + min(_half_unit(given[name]), most) for name in ctx.coords]
                if gap is None or not _within(points[side], wants, allowed):
                    raise _Stop(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "curve_misses_endpoint",
                        "the curve does not pass through the given endpoint at the given parameter value: "
                        f"it is at {_shown_point(points[side])} there, and the given point is "
                        f"{_shown_point(wants)}",
                    )
                ctx.notes.append(
                    f"{ENDS_NOTE}the curve is at {_shown_point(points[side])} and the given point is "
                    f"{_shown_point(wants)}; they differ by {_digits(gap, 2)}, and rounding explains up "
                    f"to {_digits(max(allowed), 2)}. The curve is used as typed"
                )


EXACT_END = mpmath.mpf(10) ** -25  # two ends given exactly are the same point below this
ROUNDED_DIGITS = 4  # a shorter decimal (0.5, 1.01) is a choice, not a rounding
MAX_ROUNDED = 8  # decimals varied for one curve
ROUNDING_SHARE = (
    1e-3  # and rounding never explains more than this share of the distance between the ends
)
_DECIMAL = re.compile(r"(?<![\d.])\d*\.\d+(?![\d.]|[eE][-+]?\d)")


def _end_points(c: _Curve, ends: tuple[sp.Expr, sp.Expr]) -> tuple[list[Any], list[Any]]:
    return (
        [_point(c, i, ends[0], ends[1]) for i in range(len(c.q))],
        [_point(c, i, ends[1], ends[0]) for i in range(len(c.q))],
    )


def _gap(a: list[Any], b: list[Any]) -> Any | None:
    """The largest difference of a coordinate, or None where a point does not exist."""
    if any(x is None or not mpmath.isfinite(x) for x in (*a, *b)):
        return None
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _shown_point(point: list[Any]) -> str:
    return "(" + ", ".join("undefined" if x is None else _digits(x, 9) for x in point) + ")"


def _half_unit(text: str) -> Any:
    """Half a unit of the last digit of a coordinate typed as one rounded decimal; 0 for any other text."""
    bare = text.strip().removeprefix("-")
    if not _DECIMAL.fullmatch(bare) or not _is_rounded(bare):
        return mpmath.mpf(0)
    return mpmath.mpf(str(Decimal(5).scaleb(int(Decimal(bare).as_tuple().exponent) - 1)))


def _within(a: list[Any], b: list[Any], allowed: list[Any]) -> bool:
    """Whether each coordinate agrees within what rounding explains for that one."""
    return all(abs(x - y) <= max(gap, EXACT_END) for x, y, gap in zip(a, b, allowed, strict=True))


def _is_rounded(literal: str) -> bool:
    return len(literal.replace(".", "").lstrip("0")) >= ROUNDED_DIGITS


def _rounding(
    c: _Curve, spec: CurveSpec, ends: tuple[sp.Expr, sp.Expr], points: tuple[list[Any], list[Any]]
) -> tuple[Any, Any]:
    """How far the start and the end of a curve can move when each decimal the user typed for it (in the curve, its
    ends or `values`) moves by half a unit of its last digit. 0 for exact input: a curve without such a decimal must
    join exactly. A decimal of fewer than four digits is taken as exact."""
    ctx = c.ctx
    zero = mpmath.mpf(0)
    fields = {**{("curve", k): v for k, v in spec.curve.items()}, ("end", "0"): spec.start}
    fields[("end", "1")] = spec.end
    names = {s.name for e in c.raw_q for s in _read_symbols(ctx, spec, e)}
    fields |= {("values", k): str(v) for k, v in ctx.data.values.items() if k in names}
    found = [
        (key, m)
        for key, text in fields.items()
        for m in _DECIMAL.finditer(text)
        if _is_rounded(m[0])
    ]
    if not found or len(found) > MAX_ROUNDED:
        return zero, zero
    total = [zero, zero]
    for key, match in found:
        _check_time(ctx)
        typed = Decimal(match[0])
        half = Decimal(5).scaleb(int(typed.as_tuple().exponent) - 1)
        moved = [zero, zero]
        for value in (typed - half, typed + half):
            text = fields[key][: match.start()] + format(value, "f") + fields[key][match.end() :]
            try:
                other = _varied(c, spec, ends, key, text)
            except (MinervaMathError, _Stop, ArithmeticError, ValueError, TypeError):
                continue  # the curve does not exist there: that side explains nothing
            for side in (0, 1):
                step = _gap(other[side], points[side])
                moved[side] = max(moved[side], step if step is not None else zero)
        total = [a + b for a, b in zip(total, moved, strict=True)]
    span = _gap(points[0], points[1]) or zero
    return min(total[0], ROUNDING_SHARE * span), min(total[1], ROUNDING_SHARE * span)


def _read_symbols(ctx: _Context, spec: CurveSpec, expr: sp.Expr) -> set[sp.Symbol]:
    """The symbols of the curve and its ends before `values` were put in."""
    found = set(expr.free_symbols)
    for text in (*spec.curve.values(), spec.start, spec.end):
        found |= _read(ctx, text, path=True).free_symbols
    return found


def _varied(
    c: _Curve, spec: CurveSpec, ends: tuple[sp.Expr, sp.Expr], key: tuple[str, str], text: str
) -> tuple[list[Any], list[Any]]:
    """The ends of the curve with one of its texts replaced."""
    ctx, (kind, name) = c.ctx, key
    if kind == "end":
        at = _value(ctx, text, "end value")
        return _end_points(c, (at, ends[1]) if name == "0" else (ends[0], at))
    if kind == "values":
        ctx = replace(ctx, values={**ctx.values, name: sp.Rational(text)})
        ends = (_value(ctx, spec.start, "start value"), _value(ctx, spec.end, "end value"))
    q = []
    for coordinate, old in zip(ctx.coords, c.q, strict=True):
        if coordinate not in spec.curve:
            q.append(old)
            continue
        source = text if key == ("curve", coordinate) else spec.curve[coordinate]
        expr = _by_name(_read(ctx, source, path=True), ctx.values)
        q.append(_by_name(expr, {c.parameter: c.p}))
    return _end_points(replace(c, q=q), ends)


@dataclass
class _Segment:
    """A smooth piece of the curve, `a` to `b` in the direction of travel."""

    curve: _Curve
    a: sp.Expr
    b: sp.Expr


def _segments(c: _Curve, p0: sp.Expr, p1: sp.Expr) -> list[_Segment]:
    """The curve from p0 to p1 cut at its corners and at the zeros of g(q', q') (cusps), each piece smooth.

    Refuses a curve that jumps or that no piece covers somewhere. A corner between two pieces adds the premise
    that the speed is kept there to `ctx.premises`.
    """
    ctx = c.ctx
    lo, hi = (p0, p1) if bool(p0 < p1) else (p1, p0)
    entries: list[sp.Expr] = []
    if ctx.metric is not None:
        sub = dict(zip(ctx.coords, c.q, strict=True))
        entries = [_by_name(e, {**ctx.values, **sub}) for row in ctx.metric for e in row]
    along = [*c.q, *([c.U] if c.U is not None else []), *entries]
    pieces = split(along, c.p, lo, hi)
    jump = jumps(pieces, c.p)
    if jump is not None and jump[1] < len(c.q):
        where, k, before, after = jump
        name, at = ctx.coords[k], f"{c.p} = {shown(where)}"
        said = (
            f"jumps at {at} ({name} goes from {mpmath.nstr(before, 8)} to {mpmath.nstr(after, 8)})"
            if before is not None and after is not None
            else f"breaks at {at} ({name} has no finite value there, as at a pole)"
        )
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "path_not_continuous",
            f"the curve {said}, so it is not a path",
        )
    if jump is not None:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "speed_not_real",
            f"the potential or the metric is not continuous along the curve at {c.p} = {shown(jump[0])}",
        )
    if is_nonsmooth(along) and not agrees_with_original(along, pieces, c.p):
        raise _Stop(
            Status.NOT_VERIFIED,
            "form_check_failed",
            "the smooth pieces did not reproduce the curve as written, so nothing is shown",
        )
    if missing := uncovered_breaks(c.q, pieces, c.p):
        _note(
            ctx,
            f"{_of(ctx)}no piece of the curve covers {c.p} = {', '.join(shown(x) for x in missing[:4])}; the "
            "neighbouring pieces meet there, and that point is used",
        )
    out: list[_Segment] = []
    for piece in pieces:
        _check_time(ctx)
        if len(pieces) == 1 and not is_nonsmooth(along):
            smooth = c
        else:
            q = list(piece.exprs[: len(c.q)])
            G, U = _forms(ctx, c.p, q)
            if U is not None:
                U = piece.exprs[len(c.q)]
            smooth = _Curve(c.p, q, c.raw_q, G, U, c.free, c.parameter, ctx)
        cusps = distinct(zeros_inside(smooth.G, c.p, piece.lower, piece.upper, touching=True))
        ends = [piece.lower, *cusps, piece.upper]
        out += [_Segment(smooth, a, b) for a, b in itertools.pairwise(ends)]
    if lo is not p0:
        out = [_Segment(s.curve, s.b, s.a) for s in reversed(out)]
    corners = [shown(s.b) for s, after in itertools.pairwise(out) if _turns(s, after, len(c.q))]
    if corners:
        premise = (
            f"the speed is kept through the corner{'s' if len(corners) > 1 else ''} at {c.p} = "
            + ", ".join(corners[:6])
            + (", ..." if len(corners) > 6 else "")
            + " (the mass loses no energy there)"
        )
        if premise not in ctx.premises:
            ctx.premises.append(premise)
    return out


def _turns(s: _Segment, after: _Segment, n: int) -> bool:
    """Whether the direction of travel changes abruptly between two neighbouring pieces."""
    with mpmath.workdps(60):
        tangents = []
        for seg, at, inside in ((s, s.b, s.a), (after, after.a, after.b)):
            x, y = _mpf(at), _mpf(inside)
            x += (y - x) * mpmath.mpf(10) ** -14
            way = 1 if _mpf(seg.b) > _mpf(seg.a) else -1
            g = _real(_call(_fn(seg.curve.G, seg.curve.p), x))
            if g is None or g <= 0:
                return True
            tangents.append(
                [
                    way
                    * (_real(_call(_fn(sp.diff(e, seg.curve.p), seg.curve.p), x)) or 0)
                    / mpmath.sqrt(g)
                    for e in seg.curve.q[:n]
                ]
            )
        return any(abs(u - v) > mpmath.mpf(10) ** -5 for u, v in zip(*tangents, strict=True))


def _check_segments(segments: list[_Segment], checks: list[CurveMotionCheck]) -> None:
    """Metric, shown forms and positive speed on every piece; one check line for all of them."""
    found: list[CurveMotionCheck] = []
    for s in segments:
        _check_time(s.curve.ctx)
        lo, hi = (s.a, s.b) if bool(s.a < s.b) else (s.b, s.a)
        _check_metric(s.curve, lo, hi)
        _check_forms(s.curve, lo, hi, found)
        with mpmath.workdps(EVAL_DPS):
            _speed_samples_positive(s.curve, _mpf(lo), _mpf(hi))
    checks.append(max(found, key=lambda check: check.relative_difference or 0.0))


@dataclass
class _Chart:
    """Half of a piece (or a whole one) measured from one of its ends, the only place where it may be singular.

    `p = anchor + reach w^(1/power)`, w from 0 at the anchor to 1: the length grows like `|p - anchor|^power`
    near the anchor, so `ds/dw` is finite and not zero there.
    """

    curve: _Curve
    anchor: Any
    reach: Any
    power: Any
    leaving: bool  # travel goes away from the anchor
    singular: bool
    rest: bool = False  # the bead is at rest at the anchor
    stop: Any = 0  # the motion ends here, short of an anchor just past the end of the curve
    cuts: list[Any] = field(default_factory=list)  # values of w: ends of the panels, increasing

    def __post_init__(self) -> None:
        c = self.curve
        self.G = _fn(c.G, c.p)
        self.U = _fn(c.U, c.p) if c.U is not None else None
        self.dU = _fn(sp.diff(c.U, c.p), c.p) if c.U is not None else None
        self.dps = SINGULAR_DPS if self.singular else EVAL_DPS

    def at(self, w: Any) -> tuple[Any, Any]:
        """(p, |dp/dw|)"""
        if self.power == 1:
            return self.anchor + self.reach * w, abs(self.reach)
        x = w ** (1 / self.power)
        return self.anchor + self.reach * x, abs(self.reach) * x / (w * self.power)

    def resolve(self, U0: Any) -> None:
        """Find the panels on which ds (U0 None) or ds / sqrt(2 (U0 - U)) is resolved, and keep their ends."""
        c = self.curve
        rate = sp.sqrt(c.G)
        if U0 is not None:
            rate /= sp.sqrt(2 * (sp.Float(str(U0), EVAL_DPS) - _need_potential(c)))
        lo, hi = sorted((self.anchor, self.anchor + self.reach))
        try:
            found = panels(rate, c.p, lo, hi, lambda: _check_time(c.ctx)) or []
        except Unresolved as exc:
            raise _Stop(Status.NOT_VERIFIED, "quadrature_failed", str(exc)) from None
        cuts = sorted((abs(p - self.anchor) / abs(self.reach)) ** self.power for p in found)
        self.cuts = [w for w in cuts if w > self.stop]

    def length_rate(self, w: Any) -> Any:
        """ds/dw"""
        p, rate = self.at(w)
        g = _call_real(self.G, p)
        if g <= 0:
            raise _QuadFail
        return mpmath.sqrt(g) * rate

    def force(self, w: Any) -> Any:
        """The force along the direction of travel, -dU/ds."""
        p, _ = self.at(w)
        g = _call_real(self.G, p)
        if g <= 0:
            raise _QuadFail
        up = (self.reach > 0) == self.leaving
        return (-1 if up else 1) * _call_real(self.dU, p) / mpmath.sqrt(g)


def _length_power(c: _Curve, anchor: Any, far: Any) -> tuple[Any, bool]:
    """(a, singular) with length ~ |p - anchor|^a near the anchor: a = 1 where g(q', q') is finite and positive,
    2 at an ordinary cusp, 1/2 at a vertical tangent of a graph such as -sqrt(x)."""
    G_fn = _fn(c.G, c.p)
    with mpmath.workdps(SINGULAR_DPS):
        g0, ref = _real(_call(G_fn, anchor)), _real(_call(G_fn, (anchor + far) / 2))
        if g0 is not None and ref is not None and g0 > mpmath.mpf(10) ** -30 * (1 + abs(ref)):
            return mpmath.mpf(1), False
        near = [
            _real(_call(G_fn, anchor + (far - anchor) * mpmath.mpf(10) ** -k)) for k in (20, 22)
        ]
        if near[0] is None or near[1] is None or min(near) <= 0:
            return mpmath.mpf(1), True
        slope = mpmath.log10(near[0] / near[1]) / 4  # sqrt(G) ~ |p - anchor|^slope
        simple = sp.nsimplify(sp.Float(mpmath.nstr(slope, 12)), rational=True).limit_denominator(12)
        close = mpmath.mpf(simple.p) / simple.q
        power = 1 + (close if abs(close - slope) < 1e-6 else slope)
        if power <= mpmath.mpf(10) ** -3:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "length_infinite",
                f"the curve is infinitely long near {c.p} = {mpmath.nstr(anchor, 8)}",
            )
        return power, True


def _just_beyond(s: _Segment, level: Any) -> Any | None:
    """A cusp or a turning point just past the end, within a thousandth of the piece: the integrand is nearly singular
    at the end, and measured from that point it is not."""
    c = s.curve
    a, b = _mpf(s.a), _mpf(s.b)
    far = b + (b - a) / 1000
    lo, hi = (sp.Float(str(x), EVAL_DPS) for x in sorted((b, far)))
    found = zeros_inside(c.G, c.p, lo, hi, touching=True)
    if level is not None:
        found += zeros_inside(
            _need_potential(c) - sp.Float(str(level), EVAL_DPS), c.p, lo, hi, touching=True
        )
    return min((_mpf(z) for z in found), key=lambda z: abs(z - b), default=None)


def _charts(
    segments: list[_Segment], start_rest: bool, end_rest: bool, level: Any = None
) -> list[_Chart]:
    """The pieces as charts in the order of travel; a piece with something at both ends is halved. `level` is given
    for a motion that is still going at the end: something singular just past the end then has its own chart."""
    out: list[_Chart] = []
    for k, s in enumerate(segments):
        a, b = _mpf(s.a), _mpf(s.b)
        power_a, singular_a = _length_power(s.curve, a, b)
        power_b, singular_b = _length_power(s.curve, b, a)
        rest_a = start_rest and k == 0
        rest_b = end_rest and k == len(segments) - 1
        beyond = None
        if level is not None and k == len(segments) - 1:
            beyond = _just_beyond(s, level)
        if beyond is not None:
            middle = (a + b) / 2
            power, singular = _length_power(s.curve, beyond, a)
            stop = (abs(b - beyond) / abs(middle - beyond)) ** power
            out.append(_Chart(s.curve, a, middle - a, power_a, True, singular_a, rest_a))
            at_rest = abs(level - (_real(_call(_fn(s.curve.U, s.curve.p), beyond)) or 0))
            rest = bool(at_rest <= mpmath.mpf(10) ** -40 * (1 + abs(level)))
            out.append(
                _Chart(s.curve, beyond, middle - beyond, power, False, singular, rest, stop=stop)
            )
        elif singular_b or rest_b:
            middle = (a + b) / 2
            out.append(_Chart(s.curve, a, middle - a, power_a, True, singular_a, rest_a))
            out.append(_Chart(s.curve, b, middle - b, power_b, False, singular_b, rest_b))
        else:
            out.append(_Chart(s.curve, a, b - a, power_a, True, singular_a, rest_a))
    return out


def _force_near(s: _Segment, at_start: bool) -> tuple[Literal["zero", "value", "undecided"], Any]:
    """The force along the direction of travel at one end of the motion: its value, or its limit where the
    curve has a cusp or a vertical tangent. `zero` also for a limit that falls to zero like a power."""
    c = s.curve
    anchor, far = (_mpf(s.a), _mpf(s.b)) if at_start else (_mpf(s.b), _mpf(s.a))
    way = 1 if _mpf(s.b) > _mpf(s.a) else -1
    G_fn, dU_fn, U_fn = _fn(c.G, c.p), _fn(sp.diff(c.U, c.p), c.p), _fn(c.U, c.p)
    with mpmath.workdps(SINGULAR_DPS):

        def force(p: Any) -> Any:
            g, d = _real(_call(G_fn, p)), _real(_call(dU_fn, p))
            if g is None or d is None or g <= 0:
                return None
            return -way * d / mpmath.sqrt(g)

        scale = 1 + abs(_real(_call(U_fn, anchor)) or 0)
        g0, ref = _real(_call(G_fn, anchor)), _real(_call(G_fn, (anchor + far) / 2))
        if g0 is not None and ref is not None and g0 > mpmath.mpf(10) ** -30 * (1 + abs(ref)):
            f0 = force(anchor)
            if f0 is not None:
                return ("zero" if abs(f0) <= mpmath.mpf(10) ** -30 * scale else "value"), f0
        vals = [force(anchor + (far - anchor) * mpmath.mpf(10) ** -k) for k in (8, 12, 16, 20, 24)]
        if any(v is None for v in vals):
            return "undecided", None
        if all(abs(v) <= mpmath.mpf(10) ** -20 * scale for v in vals):
            return "zero", vals[-1]
        ratios = [abs(b) / abs(a) for a, b in itertools.pairwise(vals) if a != 0]
        # 10^-4 closer each time: a power law keeps the same factor below one (a logarithm does not)
        if len(ratios) == 4 and max(ratios) < 0.7 and max(ratios) - min(ratios) < 1e-2:
            return "zero", vals[-1]
        if abs(vals[-1] - vals[-2]) <= mpmath.mpf(10) ** -3 * abs(vals[-1]) and all(
            v * vals[-1] > 0 for v in vals
        ):
            return "value", vals[-1]
        return "undecided", None


def _infinite_time_at(s: _Segment, *, at_start: bool) -> bool:
    """At an end where speed and force are both zero: whether the time to leave it or get there is infinite.

    With U0 - U falling like (distance along the curve)^q, the time integral of ds / sqrt(U0 - U) diverges
    exactly when q >= 2 (q = 2 logarithmically).
    """
    c = s.curve
    anchor, far = (_mpf(s.a), _mpf(s.b)) if at_start else (_mpf(s.b), _mpf(s.a))
    power, _ = _length_power(c, anchor, far)
    U_fn = _fn(c.U, c.p)
    with mpmath.workdps(SINGULAR_DPS):
        U_end = _real(_call(U_fn, anchor))
        if U_end is None:
            U_end = _one_sided(s, at_start=at_start)
        drops = [
            _real(_call(U_fn, anchor + (far - anchor) * mpmath.mpf(10) ** -k)) for k in (16, 18)
        ]
        if U_end is None or None in drops:
            return False
        a, b = abs(U_end - drops[0]), abs(U_end - drops[1])
        if a == 0 or b == 0:
            return True
        return bool(mpmath.log10(a / b) / 2 / power >= mpmath.mpf("1.999"))


def _time(c: _Curve, p0: sp.Expr, p1: sp.Expr, checks: list[CurveMotionCheck]) -> _Timed:
    """The verified descent time from rest at p0 to p1 (both legs), or a refusal."""
    _need_potential(c)
    ctx = c.ctx
    if c.free:
        raise _Stop(
            Status.CONDITIONS_NOT_SATISFIED,
            "value_missing",
            "a numeric action needs a value for every remaining symbol (" + _names(c.free) + ")",
        )
    if p0 == p1:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the start and end values are equal")
    segments = _segments(c, p0, p1)
    _check_segments(segments, checks)
    with mpmath.workdps(EVAL_DPS):
        p0m, p1m = _mpf(p0), _mpf(p1)
        delta = p1m - p0m
        v0 = _mpf(ctx.start_speed)
        U0 = _one_sided(segments[0], at_start=True)
        ue = _one_sided(segments[-1], at_start=False)
        for value, where in ((U0, "start"), (ue, "end")):
            if value is None:
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "speed_not_real",
                    f"the potential is not real at the {where}",
                )
        scale = 1 + abs(U0)
        level = U0 + v0**2 / 2  # the mass is at rest where U reaches this
        tol = mpmath.mpf(10) ** -40 * scale
        decided, push = _force_near(segments[0], True)
        if v0 == 0 and decided != "value":
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "start_is_equilibrium",
                "the force along the curve at the start could not be decided from its limit there, so "
                "nothing is shown"
                if decided != "zero"
                else "the force along the curve is zero at the start: released from rest the mass does not move"
                if not _falls_away(segments[0]) or _infinite_time_at(segments[0], at_start=True)
                else "the force along the curve is zero at the start, and the motion from there is not unique: "
                "staying at rest is one solution of the equation of motion, and leaving at any moment is another "
                "(the force does not vanish smoothly there), so the descent time is not determined",
            )
        # admissibility: the speed must be real between the ends (U < U0 strictly), U(end) <= U0
        fractions = [mpmath.mpf(k) / ADMISSIBILITY_SAMPLES for k in range(1, ADMISSIBILITY_SAMPLES)]
        fractions += [mpmath.mpf(10) ** -e for e in (2, 4, 6)]
        fractions += [1 - mpmath.mpf(10) ** -e for e in (2, 4, 6)]
        points = [p0m + delta * t for t in fractions]
        levels = []
        for s in (
            segments
        ):  # each piece by its own expression: the path itself may be undefined at a break
            _check_time(ctx)
            lo, hi = sorted((_mpf(s.a), _mpf(s.b)))
            U_s = _need_potential(s.curve)
            near = [x for x in (*points, *narrow_points(U_s, c.p, lo, hi)) if lo < x < hi]
            f = _fn(U_s, c.p)
            levels += [_real(_call(f, x)) for x in near]
        breaks = [_one_sided(s, at_start=False) for s in segments[:-1]]
        if any(u is None for u in (*levels, *breaks)):
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at a sample point of the curve",
            )
        end_margin = level - ue
        if (
            (v0 == 0 and push < 0)
            or any(u >= level for u in levels)
            or any(u >= level - tol for u in breaks)
            or end_margin < -tol
        ):
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "energy_not_sufficient",
                _why_not_there(segments, U0, level, levels, bool(v0 == 0 and push < 0)),
            )
        turning = abs(end_margin) <= tol
        if (
            turning
            and _force_near(segments[-1], False)[0] == "zero"
            and _infinite_time_at(segments[-1], at_start=False)
        ):
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "time_diverges",
                "the mass approaches the end ever more slowly and never arrives in a finite time: its "
                "speed and the force along the curve are both zero there, and the time integral diverges",
            )
        checks.append(
            CurveMotionCheck(
                name="energy_admissible",
                passed=True,
                detail="V(q(p)) is below V(q(start))"
                + (" + (starting speed)^2/2" if v0 else "")
                + " at every sampled interior point"
                + ("; the end is a turning point (zero speed)" if turning else ""),
            )
        )
        charts = _charts(segments, v0 == 0, turning, None if turning else level)
        for chart in charts:
            chart.resolve(level)
    # leg 1: tanh-sinh quadrature of the formulation, chart by chart
    value, err = _quadrature(charts, level, ctx, "time")
    checks.append(
        CurveMotionCheck(
            name="quadrature_of_formulation",
            passed=True,
            relative_difference=float(err / abs(value)),
            detail="tanh-sinh quadrature at 100 digits; the number is its error estimate relative to T"
            + (f"; the interval is cut into {len(charts)} parts" if len(charts) > 1 else ""),
        )
    )
    # leg 2: the equation of motion
    t_motion = _integrate_motion(charts, float(value), turning, float(v0))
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
            detail="arrival time of the integrated equation of motion"
            + (" with the starting speed" if v0 else " from rest")
            + ", against the quadrature",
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


def _why_not_there(
    segments: list[_Segment], U0: Any, level: Any, levels: list[Any], pushed_back: bool
) -> str:
    """Why the mass does not get to the end: where it comes to rest, or that it does not set off towards it."""
    p = segments[0].curve.p
    if pushed_back:
        said = "released from rest at the start the mass does not move towards the end: V increases along the curve there"
        if all(u > U0 for u in levels):
            said += (
                ". V is above its starting value everywhere on the curve, as when the sign of V does not fit the axis: "
                "with y measured downwards gravity is V = -g y"
            )
        return said
    first = None
    for s in segments:
        lo, hi = (s.a, s.b) if bool(s.a < s.b) else (s.b, s.a)
        gap = _need_potential(s.curve) - sp.Float(str(level), EVAL_DPS)
        zeros = zeros_inside(gap, s.curve.p, lo, hi, touching=True)
        near = mpmath.mpf(10) ** -12 * abs(_mpf(segments[-1].b) - _mpf(segments[0].a))
        zeros = [z for z in zeros if abs(_mpf(z) - _mpf(segments[0].a)) > near]
        there = _one_sided(s, at_start=False)
        if (
            s is not segments[-1]
            and there is not None
            and there >= level - mpmath.mpf(10) ** -40 * (1 + abs(U0))
        ):
            zeros.append(s.b)
        if zeros:
            first = min(zeros, key=lambda z: abs(_mpf(z) - _mpf(s.a)))
            break
    if first is None:
        return "the mass cannot reach every point up to the end: V is not below its starting value there"
    return (
        f"the mass comes to rest at {p} = {shown(first)}, before the end {p} = {shown(segments[-1].b)}: V is back "
        "at the level its energy allows there. For the time to that point give it exactly as the end"
    )


def _falls_away(s: _Segment) -> bool:
    """Whether the potential just after the start is below its value there."""
    a, b = _mpf(s.a), _mpf(s.b)
    with mpmath.workdps(SINGULAR_DPS):
        U0 = _one_sided(s, at_start=True)
        near = _real(_call(_fn(s.curve.U, s.curve.p), a + (b - a) * mpmath.mpf(10) ** -16))
        return U0 is not None and near is not None and bool(near < U0)


def _one_sided(s: _Segment, *, at_start: bool) -> Any:
    """The potential at an end of a piece, from inside the piece."""
    if at_start:
        return limit_at(_need_potential(s.curve), s.curve.p, s.a, s.b)
    return limit_at(_need_potential(s.curve), s.curve.p, s.b, s.a)


def _quadrature(
    charts: list[_Chart], U0: Any, ctx: _Context, what: Literal["time", "length"]
) -> tuple[Any, Any]:
    """The sum over the charts of the integral of ds (length) or ds / sqrt(2 (U0 - U)) (time), with its error."""

    def integrand(chart: _Chart) -> Any:
        # from rest U0 - U grows like w: w = z^2 leaves nothing singular
        dps = 40 if what == "length" and not chart.singular else chart.dps

        def f(z: Any) -> Any:
            with mpmath.workdps(dps):
                z = max(z, W_FLOOR)
                w = z * z if chart.rest else z
                ds = chart.length_rate(w) * (2 * z if chart.rest else 1)
                if what == "length":
                    return ds
                drop = U0 - _call_real(chart.U, chart.at(w)[0])
                if drop <= 0:
                    raise _QuadFail
                return ds / mpmath.sqrt(2 * drop)

        return f

    total, error = mpmath.mpf(0), mpmath.mpf(0)
    try:
        for chart in charts:
            _check_time(ctx)
            with mpmath.workdps(QUAD_DPS):
                part, err = mpmath.mpf(0), mpmath.inf
                first = mpmath.sqrt(chart.stop) if chart.rest else mpmath.mpf(chart.stop)
                if not chart.cuts:
                    part, err = mpmath.quad(integrand(chart), [first, 1], error=True, maxdegree=9)
                if err > QUAD_ERROR_MAX * abs(part):  # narrow features or many oscillations
                    _check_time(ctx)
                    got = adaptive_gauss(
                        integrand(chart),
                        first,
                        mpmath.mpf(1),
                        QUAD_ERROR_MAX / 2,
                        orders=(12, 18),
                        cuts=[mpmath.sqrt(w) if chart.rest else w for w in chart.cuts],
                        tick=lambda: _check_time(ctx),
                    )
                    part, err = got.value, got.error
            total, error = total + part, error + err
    except (_QuadFail, PanelsExhausted, ZeroDivisionError, ValueError, TypeError):
        raise _Stop(
            Status.NOT_VERIFIED,
            "quadrature_failed",
            f"the quadrature of the {what} integral did not run (the integrand is not real or not "
            "defined somewhere on the interval)",
        ) from None
    value = _real(total)
    if value is None or value <= 0 or error > QUAD_ERROR_MAX * abs(value):
        raise _Stop(
            Status.NOT_VERIFIED,
            "quadrature_failed",
            f"the quadrature of the {what} integral did not converge to its tolerance, so nothing is shown",
        )
    return value, error


def _length(segments: list[_Segment]) -> tuple[Any, Any, Any]:
    """(length, error estimate, the length from the curve as written by another rule)."""
    ctx = segments[0].curve.ctx
    with mpmath.workdps(EVAL_DPS):
        charts = _charts(segments, False, False)
        for chart in charts:
            chart.resolve(None)
    value, err = _quadrature(charts, None, ctx, "length")
    second = mpmath.mpf(0)
    with mpmath.workdps(40):
        speed = _speed_as_written(segments[0].curve)
        try:
            for chart in charts:
                _check_time(ctx)

                def rate(w: Any, chart: _Chart = chart) -> Any:
                    share = w ** (1 / chart.power)  # of the way from the anchor
                    digits = 40 + max(0, int(-0.61 * mpmath.mag(share)))  # two for each decade
                    with mpmath.workdps(digits):
                        p, step = chart.at(w)
                        return speed(p, abs(chart.reach) * min(share, 1 - share)) * step

                second += adaptive_gauss(
                    rate,
                    mpmath.mpf(0),
                    mpmath.mpf(1),
                    mpmath.mpf(10) ** -9,
                    orders=(8, 13),
                    start=3,
                    cuts=chart.cuts[
                        1::2
                    ],  # half of them: what this rule misses the other one has, and they differ
                    tick=lambda: _check_time(ctx),
                ).value
        except (_QuadFail, PanelsExhausted):
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the curve is not real or not defined somewhere on the interval",
            ) from None
    return value, err, second


def _speed_as_written(c: _Curve) -> Any:
    """ds/dp from central differences of the original curve and the metric evaluated at its points.

    The step is relative to `room`, the distance to the nearer end of the piece: the curve may not exist beyond it.
    """
    ctx = c.ctx
    q_fn = [_fn(e, c.p) for e in c.raw_q]
    names = [sp.Symbol(name, real=True) for name in ctx.coords]
    g_fn = None
    if ctx.metric is not None:
        g_fn = [
            [
                _fn(
                    (e := _by_name(entry, ctx.values)).xreplace(
                        {s: sp.Symbol(s.name, real=True) for s in e.free_symbols}
                    ),
                    *names,
                )
                for entry in row
            ]
            for row in ctx.metric
        ]

    def speed(p: Any, room: Any) -> Any:
        h = mpmath.mpf(10) ** -16 * room
        dq = [(_call_real(f, p + h) - _call_real(f, p - h)) / (2 * h) for f in q_fn]
        if g_fn is None:
            return mpmath.sqrt(sum(d * d for d in dq))
        q = [_call_real(f, p) for f in q_fn]
        n = range(len(dq))
        return mpmath.sqrt(sum(_call_real(g_fn[i][j], *q) * dq[i] * dq[j] for i in n for j in n))

    return speed


def _integrate_motion(
    charts: list[_Chart], t_hint: float, turning: bool, start_speed: float = 0.0
) -> float | None:
    """Arrival time of a bead released from rest, or with a speed along the curve: `dw/dt = v / (ds/dw)`, `dv/dt = ` the force along the curve.

    v is the speed along the curve. It comes from the force alone (never from U0 - U) and is carried from one
    chart to the next, so it is kept through a corner. In w both rates are finite at a cusp and at a vertical
    tangent, so the motion starts from the start itself, not from a point next to it.
    """
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    clock, speed = 0.0, start_speed
    calls = itertools.count(1)
    for k, chart in enumerate(charts):
        rates = _rates(chart)
        way = 1.0 if chart.leaving else -1.0
        goals = [*(float(w) for w in chart.cuts), 1.0]
        w = 0.0
        if not chart.leaving:
            w, goals = 1.0, [*goals[-2::-1], float(chart.stop)]

        def rhs(_t: float, y: Any, rates: Any = rates, way: float = way) -> list[float]:
            if next(calls) % 2000 == 0:
                _check_time(charts[0].curve.ctx)
            ds, force = rates(y[0])
            return [way * y[1] / ds, force]

        for goal in goals:
            _check_time(chart.curve.ctx)
            # an end this close to the point of rest is below the drift of the integration in w
            near_rest = bool(chart.rest and 0 < chart.stop < 1e-10 and goal == float(chart.stop))
            last = near_rest or (turning and k == len(charts) - 1 and goal == 0.0)

            def arrives(_t: float, y: Any, goal: float = goal) -> float:
                return float(y[0] - goal)

            def stops(_t: float, y: Any) -> float:
                return float(y[1])

            arrives.terminal = stops.terminal = True  # type: ignore[attr-defined]
            arrives.direction, stops.direction = way, -1.0  # type: ignore[attr-defined]
            events: Any = [stops] if last else [arrives]
            # it may stop within rounding of the end
            close = chart.stop and goal == float(chart.stop) and not near_rest
            if close:
                events.append(stops)
            with np.errstate(all="ignore"):
                sol = solve_ivp(
                    rhs,
                    (clock, clock + 4 * t_hint + 1e-9),
                    [w, speed],
                    method="DOP853",
                    rtol=1e-13,
                    atol=1e-16,
                    max_step=_longest_step(rates, w, goal, speed) if chart.cuts else np.inf,
                    events=events,
                    dense_output=bool(close),
                )
            hit = next((n for n, times in enumerate(sol.t_events) if len(times)), None)
            if sol.status != 1 or hit is None:
                return None
            clock = float(sol.t_events[hit][0])
            w, speed = (float(x) for x in sol.y_events[hit][0])
            if close and hit == 1 and w < goal:  # it stopped just past the end, in the same step
                before = float(sol.t[-2])
                return (
                    float(
                        brentq(
                            lambda t, at=goal, y=sol.sol: y(t)[0] - at,
                            before,
                            clock,
                            xtol=1e-300,
                            rtol=1e-15,
                        )
                    )
                    if sol.y[0][-2] > goal
                    else None
                )
            if close:
                return clock if abs(w - goal) < 1e-14 else None
            if last and abs(w) > 1e-6:
                return None
            if (
                near_rest
            ):  # before the rest w = (|dv/dt| / (ds/dw)) t^2 / 2, t being the time still to go
                ds, force = rates(goal)
                return clock - math.sqrt(2 * goal * ds / -force) if force < 0 else None
            if not last and speed <= 0:
                return None
    return clock


def _longest_step(rates: Any, w: float, goal: float, speed: float) -> float:
    """A quarter of the time to cross a panel at the speed and force at its beginning: a step must not pass over it."""
    ds, force = rates(w or 1e-9)
    length = abs(goal - w) * ds
    return float(length / (speed + math.sqrt(speed**2 + 2 * abs(force) * length)) / 2)


def _rates(chart: _Chart) -> Any:
    """(ds/dw, force along the travel) at a float w; next to a singular end the digits come from mpmath."""
    c = chart.curve
    start = float(chart.anchor)
    reach, power = float(chart.reach), float(chart.power)
    middle = start + reach / 2
    G = _float_fn(c.G, c.p, middle)
    dU = _float_fn(sp.diff(c.U, c.p), c.p, middle)
    sign = -1.0 if (reach > 0) == chart.leaving else 1.0
    special = chart.singular or _real(_call(chart.dU, chart.anchor)) is None

    # on a short piece a float cannot tell its points from the anchor to enough digits
    near = math.inf if abs(reach) < 1e-2 * max(1.0, abs(start)) else 0.02

    def rates(w: float) -> tuple[float, float]:
        if special and w < near:
            with mpmath.workdps(SINGULAR_DPS):
                x = max(abs(mpmath.mpf(w)), mpmath.mpf(10) ** -24)
                try:
                    return float(chart.length_rate(x)), float(chart.force(x))
                except _QuadFail:
                    return float("nan"), float("nan")
        for value in (
            w,
            min(max(w, 0.0), 1.0),
        ):  # a step may look a little past the end of the piece
            x = value if power == 1 else abs(value) ** (1 / power)
            p = start + reach * x
            g = G(p)
            if g > 0:
                root = g**0.5
                rate = abs(reach) if power == 1 else abs(reach) * x / (value * power)
                ds, force = root * rate, sign * dU(p) / root
                if math.isfinite(ds) and math.isfinite(force):
                    return ds, force
        return float("nan"), float("nan")

    return rates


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


# --- actions -------------------------------------------------------------------------------------
def _ends(c: _Curve, start: str | None, end: str | None) -> tuple[sp.Expr, sp.Expr]:
    if start is None or end is None:
        raise _Stop(
            Status.PARSE_ERROR,
            "input_incomplete",
            "the start and end values of the parameter are the user's: give both",
        )
    return _parameter_value(c, start, "start value"), _parameter_value(c, end, "end value")


_NAMED = re.compile(r"\s*(\\?\w+|[^\W\d_])\s*=(.+)")
_TUPLE = re.compile(r"\s*\(([^()]+,[^()]+)\)\s*")


def _parameter_value(c: _Curve, text: str, what: str) -> sp.Expr:
    """An end of the curve: a value of its parameter, also written `u = 0`, or as a point of a graph over a coordinate."""
    ctx = c.ctx
    point = _TUPLE.fullmatch(text)
    graph = point and c.parameter in ctx.coords and point[1].count(",") == len(ctx.coords) - 1
    if (m := _NAMED.fullmatch(text)) and _bare(m[1]) == c.parameter:
        text = m[2]
    elif m or (point and not graph):
        raise _Stop(
            Status.PARSE_ERROR,
            "unreadable_input",
            f"the {what} is a value of the curve's parameter {c.parameter}, and {text.strip()} is not one: give the "
            f"value of {c.parameter} there (a point goes in `start_point` or `end_point`)",
        )
    elif point:  # a graph y(x): the point (x, y) is at the parameter value x, if it is on the curve
        parts = point[1].split(",")
        given = [_value(ctx, part, what) for part in parts]
        at = given[ctx.coords.index(c.parameter)]
        with mpmath.workdps(40):
            there = [_real(_call(_fn(e, c.p), _mpf(at))) for e in c.q]
            wants = [_mpf(v) for v in given]
            gap = _gap(there, wants)
            typed = [_half_unit(part) for part in parts]
            if gap is None or not _within(there, wants, typed):
                raise _Stop(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "curve_misses_endpoint",
                    f"the curve does not pass through the given point: at {c.parameter} = {shown(at)} it is at "
                    f"{_shown_point(there)}, and the given point is {_shown_point(wants)}",
                )
            if gap > EXACT_END:
                ctx.notes.append(
                    f"{ENDS_NOTE}the curve is at {_shown_point(there)} and the given point is "
                    f"{_shown_point(wants)}. The curve is used as typed"
                )
        return at
    return _value(ctx, text, what)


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
        "{\\sqrt{" + _energy_difference(c, u0 + c.ctx.start_speed**2 / 2, U) + "}}\\,d" + p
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
    v0 = ctx.start_speed
    end_symbols = sorted(
        (p0.free_symbols | p1.free_symbols | v0.free_symbols) - set(c.free) - {c.p},
        key=lambda s: s.name,
    )
    if end_symbols:
        c.free = sorted(set(c.free) | set(end_symbols), key=lambda s: s.name)
    checks: list[CurveMotionCheck] = []
    kinetic = " + (starting speed)^2/2" if v0 != 0 else ""
    how = "starts from rest" if v0 == 0 else f"starts with the speed {to_latex(v0)} towards the end"
    conditions = [
        f"the integrand is real on the interval: V(q(p)) < V(q(p_start)){kinetic} for p strictly between "
        f"the start and the end (the mass {how}); at the end V(q(p_end)) <= V(q(p_start)){kinetic}",
        "g(q', q') > 0 on the interval (a real length element)",
    ]
    if v0 == 0:
        conditions.append(
            "the start is not an equilibrium of the motion along the curve (U'(p_start) != 0)"
        )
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
        segments = _segments(c, p0, p1)
        _check_segments(segments, checks)
        conditions += ctx.premises
        _admissibility_only(segments, checks)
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


def _admissibility_only(segments: list[_Segment], checks: list[CurveMotionCheck]) -> None:
    ctx = segments[0].curve.ctx
    count = max(8, ADMISSIBILITY_SAMPLES // len(segments))
    with mpmath.workdps(60):
        U0 = _one_sided(segments[0], at_start=True)
        if U0 is None:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at the start",
            )
        level = U0 + _mpf(ctx.start_speed) ** 2 / 2
        levels = []
        for s in segments:
            f, a, b = _fn(_need_potential(s.curve), s.curve.p), _mpf(s.a), _mpf(s.b)
            levels += [_real(_call(f, a + (b - a) * k / count)) for k in range(1, count)]
        breaks = [_one_sided(s, at_start=False) for s in segments[:-1]]
        ue = _one_sided(segments[-1], at_start=False)
        if ue is None or None in levels or None in breaks:
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "speed_not_real",
                "the potential is not real at a sample point of the curve",
            )
        tol = mpmath.mpf(10) ** -40 * (1 + abs(U0))
        if (
            any(u >= level for u in levels)
            or any(u >= level - tol for u in breaks)
            or ue > level + tol
        ):
            back = ctx.start_speed == 0 and levels[0] > U0
            raise _Stop(
                Status.CONDITIONS_NOT_SATISFIED,
                "energy_not_sufficient",
                _why_not_there(segments, U0, level, levels, bool(back)),
            )
    checks.append(
        CurveMotionCheck(
            name="energy_admissible",
            passed=True,
            detail="V(q(p)) is below V(q(start))"
            + (" + (starting speed)^2/2" if ctx.start_speed != 0 else "")
            + " at every sampled interior point",
        )
    )


def _metric_note(ctx: _Context) -> str:
    return EUCLIDEAN_NOTE if ctx.metric is None else "metric as given"


def _action_time(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, True)
    p0, p1 = _ends(c, data.start, data.end)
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
        conditions=list(ctx.premises),
        checks=checks,
        message=(
            "Descent time from rest"
            if ctx.start_speed == 0
            else "Travel time with the given starting speed"
        )
        + ", checked numerically by two legs "
        "(quadrature of the formulation and the integrated equation of motion).",
    )


def _lowest_end(c: _Curve, end: sp.Expr, typed: str, starts: list[sp.Expr]) -> tuple[sp.Expr, str]:
    """The end of an isochrony question, and what to say when it is not the lowest point of the curve.

    An end typed as a decimal is the lowest point when that point lies within half a unit of its last digit (`3.14159`
    for pi): times to a point next to the lowest one differ from start to start however good the curve is."""
    ctx = c.ctx
    if c.free or any(s == end for s in starts):
        return end, ""  # refused by the timing, with its own message
    U = _need_potential(c)
    slope = sp.diff(U, c.p)
    reach = sp.Integer(0)
    for m in _DECIMAL.finditer(typed):
        half = Decimal(5).scaleb(int(Decimal(m[0]).as_tuple().exponent) - 1)
        moved = [
            _parameter_value(c, typed[: m.start()] + format(v, "f") + typed[m.end() :], "end value")
            for v in (Decimal(m[0]) - half, Decimal(m[0]) + half)
        ]
        reach += max(abs(v - end) for v in moved)
    far = min(abs(s - end) for s in starts)
    with mpmath.workdps(60):
        at = _real(_call(_fn(slope, c.p), _mpf(end)))
        size = max((abs(_real(_call(_fn(slope, c.p), _mpf(s))) or 0) for s in starts), default=0)
        if at is not None and abs(at) <= mpmath.mpf(10) ** -40 * (1 + size):
            return end, ""
        lowest = None
        if reach > 0 and bool(reach < far):
            curvature = _fn(sp.diff(slope, c.p), c.p)
            found = [
                z
                for z in zeros_inside(slope, c.p, end - reach, end + reach)
                if (_real(_call(curvature, _mpf(z))) or 0) > 0
            ]
            lowest = found[0] if len(found) == 1 else None
    if lowest is None:
        return end, (
            f" The end {c.p} = {shown(end)} is not the lowest point of the curve (there is still a force along the "
            "curve there), and only times to the lowest point can be equal."
        )
    exact = _as_multiple_of_pi(lowest)
    _note(
        ctx,
        f"end read as the lowest point {c.p} = {shown(lowest) if exact is None else exact}: the typed end "
        f"{typed.strip()} is that point rounded",
    )
    return (lowest if exact is None else exact), ""


def _as_multiple_of_pi(x: sp.Expr) -> sp.Expr | None:
    """A simple fraction of pi equal to x to 60 digits, for display and exact arithmetic."""
    guess = sp.Rational(str(sp.N(x / sp.pi, 40))).limit_denominator(60) * sp.pi
    return guess if guess != 0 and abs(sp.N(guess - x, 80)) < sp.Rational(1, 10**60) else None


def _action_isochrony(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, True)
    if data.end is None:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "the end value (the user's) is needed")
    end = _parameter_value(c, data.end, "end value")
    if data.starts:
        starts = [_parameter_value(c, s, "start value") for s in data.starts]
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
    end, off = _lowest_end(c, end, data.end, starts)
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
            f"{_digits(tmax, 10)}. This curve is not isochronous for these starts and this end.{off}"
        )
    else:
        verdict = "undecided"
        message = (
            f"The relative spread {spread:.3e} is between the two thresholds "
            f"({ISOCHRONOUS_BELOW:.0e} and {NOT_ISOCHRONOUS_ABOVE:.0e}): undecided.{off}"
        )
    symbolic = (
        "not_run"
        if is_nonsmooth([*c.q, _need_potential(c)])
        else _symbolic_isochrony(c, end, starts)
    )
    return CurveMotionResult(
        status=Status.OK,
        action="isochrony",
        result_kind="verdict",
        verdict=verdict,
        spread_relative=spread,
        symbolic_leg=symbolic,
        metric_note=_metric_note(ctx),
        times=entries,
        conditions=list(ctx.premises),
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
        with stop_at(min(c.ctx.deadline, time.monotonic() + SYMBOLIC_SECONDS)):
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


@contextmanager
def _naming(label: str) -> Iterator[None]:
    """A refusal about one of several candidates says which one it is about."""
    try:
        yield
    except _Stop as exc:
        raise _Stop(exc.status, exc.reason, f"the curve {label!r}: {exc.message}") from exc
    except MinervaMathError as exc:
        exc.args = (f"the curve {label!r}: {exc}",)  # the same error, with its diagnostic
        raise


def _check_shared_ends(
    ctx: _Context, built: list[tuple[CurveSpec, _Curve, sp.Expr, sp.Expr]]
) -> tuple[float, float]:
    """The candidates join the same two points: exactly, or within the rounding of the decimals the user typed.
    Returned: the largest difference of the starts and of the ends, relative to the distance between them."""
    points = [_end_points(c, (p0, p1)) for _, c, p0, p1 in built]
    slack: dict[int, tuple[Any, Any]] = {}
    worst = [0.0, 0.0]
    with mpmath.workdps(40):
        for k in range(1, len(built)):
            gaps = [_gap(points[0][side], points[k][side]) for side in (0, 1)]
            if all(g is not None and g <= EXACT_END for g in gaps):
                continue
            if None not in gaps:
                for n in (0, k):
                    if n not in slack:
                        spec, c, p0, p1 = built[n]
                        slack[n] = _rounding(c, spec, (p0, p1), points[n])
            allowed = [slack[0][i] + slack[k][i] if slack else mpmath.mpf(0) for i in (0, 1)]
            names = [built[0][0].label, built[k][0].label]
            for side, gap in enumerate(gaps):
                if gap is None or gap > max(allowed[side], EXACT_END):
                    routes = "; ".join(
                        f"{name!r} goes from {_shown_point(points[n][0])} to {_shown_point(points[n][1])}"
                        for name, n in zip(names, (0, k), strict=True)
                    )
                    raise _Stop(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "curves_do_not_share_endpoints",
                        f"the curve {names[1]!r} does not join the same two points as {names[0]!r}: {routes}"
                        + (
                            ". The difference is more than the rounding of the typed decimals explains"
                            if gap is not None and allowed[side]
                            else ""
                        ),
                    )
                if gap > EXACT_END:
                    where = "starts" if side == 0 else "ends"
                    ctx.notes.append(
                        f"{ENDS_NOTE}the {where} of {names[0]!r} and {names[1]!r} are "
                        f"{_shown_point(points[0][side])} and {_shown_point(points[k][side])}; they differ by "
                        f"{_digits(gap, 2)}, and rounding explains up to {_digits(allowed[side], 2)}. Each "
                        "curve is timed as typed"
                    )
                    span = _gap(points[0][0], points[0][1])
                    worst[side] = max(worst[side], float(gap / span))
    return worst[0], worst[1]


def _labelled(curves: list[CurveSpec]) -> list[CurveSpec]:
    """Every candidate with a name of its own: a missing or repeated label gets its number."""
    names = [spec.label.strip() or f"curve {k}" for k, spec in enumerate(curves, 1)]
    return [
        spec.model_copy(
            update={
                "label": name if names.count(name) == 1 else f"{name} ({names[:k].count(name) + 1})"
            }
        )
        for k, (spec, name) in enumerate(zip(curves, names, strict=True))
    ]


_Built = tuple[CurveSpec, _Curve, sp.Expr, sp.Expr]


def _same_direction(ctx: _Context, built: list[_Built]) -> list[_Built]:
    """A candidate given from the common end to the common start is timed the other way round, and a note says so."""
    points = [_end_points(c, (p0, p1)) for _, c, p0, p1 in built]
    with mpmath.workdps(40):
        span = _gap(*points[0])
        if span is None or span == 0:
            return built

        def backwards(k: int) -> bool:
            crossed = [_gap(points[0][side], points[k][1 - side]) for side in (0, 1)]
            return all(g is not None and g <= ROUNDING_SHARE * span for g in crossed)

        turned = {k for k in range(1, len(built)) if backwards(k)}
        # the first candidate sets the direction, unless from its start the mass would have to climb
        _, c, p0, p1 = built[0]
        first, last = (
            (_real(_call(_fn(_need_potential(c), c.p), _mpf(p))) for p in (p0, p1))
            if not (c.free)
            else (None, None)
        )
        if (
            turned
            and first is not None
            and last is not None
            and first < last
            and ctx.start_speed == 0
        ):
            turned = {k for k in range(len(built)) if k not in turned}
    out = []
    for k, (spec, c, p0, p1) in enumerate(built):
        if k in turned:
            _note(
                ctx,
                f"{spec.label!r} was given backwards, from the end of the others to their start: it is timed from "
                f"{c.p} = {shown(p1)} to {c.p} = {shown(p0)}",
            )
            spec, p0, p1 = spec.model_copy(update={"start": spec.end, "end": spec.start}), p1, p0
        out.append((spec, c, p0, p1))
    return out


def _action_compare(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    if len(data.curves) < 2:
        raise _Stop(Status.PARSE_ERROR, "input_incomplete", "give at least two candidate curves")
    built: list[tuple[CurveSpec, _Curve, sp.Expr, sp.Expr]] = []
    for spec in _labelled(data.curves):
        with _naming(spec.label):
            ctx.label = spec.label
            c = _build(ctx, spec.parameter or data.parameter, spec.curve, True)
            p0, p1 = _ends(c, spec.start, spec.end)
        built.append((spec, c, p0, p1))
    ctx.label = ""
    built = _same_direction(ctx, built)
    if data.start_point or data.end_point:
        spec, c, p0, p1 = built[0]
        with _naming(spec.label):
            _check_endpoints(c, p0, p1, (p0, p1))
    blur = _check_shared_ends(ctx, built)
    entries: list[tuple[Any, TimeEntry]] = []
    checks: list[CurveMotionCheck] = []
    turning = False
    for spec, c, p0, p1 in built:
        _check_time(ctx)
        local: list[CurveMotionCheck] = []
        with _naming(spec.label):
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
        turning = turning or t.turning
    entries.sort(key=lambda e: e[0])
    # Ends that agree only within rounding move a time a little: about in proportion where the mass moves, and like
    # the square root of the difference where it is at rest.
    at_rest = [blur[0], *([blur[1]] if turning else [])]
    unsure = max(10 * blur[1], *(math.sqrt(b) for b in at_rest))
    lead = float((entries[1][0] - entries[0][0]) / entries[1][0])
    if lead <= AGREE_TOL and not unsure:
        tied = [e.label for t, e in entries if float((t - entries[0][0]) / t) <= AGREE_TOL]
        return CurveMotionResult(
            status=Status.OK,
            action="compare",
            result_kind="verdict",
            verdict="equal_within_the_check",
            metric_note=_metric_note(ctx),
            times=[e for _, e in entries],
            conditions=list(ctx.premises),
            checks=checks,
            message=f"The times of {', '.join(repr(n) for n in tied)} are equal to the accuracy of the check (relative "
            f"difference below {AGREE_TOL:.0e}): none of them is shown to be faster than the other"
            + ("s" if len(tied) > 2 else "")
            + (". The remaining candidates are slower." if len(tied) < len(entries) else "."),
        )
    if unsure and lead <= unsure:
        return CurveMotionResult(
            status=Status.OK,
            action="compare",
            result_kind="verdict",
            verdict="undecided",
            metric_note=_metric_note(ctx),
            times=[e for _, e in entries],
            conditions=list(ctx.premises),
            checks=checks,
            message=f"The times of {entries[0][1].label!r} and {entries[1][1].label!r} are closer than the rounding "
            "of the typed ends allows to tell apart: which one is faster is undecided. Exact ends would decide it.",
        )
    return CurveMotionResult(
        status=Status.OK,
        action="compare",
        result_kind="verdict",
        verdict="fastest_of_these_candidates",
        metric_note=_metric_note(ctx),
        times=[e for _, e in entries],
        conditions=list(ctx.premises),
        checks=checks,
        message=f"{entries[0][1].label!r} is the fastest of these candidates. This says nothing about "
        "curves that were not compared.",
    )


def _action_arc_length(ctx: _Context) -> CurveMotionResult:
    data = ctx.data
    c = _build(ctx, data.parameter, data.curve, False)
    p0, p1 = _ends(c, data.start, data.end)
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
    segments = _segments(c, lo, hi)
    _check_segments(segments, checks)
    length, err, second = _length(segments)
    ok, rel = times_agree(length, second)
    checks.append(
        CurveMotionCheck(
            name="quadrature_of_formulation",
            passed=True,
            relative_difference=float(err / abs(length)),
            detail="tanh-sinh quadrature of the length element, piece by piece",
        )
    )
    checks.append(
        CurveMotionCheck(
            name="quadrature_of_original_input",
            passed=ok,
            relative_difference=rel,
            detail="the length again, by Gauss-Legendre quadrature of a speed read from central differences "
            "of the curve as written",
        )
    )
    if not ok:
        raise _Stop(
            Status.NOT_VERIFIED,
            "legs_disagree",
            "two quadratures of the length disagree, so nothing is shown",
        )
    kind: ResultKind = "representation"
    result_latex: str | None = None
    # a closed form is proposed by SymPy and shown only if quadrature of the original agrees
    candidate: sp.Expr | None = None
    try:
        with stop_at(min(ctx.deadline, time.monotonic() + (8.0 if len(segments) == 1 else 0.0))):
            if len(segments) > 1:
                raise NotImplementedError  # an antiderivative across a corner is not proposed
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


def _unused(ctx: _Context) -> list[str]:
    return [n for n in ctx.values if n not in ctx.seen]


def _refuse_unused(ctx: _Context, result: CurveMotionResult) -> CurveMotionResult:
    """A number the user gave and nothing used is a condition the result would silently leave out."""
    unused = _unused(ctx)
    if masses := [n for n in unused if n in MASS_NAMES]:
        ctx.notes.append(
            f"the mass {', '.join(masses)} is not used: V is read per unit mass and contains none, and without friction "
            "the time does not depend on it"
        )
    if rest := [n for n in unused if n not in MASS_NAMES]:
        raise _Stop(
            Status.PARSE_ERROR,
            "value_unused",
            f"a value was given that nothing uses, so nothing is shown. {argument_hint(rest)}. Give the condition "
            "in its own field, or leave the value out",
        )
    return result


def curve_motion(data: CurveMotionInput, limits: Limits) -> CurveMotionResult:
    started = time.monotonic()
    deadline = started + TIME_SHARE * limits.timeout_seconds
    ctx: _Context | None = None
    try:
        ctx = _context(data, limits, deadline)
        result = _refuse_unused(ctx, _ACTIONS[data.action](ctx))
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
    except (PathGap, PathNotReal) as exc:
        result = CurveMotionResult(
            status=Status.CONDITIONS_NOT_SATISFIED,
            action=data.action,
            reason="path_not_defined",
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
        result.notes = [n for n in dict.fromkeys(ctx.notes) if n != EUCLIDEAN_NOTE]
        if result.reason in ("energy_not_sufficient", "start_is_equilibrium", "time_diverges") and (
            unused := _unused(ctx)
        ):
            result.message += f". Also: {argument_hint(unused)}"
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result
