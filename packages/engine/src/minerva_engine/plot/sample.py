"""Sampling a curve for a plot (issue #235): what the picture shows is what was evaluated, nothing joined across gaps.

A plot is not a proof and makes no claim beyond the samples. What it must not do is draw something false:

* every sample is evaluated twice, in floating point and with mpmath at 30 digits; a point where the two disagree
  (cancellation, overflow) is a gap and is listed, never drawn;
* a non-finite or non-real value is a gap, never interpolated across; an isolated undefined point (a removable
  hole such as sin(x)/x at 0) is listed as excluded;
* refinement bisects where neighbouring samples jump; a jump that survives the depth limit with the values
  growing in size is a pole: the curve is split there and the point listed. Whether refinement finished within
  its bounds is reported (`refinement_complete`);
* only a registry family is a density (or mass points for a discrete family); an expression is a function and is
  never normalised. A family whose parameters are not all numbers is refused (a plot needs numbers), and an
  unestablished parameter condition travels with the curve as a premise. When the engine chooses the window
  for a family, the probability outside it is computed by quadrature (or summation) and reported.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from typing import Any

import mpmath as mp
import sympy as sp

from ..errors import MinervaMathError
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from ..stats.families import FAMILIES
from ..stats.models import StatModelInput
from ..stats.statmodel import read_model
from ..stats.statmodel_types import Refusal
from .models import Excluded, PlotCurveIn, PlotCurveOut, PlotInput, PlotReason, PlotResult

INITIAL = 241  # samples before refinement
MAX_POINTS = 4_000  # per curve
MAX_DEPTH = 14  # bisections of one interval
AGREE = 1e-9  # float route against mpmath, relative
DPS = 30
TAIL = 1e-6  # probability a chosen window may leave out
MAX_TERMS = 20_000  # mass points of a discrete family


class PlotRefusal(MinervaMathError):
    def __init__(self, status: Status, reason: PlotReason, message: str) -> None:
        super().__init__(message)
        self.status, self.reason = status, reason


Evaluator = Callable[[float], float | None]


# ---------------------------------------------------------------------------------------- evaluation


def _evaluators(
    expr: sp.Expr, var: sp.Symbol
) -> tuple[Callable[[float], complex], Callable[[float], mp.mpc]]:
    as_float = sp.lambdify(var, expr, modules=["math"])
    as_mp = sp.lambdify(var, expr, modules=["mpmath"])

    def f(t: float) -> complex:
        return complex(as_float(t))

    def g(t: float) -> mp.mpc:
        with mp.workdps(DPS):
            return mp.mpc(as_mp(mp.mpf(t)))

    return f, g


class _Sampler:
    def __init__(self, expr: sp.Expr, var: sp.Symbol) -> None:
        self.f, self.g = _evaluators(expr, var)
        fine = sp.lambdify(var, expr, modules=["mpmath"])
        self.g_fine: Callable[[float], Any] = lambda t: fine(mp.mpf(t))
        self.cache: dict[float, tuple[float | None, str | None]] = {}

    def __call__(self, t: float) -> tuple[float | None, str | None]:
        """(value, None) or (None, why): why in undefined / non_real / evaluators_disagree."""
        if t in self.cache:
            return self.cache[t]
        try:
            precise = self.g(t)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError, NameError, AttributeError):
            out: tuple[float | None, str | None] = (None, "undefined")
        else:
            if not (mp.isfinite(precise.real) and mp.isfinite(precise.imag)):
                out = (None, "undefined")
            elif abs(precise.imag) > AGREE * max(1, abs(precise.real)):
                out = (None, "non_real")
            else:
                out = self._compare(t, float(precise.real))
        self.cache[t] = out
        return out

    def _compare(self, t: float, reference: float) -> tuple[float | None, str | None]:
        try:
            quick = self.f(t)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return (None, "evaluators_disagree")
        if not (math.isfinite(quick.real) and abs(quick.imag) <= AGREE * max(1.0, abs(quick.real))):
            return (None, "evaluators_disagree")
        if abs(quick.real - reference) > AGREE * max(1.0, abs(reference)):
            # the float route lost precision (cancellation): the high-precision value is drawn only if it is
            # itself stable from 30 to 60 digits
            try:
                with mp.workdps(2 * DPS):
                    finer = complex(self.g_fine(t))
            except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                return (None, "evaluators_disagree")
            if abs(finer.real - reference) <= AGREE * 1e-3 * max(1.0, abs(reference)):
                return (reference, None)
            return (None, "evaluators_disagree")
        return (reference, None)


# ----------------------------------------------------------------------------------------- sampling


def _critical_points(expr: sp.Expr, var: sp.Symbol, lo: float, hi: float) -> list[float]:
    """Where the expression can stop being drawable, found exactly: real zeros, inside the window, of its
    denominator and of the arguments of roots, fractional powers and logarithms. They are sampled (with points
    just beside them and between them), so a pole or a non-real stretch between two equal grid values is not
    stepped over. Only what SymPy returns as a finite set is used; anything else is left to the sampler."""
    if sp.count_ops(expr) > 300:
        return []
    targets = [sp.denom(sp.together(expr))]
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and not node.exp.is_integer:
            targets.append(node.base)
        elif isinstance(node, sp.log):
            targets.append(node.args[0])
    found: set[float] = set()
    window = sp.Interval(sp.nsimplify(lo), sp.nsimplify(hi))
    for target in targets:
        if not target.has(var):
            continue
        try:
            roots = sp.solveset(target, var, domain=window)
        except Exception:  # noqa: S112 - an unsolvable target is left to the sampler
            continue
        if isinstance(roots, sp.FiniteSet) and len(roots) <= 200:
            for r in roots:
                value = complex(sp.N(r, 20))
                if value.imag == 0 and lo <= value.real <= hi:
                    found.add(value.real)
    points = sorted(found)
    width = hi - lo
    extra: list[float] = []
    for r in points:
        extra += [r, r - width * 1e-9, r + width * 1e-9]
    extra += [(a + b) / 2 for a, b in itertools.pairwise(points)]
    return [t for t in extra if lo <= t <= hi]


def _sample(
    sampler: _Sampler, lo: float, hi: float, deadline: float, extra: list[float] | None = None
) -> tuple[list[tuple[float, float | None, str | None]], bool]:
    grid = [lo + (hi - lo) * k / (INITIAL - 1) for k in range(INITIAL)]
    xs = sorted(set(grid) | set(extra or []))
    pts = [(t, *sampler(t)) for t in xs]
    complete = True
    finite = [y for _, y, _ in pts if y is not None]
    span = (max(finite) - min(finite)) if finite else 1.0
    scale = max((abs(y) for y in finite), default=1.0)
    threshold = max(span, 1e-6 * scale, 1e-300) * 0.05
    depth = [0] * len(pts)
    i = 0
    while i < len(pts) - 1:
        if len(pts) >= MAX_POINTS or time.monotonic() > deadline:
            complete = False
            break
        (a, ya, _), (b, yb, _) = pts[i], pts[i + 1]
        steep = ya is not None and yb is not None and abs(yb - ya) > threshold
        boundary = (ya is None) != (yb is None)  # find where a gap starts or ends
        d = depth[i]
        if (steep or boundary) and d < MAX_DEPTH and b - a > 1e-12 * max(1.0, abs(a)):
            m = (a + b) / 2
            pts.insert(i + 1, (m, *sampler(m)))
            depth[i] = d + 1
            depth.insert(i + 1, d + 1)
            continue
        i += 1
    return pts, complete


def _segments(
    pts: list[tuple[float, float | None, str | None]], threshold: float, sampler: _Sampler
) -> tuple[list[list[tuple[float, float]]], list[Excluded]]:
    segments: list[list[tuple[float, float]]] = []
    excluded: list[Excluded] = []
    current: list[tuple[float, float]] = []
    for k, (t, y, why) in enumerate(pts):
        if y is None:
            if current:
                segments.append(current)
                current = []
            left = pts[k - 1][1] if k > 0 else None
            right = pts[k + 1][1] if k < len(pts) - 1 else None
            isolated = left is not None and right is not None
            reason = why or "undefined"
            if isolated and reason == "undefined":
                reason = _hole_or_pole(t, pts[-1][0] - pts[0][0], sampler)
            if isolated or not excluded or excluded[-1].reason != reason:
                excluded.append(Excluded(x=t, reason=reason))
            continue
        if current:
            t0, y0 = current[-1]
            if abs(y - y0) > threshold and _pole_between(t0, y0, t, y, sampler):
                segments.append(current)
                current = []
                excluded.append(Excluded(x=(t0 + t) / 2, reason="pole"))
        current.append((t, y))
    if current:
        segments.append(current)
    return [s for s in segments if s], excluded


def _pole_between(t0: float, y0: float, t1: float, y1: float, sampler: _Sampler) -> bool:
    """A jump that refinement could not resolve is a pole only if the function grows past both neighbours in
    between (tan at pi/2: values beyond both, with a sign change) or is undefined there; a steep monotone
    stretch (x^(-1/2) near 0, 1000 x) stays one curve."""
    edge = max(abs(y0), abs(y1))
    inner = []
    for frac in (0.25, 0.5, 0.75):
        y, _ = sampler(t0 + (t1 - t0) * frac)
        if y is None:
            return True
        inner.append(y)
    lo, hi = min(y0, y1), max(y0, y1)
    slack = 1e-9 * max(edge, 1e-300)
    outside = any(y < lo - slack or y > hi + slack for y in inner)
    # a monotone steep stretch keeps every inner value between its neighbours; a pole does not
    return outside and (y0 * y1 < 0 or max(abs(y) for y in inner) > 2 * edge)


def _hole_or_pole(t: float, width: float, sampler: _Sampler) -> str:
    """At a sample where the expression is undefined: unbounded next to it (1/x at 0) is a pole, bounded
    (sin(x)/x at 0) a hole, reported as undefined."""
    h = max(width * 1e-7, abs(t) * 1e-9, 1e-300)
    for sign in (1, -1):
        near, _ = sampler(t + sign * h)
        far, _ = sampler(t + sign * 10 * h)
        if near is not None and far is not None and abs(near) > 3 * abs(far) and abs(near) > 1:
            return "pole"
    return "undefined"


# --------------------------------------------------------------------------------------- the curves


def _number(text: str, limits: Limits, what: str) -> float:
    try:
        value = parse_expression(ExpressionInput(input=text, format="text"), limits)
    except MinervaMathError as exc:
        raise PlotRefusal(Status.PARSE_ERROR, "window_invalid", f"{what}: {exc}") from exc
    if value.free_symbols or not value.is_real or not value.is_finite:
        raise PlotRefusal(
            Status.PARSE_ERROR, "window_invalid", f"{what} must be a finite real number"
        )
    number = float(value)
    if not math.isfinite(number):  # 10^309 is a finite integer, but not a finite float
        raise PlotRefusal(Status.PARSE_ERROR, "window_invalid", f"{what} is too large to draw")
    return number


def _expression_curve(
    curve: PlotCurveIn,
    data: PlotInput,
    limits: Limits,
    window: tuple[float, float] | None,
    deadline: float,
) -> PlotCurveOut:
    if window is None:
        raise PlotRefusal(
            Status.PARSE_ERROR,
            "window_missing",
            "a function needs the interval to draw it on: give the lower and upper end",
        )
    if not curve.variable:
        raise PlotRefusal(Status.PARSE_ERROR, "parse_error", "name the variable of the expression")
    try:
        expr = parse_expression(
            ExpressionInput(
                input=curve.expression or "", format=curve.format, assumptions=data.assumptions
            ),
            limits,
        )
    except MinervaMathError as exc:
        raise PlotRefusal(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    names = {s.name: s for s in expr.free_symbols if isinstance(s, sp.Symbol)}
    others = sorted(set(names) - {curve.variable})
    if others:
        raise PlotRefusal(
            Status.PARSE_ERROR,
            "not_numeric",
            f"a plot needs numbers: give values for {', '.join(others)} (only {curve.variable} may vary)",
        )
    var = names.get(curve.variable, sp.Symbol(curve.variable, real=True))
    lo, hi = window
    sampler = _Sampler(expr, var)
    extra = _critical_points(expr, var, lo, hi)
    pts, complete = _sample(sampler, lo, hi, deadline, extra)
    finite = [y for _, y, _ in pts if y is not None]
    span = (max(finite) - min(finite)) if finite else 1.0
    scale = max((abs(y) for y in finite), default=1.0)
    segments, excluded = _segments(pts, max(span, 1e-6 * scale, 1e-300) * 0.05, sampler)
    return PlotCurveOut(
        label=curve.label or to_latex(expr),
        kind="function",
        source=curve.source,
        variable=curve.variable,
        lower=lo,
        upper=hi,
        segments=segments,
        excluded=excluded,
        refinement_complete=complete,
        points=len(pts),
        latex=to_latex(expr),
    )


def _family_curve(
    curve: PlotCurveIn,
    data: PlotInput,
    limits: Limits,
    window: tuple[float, float] | None,
    deadline: float,
) -> PlotCurveOut:
    family = FAMILIES.get(curve.family or "")
    if family is None:
        raise PlotRefusal(
            Status.UNSUPPORTED,
            "unsupported_family",
            f"{curve.family!r} is not a family Minerva knows",
        )
    try:
        reading = read_model(
            StatModelInput(
                family=family.id,
                parametrization=curve.parametrization,
                parameters=curve.parameters,
                action="moments",
                assumptions=data.assumptions,
            ),
            limits,
        )
    except Refusal as exc:
        reason: PlotReason = "parse_error"
        if exc.reason == "parameter_invalid":
            reason = "parameter_invalid"
        elif exc.reason == "parameter_missing":
            reason = "parameter_missing"
        raise PlotRefusal(exc.status, reason, str(exc)) from exc
    swap = {family.symbols[n]: e for n, e in reading.exprs.items()}
    name = curve.variable or "x"
    t = sp.Dummy(name, real=True)  # never the same object as a parameter named alike
    density = family.density(family.symbols, t).xreplace(swap)
    lo_s, hi_s = (b.xreplace(swap) for b in family.support(family.symbols))
    free = sorted(
        s.name for s in (density.free_symbols | lo_s.free_symbols | hi_s.free_symbols) if s != t
    )
    if free:
        raise PlotRefusal(
            Status.PARSE_ERROR,
            "not_numeric",
            f"a density plot needs numbers for every parameter: give {', '.join(free)}",
        )
    premises = [f"{c.latex} (not established)" for c in reading.conditions if not c.established]
    support = (float(lo_s), float(hi_s))
    label = curve.label or family.title
    source = "conditional_result" if premises else curve.source
    common = dict(
        label=label,
        source=source,
        variable=name,
        conditions=reading.conditions,
        premises=premises,
        latex=to_latex(density),
    )
    if family.discrete:
        return _mass(density, t, support, window, common)
    return _density(density, t, support, window, deadline, common)


def _pmf(density: sp.Expr, t: sp.Symbol) -> Callable[[int], float]:
    fn = sp.lambdify(t, density, modules=["mpmath"])

    def p(k: int) -> float:
        with mp.workdps(DPS):
            return float(mp.re(fn(mp.mpf(k))))

    return p


def _mass(
    density: sp.Expr,
    t: sp.Symbol,
    support: tuple[float, float],
    window: tuple[float, float] | None,
    common: dict[str, Any],
) -> PlotCurveOut:
    p = _pmf(density, t)
    lo = math.ceil(max(support[0], window[0] if window else support[0]))
    if window is not None:
        hi = math.floor(min(support[1], window[1]))
        chosen = False
    else:
        hi, total, k = lo, 0.0, lo
        while k <= support[1] and k - lo < MAX_TERMS:
            total += p(k)
            hi = k
            if total >= 1 - TAIL:
                break
            k += 1
        chosen = True
    points = [(float(k), p(k)) for k in range(lo, hi + 1)] if hi - lo < MAX_TERMS else []
    tail = max(0.0, 1.0 - math.fsum(m for _, m in points)) if chosen else None
    return PlotCurveOut(
        kind="mass",
        lower=float(lo),
        upper=float(hi),
        mass=points,
        points=len(points),
        tail_mass=tail,
        window_chosen_by_engine=chosen,
        refinement_complete=hi - lo < MAX_TERMS,
        **common,
    )


def _cdf_window(
    density: sp.Expr, t: sp.Symbol, support: tuple[float, float]
) -> tuple[float, float, float]:
    """A window holding all but about TAIL of the probability. A support finite at both ends is the window (nothing
    left out). Otherwise each end is the TAIL/2 quantile measured from that end of the support: bisection on a log
    scale of the distance from the mode, with quadrature of the tail only (it never crosses the peak, so a narrow
    peak cannot be stepped over). The probability left outside is measured on the result."""
    lo_s, hi_s = support
    if math.isfinite(lo_s) and math.isfinite(hi_s):
        return lo_s, hi_s, 0.0
    anchor = _mode(density, t, support)
    fn = sp.lambdify(t, density, modules=["mpmath"])

    def mass(a: float, b: float) -> float:
        if not a < b:
            return 0.0
        with mp.workdps(20):
            return float(mp.quad(lambda u: mp.re(fn(u)), [a, b]))

    def end(direction: int) -> float:
        edge = lo_s if direction < 0 else hi_s

        def tail(u: float) -> float:
            q = anchor + direction * 10.0**u
            if (direction < 0 and q <= lo_s) or (direction > 0 and q >= hi_s):
                return 0.0
            return mass(edge, q) if direction < 0 else mass(q, edge)

        if tail(-300) <= TAIL / 2:  # nothing on this side: a finite support end at the mode
            return edge if math.isfinite(edge) else anchor
        lo_u, hi_u = -300.0, 300.0
        for _ in range(70):
            mid = (lo_u + hi_u) / 2
            if tail(mid) <= TAIL / 2:
                hi_u = mid
            else:
                lo_u = mid
        q = anchor + direction * 10.0**hi_u
        return float(max(q, lo_s) if direction < 0 else min(q, hi_s))

    left, right = end(-1), end(1)
    outside = mass(lo_s, left) + mass(right, hi_s)
    if not math.isfinite(outside) or outside > 0.5 or not left < right:
        raise PlotRefusal(
            Status.PARSE_ERROR,
            "window_missing",
            "the window for this density could not be found reliably: give the interval to draw",
        )
    return left, right, max(0.0, outside)


def _mode(density: sp.Expr, t: sp.Symbol, support: tuple[float, float]) -> float:
    """Where the density peaks: a real zero of d/dt log f inside the support at which log f is concave, else a
    finite end of the support (a density decreasing from it). Refused when neither is found."""
    lo_s, hi_s = support
    slope = sp.diff(sp.expand_log(sp.log(density), force=True), t)
    try:
        roots = sp.solveset(slope, t, domain=sp.Interval(lo_s, hi_s))
    except Exception:
        roots = sp.EmptySet
    if isinstance(roots, sp.FiniteSet):
        curvature = sp.diff(slope, t)
        best: tuple[float, float] | None = None
        for r in roots:
            value = complex(sp.N(r, 20))
            if value.imag != 0 or not lo_s <= value.real <= hi_s:
                continue
            c = complex(sp.N(curvature.subs(t, r), 20))
            height = complex(sp.N(density.subs(t, r), 20)).real
            if c.real < 0 and (best is None or height > best[1]):
                best = (value.real, height)
        if best is not None:
            return float(best[0])
    for edge in (lo_s, hi_s):
        if math.isfinite(edge):
            return edge
    raise PlotRefusal(
        Status.PARSE_ERROR,
        "window_missing",
        "the peak of this density could not be located: give the interval to draw",
    )


def _density(
    density: sp.Expr,
    t: sp.Symbol,
    support: tuple[float, float],
    window: tuple[float, float] | None,
    deadline: float,
    common: dict[str, Any],
) -> PlotCurveOut:
    if window is None:
        lo, hi, tail = _cdf_window(density, t, support)
        chosen: bool = True
        tail_mass: float | None = tail
    else:
        lo, hi = window
        chosen, tail_mass = False, None
    sampler = _Sampler(density, t)
    edges = [e for e in support if math.isfinite(e) and lo <= e <= hi]
    pts, complete = _sample(sampler, lo, hi, deadline, edges)
    # Outside the support the density is 0, whatever its formula gives there (x e^(-x) is -e at x = -1), and it is
    # drawn as its own pieces: a line never joins the outside to the inside across a support edge.
    finite = [y for u, y, _ in pts if y is not None and support[0] <= u <= support[1]]
    span = (max(finite) - min(finite)) if finite else 1.0
    scale = max((abs(y) for y in finite), default=1.0)
    threshold = max(span, 1e-6 * scale, 1e-300) * 0.05
    Sample = tuple[float, float | None, str | None]
    below: list[Sample] = [(u, 0.0, None) for u, _, _ in pts if u < support[0]]
    inside = [p for p in pts if support[0] <= p[0] <= support[1]]
    above: list[Sample] = [(u, 0.0, None) for u, _, _ in pts if u > support[1]]
    segments: list[list[tuple[float, float]]] = []
    excluded: list[Excluded] = []
    for piece in (below, inside, above):
        if piece:
            seg, exc = _segments(piece, threshold, sampler)
            segments += seg
            excluded += exc
    return PlotCurveOut(
        kind="density",
        lower=lo,
        upper=hi,
        segments=segments,
        excluded=excluded,
        refinement_complete=complete,
        points=len(pts),
        tail_mass=tail_mass,
        window_chosen_by_engine=chosen,
        **common,
    )


def plot(data: PlotInput, limits: Limits) -> PlotResult:
    start = time.monotonic()
    deadline = start + 0.7 * limits.timeout_seconds
    if data.contour is not None:
        from .contour import plot_contours

        return plot_contours(data.contour, limits)
    try:
        window: tuple[float, float] | None = None
        if data.window is not None:
            lo = _number(data.window.lower, limits, "the lower end")
            hi = _number(data.window.upper, limits, "the upper end")
            if not lo < hi:
                raise PlotRefusal(
                    Status.PARSE_ERROR,
                    "window_invalid",
                    "the lower end must be below the upper end",
                )
            window = (lo, hi)
        curves: list[PlotCurveOut] = []
        for curve in data.curves:
            if curve.family:
                curves.append(_family_curve(curve, data, limits, window, deadline))
            elif curve.expression:
                curves.append(_expression_curve(curve, data, limits, window, deadline))
            else:
                raise PlotRefusal(
                    Status.PARSE_ERROR,
                    "nothing_to_plot",
                    "each curve needs an expression or a family",
                )
    except PlotRefusal as exc:
        return PlotResult(status=exc.status, reason=exc.reason, message=str(exc))
    message = "sampled at the points listed; a plot shows samples, it is not a proof"
    if any(not c.refinement_complete for c in curves):
        message += "; refinement stopped at its bounds for at least one curve"
    return PlotResult(status=Status.OK, curves=curves, message=message)
