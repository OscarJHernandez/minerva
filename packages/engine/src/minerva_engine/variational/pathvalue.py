"""The action along one path the user wrote, when the path has corners or the integrand is singular on it.

`action.evaluate` integrates a smooth path with a finite integrand directly. Everything else comes here: a path
with corners (`|t - 1/3|`, `min`, `Piecewise`) is split at them, a corner that the integrand cannot take (a jump of
a function it differentiates, or of `x'` when the integrand has `x''`) is refused with its position, an end where the integrand is
infinite is classified from its values at decreasing distances, and a fast oscillation is resolved by halving panels.

Two routes that differ in rule, in panels and in the change of variables at a singular end must agree. "The action
is infinite" is said only when the integrand grows at least like 1/distance over many decades with one sign and the
integral over successive decades does not shrink; anything in between is not decided and has no value.

Neither rule sees a feature narrower than the distance of its points, so the panels both start from come from the exact
integrand (`panels`): a bump of width 10^-7 is resolved, and what cannot be resolved is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Literal

import mpmath as mp
import sympy as sp

from .. import nonsmooth as ns
from ..errors import LimitError, MinervaMathError, UnsupportedInput
from ..panels import Unresolved, panels
from .jets import apply_standins
from .numerics import Numerics
from .quadrature import Integral, PanelsExhausted, adaptive_gauss, gauss_legendre

QUAD_DPS = 30
PLAIN_DPS = 45  # evaluation away from singular ends
DERIVATIVE_TOL = mp.mpf("1e-12")
CLOSEST = 90  # decades: how near a singular end the integrand is evaluated
SCALES = (24, 28, 32, 36)  # decades at which the growth of the integrand is read
INTEGRABLE = -0.95  # a growth exponent above this is integrable (-1 is not)
DIVERGENT = -1 + 1e-9
AGREE = mp.mpf("1e-9")  # what each rule aims at; the routes are compared by the caller


class NoValue(MinervaMathError):
    """The two routes cannot decide a value; nothing is shown."""


class InfiniteAction(MinervaMathError):
    """The integral diverges along this path, with the evidence in the message."""


@dataclass
class PathValue:
    integral: Integral
    ends: tuple[
        list[list[Any]], list[list[Any]]
    ]  # x^(k) at the lower and the upper end (None: infinite)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _End:
    at: Any
    exponent: float
    singular: bool
    diverges: Literal["", "+", "-", "?"] = ""


def path_action(
    num: Numerics,
    expressions: Sequence[sp.Expr],
    values: Mapping[sp.Symbol, sp.Expr],
    lower: sp.Expr,
    upper: sp.Expr,
    tick: Callable[[], None],
) -> PathValue:
    """The integral of L along `expressions` (functions of the variable alone) between exact numbers."""
    problem = num.problem
    t = problem.variable
    names = problem.jets.names
    orders = problem.jets.orders
    pieces = ns.split(expressions, t, lower, upper)
    if not ns.agrees_with_original(expressions, pieces, t):
        raise NoValue(
            "the path could not be split into smooth pieces that agree with it as written"
        )
    notes: list[str] = []
    # the momentum in p x' - H may jump: the integrand has no derivative of it, so no delta function appears
    moving = [k for k, order in enumerate(orders) if order > 0]
    jump = ns.jumps(pieces, t, between_limits=True, of=moving)
    if jump is not None:
        where, k, before, after = jump
        raise UnsupportedInput(
            f"{names[k]} jumps at {t} = {ns.shown(where)}{_sides(before, after)}: the action is not "
            "defined for a path that is not continuous"
        )
    notes += [
        f"no piece covers {t} = {ns.shown(x)}; both sides have the same limit there, which was used"
        for x in ns.uncovered_breaks(expressions, pieces, t)
    ]
    tables = [_table(piece, t, orders) for piece in pieces]
    _corners(pieces, tables, t, names, orders, notes)
    _confirm_derivatives(expressions, pieces, tables, t)

    lagrangian = _numeric_lagrangian(num, values)
    real = all(v.is_real for v in values.values())
    total: Any = mp.mpf(0)
    second: Any = mp.mpf(0)
    error = mp.mpf(0)
    infinite: dict[str, list[str]] = {}
    for piece, table in zip(pieces, tables, strict=True):
        f = _integrand(lagrangian, num, table, real)
        along = _along(lagrangian, num, table)
        for lo, hi in pairwise(_with_singular_points(along, piece, t)):
            tick()
            a, b = ns.number(lo), ns.number(hi)
            ends = (_classify(f, a, b, t), _classify(f, b, a, t))
            for end in ends:
                if end.diverges:
                    infinite.setdefault(end.diverges, []).append(_shown(end.at))
                elif end.singular:
                    notes.append(
                        f"The integrand is infinite at {t} = {_shown(end.at)}, but the integral converges there."
                    )
            if infinite:
                continue
            try:
                cuts = panels(along, t, a, b, tick) or []
            except Unresolved as exc:
                raise NoValue(str(exc)) from None
            for value, other, gap in _pieces_integral(f, ends, cuts, tick):
                total, second, error = total + value, second + other, error + gap
    if infinite:
        raise _divergence(infinite, str(t))
    first, last = pieces[0], pieces[-1]
    return PathValue(
        Integral(total, max(error, abs(total - second))),
        (
            _end_row(tables[0], t, first.lower, first.upper),
            _end_row(tables[-1], t, last.upper, last.lower),
        ),
        list(dict.fromkeys(notes)),
    )


def is_resolved(
    num: Numerics, exprs: Sequence[sp.Expr], values: Mapping[sp.Symbol, sp.Expr]
) -> bool:
    """Whether equal panels resolve the integrand along a smooth path (else it is `path_action`'s to integrate)."""
    problem = num.problem
    t = problem.variable
    piece = ns.Piece(problem.lower, problem.upper, tuple(e.xreplace(dict(values)) for e in exprs))
    along = _along(_numeric_lagrangian(num, values), num, _table(piece, t, problem.jets.orders))
    try:
        return not panels(along, t, num.lower, num.upper)
    except Unresolved:
        return False


def _numeric_lagrangian(num: Numerics, values: Mapping[sp.Symbol, sp.Expr]) -> sp.Expr:
    lagrangian = num.problem.lagrangian
    if num.replacements:
        lagrangian = apply_standins(lagrangian, num.replacements)
    return lagrangian.xreplace(dict(values))


def _sides(before: Any, after: Any) -> str:
    if before is None or after is None:
        return ""
    return f" (from {mp.nstr(before, 6)} to {mp.nstr(after, 6)})"


def _shown(x: Any) -> str:
    return str(mp.nstr(x, 8)).removesuffix(".0")


def _divergence(infinite: dict[str, list[str]], t: str) -> MinervaMathError:
    places = ", ".join(dict.fromkeys(p for ps in infinite.values() for p in ps))
    if "?" in infinite:
        return NoValue(
            f"whether the action converges at {t} = {places} could not be decided from the growth of "
            "the integrand, so no value is shown"
        )
    if len(infinite) == 1:
        sign = "" if "+" in infinite else "minus "
        return InfiniteAction(
            f"The action is {sign}infinite along this path: near {t} = {places} the integrand grows at "
            f"least like 1/distance, and the integral over each decade closer to {t} = {places} does "
            "not shrink (measured numerically)."
        )
    return InfiniteAction(
        f"The action has no value along this path: the integral diverges at {t} = {places} with both "
        "signs (measured numerically). No principal value is taken."
    )


# -- pieces and their derivatives ---------------------------------------------------------------
Table = list[list[sp.Expr]]


def _table(piece: ns.Piece, t: sp.Symbol, orders: Sequence[int]) -> Table:
    return [
        [sp.diff(e, t, k) for k in range(max(n, 1) + 1)]
        for e, n in zip(piece.exprs, orders, strict=True)
    ]


def _corners(
    pieces: Sequence[ns.Piece],
    tables: Sequence[Table],
    t: sp.Symbol,
    names: Sequence[str],
    orders: Sequence[int],
    notes: list[str],
) -> None:
    """Refuse a jump of a derivative the integrand differentiates again; note the corners that are allowed."""
    corners: dict[str, list[str]] = {}
    jumps: dict[str, list[str]] = {}
    for n, (left, right) in enumerate(pairwise(pieces)):
        for i, name in enumerate(names):
            ends = (left.upper, left.lower), (right.lower, right.upper)
            if None in (
                ns.limit_at(tables[n + j][i][0], t, at, inside)
                for j, (at, inside) in enumerate(ends)
            ):
                notes.append(f"{name} has no finite value at {t} = {ns.shown(left.upper)}.")
                continue
            if orders[i] == 0:
                if ns.jumps((left, right), t, of=(i,)) is not None:
                    jumps.setdefault(name, []).append(ns.shown(left.upper))
                continue
            for k in range(1, orders[i]):
                u, v = tables[n][i][k], tables[n + 1][i][k]
                if u == v:
                    continue
                x = ns.limit_at(u, t, left.upper, left.lower)
                y = ns.limit_at(v, t, right.lower, right.upper)
                if x is not None and y is not None and abs(x - y) <= mp.mpf("1e-15") * (1 + abs(x)):
                    continue
                raise UnsupportedInput(
                    f"{_prime(name, k)} {'is infinite' if x is None or y is None else 'jumps'} at "
                    f"{t} = {ns.shown(left.upper)}{_sides(x, y)}, so {_prime(name, k + 1)}, which the "
                    "integrand contains, is not an ordinary function there (a jump gives a delta "
                    "function): the action has no ordinary value along this path"
                )
            x1 = ns.limit_at(tables[n][i][1], t, left.upper, left.lower)
            y1 = ns.limit_at(tables[n + 1][i][1], t, right.lower, right.upper)
            if x1 is None or y1 is None or abs(x1 - y1) > mp.mpf("1e-15") * (1 + abs(x1)):
                corners.setdefault(name, []).append(ns.shown(left.upper))
    for name, places in jumps.items():
        notes.append(
            f"{name} jumps at {t} = {_listed(places)}: the integrand has no derivative of {name}, so the "
            "integral is taken piece by piece between jumps."
        )
    for name, places in corners.items():
        shown = _listed(places)
        notes.append(
            f"{name} has a corner at {t} = {shown}: the integral is taken piece by piece between corners."
        )


def _listed(places: Sequence[str]) -> str:
    return ", ".join(places[:6]) + (", ..." if len(places) > 6 else "")


def _prime(name: str, k: int) -> str:
    return name + "'" * k if k <= 3 else f"{name}^({k})"


def _confirm_derivatives(
    originals: Sequence[sp.Expr], pieces: Sequence[ns.Piece], tables: Sequence[Table], t: sp.Symbol
) -> None:
    """Every derivative used against numerical derivatives of the path as the user wrote it."""
    fns = [ns.real_function(e, t) for e in originals]
    with mp.workdps(160):
        for piece, table in zip(pieces, tables, strict=True):
            a, b = ns.number(piece.lower), ns.number(piece.upper)
            for f, row in zip(fns, table, strict=True):
                for k, expr in enumerate(row[1:], start=1):
                    g = ns.real_function(expr, t)
                    for c in ("0.137", "0.419", "0.773"):
                        s = a + (b - a) * mp.mpf(c)
                        h = (b - a) * mp.mpf(10) ** -20
                        stencil = [f(s + (j - mp.mpf(k) / 2) * h) for j in range(k + 1)]
                        exact = g(s)
                        if exact is None or None in stencil:
                            raise NoValue("a derivative of the path is not defined inside a piece")
                        rough = (
                            mp.fsum(
                                (-1) ** (k - j) * mp.binomial(k, j) * v
                                for j, v in enumerate(stencil)
                            )
                            / h**k
                        )
                        if abs(rough - exact) > DERIVATIVE_TOL * (1 + abs(exact)):
                            raise NoValue(
                                "a derivative of the path could not be confirmed numerically"
                            )


def _end_row(table: Table, t: sp.Symbol, at: sp.Expr, inside: sp.Expr) -> list[list[Any]]:
    return [[ns.limit_at(e, t, at, inside) for e in row] for row in table]


# -- the integrand along a piece ----------------------------------------------------------------
def _integrand(
    lagrangian: sp.Expr, num: Numerics, table: Table, real: bool
) -> Callable[[Any], Any]:
    """L from the values of the path and its derivatives (never from an expression simplified in t)."""
    t = num.problem.variable
    jets = num.jets
    wanted = [
        (jets.u[i][k], sp.lambdify(t, table[i][k], modules="mpmath"))
        for i in range(jets.count)
        for k in range(min(len(table[i]), len(jets.u[i])))
        if jets.u[i][k] in lagrangian.free_symbols
    ]
    fn = sp.lambdify([t, *[s for s, _ in wanted]], lagrangian, modules="mpmath")

    def f(s: Any) -> Any:
        try:
            value = fn(s, *[g(s) for _, g in wanted])
        except (ZeroDivisionError, ValueError, OverflowError):
            return None
        if not mp.isfinite(value):
            return None
        if real and isinstance(value, mp.mpc):
            if abs(value.imag) > mp.mpf(10) ** (10 - mp.mp.dps) * (1 + abs(value)):
                raise UnsupportedInput(
                    f"the integrand is not real along this path (for example at {t} = {_shown(s)}), so the "
                    "action has no real value"
                )
            value = value.real
        return value

    return f


def _along(lagrangian: sp.Expr, num: Numerics, table: Table) -> sp.Expr:
    """L as an expression in the variable alone: for its singular points and its panels, never for a value."""
    return lagrangian.xreplace(
        {u: e for i, row in enumerate(table) for u, e in zip(num.jets.u[i], row, strict=False)}
    )


def _with_singular_points(along: sp.Expr, piece: ns.Piece, t: sp.Symbol) -> list[sp.Expr]:
    """The ends of the piece and the points inside where L along it may be singular."""
    if along.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise UnsupportedInput("the integrand is not defined along this path (it divides by zero)")
    bases = [n.base for n in along.atoms(sp.Pow) if n.exp.is_number and not n.exp.is_nonnegative]
    bases += [n.args[0] for n in along.atoms(sp.log)]
    bases += ns.corners(along, t)[1]
    points: list[sp.Expr] = []
    for base in dict.fromkeys(b for b in bases if b.has(t)):
        points += ns.zeros_inside(base, t, piece.lower, piece.upper, touching=True)
    points = ns.distinct(points)
    if len(points) > ns.MAX_BREAKS:
        raise LimitError("the integrand has too many singular points on the interval")
    return [piece.lower, *points, piece.upper]


def _classify(f: Callable[[Any], Any], end: Any, other: Any, t: sp.Symbol) -> _End:
    """How the integrand behaves towards one end, from its size at distances 10^-24 to 10^-36 of the interval."""
    with mp.workdps(ns.ROOT_DPS):
        width = other - end
        sizes, signs = [], set()
        for k in SCALES:
            vals = [f(end + width * mp.mpf(10) ** -k * (1 - mp.mpf(c) / 11)) for c in range(8)]
            if any(v is None for v in vals):
                raise UnsupportedInput(
                    f"the integrand is not defined along this path near {t} = {_shown(end)}"
                )
            sizes.append(max(abs(v) for v in vals))
            signs |= {mp.sign(mp.re(v)) for v in vals}
        middle = f(end + width / 2)
        try:
            finite = f(end)
        except (
            UnsupportedInput
        ):  # the end itself is rounded, so a root of zero there may be imaginary
            finite = None
        if finite is not None and abs(finite - vals[0]) <= mp.mpf("1e-5") * (1 + abs(finite)):
            return _End(end, 0.0, False)
        if min(sizes) == 0:
            return _End(end, 0.0, False)
        gains = [
            float(mp.log10(s2 / s1) / (k1 - k2))
            for (k1, s1), (k2, s2) in pairwise(zip(SCALES, sizes, strict=True))
        ]
        if min(gains) > INTEGRABLE:
            grows = sizes[-1] > mp.mpf(10) ** 3 * (1 + abs(middle or 0)) and max(gains) < 0
            return _End(end, min(0.0, *gains), grows)
        if max(gains) <= DIVERGENT and len(signs) == 1 and signs != {0}:
            decades = [
                abs(
                    gauss_legendre(
                        lambda x: f(end + width * mp.exp(x)) * mp.exp(x),
                        -mp.log(10) * (k + 1),
                        -mp.log(10) * k,
                        panels=1,
                        order=16,
                    )
                )
                for k in (20, 21, 22)
            ]
            if decades[1] >= decades[0] * (1 - mp.mpf("1e-9")) and decades[2] >= decades[1] * (
                1 - mp.mpf("1e-9")
            ):
                return _End(end, min(gains), True, "+" if signs == {1} else "-")
        return _End(end, min(gains), True, "?")


def _pieces_integral(
    f: Callable[[Any], Any],
    ends: tuple[_End, _End],
    cuts: Sequence[Any],
    tick: Callable[[], None],
) -> list[tuple[Any, Any, Any]]:
    """(value, value by the second route, error estimate) of each part of one interval."""
    a, b = ends[0].at, ends[1].at
    if not any(e.exponent < 0 for e in ends):
        parts = [(a, b - a, 0.0)]
    else:
        with mp.workdps(ns.ROOT_DPS):
            half = (b - a) / 2
            parts = [(a, half, ends[0].exponent), (b, -half, ends[1].exponent)]
    out = []
    for start, width, exponent in parts:
        with mp.workdps(ns.ROOT_DPS):
            inside = sorted(d for c in cuts if 0 < (d := (c - start) / width) < 1)
        out.append(_one(f, start, width, exponent, inside, tick))
    return out


def _digits(distance: Any, most: int) -> int:
    decades = -mp.log10(distance) if distance > 0 else mp.mpf(most)
    return min(most, 50 + int(2.3 * float(max(decades, 0))))


def _one(
    f: Callable[[Any], Any],
    start: Any,
    width: Any,
    exponent: float,
    cuts: Sequence[Any],
    tick: Callable[[], None],
) -> tuple[Any, Any, Any]:
    """One interval from `start` (the possibly singular end) over `width`, by two rules.

    With f ~ distance^q the substitution distance = z^m leaves z^(m(q+1) - 1), which vanishes at the end for
    m > 1/(q+1); the two routes use different m, so an error in it cannot be shared. `cuts` are distances (0 to 1)
    between which f is resolved.
    """
    singular = exponent < 0
    dps = ns.ROOT_DPS if singular else PLAIN_DPS
    m = max(1, int(mp.ceil(2 / (exponent + 1)))) if singular else 1

    def g(power: int) -> Callable[[Any], Any]:
        nearest = mp.mpf(10) ** (-mp.mpf(CLOSEST) / power)

        def h(z: Any) -> Any:
            tick()
            with mp.workdps(dps):
                if singular:
                    z = max(z, nearest)
                distance = z**power
                # an integrand built on cos(s) - 1 needs twice as many digits as the distance has zeros
                with mp.workdps(_digits(distance, dps) if singular else dps):
                    value = f(start + width * distance)
                if value is None:
                    raise NoValue("the integrand is not defined at a point of the path")
                return value * power * z ** (power - 1) * abs(width)

        return h

    one, zero = mp.mpf(1), mp.mpf(0)
    try:
        with mp.workdps(QUAD_DPS):
            first = [d ** (one / m) for d in cuts]
            if not cuts:
                value, error = mp.quad(g(m), [0, 1], error=True, maxdegree=7)
            if cuts or not error <= AGREE * (1 + abs(value)):
                got = adaptive_gauss(g(m), zero, one, AGREE / 4, orders=(15, 24), cuts=first)
                value, error = got.value, got.error
            m2 = m + 1 if singular else 1
            second = [d ** (one / m2) for d in cuts]
            other = adaptive_gauss(
                g(m2), zero, one, AGREE / 4, orders=(10, 17), start=3, cuts=second
            )
    except PanelsExhausted:
        raise NoValue(
            "the integrand is not resolved by the quadrature, so no value is shown"
        ) from None
    unseen = mp.mpf(
        0
    )  # both routes stop at the same smallest distance: what lies closer is an error
    if singular:
        with mp.workdps(dps):
            nearest = abs(width) * mp.mpf(10) ** -CLOSEST
            unseen = abs(f(start + mp.sign(width) * nearest) or 0) * nearest / (exponent + 1)
    return value, other.value, max(mp.mpf(error), other.error) + unseen
