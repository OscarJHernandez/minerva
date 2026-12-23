"""Break points of a path the user gives, and the path as smooth pieces between them.

A path may be piecewise (`Piecewise(...)`, `\\begin{cases}`) or have corners from `|u|`, `min`, `max`, `sign`, steps (`floor`,
`Heaviside`), poles, or a fractional power of something that vanishes. Every numerical route of `curve_motion` and of the action of
`variation` needs to know where: a quadrature or an integrator that steps over a corner is quietly inaccurate, and a
derivative taken through one misses the jump. `split` finds the points and returns, for each interval between two of
them, the expressions with the piece that holds there written in, so each piece is smooth inside its interval.

Nothing is assumed about the user's path: an interval no piece covers is refused (`PathGap`), and `jumps` names the
first point where the path is not continuous. The caller compares the pieces with the path as written
(`agrees_with_original`), so a corner the search missed is a refusal, not a wrong number.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

import mpmath
import sympy as sp

from .errors import UnsupportedInput
from .panels import Unresolved, panels

ROOT_DPS = 250  # digits of a break point that has no exact form
SCAN = 1200  # intervals of the scan for sign changes
MAX_BREAKS = 60
JUMP_TOL = 1e-20  # of the size of the function on the two pieces
_MIDDLE = sp.Rational(5021, 10007)  # where the piece that holds in an interval is read


class PathGap(UnsupportedInput):
    """No piece of a piecewise path holds on part of the interval."""


class PathNotReal(UnsupportedInput):
    """The path is not real or not defined inside the interval."""


@dataclass(frozen=True)
class Piece:
    lower: sp.Expr
    upper: sp.Expr
    exprs: tuple[sp.Expr, ...]


def number(x: Any) -> Any:
    """A SymPy number as an mpf with ROOT_DPS digits."""
    with mpmath.workdps(ROOT_DPS + 10):
        return mpmath.mpmathify(str(sp.N(x, ROOT_DPS + 10)))


def shown(x: sp.Expr) -> str:
    """A parameter value for a sentence: exact when it is a short exact number, else 8 digits."""
    if x.is_Rational and len(str(x)) <= 12:
        return str(x)
    return str(sp.N(x, 8))


def real_function(expr: sp.Expr, p: sp.Symbol) -> Callable[[Any], Any]:
    """`expr` as a function of p giving an mpf, or None where it is undefined, infinite or not real."""
    f = sp.lambdify(p, expr, modules="mpmath")

    def at(x: Any) -> Any:
        try:
            v = f(x)
            if isinstance(v, mpmath.mpc):
                if abs(v.imag) > mpmath.mpf(10) ** (8 - mpmath.mp.dps) * (1 + abs(v.real)):
                    return None
                v = v.real
            v = mpmath.mpf(v)
        except (ZeroDivisionError, ValueError, TypeError, OverflowError, ArithmeticError):
            return None
        return v if mpmath.isfinite(v) else None

    return at


def corners(expr: sp.Expr, p: sp.Symbol) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Functions of p whose sign changes, and whose zeros of any kind, are where `expr` may not be smooth."""
    signs: list[sp.Expr] = []
    zeros: list[sp.Expr] = []
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Piecewise):
            for _, cond in node.args:
                for rel in cond.atoms(sp.core.relational.Relational):
                    if rel.free_symbols - {p}:
                        raise UnsupportedInput(
                            f"the conditions of a piecewise path must compare {p} with numbers; "
                            f"{rel} contains {', '.join(sorted(s.name for s in rel.free_symbols - {p}))}"
                        )
                    signs.append(rel.lhs - rel.rhs)
        elif isinstance(node, sp.Abs | sp.sign | sp.Heaviside):
            signs.append(node.args[0])
        elif isinstance(node, sp.Max | sp.Min):
            args = list(node.args)
            signs += [a - b for i, a in enumerate(args) for b in args[i + 1 :]]
        elif isinstance(node, sp.Pow) and node.exp.is_number:
            if not node.exp.is_nonnegative or not node.exp.is_integer:
                zeros.append(node.base)
        elif isinstance(node, sp.tan | sp.sec):
            zeros.append(sp.cos(node.args[0]))
        elif isinstance(node, sp.cot | sp.csc):
            zeros.append(sp.sin(node.args[0]))
    return (
        [e for e in dict.fromkeys(signs) if e.has(p)],
        [e for e in dict.fromkeys(zeros) if e.has(p)],
    )


def zeros_inside(
    expr: sp.Expr, p: sp.Symbol, lower: sp.Expr, upper: sp.Expr, *, touching: bool = False
) -> list[sp.Expr]:
    """The zeros of `expr` strictly between the ends: exact for a polynomial, else a scan refined to
    ROOT_DPS digits. `touching` also looks for zeros without a sign change."""
    if expr.is_polynomial(p):
        poly = sp.Poly(expr, p)
        if poly.is_zero or poly.degree() < 1:
            return []
        if poly.degree() <= 8 and all(c.is_Rational for c in poly.all_coeffs()):
            return [
                r for r in dict.fromkeys(sp.real_roots(poly)) if bool(r > lower) and bool(r < upper)
            ]
    f = real_function(expr, p)
    found: list[Any] = []
    lo, hi = number(lower), number(upper)
    with mpmath.workdps(30):
        step = (hi - lo) / SCAN
        xs = [lo + step * k for k in range(SCAN + 1)]
        near_ends = [step * mpmath.mpf(10) ** -k for k in range(1, 21)]  # a zero just inside an end
        xs += [x for d in near_ends for x in (lo + d, hi - d)]
        xs = sorted({*xs, *narrow_points(expr, p, lo, hi)})
        vals = [f(x) for x in xs]
        size = max((abs(v) for v in vals if v is not None), default=mpmath.mpf(0))
        tiny = size * mpmath.mpf(10) ** -25
    if size == 0:
        return []
    slope = real_function(sp.diff(expr, p), p) if touching else None
    for k in range(len(xs) - 1):
        a, b = vals[k], vals[k + 1]
        if a is None or b is None:
            continue
        if abs(a) <= tiny:
            near = [_refine(f, xs[k - 1], xs[k + 1]), xs[k]] if k else []
            exact = [x for x in near if x is not None and _vanishes(f, x, size)]
            if exact:
                found.append(exact[0])
                continue
        elif abs(b) > tiny and a * b < 0:
            root = _refine(f, xs[k], xs[k + 1])
            if root is not None:
                found.append(root)
            continue
        if slope is not None and k and abs(a) <= abs(b):
            before = vals[k - 1]
            if before is None or abs(before) < abs(a) or before * a < 0:
                continue
            root = _refine(slope, xs[k - 1], xs[k + 1])
            if root is not None and _vanishes(f, root, size):
                found.append(root)
    edge = (hi - lo) * mpmath.mpf(10) ** -25
    return [
        sp.Float(mpmath.nstr(r, ROOT_DPS), ROOT_DPS) for r in found if lo + edge < r < hi - edge
    ]


def _vanishes(f: Callable[[Any], Any], x: Any, size: Any) -> bool:
    """Zero there, and not only close to a zero next door."""
    with mpmath.workdps(ROOT_DPS):
        there = f(x)
        return there is not None and abs(there) <= size * mpmath.mpf(10) ** -60


def narrow_points(expr: sp.Expr, p: sp.Symbol, lo: Any, hi: Any) -> list[Any]:
    """More points for a scan where `expr` has structure that equal steps may jump over."""
    try:
        cuts = panels(expr, p, lo, hi, most=SCAN)
    except Unresolved:
        return []
    return [a + (b - a) * k / 8 for a, b in itertools.pairwise(cuts or []) for k in range(9)]


def _steps(expr: sp.Expr, p: sp.Symbol, lower: sp.Expr, upper: sp.Expr) -> list[sp.Expr]:
    """Where a rounding function in `expr` steps: its argument is a whole number."""
    points: list[sp.Expr] = []
    lo, hi = number(lower), number(upper)
    for node in expr.atoms(sp.floor, sp.ceiling):
        f = real_function(node.args[0], p)
        with mpmath.workdps(30):
            seen = [f(lo + (hi - lo) * k / SCAN) for k in range(SCAN + 1)]
        values = [v for v in seen if v is not None]
        if not values:
            continue
        first, last = int(mpmath.floor(min(values))), int(mpmath.ceil(max(values)))
        if last - first > MAX_BREAKS:
            raise UnsupportedInput(
                f"the path has more than {MAX_BREAKS} steps on the interval; give a shorter interval"
            )
        for n in range(first, last + 1):
            points += zeros_inside(node.args[0] - n, p, lower, upper, touching=True)
    return points


def _refine(f: Callable[[Any], Any], a: Any, b: Any) -> Any:
    """Bisection to working accuracy, then secant steps: the zero of f in a bracket with a sign change."""
    with mpmath.workdps(ROOT_DPS + 5):
        fa, fb = f(a), f(b)
        if fa is None or fb is None or fa * fb > 0:
            return None
        for _ in range(60):
            m = (a + b) / 2
            fm = f(m)
            if fm is None:
                return None
            if fm == 0:
                return m
            if fa * fm < 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        x0, x1, f0, f1 = a, b, fa, fb
        for _ in range(12):
            if f1 == f0:
                break
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            f2 = f(x2)
            if f2 is None or abs(x2 - a) > 10 * abs(b - a):
                return (a + b) / 2
            x0, f0, x1, f1 = x1, f1, x2, f2
            if f1 == 0 or abs(x1 - x0) <= mpmath.mpf(10) ** -ROOT_DPS * (1 + abs(x1)):
                break
        return x1


def _written_in(expr: sp.Expr, p: sp.Symbol, at: Any) -> sp.Expr:
    """`expr` with the piece, sign or argument that holds at the point `at` written in."""

    def value(e: sp.Expr) -> Any:
        v = real_function(e, p)(at)
        if v is None:
            raise PathNotReal(
                f"the path is not real or not defined near {p} = {mpmath.nstr(at, 8)}"
            )
        return v

    def walk(e: sp.Expr) -> sp.Expr:
        if not e.args or not e.has(p):
            return e
        if isinstance(e, sp.Piecewise):
            for branch, cond in e.args:
                holds = cond if cond in (sp.true, sp.false) else cond.subs(p, sp.Float(str(at), 40))
                if holds is sp.true or holds == True:  # noqa: E712
                    return walk(branch)
            raise PathGap(f"no piece of the path covers {p} = {mpmath.nstr(at, 8)}")
        args = [walk(a) for a in e.args]
        if isinstance(e, sp.Abs):
            return args[0] if value(args[0]) >= 0 else -args[0]
        if isinstance(e, sp.sign):
            return sp.Integer(1 if value(args[0]) > 0 else -1)
        if isinstance(e, sp.Heaviside):
            return sp.Integer(1 if value(args[0]) > 0 else 0)
        if isinstance(e, sp.floor):
            return sp.Integer(int(mpmath.floor(value(args[0]))))
        if isinstance(e, sp.ceiling):
            return sp.Integer(int(mpmath.ceil(value(args[0]))))
        if isinstance(e, sp.Max | sp.Min):
            return (max if isinstance(e, sp.Max) else min)(args, key=value)
        return e.func(*args)

    return walk(expr)


def is_nonsmooth(exprs: Sequence[sp.Expr]) -> bool:
    kinds = (sp.Piecewise, sp.Abs, sp.sign, sp.Max, sp.Min, sp.Heaviside, sp.floor, sp.ceiling)
    return any(e.has(*kinds) for e in exprs)


def split(exprs: Sequence[sp.Expr], p: sp.Symbol, lower: sp.Expr, upper: sp.Expr) -> list[Piece]:
    """`exprs` (functions of p alone) on [lower, upper] as smooth pieces, in increasing order of p."""
    points: list[sp.Expr] = []
    for e in exprs:
        signs, zeros = corners(e, p)
        for s in signs:
            points += zeros_inside(s, p, lower, upper)
        for z in zeros:
            points += zeros_inside(z, p, lower, upper, touching=True)
        points += _steps(e, p, lower, upper)
    points = distinct(points)
    if len(points) > MAX_BREAKS:
        raise UnsupportedInput(
            f"the path has more than {MAX_BREAKS} corners on the interval; give a shorter interval"
        )
    ends = [lower, *points, upper]
    out = []
    with mpmath.workdps(40):
        for a, b in itertools.pairwise(ends):
            middle = number(a) + (number(b) - number(a)) * number(_MIDDLE)
            out.append(Piece(a, b, tuple(_written_in(e, p, middle) for e in exprs)))
    return out


def distinct(points: list[sp.Expr]) -> list[sp.Expr]:
    """Sorted, with the same point found twice kept once (an exact form is preferred)."""
    kept: list[tuple[Any, sp.Expr]] = []
    with mpmath.workdps(ROOT_DPS):
        for value, x in sorted(((number(x), x) for x in points), key=lambda t: t[0]):
            if kept and abs(value - kept[-1][0]) <= mpmath.mpf(10) ** -30 * (1 + abs(value)):
                if x.is_Rational:
                    kept[-1] = (value, x)
                continue
            kept.append((value, x))
    return [x for _, x in kept]


def limit_at(expr: sp.Expr, p: sp.Symbol, at: sp.Expr, inside: sp.Expr) -> Any:
    """The value of a smooth piece at one of its ends, or its one-sided limit there when it is not defined
    at the end itself (two nearby values must agree); None when neither exists.

    A break point without an exact form is off by rounding, so at a pole the value there is huge but finite: it counts
    only if the values on the way to it approach it."""
    f = real_function(expr, p)
    with mpmath.workdps(ROOT_DPS):
        x, y = number(at), number(inside)
        v = f(x)
        if v is not None:
            far, close = (f(x + (y - x) * mpmath.mpf(10) ** -k) for k in (25, 50))
            if far is None or close is None:
                return v
            left = abs(close - v)
            settled = left <= mpmath.mpf(10) ** -15 * (1 + abs(close))
            return v if settled or left <= 0.8 * abs(far - v) else None
        near = [f(x + (y - x) * mpmath.mpf(10) ** -k) for k in (50, 60)]
        if None in near or abs(near[0] - near[1]) > mpmath.mpf(10) ** -15 * (1 + abs(near[1])):
            return None
        return near[1]


def jumps(
    pieces: Sequence[Piece],
    p: sp.Symbol,
    *,
    between_limits: bool = False,
    of: Collection[int] | None = None,
) -> tuple[sp.Expr, int, Any, Any] | None:
    """The first break where the path jumps: (where, which expression, value before, value after).

    A side without a finite limit is None and counts as a jump, unless only jumps `between_limits` are asked for.
    `of` names the expressions looked at (all of them when it is not given).
    """
    for left, right in itertools.pairwise(pieces):
        for k, (e, g) in enumerate(zip(left.exprs, right.exprs, strict=True)):
            if of is not None and k not in of:
                continue
            a = limit_at(e, p, left.upper, left.lower)
            b = limit_at(g, p, right.lower, right.upper)
            if between_limits and (a is None or b is None):
                continue
            if a is None or b is None or differs(a, b, e, g, left, right, p, JUMP_TOL):
                return left.upper, k, a, b
    return None


def differs(
    a: Any, b: Any, e: sp.Expr, g: sp.Expr, left: Piece, right: Piece, p: sp.Symbol, tol: Any
) -> bool:
    """Whether the one-sided values a of `e` and b of `g` differ, measured against the size of the two functions on
    their pieces: a path of atoms or an electron's momentum may jump by 1e-25."""
    if a == b:
        return False
    size = max(abs(a), abs(b))
    with mpmath.workdps(30):
        for expr, piece in ((e, left), (g, right)):
            f = real_function(expr, p)
            lo, hi = number(piece.lower), number(piece.upper)
            seen = [f(lo + (hi - lo) * k / 8) for k in range(1, 8)]
            size = max([size, *(abs(v) for v in seen if v is not None)])
    return bool(abs(a - b) > tol * size)


def uncovered_breaks(
    exprs: Sequence[sp.Expr], pieces: Sequence[Piece], p: sp.Symbol
) -> list[sp.Expr]:
    """Break points where the path as written has no value (`x < 1/2`, `x > 1/2`), though the pieces meet there."""
    piecewise = [real_function(e, p) for e in exprs if e.has(sp.Piecewise)]
    with mpmath.workdps(ROOT_DPS):
        return [
            piece.upper
            for piece in pieces[:-1]
            if any(f(number(piece.upper)) is None for f in piecewise)
        ]


def agrees_with_original(
    exprs: Sequence[sp.Expr], pieces: Sequence[Piece], p: sp.Symbol, samples: int = 97
) -> bool:
    """The pieces against the path as written, at scattered points of every piece."""
    original = [real_function(e, p) for e in exprs]
    with mpmath.workdps(30):
        for piece in pieces:
            a, b = number(piece.lower), number(piece.upper)
            split_fns = [real_function(e, p) for e in piece.exprs]
            for k in range(1, samples + 1):
                x = a + (b - a) * mpmath.frac(k * mpmath.mpf("0.6180339887498948482"))
                for f, g in zip(original, split_fns, strict=True):
                    u, v = f(x), g(x)
                    if u is None or v is None or abs(u - v) > mpmath.mpf(10) ** -18 * (1 + abs(u)):
                        return False
    return True
