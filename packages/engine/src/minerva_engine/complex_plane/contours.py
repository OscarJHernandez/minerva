"""Contours of the complex plane: each piece has an exact z(t) and z'(t) (mpmath, for the quadrature) and a
sampled polyline (for the picture and the checks). Nothing is chosen for the user: every number, the side of an
indentation and the width of a gap are theirs, and a missing one is a refusal that says so."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

from ..errors import MinervaMathError
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from .core import DPS, Refusal, complex_number, real_number
from .models import Arrow, ContourSpec
from .models import Piece as PieceOut

MAX_PATH_POINTS = 2_000
ZFun = Callable[[Any], Any]


@dataclass
class Segment:
    name: str
    t0: Any
    t1: Any
    z: ZFun
    dz: ZFun
    samples: int = 24

    def at(self, t: Any) -> complex:
        return complex(self.z(t))

    def reversed(self) -> Segment:
        s = self.t0 + self.t1
        return Segment(
            self.name,
            self.t0,
            self.t1,
            lambda t: self.z(s - t),
            lambda t: -self.dz(s - t),
            self.samples,
        )

    def transformed(self, rot: Any, shift: Any) -> Segment:
        return Segment(
            self.name,
            self.t0,
            self.t1,
            lambda t: rot * self.z(t) + shift,
            lambda t: rot * self.dz(t),
            self.samples,
        )


def line(name: str, a: Any, b: Any) -> Segment:
    a, b = mp.mpc(a), mp.mpc(b)
    return Segment(name, mp.mpf(0), mp.mpf(1), lambda t: a + (b - a) * t, lambda t: b - a, 24)


def arc(name: str, centre: Any, r: Any, th0: Any, th1: Any) -> Segment:
    c, r, th0, th1 = mp.mpc(centre), mp.mpf(r), mp.mpf(th0), mp.mpf(th1)
    n = max(24, math.ceil(abs(float(th1 - th0)) / (2 * math.pi) * 160))
    return Segment(
        name,
        th0,
        th1,
        lambda t: c + r * mp.expj(t),
        lambda t: 1j * r * mp.expj(t),
        n,
    )


@dataclass
class Contour:
    kind: str
    pieces: list[Segment]
    closed: bool
    orientation: str = "ccw"
    notes: list[str] = field(default_factory=list)

    def reversed(self) -> Contour:
        return Contour(
            self.kind,
            [p.reversed() for p in reversed(self.pieces)],
            self.closed,
            self.orientation,
            self.notes,
        )

    def ends(self) -> list[tuple[complex, complex]]:
        return [(p.at(p.t0), p.at(p.t1)) for p in self.pieces]


def _check_joined(c: Contour) -> None:
    ends = c.ends()
    scale = max((abs(a) + abs(b) for a, b in ends), default=1.0) or 1.0
    for (_, end), (start, _) in itertools.pairwise(ends):
        if abs(end - start) > 1e-9 * scale:
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", "the pieces of this contour do not join"
            )
    if c.closed and abs(ends[-1][1] - ends[0][0]) > 1e-9 * scale:
        raise Refusal(Status.PARSE_ERROR, "contour_invalid", "the contour is not closed")


# ------------------------------------------------------------------------------------------ builders


def _need(spec: ContourSpec, *names: str) -> None:
    missing = [n for n in names if getattr(spec, n) is None]
    if missing:
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_invalid",
            f"{'an' if spec.kind[0] in 'aeiou' else 'a'} {spec.kind} contour needs {', '.join(missing)} (the numbers are yours to give)",
        )


def _positive(x: Any, what: str) -> Any:
    if not x > 0:
        raise Refusal(Status.PARSE_ERROR, "contour_invalid", f"{what} must be positive")
    return x


def build_contour(spec: ContourSpec, limits: Limits, fmt: str) -> Contour:
    with mp.workdps(DPS):
        try:
            contour = _build(spec, limits, fmt)
        except MinervaMathError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", f"this contour cannot be built: {exc}"
            ) from exc
        _check_joined(contour)
        if spec.orientation == "cw" and spec.kind not in ("arc", "polygon", "parametric"):
            contour = contour.reversed()
            contour.orientation = "cw"
        return contour


def _real(spec: ContourSpec, name: str, limits: Limits) -> Any:
    return real_number(getattr(spec, name), limits, name, "contour_invalid")


def xf(ps: list[Segment], rot: Any = 1, shift: Any = 0) -> list[Segment]:
    return [p.transformed(rot, shift) for p in ps]


def _build(spec: ContourSpec, limits: Limits, fmt: str) -> Contour:
    k = spec.kind
    if k == "circle":
        _need(spec, "center", "radius")
        c = complex_number(spec.center or "0", limits, "center")
        r = _positive(_real(spec, "radius", limits), "the radius")
        return Contour(k, [arc("circle", c, r, 0, 2 * mp.pi)], True)
    if k == "arc":
        _need(spec, "center", "radius", "theta_start", "theta_end")
        c = complex_number(spec.center or "0", limits, "center")
        r = _positive(_real(spec, "radius", limits), "the radius")
        return Contour(
            k,
            [
                arc(
                    "arc",
                    c,
                    r,
                    _real(spec, "theta_start", limits),
                    _real(spec, "theta_end", limits),
                )
            ],
            False,
        )
    if k == "rectangle":
        _need(spec, "re_lo", "re_hi", "im_lo", "im_hi")
        x0, x1, y0, y1 = (_real(spec, n, limits) for n in ("re_lo", "re_hi", "im_lo", "im_hi"))
        if not (x0 < x1 and y0 < y1):
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", "a rectangle needs lo < hi on both axes"
            )
        corners = [mp.mpc(x0, y0), mp.mpc(x1, y0), mp.mpc(x1, y1), mp.mpc(x0, y1)]
        return Contour(
            k, [line("segment", corners[i], corners[(i + 1) % 4]) for i in range(4)], True
        )
    if k == "polygon":
        if not spec.points or len(spec.points) < 2:
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", "a polygon needs at least two points"
            )
        pts = [complex_number(p, limits, "a polygon point") for p in spec.points]
        closed = bool(spec.closed)
        if closed:
            pts.append(pts[0])
        segs = [line("segment", a, b) for a, b in itertools.pairwise(pts) if a != b]
        if not segs:
            raise Refusal(Status.PARSE_ERROR, "contour_invalid", "the polygon has no length")
        return Contour(k, segs, closed)
    if k in ("semicircle", "indented_semicircle"):
        return _semicircle(spec, limits)
    if k == "keyhole":
        _need(spec, "radius", "eps", "cut_angle", "gap")
        R, eps, g = (_real(spec, n, limits) for n in ("radius", "eps", "gap"))
        c = _real(spec, "cut_angle", limits)
        if not (0 < g < eps < R):
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", "a keyhole needs 0 < gap < eps < radius"
            )
        pR, pe = mp.asin(g / R), mp.asin(g / eps)
        xR, xe = mp.sqrt(R * R - g * g), mp.sqrt(eps * eps - g * g)
        local = [
            line("segment", mp.mpc(xe, g), mp.mpc(xR, g)),
            arc("arc", 0, R, pR, 2 * mp.pi - pR),
            line("segment", mp.mpc(xR, -g), mp.mpc(xe, -g)),
            arc("arc", 0, eps, -pe, pe - 2 * mp.pi),
        ]
        return Contour(k, xf(local, mp.expj(c)), True)
    if k == "wedge":
        _need(spec, "radius", "angle")
        R = _positive(_real(spec, "radius", limits), "the radius")
        a = _real(spec, "angle", limits)
        if a == 0 or abs(a) > 2 * mp.pi + 1e-12:
            raise Refusal(
                Status.PARSE_ERROR,
                "contour_invalid",
                "the wedge angle must be nonzero and at most 2*pi",
            )
        e = mp.expj(a)
        return Contour(
            k, [line("segment", 0, R), arc("arc", 0, R, 0, a), line("segment", R * e, 0)], True
        )
    if k == "dogbone":
        _need(spec, "a", "b", "eps", "gap")
        a, b, eps, g = (_real(spec, n, limits) for n in ("a", "b", "eps", "gap"))
        if not (0 < g < eps and a < b):
            raise Refusal(
                Status.PARSE_ERROR, "contour_invalid", "a dogbone needs a < b and 0 < gap < eps"
            )
        s, ph = mp.sqrt(eps * eps - g * g), mp.asin(g / eps)
        if not b - a > 2 * s:
            raise Refusal(
                Status.PARSE_ERROR,
                "contour_invalid",
                "the two end circles of the dogbone overlap: increase b - a or decrease eps",
            )
        pieces = [
            line("segment", mp.mpc(a + s, -g), mp.mpc(b - s, -g)),
            arc("arc", b, eps, ph - mp.pi, mp.pi - ph),
            line("segment", mp.mpc(b - s, g), mp.mpc(a + s, g)),
            arc("arc", a, eps, ph, 2 * mp.pi - ph),
        ]
        return Contour(k, pieces, True)
    if k == "bromwich":
        _need(spec, "c", "close")
        c = _real(spec, "c", limits)
        if spec.radius is not None:
            rho = _positive(_real(spec, "radius", limits), "the radius")
            if not rho > abs(c):
                raise Refusal(
                    Status.PARSE_ERROR,
                    "contour_invalid",
                    "the closing circle must be larger than |c|",
                )
            H = mp.sqrt(rho * rho - c * c)
            centre, rr = mp.mpf(0), rho
        else:
            _need(spec, "height")
            H = _positive(_real(spec, "height", limits), "the height")
            centre, rr = c, H
        pieces = [line("line", mp.mpc(c, -H), mp.mpc(c, H))]
        th = mp.atan2(H, c - centre)
        if spec.close == "left":
            pieces.append(arc("arc", centre, rr, th, 2 * mp.pi - th))
        elif spec.close == "right":
            pieces.append(arc("arc", centre, rr, th, -th))
        return Contour(k, pieces, spec.close != "none")
    if k == "hankel":
        _need(spec, "eps", "length", "cut_angle")
        eps, L = (_real(spec, n, limits) for n in ("eps", "length"))
        ca = _real(spec, "cut_angle", limits)
        notes = []
        if spec.gap is None:
            g = eps / 10
            notes.append(
                f"the legs of the Hankel contour sit {float(g):.4g} (eps/10) either side of the cut: no gap was given"
            )
        else:
            g = _real(spec, "gap", limits)
        if not (0 < g < eps < L):
            raise Refusal(
                Status.PARSE_ERROR,
                "contour_invalid",
                "a Hankel contour needs 0 < gap < eps < length",
            )
        s, ph = mp.sqrt(eps * eps - g * g), mp.asin(g / eps)
        local = [
            line("segment", mp.mpc(L, g), mp.mpc(s, g)),
            arc("arc", 0, eps, ph, 2 * mp.pi - ph),
            line("segment", mp.mpc(s, -g), mp.mpc(L, -g)),
        ]
        return Contour(k, xf(local, mp.expj(ca)), False, notes=notes)
    if k == "parametric":
        return _parametric(spec, limits, fmt)
    raise Refusal(Status.PARSE_ERROR, "contour_invalid", f"unknown contour kind {k!r}")


def _semicircle(spec: ContourSpec, limits: Limits) -> Contour:
    k = spec.kind
    _need(spec, "radius", "half")
    R = _positive(_real(spec, "radius", limits), "the radius")
    c0 = _real(spec, "center_re", limits) if spec.center_re is not None else mp.mpf(0)
    indents = spec.indents or []
    if spec.eps is not None:
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_invalid",
            (
                "remove the top-level `eps` and send the call again: a semicircle has no `eps` of its own, "
                "each indent carries its own radius inside it: indents: [{at, eps}]"
                if indents
                else "`eps` of a semicircle goes inside each indent: indents: [{at, eps}], "
                "with no top-level `eps`"
            ),
        )
    if k == "indented_semicircle" and not indents:
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_invalid",
            "an indented semicircle needs `indents`, a list of {at, eps} (the points to go round and the "
            "radius of each bump); none is chosen for you. Without bumps it is a plain `semicircle`",
        )
    if k == "semicircle" and indents:
        raise Refusal(
            Status.PARSE_ERROR, "contour_invalid", "use indented_semicircle to indent the diameter"
        )
    if indents and spec.side is None:
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_invalid",
            "an indented semicircle needs `side` (over or under): which way the bumps go round the points is your choice",
        )
    bumps = sorted(
        (
            (
                _real_pair(i.at, limits, "an indent position"),
                _positive(_real_pair(i.eps, limits, "an indent eps"), "eps"),
            )
            for i in indents
        ),
        key=lambda p: p[0],
    )
    axis: list[Segment] = []
    x = c0 - R
    for at, eps in bumps:
        if not (x < at - eps and at + eps < c0 + R):
            raise Refusal(
                Status.PARSE_ERROR,
                "contour_invalid",
                "the indentations must lie inside the diameter and not overlap each other",
            )
        axis.append(line("segment", x, at - eps))
        th1 = 0 if spec.side == "over" else 2 * mp.pi
        axis.append(arc("indent", at, eps, mp.pi, th1))
        x = at + eps
    axis.append(line("segment", x, c0 + R))
    if spec.half == "upper":
        pieces = [*axis, arc("arc", c0, R, 0, mp.pi)]
    else:
        pieces = [arc("arc", c0, R, mp.pi, 2 * mp.pi), *[p.reversed() for p in reversed(axis)]]
    return Contour(k, pieces, True)


def _real_pair(text: str, limits: Limits, what: str) -> Any:
    return real_number(text, limits, what, "contour_invalid")


def _parametric(spec: ContourSpec, limits: Limits, fmt: str) -> Contour:
    _need(spec, "z_of_t", "t_lo", "t_hi")
    t0, t1 = _real(spec, "t_lo", limits), _real(spec, "t_hi", limits)
    if not t0 < t1:
        raise Refusal(Status.PARSE_ERROR, "contour_invalid", "t_lo must be below t_hi")
    try:
        expr = parse_expression(ExpressionInput(input=spec.z_of_t or "", format=fmt), limits)
    except MinervaMathError as exc:
        raise Refusal(Status.PARSE_ERROR, "contour_invalid", f"z(t): {exc}") from exc
    symbols = {s.name: s for s in expr.free_symbols if isinstance(s, sp.Symbol)}
    extra = sorted(set(symbols) - {"t"})
    if extra:
        raise Refusal(
            Status.PARSE_ERROR, "contour_invalid", f"z(t) may only use t, not {', '.join(extra)}"
        )
    t = symbols.get("t", sp.Symbol("t"))
    f = sp.lambdify(t, expr, modules=["mpmath"])
    df = sp.lambdify(t, sp.diff(expr, t), modules=["mpmath"])
    seg = Segment("curve", t0, t1, lambda x: mp.mpc(f(x)), lambda x: mp.mpc(df(x)), 400)
    a, b = seg.at(t0), seg.at(t1)
    closed = abs(a - b) <= 1e-12 * max(1.0, abs(a)) if spec.closed is None else bool(spec.closed)
    if spec.closed and abs(a - b) > 1e-9 * max(1.0, abs(a)):
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_invalid",
            "z(t_lo) and z(t_hi) differ: the curve is not closed",
        )
    return Contour("parametric", [seg], closed)


# ----------------------------------------------------------------------------------------- sampling


def polyline(c: Contour) -> tuple[list[tuple[float, float]], list[PieceOut], list[Arrow]]:
    total = sum(p.samples for p in c.pieces)
    scale = min(1.0, MAX_PATH_POINTS / max(total, 1))
    path: list[tuple[float, float]] = []
    pieces: list[PieceOut] = []
    lengths: list[float] = []
    for p in c.pieces:
        n = max(2, int(p.samples * scale))
        start = len(path) - (1 if path else 0)
        pts = [complex(p.z(p.t0 + (p.t1 - p.t0) * mp.mpf(i) / n)) for i in range(n + 1)]
        for q in pts[1:] if path else pts:
            path.append((q.real, q.imag))
        pieces.append(PieceOut(name=p.name, start=max(start, 0), end=len(path) - 1))
        lengths.append(sum(abs(a - b) for a, b in itertools.pairwise(pts)))
    arrows: list[Arrow] = []
    longest = max(lengths) if lengths else 0.0
    total_length = sum(lengths) or 1.0
    for p, ln in zip(c.pieces, lengths, strict=True):
        if ln >= 0.1 * total_length or ln == longest:
            tm = p.t0 + (p.t1 - p.t0) / 2
            z, d = complex(p.z(tm)), complex(p.dz(tm))
            if abs(d) > 0:
                arrows.append(Arrow(at=(z.real, z.imag), dir=(d.real / abs(d), d.imag / abs(d))))
    return path, pieces, arrows


def extent(c: Contour) -> tuple[float, float, float, float, float]:
    """The bounding box of the sampled path and its diagonal (the contour's scale)."""
    path, _, _ = polyline(c)
    xs, ys = [p[0] for p in path], [p[1] for p in path]
    box = (min(xs), max(xs), min(ys), max(ys))
    return (*box, max(math.hypot(box[1] - box[0], box[3] - box[2]), 1e-12))


def _sweep(p: Segment, a: complex) -> float:
    """The change of arg(z(t) - a) along one piece, refined until no step turns by more than 0.4 rad."""

    def f(t: Any) -> complex:
        return complex(p.z(t)) - a

    t0, t1 = p.t0, p.t1
    pts = [(t0 + (t1 - t0) * mp.mpf(i) / 32, f(t0 + (t1 - t0) * mp.mpf(i) / 32)) for i in range(33)]
    total = 0.0
    stack = list(reversed(list(itertools.pairwise(pts))))
    guard = 0
    while stack:
        (ta, za), (tb, zb) = stack.pop()
        guard += 1
        d = math.atan2((zb * za.conjugate()).imag, (zb * za.conjugate()).real) if za and zb else 0.0
        near = min(abs(za), abs(zb)) < 4 * abs(zb - za)
        if (abs(d) > 0.4 or near) and guard < 400_000 and abs(zb - za) > 1e-13:
            tm = (ta + tb) / 2
            zm = f(tm)
            stack.append(((tm, zm), (tb, zb)))
            stack.append(((ta, za), (tm, zm)))
            continue
        total += d
    return total


def winding_number(c: Contour, a: complex) -> int | None:
    """The winding number of a closed contour about a, an exact integer from the sum of the argument changes, or
    None if the sum is not within 1e-6 of an integer (the point is on the path, or the path is not closed)."""
    if not c.closed:
        return None
    with mp.workdps(DPS):
        total = sum(_sweep(p, a) for p in c.pieces) / (2 * math.pi)
    n = round(total)
    return n if abs(total - n) < 1e-6 else None


def distance_to(c: Contour, a: complex) -> tuple[float, int, Any]:
    """The least distance from a to the path (dense samples, then a bounded minimisation on the best piece), the
    piece it is on and the parameter t there."""
    best: tuple[float, int, Any] = (float("inf"), 0, c.pieces[0].t0)
    with mp.workdps(DPS):
        for i, p in enumerate(c.pieces):
            ts = np.linspace(0, 1, 801)

            def d(u: float, p: Segment = p) -> float:
                return float(abs(complex(p.z(p.t0 + (p.t1 - p.t0) * mp.mpf(u))) - a))

            vals = np.array([d(float(u)) for u in ts])
            j = int(np.argmin(vals))
            lo, hi = ts[max(j - 1, 0)], ts[min(j + 1, 800)]
            res = minimize_scalar(d, bounds=(lo, hi), method="bounded", options={"xatol": 1e-14})
            u, value = (
                (float(res.x), float(res.fun))
                if res.fun <= vals[j]
                else (float(ts[j]), float(vals[j]))
            )
            if value < best[0]:
                best = (value, i, p.t0 + (p.t1 - p.t0) * mp.mpf(u))
    return best
