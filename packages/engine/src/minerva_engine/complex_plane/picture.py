"""The picture: domain colouring of f over the user's window, with the singular points sampling confirms and the
branch cuts of the principal (or the user's) branches, clipped to the window."""

from __future__ import annotations

import base64
import cmath
import contextlib
import math
import time

import mpmath as mp
import numpy as np
import sympy as sp

from ..latexprint import to_latex
from ..models import Limits, Status
from .core import (
    Box,
    Refusal,
    Setup,
    branch_key,
    read_function,
    real_number,
    singular_points,
)
from .models import ComplexPlaneInput, ComplexPlaneResult, Cut, Grid

MAX_FALLBACK_CELLS = 6_000


def read_window(data: ComplexPlaneInput, limits: Limits) -> Box:
    if data.window is None:
        raise Refusal(
            Status.PARSE_ERROR,
            "window_missing",
            "a picture needs the region to draw: give the real and imaginary ranges (it is yours to choose)",
        )
    r0, r1 = (real_number(t, limits, "the real range", "window_invalid") for t in data.window.re)
    i0, i1 = (
        real_number(t, limits, "the imaginary range", "window_invalid") for t in data.window.im
    )
    box = (float(r0), float(r1), float(i0), float(i1))
    if not (box[0] < box[1] and box[2] < box[3]) or not all(math.isfinite(v) for v in box):
        raise Refusal(
            Status.PARSE_ERROR,
            "window_invalid",
            "each range needs a finite lower end below its upper end",
        )
    return box


def _bytes(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _cells(box: Box, resolution: int) -> tuple[int, int]:
    w, h = box[1] - box[0], box[3] - box[2]
    if w >= h:
        return resolution, max(8, round(resolution * h / w))
    return max(8, round(resolution * w / h)), resolution


def _values(setup: Setup, z: np.ndarray, notes: list[str]) -> np.ndarray:
    values = setup.fn.grid(z)
    if values is not None:
        return values
    h, w = z.shape
    if w * h > MAX_FALLBACK_CELLS:
        step = math.ceil(math.sqrt(w * h / MAX_FALLBACK_CELLS))
        raise Refusal(
            Status.RESOURCE_LIMIT,
            "resource_limit",
            f"this function has no fast evaluator here: use a resolution of about {max(32, w // step)}",
        )
    out = np.full(z.shape, np.nan + 0j)
    with mp.workdps(15):
        for (j, i), zz in np.ndenumerate(z):
            with contextlib.suppress(ZeroDivisionError, ValueError, OverflowError, TypeError):
                out[j, i] = complex(setup.fn(zz))
    notes.append("evaluated cell by cell at 15 digits (this function has no fast evaluator)")
    return out


def encode(values: np.ndarray, box: Box) -> Grid:
    h, w = values.shape
    finite = np.isfinite(values.real) & np.isfinite(values.imag) & (np.abs(values) < 1e300)
    safe = np.where(finite, values, 1.0)
    phase = np.round((np.angle(safe) + np.pi) / (2 * np.pi) * 255)
    magnitude = np.round(255 * (2 / np.pi) * np.arctan(np.log1p(np.abs(safe)) / 2))
    phase = np.where(finite, phase, 0)
    magnitude = np.where(finite, magnitude, 255)
    return Grid(
        width=w,
        height=h,
        re=(box[0], box[1]),
        im=(box[2], box[3]),
        phase_b64=_bytes(np.clip(phase, 0, 255)),
        magnitude_b64=_bytes(np.clip(magnitude, 0, 255)),
        undefined_b64=_bytes((~finite).astype(np.uint8)),
    )


def _clip_ray(z0: complex, d: complex, box: Box) -> tuple[complex, complex] | None:
    """The part of the ray z0 + t d (t >= 0) inside the box, as (from, to), or None."""
    lo, hi = 0.0, float("inf")
    for p0, dp, a, b in ((z0.real, d.real, box[0], box[1]), (z0.imag, d.imag, box[2], box[3])):
        if abs(dp) < 1e-15:
            if not a <= p0 <= b:
                return None
            continue
        t0, t1 = sorted(((a - p0) / dp, (b - p0) / dp))
        lo, hi = max(lo, t0), min(hi, t1)
    if lo > hi or not math.isfinite(hi):
        return None
    return z0 + lo * d, z0 + hi * d


def cuts_in_window(setup: Setup, box: Box) -> tuple[list[Cut], list[str]]:
    """Cuts of log, sqrt and non-integer powers of an affine argument a z + b, as rays clipped to the window."""
    cuts: list[Cut] = []
    notes: list[str] = []
    seen: set[tuple[float, float, str]] = set()
    other = False
    for node in sp.preorder_traversal(setup.expr):
        key = branch_key(node, setup.var)
        if key is None:
            continue
        base = node.args[0] if isinstance(node, sp.log) else node.base
        a = sp.diff(base, setup.var)
        b = base.subs(setup.var, 0)
        if a.free_symbols or b.free_symbols or a == 0 or sp.diff(a, setup.var) != 0:
            other = True
            continue
        ac, bc = complex(sp.N(a)), complex(sp.N(b))
        z0 = -bc / ac
        top = float(setup.fn.tops[key])
        piece = _clip_ray(z0, cmath.exp(1j * top) / ac, box)
        tag = (round(z0.real, 9), round(z0.imag, 9), key)
        if piece is None or tag in seen:
            continue
        seen.add(tag)
        cuts.append(
            Cut(
                **{"from": (piece[0].real, piece[0].imag)},
                to=(piece[1].real, piece[1].imag),
                function_latex=to_latex(node),
            )
        )
    if other:
        notes.append(
            "a function of a non-linear argument has its cut where that argument crosses the ray: it shows as a colour discontinuity and is not drawn as a line"
        )
    return cuts, notes


def picture(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    box = read_window(data, limits)
    setup = read_function(data, limits)
    started = time.monotonic()
    w, h = _cells(box, data.resolution)
    xs = box[0] + (np.arange(w) + 0.5) * (box[1] - box[0]) / w
    ys = box[3] - (np.arange(h) + 0.5) * (box[3] - box[2]) / h
    z = xs[None, :] + 1j * ys[:, None]
    notes = [*setup.notes]
    values = _values(setup, z, notes)
    grid = encode(values, box)
    found, complete, point_notes = singular_points(
        setup, box, deadline=started + 0.6 * limits.timeout_seconds
    )
    cuts, cut_notes = cuts_in_window(setup, box)
    if not complete:
        notes.append(
            "not every singular point could be listed (the equation for them has no closed solution set here): the picture itself is complete, the marks may not be"
        )
    if any(f.point.kind == "essential" for f in found):
        notes.append("an essential singularity is marked as such: it is not a pole")
    notes += [
        *point_notes[:6],
        *cut_notes,
        "hue is arg f, brightness is |f|; zeros and poles are marked only where sampling confirmed them. A picture shows samples, it is not a proof",
    ]
    return ComplexPlaneResult(
        status=Status.OK,
        action="picture",
        expression_latex=setup.latex,
        grid=grid,
        points=[f.point for f in found],
        cuts=cuts,
        notes=notes,
    )
