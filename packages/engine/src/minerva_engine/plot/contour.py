"""Contours of the bivariate Normal (issue #235, part 3): exact ellipses, shown only if three checks agree.

For a mean m and a positive definite covariance S the density is constant on the ellipses
Q(x) = (x - m)^T S^-1 (x - m) = c, with density value exp(-c/2) / (2 pi sqrt(det S)). Q is chi-squared with two
degrees of freedom, so the probability inside Q <= c is exactly 1 - exp(-c/2): the ellipse that encloses
probability p has c_p = -2 ln(1 - p) and lies on the density level (1 - p) / (2 pi sqrt(det S)). Its axes are the
eigenvectors of S with half-lengths sqrt(c_p lambda_i).

The ellipse is built from the eigen-decomposition of S. It is shown only if checks that do not use that route
agree (a result that fails is `not_verified` and nothing is drawn):

* every vertex of the polyline, read back, has Q = c_p to 1e-9 (relative), with Q taken from NumPy's inverse of
  S, and SciPy's `multivariate_normal` density there equals the level;
* the probability enclosed by the curve through the polyline's vertices, measured by quadrature of the density
  (from NumPy's inverse of S) as a sector integral about the mean: the curve is a periodic cubic spline through the
  vertices (a straight-sided polygon of 256 vertices would miss p by about 1e-5), the radial integral and the
  outer integral are Gauss-Legendre (`scipy.special.roots_legendre`), and the estimate is repeated with more nodes
  and required to have converged. It must agree with p to 1e-7 (the spline's own error is about 4e-10 at any
  eccentricity, which a polar-angle spline was not);
* the density grid agrees with SciPy's `multivariate_normal.pdf` at every cell, and its largest value is at the
  cell closest to the mean in the metric of the density itself (smallest Q), when the mean is in the window.

A picture of the contours shows what was computed: it is not a proof and carries no equation.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from scipy.stats import multivariate_normal

from ..errors import MinervaMathError
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from ..stats.mvn import MvnRefusal, _Model
from ..stats.mvn_models import MvnInput
from .models import (
    ContourAxis,
    ContourCheck,
    ContourGrid,
    ContourOut,
    ContourView,
    PlotContourIn,
    PlotReason,
    PlotResult,
)

MAX_CONTOURS = 6
VERTICES = 256
GRID = 81
MARGIN = 1.15  # of the largest contour's half-extent, for a window the engine chooses
P_MIN, P_MAX = 1e-9, 1 - 1e-9  # c_p = -2 ln(1 - p) loses all digits beyond these
VERTEX_TOL = 1e-9
PROBABILITY_TOL = 1e-7
GRID_TOL = 1e-9


class ContourRefusal(MinervaMathError):
    def __init__(self, status: Status, reason: PlotReason, message: str) -> None:
        super().__init__(message)
        self.status, self.reason = status, reason


# ------------------------------------------------------------------------------------ the exact route


def _c_of(p: float) -> float:
    """The chi-squared (2 degrees of freedom) quantile: P(Q <= c) = 1 - exp(-c/2) = p."""
    return -2.0 * math.log1p(-p)


def _density_level(p: float, det: float) -> float:
    return (1.0 - p) / (2.0 * math.pi * math.sqrt(det))


def _ellipse(
    mu: np.ndarray, s: np.ndarray, c: float
) -> tuple[list[tuple[float, float]], list[ContourAxis]]:
    """The ellipse Q = c from the eigen-decomposition of S: a closed polyline and its axes (major first)."""
    values, vectors = np.linalg.eigh(s)
    order = np.argsort(values)[::-1]
    half = [math.sqrt(c * float(values[k])) for k in order]
    dirs = [vectors[:, k] for k in order]
    t = np.linspace(0.0, 2.0 * math.pi, VERTICES, endpoint=False)
    pts = (
        mu[None, :]
        + half[0] * np.cos(t)[:, None] * dirs[0][None, :]
        + half[1] * np.sin(t)[:, None] * dirs[1][None, :]
    )
    polyline = [(float(x), float(y)) for x, y in pts]
    polyline.append(polyline[0])
    axes = []
    for h, d in zip(half, dirs, strict=True):
        sign = -1.0 if (d[0] < -1e-12 or (abs(d[0]) <= 1e-12 and d[1] < 0)) else 1.0
        axes.append(ContourAxis(direction=(sign * float(d[0]), sign * float(d[1])), half_length=h))
    return polyline, axes


def _grid_values(mu: np.ndarray, s: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The density on the grid from the adjugate of S (no matrix inverse routine)."""
    det = float(s[0, 0] * s[1, 1] - s[0, 1] * s[0, 1])
    dx, dy = xs[None, :] - mu[0], ys[:, None] - mu[1]
    q = (s[1, 1] * dx * dx - 2.0 * s[0, 1] * dx * dy + s[0, 0] * dy * dy) / det
    out: np.ndarray = np.exp(-0.5 * q) / (2.0 * math.pi * math.sqrt(det))
    return out


# --------------------------------------------------------------------------------- the independent legs


def _check_vertices(contours: list[ContourOut], mu: np.ndarray, s: np.ndarray) -> ContourCheck:
    inv = np.linalg.inv(s)
    law = multivariate_normal(mean=mu, cov=s)
    worst = 0.0
    for contour in contours:
        pts = np.asarray(contour.polyline) - mu
        q = np.einsum("ni,ij,nj->n", pts, inv, pts)
        worst = max(worst, float(np.max(np.abs(q - contour.c) / contour.c)))
        density = law.pdf(np.asarray(contour.polyline))
        worst = max(worst, float(np.max(np.abs(density - contour.level) / contour.level)))
    return ContourCheck(
        kind="vertices",
        method="Q(x) = (x - m)^T S^-1 (x - m) from NumPy's inverse, and SciPy's density, at every vertex",
        passed=worst <= VERTEX_TOL,
        worst=worst,
        tolerance=VERTEX_TOL,
    )


def _quadrature(
    spline: CubicSpline,
    intervals: int,
    mu: np.ndarray,
    inv: np.ndarray,
    amplitude: float,
    per_interval: int,
    radial: int,
) -> float:
    """P = integral over the closed curve of [ integral_0^1 f(m + s (x - m)) s ds ] (x - m) x dx: the polar-sector
    integral of the density over the interior, with the radial integral inside and the curve as the outer one."""
    ta, wa = roots_legendre(per_interval)
    rn, rw = roots_legendre(radial)
    rs, rwt = 0.5 * (rn + 1.0), 0.5 * rw
    lo = np.arange(intervals, dtype=float)
    t = lo[:, None] + 0.5 * (ta[None, :] + 1.0)
    wt = 0.5 * wa[None, :] * np.ones_like(t)
    pos = spline(t) - mu  # (intervals, nodes, 2)
    vel = spline.derivative()(t)
    sector = pos[..., 0] * vel[..., 1] - pos[..., 1] * vel[..., 0]  # (x - m) cross x'
    dx, dy = pos[..., 0, None] * rs, pos[..., 1, None] * rs
    q = inv[0, 0] * dx * dx + 2.0 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
    inner = (amplitude * np.exp(-0.5 * q) * rs * rwt).sum(axis=-1)
    return abs(float((inner * sector * wt).sum()))


def enclosed_probability(
    polyline: list[tuple[float, float]], mu: np.ndarray, s: np.ndarray
) -> float | None:
    """The probability the closed curve through the polyline's vertices encloses: a periodic cubic spline through
    them (the chord of 256 vertices would miss p by 1e-5), the density from NumPy's inverse of S, a sector
    integral about the mean. None if the quadrature has not converged (more nodes change the value)."""
    pts = np.asarray(polyline)
    intervals = len(pts) - 1
    spline = CubicSpline(np.arange(len(pts), dtype=float), pts, bc_type="periodic")
    inv = np.linalg.inv(s)
    amplitude = 1.0 / (2.0 * math.pi * math.sqrt(float(np.linalg.det(s))))
    coarse = _quadrature(spline, intervals, mu, inv, amplitude, 4, 64)
    fine = _quadrature(spline, intervals, mu, inv, amplitude, 6, 128)
    if abs(coarse - fine) > 1e-10:
        return None
    return fine


def _check_probability(contours: list[ContourOut], mu: np.ndarray, s: np.ndarray) -> ContourCheck:
    worst = 0.0
    for contour in contours:
        measured = enclosed_probability(contour.polyline, mu, s)
        if measured is None:
            worst = math.inf
            break
        worst = max(worst, abs(measured - contour.probability))
    return ContourCheck(
        kind="enclosed_probability",
        method="quadrature of the density over the polyline's interior in polar coordinates about the mean",
        passed=worst <= PROBABILITY_TOL,
        worst=worst,
        tolerance=PROBABILITY_TOL,
    )


def _check_grid(grid: ContourGrid, mu: np.ndarray, s: np.ndarray, inside: bool) -> ContourCheck:
    xs, ys = np.asarray(grid.x), np.asarray(grid.y)
    values = np.asarray(grid.values)
    law = multivariate_normal(mean=mu, cov=s)
    gx, gy = np.meshgrid(xs, ys)
    expected = law.pdf(np.stack([gx, gy], axis=-1))
    peak = float(np.max(expected))
    worst = float(np.max(np.abs(values - expected))) / peak
    passed = worst <= GRID_TOL
    note = ""
    if inside:
        inv = np.linalg.inv(s)
        dx, dy = gx - mu[0], gy - mu[1]
        q = inv[0, 0] * dx * dx + 2.0 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
        j, i = np.unravel_index(int(np.argmin(q)), q.shape)
        top = float(values[j, i])
        passed = passed and top >= float(np.max(values)) * (1.0 - 1e-12)
        note = "the largest value is at the cell with the smallest Q (the one closest to the mean in the metric of S)"
    else:
        note = "the mean is outside the window: the position of the maximum was not checked"
    return ContourCheck(
        kind="grid",
        method="SciPy's multivariate normal density at every cell, relative to the peak",
        passed=passed,
        worst=worst,
        tolerance=GRID_TOL,
        note=note,
    )


# ------------------------------------------------------------------------------------------ reading


def _numeric(text: str, limits: Limits, reason: PlotReason, what: str) -> float:
    try:
        value = parse_expression(ExpressionInput(input=text, format="text"), limits)
    except MinervaMathError as exc:
        raise ContourRefusal(Status.PARSE_ERROR, reason, f"{what}: {exc}") from exc
    if value.free_symbols:
        raise ContourRefusal(
            Status.PARSE_ERROR, "not_numeric", f"{what} must be a number, not {text!r}"
        )
    if not value.is_real or not value.is_finite:
        raise ContourRefusal(Status.PARSE_ERROR, reason, f"{what} must be a finite real number")
    return float(value)


def _read_model(data: PlotContourIn, limits: Limits) -> tuple[np.ndarray, np.ndarray, _Model]:
    try:
        model = _Model(
            MvnInput(
                mean=data.mean,
                covariance=data.covariance,
                action="density",
                assumptions=data.assumptions,
            ),
            limits,
        )
    except MvnRefusal as exc:
        raise ContourRefusal(exc.status, exc.reason, str(exc)) from exc  # type: ignore[arg-type]
    entries = [*model.mu, *model.S]
    free = sorted({str(sym) for e in entries for sym in e.free_symbols})
    if free:
        raise ContourRefusal(
            Status.PARSE_ERROR,
            "not_numeric",
            f"contours need numbers: the mean and covariance contain {', '.join(free)}",
        )
    mu = np.array([float(e) for e in model.mu])
    s = np.array([[float(model.S[i, j]) for j in range(2)] for i in range(2)])
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(s)):
        raise ContourRefusal(Status.PARSE_ERROR, "not_numeric", "the entries are too large to draw")
    eig = np.linalg.eigvalsh(s)
    if not eig[0] > 1e-8 * eig[-1]:
        raise ContourRefusal(
            Status.UNSUPPORTED,
            "singular_covariance",
            "the covariance matrix is too close to singular to draw and check (its eigenvalues differ by more than 1e8)",
        )
    return mu, s, model


def _read_probabilities(data: PlotContourIn, limits: Limits) -> list[tuple[str, float]]:
    if not data.probabilities:
        raise ContourRefusal(
            Status.PARSE_ERROR,
            "probability_missing",
            "name the probabilities the contours should enclose (for example 0.5 and 0.9): "
            "they have no default",
        )
    if len(data.probabilities) > MAX_CONTOURS:
        raise ContourRefusal(
            Status.UNSUPPORTED,
            "too_many_contours",
            f"at most {MAX_CONTOURS} contours at once",
        )
    out: list[tuple[str, float]] = []
    for text in data.probabilities:
        p = _numeric(text, limits, "probability_invalid", f"probability {text!r}")
        if not P_MIN <= p <= P_MAX:
            raise ContourRefusal(
                Status.PARSE_ERROR,
                "probability_invalid",
                f"probability {text!r} must be strictly between 0 and 1 (and within 1e-9 of neither)",
            )
        if any(abs(p - q) < 1e-12 for _, q in out):
            raise ContourRefusal(
                Status.PARSE_ERROR, "probability_invalid", f"probability {text!r} is listed twice"
            )
        out.append((text.strip(), p))
    return out


def _read_window(data: PlotContourIn, limits: Limits) -> tuple[float, float, float, float] | None:
    if data.window is None:
        return None
    x0 = _numeric(data.window.x.lower, limits, "window_invalid", "the lower x end")
    x1 = _numeric(data.window.x.upper, limits, "window_invalid", "the upper x end")
    y0 = _numeric(data.window.y.lower, limits, "window_invalid", "the lower y end")
    y1 = _numeric(data.window.y.upper, limits, "window_invalid", "the upper y end")
    if not (x0 < x1 and y0 < y1):
        raise ContourRefusal(
            Status.PARSE_ERROR, "window_invalid", "each lower end must be below its upper end"
        )
    return x0, x1, y0, y1


# ------------------------------------------------------------------------------------------ operation


def plot_contours(data: PlotContourIn, limits: Limits) -> PlotResult:
    try:
        mu, s, _model = _read_model(data, limits)
        probabilities = _read_probabilities(data, limits)
        window = _read_window(data, limits)
    except ContourRefusal as exc:
        return PlotResult(status=exc.status, reason=exc.reason, message=str(exc))
    det = float(s[0, 0] * s[1, 1] - s[0, 1] ** 2)
    contours: list[ContourOut] = []
    for text, p in probabilities:
        c = _c_of(p)
        polyline, axes = _ellipse(mu, s, c)
        contours.append(
            ContourOut(
                probability=p,
                probability_text=text,
                c=c,
                level=_density_level(p, det),
                polyline=polyline,
                axes=axes,
            )
        )
    chosen = window is None
    if window is None:
        c_max = max(c.c for c in contours)
        hx, hy = MARGIN * math.sqrt(c_max * s[0, 0]), MARGIN * math.sqrt(c_max * s[1, 1])
        window = (mu[0] - hx, mu[0] + hx, mu[1] - hy, mu[1] + hy)
    x0, x1, y0, y1 = window
    xs, ys = np.linspace(x0, x1, GRID), np.linspace(y0, y1, GRID)
    values = _grid_values(mu, s, xs, ys)
    grid = ContourGrid(
        x=[float(v) for v in xs],
        y=[float(v) for v in ys],
        values=[[float(v) for v in row] for row in values],
        max_value=float(values.max()),
    )
    inside = x0 <= mu[0] <= x1 and y0 <= mu[1] <= y1
    checks = [
        _check_vertices(contours, mu, s),
        _check_probability(contours, mu, s),
        _check_grid(grid, mu, s, inside),
    ]
    failed = [c for c in checks if not c.passed]
    if failed:
        return PlotResult(
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="the contours were not shown: "
            + "; ".join(f"the {c.kind.replace('_', ' ')} check did not pass" for c in failed),
        )
    view = ContourView(
        mean=(float(mu[0]), float(mu[1])),
        covariance=((float(s[0, 0]), float(s[0, 1])), (float(s[1, 0]), float(s[1, 1]))),
        mean_text=[sp.sstr(e) for e in _model.mu],
        covariance_text=[[sp.sstr(_model.S[i, j]) for j in range(2)] for i in range(2)],
        x_lower=x0,
        x_upper=x1,
        y_lower=y0,
        y_upper=y1,
        window_chosen_by_engine=chosen,
        grid=grid,
        checks=checks,
    )
    message = "a plot shows samples; the contours are checked against the exact ellipse"
    if chosen:
        message += "; the window was chosen by Minerva to hold the largest contour"
    return PlotResult(status=Status.OK, contours=contours, contour_view=view, message=message)
