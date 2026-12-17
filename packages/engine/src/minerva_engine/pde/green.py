"""Green's functions of the Laplace, heat and wave operators (action `green` of the `pde` operation).

The code PROPOSES a textbook form chosen from a fixed catalogue (free space in 1, 2 and 3 dimensions, the method of
images on a half-line, half-plane or half-space with Dirichlet or Neumann conditions, the Dirichlet disc and ball, and
eigenfunction expansions on an interval or a rectangle). Nothing is shown unless checks that share no code with the
catalogue pass, evaluated from the printed formula only:

* Laplace: the Laplacian of G vanishes off the source (finite differences); the flux of grad G through a small circle
  or sphere around the source (or the jump of G' in 1D) equals the stated sign; the boundary condition holds at
  sampled boundary points; G(x, xi) = G(xi, x); in 3D free space G vanishes at infinity, and in 1D and 2D the stated
  additive convention holds.
* Heat: the residual G_t - D lap G vanishes for t > tau (finite differences); the integral of G over the domain is the
  stated sign (any time when mass is conserved, a short time for Dirichlet ends), by Gauss-Legendre quadrature; the
  boundary condition; reciprocity; G = 0 for t < tau. On an interval the eigenfunction series is compared with an
  image sum that passed those checks.
* Wave: the spatial Fourier transform of the candidate (a radial quadrature, or the pairing of the delta) solves
  the transformed equation y'' + c^2 k^2 y = 0 with y(0) = 0 and y'(0+) fixed by the stated operator (an independent
  ODE integration); the support lies in the forward light cone and G = 0 for t < tau.

Agreement is numerical evidence: the result is worded "checked numerically", never "proved".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import mpmath
import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..integral_transform import _Budget
from ..latexprint import to_latex
from ..models import Limits, Status
from .common import (
    M_INDEX,
    N_INDEX,
    TAU,
    Params,
    Refusal,
    S,
    T,
    X,
    gauss_legendre,
    lambdify_mp,
    lambdify_np,
    read_positive,
    rel,
    worst_label,
)
from .models import PdeInput, PdeResult

R = sp.Symbol("r", positive=True)
R1 = sp.Symbol("r_1", positive=True)
RHO = sp.Symbol("rho", positive=True)
SS = sp.Symbol("s", positive=True)  # t - tau inside the catalogue
TOL = mpmath.mpf(10) ** -9
TOL_FD = mpmath.mpf(10) ** -10
MAX_RECT_TERMS = 40


@dataclass
class Proposal:
    """A catalogue form. `aux` is the printed expression in r, r_1, rho and s; `defs` maps those to coordinates."""

    equation: str
    n: int
    domain: str
    boundary: str | None
    sigma: int
    aux: sp.Expr = field(default_factory=lambda: sp.Integer(0))
    defs: dict[sp.Symbol, sp.Expr] = field(default_factory=dict)
    # wave: G = amplitude * H(arg) (kind "step") or amplitude * delta(arg) (kind "shell"), in r and s
    wave_kind: str | None = None
    amplitude: sp.Expr | None = None
    arg: sp.Expr | None = None
    kappa: sp.Expr = field(default_factory=lambda: sp.Integer(1))
    # series: constant + sum over n (and m) of `term`
    term: sp.Expr | None = None
    constant: sp.Expr = field(default_factory=lambda: sp.Integer(0))
    reference: sp.Expr | None = None  # an independent closed form or image sum, checked first
    notes: list[str] = field(default_factory=list)

    def coords(self) -> sp.Expr:
        return self.aux.xreplace(self.defs)


def _dist(a: tuple[sp.Expr, ...], b: tuple[sp.Expr, ...]) -> sp.Expr:
    return sp.sqrt(sum((p - q) ** 2 for p, q in zip(a, b, strict=True)))


def free_laplace(n: int, sigma: int, r: sp.Expr) -> sp.Expr:
    if n == 1:
        return sp.Rational(sigma, 2) * r
    if n == 2:
        return sigma * sp.log(r) / (2 * sp.pi)
    return -sigma / (4 * sp.pi * r)


def heat_kernel(n: int, sigma: int, r: sp.Expr, d: sp.Expr, s: sp.Expr) -> sp.Expr:
    return sigma * (4 * sp.pi * d * s) ** sp.Rational(-n, 2) * sp.exp(-(r**2) / (4 * d * s))


def wave_form(n: int, sigma: int, c: sp.Expr, kappa: sp.Expr) -> tuple[str, sp.Expr, sp.Expr]:
    """(kind, amplitude, argument) of the retarded Green's function of d_tt - c^2 lap, scaled by kappa."""
    if n == 1:
        return "step", sigma * kappa / (2 * c), c * SS - R
    if n == 2:
        return "step", sigma * kappa / (2 * sp.pi * c * sp.sqrt(c**2 * SS**2 - R**2)), c * SS - R
    return "shell", sigma * kappa / (4 * sp.pi * c**2 * R), SS - R / c


def propose(data: PdeInput, p: Params) -> Proposal:
    """Choose the catalogue form. Raises `Refusal` for what the catalogue does not cover."""
    eq, n, dom, bc = data.equation, data.dimension, data.domain, data.boundary
    assert eq is not None and n is not None and dom is not None  # noqa: S101 (checked by the caller)
    sigma = 1 if data.sign == "delta" else -1
    xs, ss = X[:n], S[:n]
    prop = Proposal(eq, n, dom, bc, sigma)
    r_c = _dist(xs, ss)
    image = (*ss[:-1], -ss[-1])
    r1_c = _dist(xs, image)
    if eq == "wave":
        if dom != "free":
            raise Refusal(
                Status.UNSUPPORTED,
                "unsupported_domain",
                "Only the free-space retarded Green's function of the wave equation is built here; bounded "
                "domains and images for the wave equation are not supported.",
            )
        c = p.exprs["wave_speed"]
        kappa = c**2 if data.wave_operator == "c2inv_d_tt_minus_laplacian" else sp.Integer(1)
        kind, amp, arg = wave_form(n, sigma, c, kappa)
        prop.wave_kind, prop.amplitude, prop.arg, prop.kappa = kind, amp, arg, kappa
        prop.defs = {R: r_c}
        return prop
    if eq == "laplace":
        if dom == "free":
            prop.aux = free_laplace(n, sigma, R)
            prop.defs = {R: r_c}
        elif dom == "half":
            sgn = -1 if bc == "dirichlet" else 1
            prop.aux = free_laplace(n, sigma, R) + sgn * free_laplace(n, sigma, R1)
            prop.defs = {R: r_c, R1: r1_c}
        elif dom == "ball":
            if n == 1:
                raise Refusal(
                    Status.UNSUPPORTED, "unsupported_domain", "In 1D use the interval domain."
                )
            if bc != "dirichlet":
                raise Refusal(
                    Status.UNSUPPORTED,
                    "zero_mode",
                    "The interior Neumann problem on a disc or ball has the constants as a zero mode: there is no "
                    "ordinary Green's function (only a modified one, which is not built here).",
                )
            rad = p.exprs["radius"]
            rho_c = sp.sqrt(sum(q**2 for q in ss))
            star = tuple(rad**2 * q / rho_c**2 for q in ss)
            prop.defs = {R: r_c, R1: _dist(xs, star), RHO: rho_c}
            if n == 2:
                prop.aux = sigma * (sp.log(R) - sp.log(RHO * R1 / rad)) / (2 * sp.pi)
            else:
                prop.aux = -sigma * (1 / R - rad / (RHO * R1)) / (4 * sp.pi)
            prop.notes.append(
                "The image point is xi* = R^2 xi / |xi|^2 (rho = |xi|, r_1 = |x - xi*|); for a source at the centre "
                "take the limit xi -> 0."
            )
        elif dom == "interval":
            if n != 1:
                raise Refusal(
                    Status.UNSUPPORTED, "unsupported_domain", "The interval domain is 1D."
                )
            if bc != "dirichlet":
                raise Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "zero_mode",
                    "With Neumann ends the constants solve the homogeneous problem: there is no Green's function "
                    "of the Laplacian (only a modified one, which is not built here).",
                )
            length = p.exprs["length"]
            x, xi = X[0], S[0]
            k = N_INDEX * sp.pi / length
            prop.term = -sigma * 2 / (length * k**2) * sp.sin(k * x) * sp.sin(k * xi)
            prop.reference = sigma * sp.Min(x, xi) * (sp.Max(x, xi) - length) / length
        elif dom == "rectangle":
            if n != 2:
                raise Refusal(
                    Status.UNSUPPORTED, "unsupported_domain", "The rectangle domain is 2D."
                )
            if bc != "dirichlet":
                raise Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "zero_mode",
                    "With Neumann sides the constants solve the homogeneous problem: there is no Green's function "
                    "of the Laplacian (only a modified one, which is not built here).",
                )
            a, b = p.exprs["length"], p.exprs["height"]
            km, kn = M_INDEX * sp.pi / a, N_INDEX * sp.pi / b
            prop.term = (
                -sigma
                * 4
                / (a * b * (km**2 + kn**2))
                * sp.sin(km * X[0])
                * sp.sin(km * S[0])
                * sp.sin(kn * X[1])
                * sp.sin(kn * S[1])
            )
        return prop
    # heat
    d = p.exprs["diffusivity"]
    if dom == "free":
        prop.aux = heat_kernel(n, sigma, R, d, SS)
        prop.defs = {R: r_c}
    elif dom == "half":
        sgn = -1 if bc == "dirichlet" else 1
        prop.aux = heat_kernel(n, sigma, R, d, SS) + sgn * heat_kernel(n, sigma, R1, d, SS)
        prop.defs = {R: r_c, R1: r1_c}
    elif dom == "interval":
        if n != 1:
            raise Refusal(Status.UNSUPPORTED, "unsupported_domain", "The interval domain is 1D.")
        length = p.exprs["length"]
        x, xi = X[0], S[0]
        k = N_INDEX * sp.pi / length
        decay = sp.exp(-d * k**2 * SS)
        if bc == "dirichlet":
            prop.term = sigma * 2 / length * decay * sp.sin(k * x) * sp.sin(k * xi)
        else:
            prop.constant = sp.Integer(sigma) / length
            prop.term = sigma * 2 / length * decay * sp.cos(k * x) * sp.cos(k * xi)
        sgn = -1 if bc == "dirichlet" else 1
        prop.reference = sum(
            heat_kernel(1, sigma, x - xi + 2 * j * length, d, SS)
            + sgn * heat_kernel(1, sigma, x + xi + 2 * j * length, d, SS)
            for j in range(-IMAGES, IMAGES + 1)
        )
    else:
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_domain",
            "The heat kernel is built here on all of R^n, a half-space and an interval only.",
        )
    return prop


IMAGES = 8


# --- numerical checks -----------------------------------------------------------------------------------------
@dataclass
class Geometry:
    n: int
    domain: str
    length: Any = None
    height: Any = None
    radius: Any = None

    def scale(self) -> Any:
        for v in (self.length, self.radius):
            if v is not None:
                return v
        return mpmath.mpf(1)

    def sources(self) -> list[tuple[Any, ...]]:
        n, sc = self.n, self.scale()
        if self.domain == "free":
            base = [(0.31, -0.27, 0.44), (-0.52, 0.18, -0.11)]
        elif self.domain == "half":
            base = [(0.31, -0.27, 0.64), (-0.12, 0.38, 0.9)]
            return [(*(mpmath.mpf(v) for v in b[: n - 1]), mpmath.mpf(b[2])) for b in base]
        elif self.domain == "ball":
            base = [(0.31, -0.22, 0.17), (-0.18, 0.41, -0.2)]
        elif self.domain == "rectangle":
            return [
                (mpmath.mpf("0.37") * self.length, mpmath.mpf("0.58") * self.height),
                (mpmath.mpf("0.71") * self.length, mpmath.mpf("0.29") * self.height),
            ]
        else:  # interval
            return [(mpmath.mpf("0.37") * sc,), (mpmath.mpf("0.74") * sc,)]
        return [tuple(mpmath.mpf(v) * sc for v in b[:n]) for b in base]

    def offsets(self) -> list[tuple[Any, ...]]:
        sc = self.scale()
        base = [(0.23, 0.11, -0.17), (-0.19, 0.29, 0.13), (0.07, -0.21, -0.26)]
        return [tuple(mpmath.mpf(v) * sc for v in b[: self.n]) for b in base]

    def inside(self, p: tuple[Any, ...]) -> bool:
        if self.domain == "half":
            return bool(p[-1] > 0)
        if self.domain == "ball":
            return bool(mpmath.sqrt(sum(q * q for q in p)) < self.radius)
        if self.domain == "interval":
            return bool(0 < p[0] < self.length)
        return True

    def distance_to_boundary(self, p: tuple[Any, ...]) -> Any:
        if self.domain == "half":
            return p[-1]
        if self.domain == "ball":
            return self.radius - mpmath.sqrt(sum(q * q for q in p))
        if self.domain == "interval":
            return min(p[0], self.length - p[0])
        return self.scale()

    def boundary_points(self) -> list[tuple[Any, ...]]:
        n, sc = self.n, self.scale()
        if self.domain == "half":
            if n == 1:
                return [(mpmath.mpf(0),)]
            pts = [(0.4, -0.7), (-0.9, 0.25), (1.3, 0.6)]
            return [(*(mpmath.mpf(v) for v in q[: n - 1]), mpmath.mpf(0)) for q in pts]
        if self.domain == "ball":
            out: list[tuple[Any, ...]] = []
            for th, ph in ((0.4, 1.1), (1.9, 2.6), (2.7, 4.4)):
                th_, ph_ = mpmath.mpf(th), mpmath.mpf(ph)
                if n == 2:
                    out.append((self.radius * mpmath.cos(ph_), self.radius * mpmath.sin(ph_)))
                else:
                    out.append(
                        (
                            self.radius * mpmath.sin(th_) * mpmath.cos(ph_),
                            self.radius * mpmath.sin(th_) * mpmath.sin(ph_),
                            self.radius * mpmath.cos(th_),
                        )
                    )
            return out
        if self.domain == "interval":
            return [(mpmath.mpf(0),), (self.length,)]
        return [(sc,)]


def _partial(f: Callable[..., Any], pt: tuple[Any, ...], i: int, order: int) -> Any:
    orders = tuple(order if j == i else 0 for j in range(len(pt)))
    return mpmath.diff(lambda *a: f(*a), pt, orders)


def _flux(f: Callable[..., Any], src: tuple[Any, ...], eps: Any) -> Any:
    """The flux of grad f out of the circle or sphere of radius eps about src (the jump of f' in 1D)."""
    n = len(src)
    if n == 1:
        s0 = src[0]
        return _partial(f, (s0 + eps,), 0, 1) - _partial(f, (s0 - eps,), 0, 1)
    if n == 2:
        m = 32
        total = mpmath.mpf(0)
        for j in range(m):
            th = 2 * mpmath.pi * j / m
            nx, ny = mpmath.cos(th), mpmath.sin(th)
            p = (src[0] + eps * nx, src[1] + eps * ny)
            total += _partial(f, p, 0, 1) * nx + _partial(f, p, 1, 1) * ny
        return total * 2 * mpmath.pi * eps / m
    us, ws = np.polynomial.legendre.leggauss(12)
    m = 20
    total = mpmath.mpf(0)
    for u, w in zip(us, ws, strict=True):
        u_ = mpmath.mpf(float(u))
        st = mpmath.sqrt(1 - u_ * u_)
        for j in range(m):
            ph = 2 * mpmath.pi * j / m
            nv = (st * mpmath.cos(ph), st * mpmath.sin(ph), u_)
            p = tuple(src[i] + eps * nv[i] for i in range(3))
            total += mpmath.mpf(float(w)) * sum(_partial(f, p, i, 1) * nv[i] for i in range(3))
    return total * eps**2 * 2 * mpmath.pi / m


@dataclass
class Tally:
    worst: dict[str, Any] = field(default_factory=dict)

    def put(self, name: str, value: Any) -> None:
        self.worst[name] = max(self.worst.get(name, mpmath.mpf(0)), value)

    def get(self, name: str) -> Any:
        return self.worst.get(name, mpmath.mpf(0))


def check_laplace_closed(
    g: Callable[..., Any],
    geo: Geometry,
    sigma: int,
    boundary: str | None,
    budget: _Budget,
    ty: Tally,
) -> None:
    """g(*x, *xi) evaluated from the printed formula."""
    n = geo.n
    for src in geo.sources():
        budget.check()

        def at(*xv: Any, src: tuple[Any, ...] = src) -> Any:
            return g(*xv, *src)

        for off in geo.offsets():
            p = tuple(src[i] + off[i] for i in range(n))
            if not geo.inside(p):
                continue
            budget.check()
            seconds = [_partial(at, p, i, 2) for i in range(n)]
            floor = abs(_partial(at, p, 0, 1)) / mpmath.sqrt(sum(o * o for o in off))
            ty.put("harmonic", rel(sum(seconds), 0, sum(abs(v) for v in seconds) + floor))
        eps = min(geo.distance_to_boundary(src), geo.scale()) / 5
        ty.put("flux", abs(_flux(at, src, eps) - sigma))
        if boundary is not None and geo.domain != "interval":
            near = at(*[q + geo.scale() / 7 for q in src])
            for b in geo.boundary_points():
                budget.check()
                if boundary == "dirichlet":
                    ty.put("boundary", rel(at(*b), 0, abs(near)))
                else:
                    grad = max(abs(_partial(at, b, i, 1)) for i in range(n))
                    ty.put(
                        "boundary",
                        rel(_partial(at, b, n - 1, 1), 0, grad + abs(near) / geo.scale()),
                    )
        for off in geo.offsets():
            q = tuple(src[i] + off[i] for i in range(n))
            if geo.inside(q):
                ty.put("reciprocity", rel(g(*q, *src), g(*src, *q)))
        if geo.domain in {"free", "half"} and n == 3:
            far = tuple(src[i] + (10**8 if i == 0 else 0) for i in range(n))
            unit = tuple(src[i] + (1 if i == 0 else 0) for i in range(n))
            ty.put("infinity", abs(at(*far)) / abs(at(*unit)) / mpmath.mpf(10) ** -5 * TOL)
        if geo.domain == "free" and n in {1, 2}:
            p = tuple(src[i] + (geo.scale() if i == 0 else 0) for i in range(n)) if n == 2 else src
            ty.put("additive", abs(at(*p)))
            if n == 1:
                d = geo.scale() / 3
                ty.put("additive", rel(at(src[0] + d), at(src[0] - d)))


def _heat_mass(
    k_np: Callable[..., Any], geo: Geometry, src: tuple[Any, ...], s: Any, d: Any
) -> Any:
    n = geo.n
    width = 14 * mpmath.sqrt(2 * d * s)
    axes = []
    for i in range(n):
        lo, hi = float(src[i] - width), float(src[i] + width)
        if geo.domain == "half" and i == n - 1:
            lo = max(lo, 0.0)
        if geo.domain == "interval":
            lo, hi = 0.0, float(geo.length)
        axes.append(gauss_legendre(lo, hi, 8 if geo.domain == "interval" else 6, 24))
    grids = np.meshgrid(*[a[0] for a in axes], indexing="ij")
    weights = axes[0][1]
    for a in axes[1:]:
        weights = np.multiply.outer(weights, a[1])
    vals = k_np(*grids, *[float(q) for q in src], float(s))
    return mpmath.mpf(float(np.sum(vals * weights)))


def check_heat_closed(
    k: Callable[..., Any],
    k_np: Callable[..., Any],
    geo: Geometry,
    d: Any,
    sigma: int,
    boundary: str | None,
    budget: _Budget,
    ty: Tally,
) -> None:
    """k(*x, *xi, s) for s = t - tau > 0, evaluated from the printed formula."""
    n = geo.n
    for src in geo.sources():
        for off in geo.offsets():
            p = tuple(src[i] + off[i] for i in range(n))
            if not geo.inside(p):
                continue
            dist2 = sum(o * o for o in off)
            for fac in (mpmath.mpf("0.6"), mpmath.mpf("2.5")):
                budget.check()
                s = fac * dist2 / (4 * d)
                pt = (*p, s)

                def f(*a: Any, src: tuple[Any, ...] = src) -> Any:
                    return k(*a[:n], *src, a[n])

                dt = _partial(f, pt, n, 1)
                lap = [_partial(f, pt, i, 2) for i in range(n)]
                ty.put("residual", rel(dt, d * sum(lap), abs(dt) + d * sum(abs(v) for v in lap)))
        budget.check()
        dmin = geo.distance_to_boundary(src)
        times = (
            [dmin**2 / (400 * d)]
            if boundary == "dirichlet"
            else [dmin**2 / (4 * d), geo.scale() ** 2 / d]
        )
        for s in times:
            ty.put("mass", abs(_heat_mass(k_np, geo, src, s, d) - sigma) / 10)  # float64 quadrature
        if boundary is not None:
            s = geo.scale() ** 2 / (3 * d)
            near = abs(k(*src, *src, s))
            for b in geo.boundary_points():
                budget.check()
                if boundary == "dirichlet":
                    ty.put("boundary", rel(k(*b, *src, s), 0, near))
                else:

                    def fb(*a: Any, src: tuple[Any, ...] = src, s: Any = s) -> Any:
                        return k(*a, *src, s)

                    ty.put("boundary", rel(_partial(fb, b, n - 1, 1), 0, near / geo.scale()))
        s = geo.scale() ** 2 / (2 * d)
        for off in geo.offsets():
            q = tuple(src[i] + off[i] for i in range(n))
            if geo.inside(q):
                ty.put("reciprocity", rel(k(*q, *src, s), k(*src, *q, s)))


def check_wave(
    prop: Proposal,
    c: Any,
    kappa: Any,
    vals_subs: dict[sp.Symbol, sp.Expr],
    budget: _Budget,
    ty: Tally,
) -> None:
    assert prop.amplitude is not None and prop.arg is not None  # noqa: S101
    amp = lambdify_mp([R, SS], prop.amplitude.xreplace(vals_subs))
    arg = lambdify_mp([R, SS], prop.arg.xreplace(vals_subs))
    n = prop.n

    def weight(k: Any, r: Any) -> Any:
        if n == 1:
            return 2 * mpmath.cos(k * r)
        if n == 2:
            return 2 * mpmath.pi * r * mpmath.besselj(0, k * r)
        return 4 * mpmath.pi * r * mpmath.sin(k * r) / k

    def root(s: Any) -> Any:
        return mpmath.findroot(lambda r: arg(r, s), (mpmath.mpf(0), mpmath.mpf(1)), solver="secant")

    kappa = mpmath.mpf(str(kappa))
    for k in (mpmath.mpf("0.7"), mpmath.mpf("1.9")):
        budget.check()
        ode = mpmath.odefun(
            lambda _t, y, k=k: [y[1], -(c**2) * k**2 * y[0]], 0, [0, prop.sigma * kappa]
        )
        for s in (mpmath.mpf("0.4") / c, mpmath.mpf("1.3") / c):
            budget.check()
            r0 = root(s)
            if not (r0 > 0 and arg(r0 / 2, s) > 0 and arg(2 * r0, s) < 0):
                ty.put("cone", mpmath.mpf(1))
                continue
            if prop.wave_kind == "step":
                gk = mpmath.quad(lambda r, s=s, k=k: amp(r, s) * weight(k, r), [0, r0])
            else:
                slope = abs(mpmath.diff(lambda r, s=s: arg(r, s), r0))
                gk = amp(r0, s) * weight(k, r0) / slope
            ty.put("fourier", rel(gk, ode(s)[0], abs(prop.sigma * kappa) * s))
    for s in (mpmath.mpf("-0.5") / c, mpmath.mpf("-2") / c):
        r0 = root(s)
        if prop.wave_kind == "step":
            ty.put("causal", mpmath.mpf(1) if arg(mpmath.mpf(0), s) >= 0 else mpmath.mpf(0))
        else:
            ty.put("causal", mpmath.mpf(1) if r0 >= 0 else mpmath.mpf(0))


# --- assembly --------------------------------------------------------------------------------------------------
def _check_rows(ty: Tally, names: dict[str, str]) -> tuple[bool, list[FieldToolCheck]]:
    checks = []
    ok = True
    for key, label in names.items():
        worst = ty.get(key)
        passed = bool(worst <= (TOL_FD if key in {"harmonic", "residual"} else TOL))
        ok = ok and passed
        # The flux is a sum at mpmath's default precision: below ROUND_OFF its digits are platform noise.
        checks.append(
            FieldToolCheck(
                name=f"{label} ({worst_label(worst, round_off=key == 'flux')})", passed=passed
            )
        )
    return ok, checks


def _printed_heat(prop: Proposal) -> sp.Expr:
    return sp.Heaviside(T - TAU) * prop.aux.xreplace({SS: T - TAU})


def _definition_rows(prop: Proposal) -> list[FieldToolRow]:
    rows = []
    labels = {R: "r = |x - xi|", R1: "r_1: the distance to the image point", RHO: "rho = |xi|"}
    for sym, expr in prop.defs.items():
        rows.append(FieldToolRow(label=labels[sym], latex=f"{to_latex(sym)} = {to_latex(expr)}"))
    return rows


def convention_text(data: PdeInput) -> str:
    n = data.dimension
    src = "\\delta(\\mathbf{x} - \\boldsymbol{\\xi})" if n and n > 1 else "\\delta(x - \\xi)"
    pre = "-" if data.sign == "minus_delta" else ""
    if data.equation == "laplace":
        return f"\\nabla^2 G = {pre}{src}"
    if data.equation == "heat":
        return f"(\\partial_t - D \\nabla^2) G = {pre}{src}\\,\\delta(t - \\tau)"
    op = (
        "(\\partial_t^2 - c^2 \\nabla^2)"
        if data.wave_operator == "d_tt_minus_c2_laplacian"
        else "(c^{-2}\\partial_t^2 - \\nabla^2)"
    )
    return f"{op} G = {pre}{src}\\,\\delta(t - \\tau),\\ G = 0 \\text{{ for }} t < \\tau"


def green(data: PdeInput, p: Params, limits: Limits, budget: _Budget) -> PdeResult:
    prop = propose(data, p)
    return verify(data, prop, p, budget)


def verify(data: PdeInput, prop: Proposal, p: Params, budget: _Budget) -> PdeResult:
    # The targets of every check (the sign of the source, the factor of the wave operator) come from the user's
    # convention, never from the proposal being checked.
    target_kappa = (
        p.exprs["wave_speed"] ** 2
        if data.equation == "wave" and data.wave_operator == "c2inv_d_tt_minus_laplacian"
        else sp.Integer(1)
    )
    prop = replace(prop, sigma=1 if data.sign == "delta" else -1, kappa=target_kappa)
    n = prop.n
    xs, ss = list(X[:n]), list(S[:n])
    ty = Tally()
    names: dict[str, str]
    sigma = prop.sigma
    measured: list[str] = []
    for vals in p.samples(budget):
        num = p.numeric(vals)
        sub = p.subs(vals)
        geo = Geometry(n, prop.domain, num.get("length"), num.get("height"), num.get("radius"))
        if prop.equation == "wave":
            check_wave(prop, num["wave_speed"], sp.N(prop.kappa.xreplace(sub), 40), sub, budget, ty)
            continue
        if prop.term is None:
            expr = prop.coords().xreplace(sub)
            if prop.equation == "laplace":
                g = lambdify_mp([*xs, *ss], expr)
                check_laplace_closed(g, geo, sigma, prop.boundary, budget, ty)
            else:
                k = lambdify_mp([*xs, *ss, SS], expr)
                k_np = lambdify_np([*xs, *ss, SS], expr)
                check_heat_closed(
                    k, k_np, geo, num["diffusivity"], sigma, prop.boundary, budget, ty
                )
        else:
            measured += _check_series(prop, data, geo, num, sub, budget, ty)
    if prop.equation == "wave":
        names = {
            "fourier": "the spatial Fourier transform of G (radial quadrature, or the delta paired with "
            "the test function) solves y'' + c^2 k^2 y = 0 with y(0) = 0 and y'(0+) set by the operator "
            "(an independent ODE integration)",
            "cone": "the support of G is the forward light cone r <= c (t - tau)",
            "causal": "G = 0 for t < tau",
        }
    elif prop.term is not None:
        names = _series_names(prop)
    elif prop.equation == "laplace":
        names = {
            "harmonic": "lap G = 0 away from the source (finite differences)",
            "flux": "the flux of grad G around the source equals the stated sign"
            if n > 1
            else "the jump of dG/dx at x = xi equals the stated sign",
            "reciprocity": "G(x, xi) = G(xi, x)",
        }
        if prop.boundary is not None:
            names["boundary"] = f"the {prop.boundary} condition at sampled boundary points"
        if prop.domain in {"free", "half"} and n == 3:
            names["infinity"] = "G -> 0 as |x| -> infinity"
        if prop.domain == "free" and n == 2:
            names["additive"] = "the additive convention: G = 0 at unit distance"
        if prop.domain == "free" and n == 1:
            names["additive"] = "the additive convention: G(xi, xi) = 0 and G even about xi"
    else:
        names = {
            "residual": "G_t - D lap G = 0 for t > tau (finite differences)",
            "mass": "the integral of G over the domain equals the stated sign"
            + (" at a short time" if prop.boundary == "dirichlet" else " (conserved)")
            + " (Gauss-Legendre quadrature)",
            "reciprocity": "G(x, xi; t) = G(xi, x; t)",
        }
        if prop.boundary is not None:
            names["boundary"] = f"the {prop.boundary} condition at sampled boundary points"
    ok, checks = _check_rows(ty, names)
    if prop.equation == "heat" and prop.term is None:
        causal = _printed_heat(prop).xreplace({T: sp.Integer(0), TAU: sp.Integer(1)}) == 0
        checks.append(
            FieldToolCheck(name="G = 0 for t < tau (the printed step factor)", passed=causal)
        )
        ok = ok and causal
    if not ok:
        failed = [c.name for c in checks if not c.passed]
        return PdeResult(
            status=Status.NOT_VERIFIED,
            reason="check_failed",
            message="The proposed Green's function failed an independent numerical check, so nothing is shown: "
            + "; ".join(failed[:3]),
            checks=list(checks),
        )
    return _assemble(data, prop, checks, measured)


def _series_names(prop: Proposal) -> dict[str, str]:
    if prop.equation == "heat":
        return {
            "residual": "the image-sum reference satisfies G_t - D lap G = 0 (finite differences)",
            "mass": "the reference integrates to the stated sign"
            + (" at a short time" if prop.boundary == "dirichlet" else " (conserved)"),
            "boundary": f"the reference satisfies the {prop.boundary} condition at both ends",
            "reciprocity": "the reference is symmetric in x and xi",
            "series": "the eigenfunction series (60 terms) agrees with the reference at t - tau = 0.05, 0.3 and "
            "1 L^2/D",
        }
    if prop.domain == "interval":
        return {
            "harmonic": "the closed-form reference has d^2 G/dx^2 = 0 off the source",
            "flux": "the reference's dG/dx jumps by the stated sign at x = xi",
            "boundary": "the reference vanishes at both ends",
            "reciprocity": "the reference is symmetric in x and xi",
            "projection": "the truncated series has the reference's sine coefficients (quadrature, modes up "
            "to 4)",
        }
    return {
        "weak": "int G lap(psi) = (sign) psi(xi) for psi = sin(p pi x/a) sin(q pi y/b), p, q up to 3 "
        "(Gauss-Legendre quadrature of the truncated series)",
        "boundary": "the truncated series vanishes on the four sides",
        "reciprocity": "G(x, xi) = G(xi, x)",
    }


def _series_sum(term: Callable[..., Any], count: int, *args: Any) -> Any:
    return mpmath.fsum(term(j, *args) for j in range(1, count + 1))


def _check_series(
    prop: Proposal,
    data: PdeInput,
    geo: Geometry,
    num: dict[str, Any],
    sub: dict[sp.Symbol, sp.Expr],
    budget: _Budget,
    ty: Tally,
) -> list[str]:
    assert prop.term is not None and data.terms is not None  # noqa: S101
    count = data.terms
    measured: list[str] = []
    x, xi = X[0], S[0]
    if prop.equation == "heat":
        assert prop.reference is not None  # noqa: S101
        d, length = num["diffusivity"], num["length"]
        ref_expr = prop.reference.xreplace(sub)
        k = lambdify_mp([x, xi, SS], ref_expr)
        k_np = lambdify_np([x, xi, SS], ref_expr)
        check_heat_closed(k, k_np, geo, d, prop.sigma, prop.boundary, budget, ty)
        term = lambdify_mp([N_INDEX, x, xi, SS], prop.term.xreplace(sub))
        const = mpmath.mpf(str(sp.N(prop.constant.xreplace(sub), 40)))
        for src in geo.sources():
            for frac in ("0.05", "0.3", "1"):
                budget.check()
                s = mpmath.mpf(frac) * length**2 / d
                xs_ = [length * mpmath.mpf(q) for q in ("0.1", "0.33", "0.5", "0.81")]
                refs = [k(q, src[0], s) for q in xs_]
                scale = max(abs(v) for v in refs)
                for q, rv in zip(xs_, refs, strict=True):
                    ty.put("series", rel(const + _series_sum(term, 60, q, src[0], s), rv, scale))
            for frac in ("0.01", "0.05", "0.3"):
                s = mpmath.mpf(frac) * length**2 / d
                err = max(
                    abs(const + _series_sum(term, count, q, src[0], s) - k(q, src[0], s))
                    for q in [length * mpmath.mpf(j) / 20 for j in range(1, 20)]
                )
                measured.append(
                    f"{count} terms, xi = {mpmath.nstr(src[0] / length, 2)} L, t - tau = {frac} L^2/D: "
                    f"max |error| on a 19-point grid = {mpmath.nstr(err, 3)}"
                )
        return measured
    if prop.domain == "interval":
        assert prop.reference is not None  # noqa: S101
        length = num["length"]
        ref = lambdify_mp([x, xi], prop.reference.xreplace(sub))

        def ref_mp(a: Any, b: Any) -> Any:
            return ref(a, b)

        check_laplace_closed(ref_mp, geo, prop.sigma, None, budget, ty)
        for src in geo.sources():
            size = abs(ref(src[0], src[0]))
            ty.put(
                "boundary", rel(abs(ref(mpmath.mpf(0), src[0])) + abs(ref(length, src[0])), 0, size)
            )
        term = lambdify_mp([N_INDEX, x, xi], prop.term.xreplace(sub))
        term_np = lambdify_np([N_INDEX, x, xi], prop.term.xreplace(sub))
        nodes, weights = gauss_legendre(0.0, float(length), 16, 64)
        modes = np.arange(1, count + 1)[:, None]
        for src in geo.sources():
            series_np = np.sum(term_np(modes, nodes[None, :], float(src[0])), axis=0)
            for pmode in range(1, min(count, 4) + 1):
                budget.check()

                def mode(q: Any, pmode: int = pmode) -> Any:
                    return mpmath.sin(pmode * mpmath.pi * q / length)

                a_ref = mpmath.quad(lambda q, s0=src[0]: ref(q, s0) * mode(q), [0, src[0], length])
                a_ser = float(
                    np.sum(series_np * np.sin(pmode * np.pi * nodes / float(length)) * weights)
                )
                ty.put(
                    "projection", rel(mpmath.mpf(a_ser), a_ref, abs(ref(src[0], src[0])) * length)
                )
            err = max(
                abs(_series_sum(term, count, q, src[0]) - ref(q, src[0]))
                for q in [length * mpmath.mpf(j) / 20 for j in range(1, 20)]
            )
            measured.append(
                f"{count} terms, xi = {mpmath.nstr(src[0] / length, 2)} L: max |error| against the closed form "
                f"on a 19-point grid = {mpmath.nstr(err, 3)}"
            )
        return measured
    # rectangle: weak form against sine test functions
    a, b = float(num["length"]), float(num["height"])
    count = min(count, MAX_RECT_TERMS)
    term_np = lambdify_np([M_INDEX, N_INDEX, X[0], S[0], X[1], S[1]], prop.term.xreplace(sub))
    gx, wx = gauss_legendre(0.0, a, 4, 32)
    gy, wy = gauss_legendre(0.0, b, 4, 32)
    mm = np.arange(1, count + 1)[:, None, None, None]
    nn = np.arange(1, count + 1)[None, :, None, None]
    for src in geo.sources():
        budget.check()
        s0, s1 = float(src[0]), float(src[1])
        grid = np.sum(
            term_np(mm, nn, gx[None, None, :, None], s0, gy[None, None, None, :], s1), axis=(0, 1)
        )
        size = float(np.max(np.abs(grid)))
        for pp in range(1, min(count, 3) + 1):
            for qq in range(1, min(count, 3) + 1):
                psi_x = np.sin(pp * np.pi * gx / a)
                psi_y = np.sin(qq * np.pi * gy / b)
                lap_psi = -((pp * np.pi / a) ** 2 + (qq * np.pi / b) ** 2) * np.outer(psi_x, psi_y)
                weak = float(np.sum(grid * lap_psi * np.outer(wx, wy)))
                target = prop.sigma * np.sin(pp * np.pi * s0 / a) * np.sin(qq * np.pi * s1 / b)
                ty.put("weak", mpmath.mpf(abs(weak - target)) / 10)
        edge = [(0.0, 0.3 * b), (a, 0.6 * b), (0.4 * a, 0.0), (0.7 * a, b)]
        for ex, ey in edge:
            val = float(np.sum(term_np(mm[:, :, 0, 0], nn[:, :, 0, 0], ex, s0, ey, s1)))
            ty.put("boundary", mpmath.mpf(abs(val) / max(size, 1e-300)))
        for px, py in ((0.2 * a, 0.7 * b), (0.85 * a, 0.15 * b)):
            g1 = float(np.sum(term_np(mm[:, :, 0, 0], nn[:, :, 0, 0], px, s0, py, s1)))
            g2 = float(np.sum(term_np(mm[:, :, 0, 0], nn[:, :, 0, 0], s0, px, s1, py)))
            ty.put("reciprocity", rel(mpmath.mpf(g1), mpmath.mpf(g2)) / 1000)
        bx = gx * (a - gx)
        by = gy * (b - gy)
        lap_bubble = -2 * np.outer(np.ones_like(gx), by) - 2 * np.outer(bx, np.ones_like(gy))
        weak = float(np.sum(grid * lap_bubble * np.outer(wx, wy)))
        target = prop.sigma * s0 * (a - s0) * s1 * (b - s1)
        measured.append(
            f"{count} x {count} terms, source at ({s0 / a:.2f} a, {s1 / b:.2f} b): weak-form residual with the "
            f"bubble psi = x(a-x) y(b-y), |int G lap psi - (sign) psi(xi)| = {abs(weak - target):.3g} "
            f"(relative {abs(weak - target) / max(abs(target), 1e-300):.3g})"
        )
    return measured


def _assemble(
    data: PdeInput, prop: Proposal, checks: list[FieldToolCheck], measured: list[str]
) -> PdeResult:
    rows: list[FieldToolRow] = []
    conv = convention_text(data)
    if prop.equation == "wave":
        assert prop.amplitude is not None and prop.arg is not None  # noqa: S101
        dist = sp.DiracDelta if prop.wave_kind == "shell" else sp.Heaviside
        printed = (prop.amplitude * dist(prop.arg)).xreplace({SS: T - TAU})
        rows.append(FieldToolRow(label="G (retarded)", latex=f"G = {to_latex(printed)}"))
        rows += _definition_rows(prop)
    elif prop.term is not None:
        n_sym = N_INDEX
        if prop.domain == "rectangle":
            series = sp.Sum(prop.term, (M_INDEX, 1, sp.oo), (N_INDEX, 1, sp.oo))
            trunc = f"truncated at m, n <= {min(data.terms or 0, MAX_RECT_TERMS)}"
        else:
            term = prop.term.xreplace({SS: T - TAU})
            series = prop.constant + sp.Sum(term, (n_sym, 1, sp.oo))
            trunc = f"truncated at n <= {data.terms}"
        pre = "\\theta(t - \\tau)\\," if prop.equation == "heat" else ""
        rows.append(
            FieldToolRow(
                label=f"G as an eigenfunction expansion ({trunc} for the measured error)",
                latex=f"G = {pre}{to_latex(series)}",
            )
        )
        if prop.reference is not None and prop.equation == "laplace":
            rows.append(
                FieldToolRow(
                    label="Closed form (the reference)", latex=f"G = {to_latex(prop.reference)}"
                )
            )
        if prop.reference is not None and prop.equation == "heat":
            sgn = "-" if prop.boundary == "dirichlet" else "+"
            k = heat_kernel(1, prop.sigma, sp.Symbol("u"), sp.Symbol("D"), T - TAU)
            rows.append(
                FieldToolRow(
                    label="Method of images (the reference; K is the free heat kernel with the stated sign)",
                    latex=f"G = \\theta(t-\\tau)\\sum_{{j=-\\infty}}^{{\\infty}}\\left[K(x - \\xi + 2jL) {sgn} "
                    f"K(x + \\xi + 2jL)\\right],\\quad K(u) = {to_latex(k)}",
                )
            )
    else:
        printed = _printed_heat(prop) if prop.equation == "heat" else prop.aux
        rows.append(FieldToolRow(label="G", latex=f"G = {to_latex(printed)}"))
        rows += _definition_rows(prop)
    notes = [
        "Checked numerically (evidence, not a proof): the form was chosen from a textbook catalogue and accepted "
        "only after the checks below, which evaluate the printed formula.",
        *prop.notes,
    ]
    if prop.equation == "laplace" and prop.domain in {"free"} and prop.n < 3:
        notes.append(
            "In 1D and 2D the free-space Green's function is fixed only up to an additive constant (1D: and a "
            "linear term); the convention used is G(xi, xi) = 0 (1D) or G = 0 at unit distance (2D)."
        )
    if (
        prop.equation == "laplace"
        and prop.domain == "half"
        and prop.boundary == "neumann"
        and prop.n < 3
    ):
        notes.append("With Neumann conditions G is fixed only up to an additive constant.")
    if prop.equation == "heat" and prop.term is None:
        notes.append("theta is the Heaviside step: G = 0 for t < tau.")
    return PdeResult(
        status=Status.OK,
        message="The Green's function passed the independent numerical checks (checked numerically, not proved).",
        rows=rows,
        checks=list(checks),
        conditions=notes,
        convention=conv,
        result_latex=rows[0].latex,
        measured=measured,
    )


def require_green(data: PdeInput, assumptions: dict[str, list[str]], limits: Limits) -> Params:
    """Read what the green action needs; refuse any missing choice."""
    missing = [
        (f, r)
        for f, r in (
            ("equation", "equation_missing"),
            ("dimension", "dimension_missing"),
            ("domain", "domain_missing"),
            ("sign", "convention_missing"),
        )
        if getattr(data, f) is None
    ]
    if missing:
        f, r = missing[0]
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            r,
            f"`{f}` is yours to choose (" + _CHOICES[f] + "): there is no default.",
        )
    if data.equation == "wave" and data.wave_operator is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "`wave_operator` is yours to choose: d^2/dt^2 - c^2 lap or c^{-2} d^2/dt^2 - lap (they differ by a "
            "factor c^2 in G).",
        )
    if data.domain != "free" and data.boundary is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "boundary_missing",
            "`boundary` (dirichlet or neumann) is yours to choose for a bounded or half domain.",
        )
    if data.domain in {"interval", "rectangle"} and data.terms is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "terms_missing",
            "An eigenfunction expansion needs the number of terms (`terms`) you want measured: there is no "
            "default.",
        )
    p = Params()
    fmt = data.format
    if data.equation == "heat":
        p.add(
            "diffusivity",
            read_positive(
                data.diffusivity, "diffusivity", fmt, assumptions, limits, "The diffusivity D"
            ),
        )
    if data.equation == "wave":
        p.add(
            "wave_speed",
            read_positive(
                data.wave_speed, "wave_speed", fmt, assumptions, limits, "The wave speed c"
            ),
        )
    if data.domain in {"interval", "rectangle"}:
        p.add(
            "length", read_positive(data.length, "length", fmt, assumptions, limits, "The length")
        )
    if data.domain == "rectangle":
        p.add(
            "height", read_positive(data.height, "height", fmt, assumptions, limits, "The height")
        )
    if data.domain == "ball":
        p.add(
            "radius", read_positive(data.radius, "radius", fmt, assumptions, limits, "The radius")
        )
    return p


_CHOICES = {
    "equation": "heat, wave or laplace",
    "dimension": "1, 2 or 3",
    "domain": "free, half, interval, rectangle or ball",
    "sign": "L G = delta or L G = -delta",
}
