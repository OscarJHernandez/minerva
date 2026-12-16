"""Laurent coefficients of f in an annulus r1 < |z - c| < r2 that the USER gives (centre, both radii, index range).

SymPy only PROPOSES exact coefficients, region by region: a rational function by partial fractions (a pole inside the
inner circle expands in powers of 1/(z - c), one outside the outer circle in powers of z - c), and a function that is
singular only at the centre (r1 = 0) or only inside the inner circle (r2 = infinity) by its series about the centre
or about infinity. `sympy.series` about c is never used for any other annulus: it gives the expansion of the
punctured disk, the wrong one.

A coefficient is shown only if an independent route agrees: a_n = (1 / 2 pi i) oint f (z - c)^(-n-1) dz by the
trapezoid rule on a circle (exponentially accurate for a function analytic near the circle), at two radii inside the
annulus and at two precisions with different numbers of points, which must give one value (a Laurent coefficient does
not depend on the radius). Exact candidates are compared with it to round-off; one that disagrees is dropped and the
quadrature values are shown, labelled numerical. Three further checks: the partial sums of the series at sample points
of the annulus approach f as the truncation grows (a measurement, never a bound), and a_{-1} is the sum of the
residues inside the inner circle (each from a small-circle integral).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mpmath as mp
import sympy as sp

from ..clock import TimeUp, stop_at
from ..latexprint import to_latex
from ..models import Limits, Status
from .core import (
    Refusal,
    Setup,
    _expr,
    cut_rays,
    read_function,
    real_number,
    require_analytic,
    singular_points,
)
from .models import ComplexPlaneInput, ComplexPlaneResult, LaurentCheck, LaurentTerm, SingularPoint
from .residues import exact_point, local_scale, residue_at, tidy

LOW = (30, 512)  # (digits, points on the circle)
HIGH = (50, 1024)
TOL = mp.mpf(10) ** -18  # relative to the size of f on the circle and of the radius power
N_RECON = 32
MAX_SPAN = 64
FRACTIONS = (mp.mpf("0.38"), mp.mpf("0.62"))
OFFSET = mp.mpf("0.1234")  # the circle's first point, so no point sits on the real axis
INFINITY_WORDS = {"oo", "inf", "infinity", "\\infty", "∞", "+oo", "+inf", "+infinity"}
EXACT_DIGITS = 45

Coef = Callable[[int], sp.Expr]


def _bad(reason: Any, message: str, status: Status = Status.PARSE_ERROR) -> Refusal:
    return Refusal(status, reason, message)


@dataclass
class Annulus:
    c: complex
    c_exact: sp.Expr
    c_mp: Any
    r1: Any  # mpf
    r1_exact: sp.Expr
    r2: Any | None  # None: no outer circle
    r2_exact: sp.Expr | None

    @property
    def text(self) -> str:
        outer = "\\infty" if self.r2 is None else to_latex(self.r2_exact)
        return f"{to_latex(self.r1_exact)} < |z - ({to_latex(self.c_exact)})| < {outer}"


def _read_annulus(data: ComplexPlaneInput, limits: Limits) -> tuple[Annulus, int, int]:
    if data.center is None or data.r_inner is None or data.r_outer is None:
        raise _bad(
            "annulus_missing",
            "give the centre c and both radii r1 < |z - c| < r2 (r1 may be 0, r2 may be infinity): "
            "they are yours to choose",
        )
    if data.n_min is None or data.n_max is None:
        raise _bad(
            "index_range_invalid",
            "give the range of indices n_min and n_max of the coefficients wanted",
        )
    if data.n_min > data.n_max or data.n_max - data.n_min + 1 > MAX_SPAN:
        raise _bad(
            "index_range_invalid",
            f"n_min must not exceed n_max and at most {MAX_SPAN} coefficients can be asked for at once",
        )
    c, c_exact = exact_point(data.center, limits)
    with mp.workdps(60):
        z = sp.N(c_exact, 60)
        c_mp = mp.mpc(mp.mpf(str(sp.re(z))), mp.mpf(str(sp.im(z))))
    r1 = real_number(str(data.r_inner), limits, "the inner radius", "annulus_invalid")
    r1_exact = _expr(str(data.r_inner), limits, "the inner radius", "annulus_invalid")
    outer_text = str(data.r_outer).strip()
    if outer_text.lower() in INFINITY_WORDS:
        r2, r2_exact = None, None
    else:
        r2 = real_number(outer_text, limits, "the outer radius", "annulus_invalid")
        r2_exact = _expr(outer_text, limits, "the outer radius", "annulus_invalid")
    if r1 < 0 or (r2 is not None and not r2 > r1) or (r2 is not None and r2 <= 0):
        raise _bad("annulus_invalid", "the radii must satisfy 0 <= r1 < r2 (r2 may be infinity)")
    return Annulus(c, c_exact, c_mp, r1, r1_exact, r2, r2_exact), data.n_min, data.n_max


def _sign(difference: sp.Expr) -> int:
    value = sp.N(difference, 60)
    if abs(value) < sp.Float(10) ** -40:
        return 0
    return 1 if value > 0 else -1


def _in_annulus(ann: Annulus, point_exact: sp.Expr) -> bool:
    d = sp.Abs(point_exact - ann.c_exact)
    if _sign(d - ann.r1_exact) <= 0:
        return False
    return ann.r2_exact is None or _sign(d - ann.r2_exact) < 0


# ------------------------------------------------------------------------------------- the user's annulus


def check_annulus(setup: Setup, ann: Annulus, limits: Limits) -> tuple[list[Any], list[str]]:
    """Refuse a singular point or a branch cut inside the annulus; return the confirmed singular points."""
    if setup.branched:
        rays, other = cut_rays(setup)
        if other:
            raise Refusal(
                Status.UNSUPPORTED,
                "multivalued_function",
                "a branched part of the function has a cut that is not a ray from a point: it is not tracked, "
                "so an annulus cannot be certified free of it",
            )
        for z0, direction, key, _node in rays:
            v = ann.c - z0
            t = max(0.0, (direction.conjugate() * v).real / abs(direction) ** 2)
            dmin = abs(z0 + t * direction - ann.c)
            if ann.r2 is None or dmin < float(ann.r2) * (1 - 1e-12):
                raise Refusal(
                    Status.UNSUPPORTED,
                    "crosses_branch_cut",
                    f"the cut of a {key} starting at {z0.real:.6g}{z0.imag:+.6g}i crosses the annulus, so f is not "
                    "single-valued on it and has no Laurent series there (log, sqrt and fractional powers are "
                    "branched; choose an annulus the cut does not reach, or another function)",
                )
    half = 1.0e8 if ann.r2 is None else 1.5 * float(ann.r2)
    box = (ann.c.real - half, ann.c.real + half, ann.c.imag - half, ann.c.imag + half)
    found, complete, notes = singular_points(
        setup, box, zeros=False, deadline=time.monotonic() + 0.4 * limits.timeout_seconds
    )
    if not complete:
        raise Refusal(
            Status.NOT_VERIFIED,
            "singularities_unresolved",
            "the singular points of f could not all be listed, so the annulus cannot be certified free of them",
        )
    for f in found:
        if f.point.kind in ("pole", "essential", "branch_point") and _in_annulus(ann, f.exact):
            what = {"pole": "a pole", "essential": "an essential singularity"}.get(
                f.point.kind, "a branch point"
            )
            at = f"{f.z.real:.6g}{f.z.imag:+.6g}i"
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "singularity_in_annulus",
                f"{what} of f at z = {at} (|z - c| = {abs(f.z - ann.c):.6g}) lies inside the annulus, so f is not "
                "analytic there and has no single Laurent series on it: choose r1 and r2 so that no singular point "
                "has r1 < |z - c| < r2",
            )
    return found, notes


# ------------------------------------------------------------------------------------- quadrature route


def radii_for(ann: Annulus) -> tuple[Any, Any]:
    if ann.r2 is not None:
        gap = ann.r2 - ann.r1
        return ann.r1 + FRACTIONS[0] * gap, ann.r1 + FRACTIONS[1] * gap
    if ann.r1 > 0:
        return mp.mpf("1.5") * ann.r1, mp.mpf("2.5") * ann.r1
    return mp.mpf(1), mp.mpf("1.7")


@dataclass
class CircleSet:
    """The trapezoid sums for one radius, precision and number of points: f at the points, and a_n on request."""

    radius: Any
    dps: int
    points: int
    values: list[Any]
    peak: Any

    def coefficient(self, n: int) -> Any:
        with mp.workdps(self.dps):
            m = self.points
            table = _roots(m, self.dps)
            total = mp.mpc(0)
            for k, v in enumerate(self.values):
                total += v * table[(n * k) % m]
            return total / m * self.radius ** (-n) * mp.expj(-n * OFFSET)


_ROOTS: dict[tuple[int, int], list[Any]] = {}


def _roots(m: int, dps: int) -> list[Any]:
    key = (m, dps)
    if key not in _ROOTS:
        with mp.workdps(dps):
            _ROOTS[key] = [mp.expj(-2 * mp.pi * j / m) for j in range(m)]
    return _ROOTS[key]


def sample_circle(setup: Setup, ann: Annulus, radius: Any, dps: int, points: int) -> CircleSet:
    values: list[Any] = []
    peak = mp.mpf(0)
    with mp.workdps(dps):
        c = mp.mpc(ann.c_mp)
        for k in range(points):
            z = c + radius * mp.expj(OFFSET + 2 * mp.pi * k / points)
            try:
                v = mp.mpc(setup.fn(z))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
                raise Refusal(
                    Status.NOT_VERIFIED,
                    "quadrature_unreliable",
                    "f is not defined at a point of the circle used to check the coefficients",
                ) from exc
            if not (mp.isfinite(v.real) and mp.isfinite(v.imag)):
                raise Refusal(
                    Status.NOT_VERIFIED,
                    "quadrature_unreliable",
                    "f is infinite at a point of the circle used to check the coefficients",
                )
            values.append(v)
            peak = max(peak, abs(v))
    return CircleSet(mp.mpf(radius), dps, points, values, peak)


class Quadrature:
    """a_n from four circles (two radii x two precisions); the coefficients must be one number."""

    def __init__(self, setup: Setup, ann: Annulus) -> None:
        rho1, rho2 = radii_for(ann)
        self.radii = (rho1, rho2)
        self.sets = [
            sample_circle(setup, ann, rho1, *LOW),
            sample_circle(setup, ann, rho2, *LOW),
            sample_circle(setup, ann, rho1, *HIGH),
            sample_circle(setup, ann, rho2, *HIGH),
        ]
        self._cache: dict[int, tuple[Any, Any]] = {}

    def tolerance(self, n: int) -> Any:
        peak = max(s.peak for s in self.sets)
        return TOL * peak * max(r ** (-n) for r in self.radii)

    def value(self, n: int) -> tuple[Any, Any]:
        """(the value at the first radius at the higher precision, the worst disagreement among the four)."""
        if n not in self._cache:
            vals = [s.coefficient(n) for s in self.sets]
            ref = vals[2]
            with mp.workdps(50):
                gap = max(abs(v - ref) for v in vals)
            self._cache[n] = (ref, gap)
        return self._cache[n]

    def consistent(self, n: int) -> bool:
        return bool(self.value(n)[1] <= self.tolerance(n))

    def agrees(self, claimed: dict[int, Any]) -> dict[int, bool]:
        """Does each claimed coefficient equal the quadrature value (and is that value radius independent)?"""
        out: dict[int, bool] = {}
        for n, c in claimed.items():
            ref, gap = self.value(n)
            with mp.workdps(50):
                diff = abs(mp.mpc(c) - ref)
            out[n] = bool(gap <= self.tolerance(n) and diff <= 2 * self.tolerance(n))
        return out


# ------------------------------------------------------------------------------------- exact proposals


def _number(expr: sp.Expr) -> Any:
    with mp.workdps(60):
        z = sp.N(expr, 55)
        return mp.mpc(mp.mpf(str(sp.re(z))), mp.mpf(str(sp.im(z))))


def _rational_route(setup: Setup, ann: Annulus, deadline: float) -> Coef | None:
    """Partial fractions about c; a pole inside the inner circle (|p| <= r1) expands in 1/(z - c), one outside
    (|p| >= r2) in z - c."""
    w = sp.Symbol("w")
    try:
        f = sp.together(setup.expr.subs(setup.var, ann.c_exact + w))
        if not f.is_rational_function(w):
            return None
        num, den = sp.fraction(f)
        num, den = sp.expand(num), sp.expand(den)
        if den.has(sp.zoo, sp.nan) or (sp.Poly(den, w).degree() < 1 and den.has(w)):
            return None
        pden = sp.Poly(den, w)
        roots = sp.roots(pden)
        if sum(roots.values()) != pden.degree():
            return None
        quotient, rest = sp.div(sp.Poly(num, w), pden)
        f_proper = rest.as_expr() / den
        parts: list[tuple[sp.Expr, int, sp.Expr]] = []  # (pole, order k, coefficient A)
        for p, mult in roots.items():
            if time.monotonic() > deadline:
                return None
            g = sp.cancel(sp.together(f_proper * (w - p) ** mult))
            for j in range(mult):
                a = sp.simplify(sp.diff(g, w, j).subs(w, p) / sp.factorial(j))
                parts.append((p, mult - j, a))
    except Exception:
        return None
    polynomial = quotient.as_expr()
    inside: dict[sp.Expr, bool] = {}
    for p, _k, _a in parts:
        d = sp.Abs(p)
        if _sign(d - ann.r1_exact) <= 0:
            inside[p] = True
        elif ann.r2_exact is None or _sign(d - ann.r2_exact) >= 0:
            inside[p] = False
        else:
            return None  # a pole in the annulus: refused earlier, never expanded here

    def coefficient(n: int) -> sp.Expr:
        total: sp.Expr = polynomial.coeff(w, n) if n >= 0 else sp.Integer(0)
        for p, k, a in parts:
            if inside[p]:
                if n <= -k:
                    m = -n
                    total += a * sp.binomial(m - 1, k - 1) * p ** (m - k)
            elif n >= 0:
                total += a * (-1) ** k * sp.binomial(n + k - 1, k - 1) * p ** (-k - n)
        return sp.simplify(total)

    return coefficient


def _series_route(setup: Setup, ann: Annulus, hi: int, deadline: float) -> Coef | None:
    """The series about c when r1 = 0 (only c is singular in 0 < |z - c| < r2), or about infinity when r2 is
    infinite (everything singular is inside r1)."""
    w = sp.Symbol("w")
    order = max(hi, N_RECON) + 2
    try:
        if ann.r1 == 0:
            g = setup.expr.subs(setup.var, ann.c_exact + w)
            with stop_at(deadline):
                s = sp.series(g, w, 0, order).removeO()
            sign = 1
        elif ann.r2 is None:
            g = setup.expr.subs(setup.var, ann.c_exact + 1 / w)
            with stop_at(deadline):
                s = sp.series(g, w, 0, order).removeO()
            sign = -1
        else:
            return None
        s = sp.expand(s)
    except (TimeUp, NotImplementedError, ValueError, RecursionError, TypeError, AttributeError):
        return None
    if s.has(sp.Order, sp.log, sp.zoo, sp.nan, sp.oo) or s.free_symbols - {w}:
        return None
    table: dict[int, sp.Expr] = {}
    for term in sp.Add.make_args(s):
        coeff, power = term.as_independent(w)
        if power == 1:
            exponent: sp.Expr = sp.Integer(0)
        else:
            base, exponent = power.as_base_exp()
            if base != w or not exponent.is_Integer:
                return None
        n = int(exponent) * sign
        table[n] = table.get(n, sp.Integer(0)) + coeff
    top = order - 1

    def coefficient(n: int) -> sp.Expr:
        if (sign == 1 and n > top) or (sign == -1 and -n > top):
            raise KeyError(n)
        return sp.simplify(table.get(n, sp.Integer(0)))

    return coefficient


def propose_exact(setup: Setup, ann: Annulus, hi: int, deadline: float) -> Coef | None:
    return _rational_route(setup, ann, deadline) or _series_route(setup, ann, hi, deadline)


# ------------------------------------------------------------------------------------- the other checks


def reconstruction(
    setup: Setup, ann: Annulus, rho: tuple[Any, Any], coef: Callable[[int], Any]
) -> tuple[bool, list[float]]:
    """Partial sums of the series with |n| <= 8, 16, 32 at sample points of the annulus against f there."""
    rmid = (rho[0] + rho[1]) / 2
    errors: list[float] = []
    with mp.workdps(40):
        pts = [ann.c_mp + rmid * mp.expj(a) for a in (mp.mpf("0.7"), mp.mpf("2.3"), mp.mpf("4.1"))]
        exact = [mp.mpc(setup.fn(z)) for z in pts]
        cs = {n: mp.mpc(coef(n)) for n in range(-N_RECON, N_RECON + 1)}
        for top in (8, 16, 32):
            worst = mp.mpf(0)
            for z, fz in zip(pts, exact, strict=True):
                t = z - ann.c_mp
                s = sum((cs[n] * t**n for n in range(-top, top + 1)), mp.mpc(0))
                worst = max(worst, abs(s - fz) / max(1, abs(fz)))
            errors.append(float(worst))
    e8, e16, e32 = errors
    ok = e32 <= 1e-12 or (e32 < e8 and e16 <= e8 * (1 + 1e-9) and e32 <= e16 * (1 + 1e-9))
    return bool(ok), errors


def residue_check(
    setup: Setup, ann: Annulus, found: list[Any], a_minus1: Any, limits: Limits
) -> LaurentCheck:
    """a_{-1} against the sum of the residues of the singular points with |z - c| <= r1, each from a small circle."""
    inside = [
        f
        for f in found
        if f.point.kind in ("pole", "essential")
        and _sign(sp.Abs(f.exact - ann.c_exact) - ann.r1_exact) <= 0
    ]
    total = mp.mpc(0)
    deadline = time.monotonic() + 0.3 * limits.timeout_seconds
    for f in inside:
        try:
            r = residue_at(setup, f.z, f.exact, local_scale(setup, f.z), 0, deadline)
        except Refusal:
            return LaurentCheck(
                name="a_{-1} against the residues inside the inner circle: not run (a residue could not be formed)",
                passed=None,
            )
        if not r.verified:
            return LaurentCheck(
                name="a_{-1} against the residues inside the inner circle: not run (a residue was not confirmed)",
                passed=None,
            )
        total += mp.mpc(r.value)
    with mp.workdps(30):
        diff = abs(total - mp.mpc(a_minus1))
        ok = diff <= mp.mpf(10) ** -10 * max(1, abs(total))
    return LaurentCheck(
        name=(
            f"a_{{-1}} equals the sum of the residues of the {len(inside)} singular point(s) with |z - c| <= r1, "
            f"each from a small-circle integral (difference {float(diff):.1e})"
        ),
        passed=bool(ok),
    )


# ------------------------------------------------------------------------------------- the action


def _decimal(z: Any) -> str:
    z = mp.mpc(z)
    re, im = tidy(float(z.real), float(z.imag))
    if abs(im) < 1e-14 * max(1.0, abs(re)):
        return f"{re:.12g}"
    mag = "" if abs(abs(im) - 1) < 1e-12 else f"{abs(im):.12g} "
    if re == 0:
        return f"{'-' if im < 0 else ''}{mag}i"
    return f"{re:.12g} {'+' if im >= 0 else '-'} {mag}i"


def laurent_action(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    setup = read_function(data, limits)
    require_analytic(setup, data)
    ann, lo, hi = _read_annulus(data, limits)
    started = time.monotonic()
    found, notes = check_annulus(setup, ann, limits)
    quad = Quadrature(setup, ann)
    wanted = list(range(lo, hi + 1))
    bad = [n for n in wanted if not quad.consistent(n)]
    if bad:
        return ComplexPlaneResult(
            status=Status.NOT_VERIFIED,
            reason="quadrature_unreliable",
            message=(
                "the circle integrals at two radii and two precisions do not agree for the index "
                f"n = {bad[0]}: another singular point may lie in the annulus, or the annulus is too thin for "
                "the quadrature, so no coefficient is shown"
            ),
            action="laurent",
            expression_latex=setup.latex,
        )
    checks: list[LaurentCheck] = [
        LaurentCheck(
            name="each coefficient is the same at two radii in the annulus and at two precisions "
            f"({LOW[0]} digits, {LOW[1]} points; {HIGH[0]} digits, {HIGH[1]} points): worst difference "
            f"{float(max(quad.value(n)[1] for n in wanted)):.1e}",
            passed=True,
        )
    ]
    deadline = started + 0.6 * limits.timeout_seconds
    exact = propose_exact(setup, ann, hi, deadline)
    claimed: dict[int, sp.Expr] = {}
    kind = "numerical"
    if exact is not None:
        try:
            claimed = {n: exact(n) for n in wanted}
            numbers = {n: _number(v) for n, v in claimed.items()}
            agree = quad.agrees(numbers)
            if all(agree.values()):
                recon_ok, _ = reconstruction(setup, ann, quad.radii, lambda n: _number(exact(n)))
                kind = "exact" if recon_ok else "numerical"
        except (KeyError, TypeError, ValueError, ZeroDivisionError, RecursionError):
            kind = "numerical"
        if kind == "numerical":
            notes.append(
                "an exact candidate from SymPy did not agree with the circle integrals, so it is dropped and the "
                "numerical coefficients are shown"
            )
    source: Callable[[int], Any]
    if kind == "exact" and exact is not None:
        checks.append(
            LaurentCheck(
                name="each exact coefficient (SymPy: partial fractions or a series, never `series` about a centre "
                "outside its region) equals the circle integral to round-off",
                passed=True,
            )
        )
        source = lambda n: _number(exact(n))  # noqa: E731
    else:
        source = lambda n: quad.value(n)[0]  # noqa: E731
    recon_ok, errors = reconstruction(setup, ann, quad.radii, source)
    checks.append(
        LaurentCheck(
            name="partial sums with |n| <= 8, 16, 32 at sample points of the annulus approach f: worst relative "
            "error " + ", ".join(f"{e:.1e}" for e in errors) + " (a measurement, never a bound)",
            passed=recon_ok,
        )
    )
    if not recon_ok:
        return ComplexPlaneResult(
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="the series does not reproduce f at sample points of the annulus as the truncation grows, so "
            "no coefficient is shown",
            action="laurent",
            expression_latex=setup.latex,
            laurent_checks=checks,
        )
    if lo <= -1 <= hi:
        rc = residue_check(setup, ann, found, source(-1), limits)
        checks.append(rc)
        if rc.passed is False:
            return ComplexPlaneResult(
                status=Status.NOT_VERIFIED,
                reason="verification_failed",
                message="a_{-1} does not equal the sum of the residues inside the inner circle, so nothing is shown",
                action="laurent",
                expression_latex=setup.latex,
                laurent_checks=checks,
            )
    terms: list[LaurentTerm] = []
    for n in wanted:
        gap = float(quad.value(n)[1])
        if kind == "exact":
            terms.append(
                LaurentTerm(
                    power=n, coefficient_latex=to_latex(claimed[n]), kind="exact", agreement=gap
                )
            )
        else:
            value = quad.value(n)[0]
            shown = "0" if abs(value) <= quad.tolerance(n) else _decimal(value)
            terms.append(
                LaurentTerm(power=n, coefficient_latex=shown, kind="numerical", agreement=gap)
            )
    points = [
        SingularPoint(**f.point.model_dump())
        for f in found
        if f.point.kind in ("pole", "essential")
    ]
    outer = "infinity" if ann.r2 is None else f"{float(ann.r2):.6g}"
    notes.append(
        f"Laurent coefficients a_n of f(z) = sum a_n (z - c)^n on {float(ann.r1):.6g} < |z - c| < {outer}, "
        f"c = {ann.c.real:.6g}{ann.c.imag:+.6g}i (the annulus is yours; the expansion is different in another one)"
    )
    if kind == "numerical":
        notes.append(
            "no exact formula was found that passes the check: the coefficients are numerical values of the circle "
            "integral, each agreeing at two radii and two precisions to the stated difference"
        )
    return ComplexPlaneResult(
        status=Status.OK,
        action="laurent",
        expression_latex=setup.latex,
        points=points,
        laurent=terms,
        laurent_checks=checks,
        notes=[*setup.notes, *notes],
        check=None,
        evidence="checked_numerically" if kind == "exact" else "numerical_estimate",
        message=(
            "the coefficients were confirmed by circle integrals at two radii and two precisions"
            + ("" if kind == "exact" else "; they are numerical, no exact formula passed")
        ),
    )
