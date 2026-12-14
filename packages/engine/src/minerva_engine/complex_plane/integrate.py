"""Contours and contour integrals. A value is shown only when two independent routes agree:

* quadrature of f(z(t)) z'(t) piece by piece (mpmath tanh-sinh at 30 digits, with an error estimate), and
* 2 pi i times the sum of n(gamma, a) Res(f, a) over the singular points, with winding numbers from the argument
  of the path and residues checked by a small-circle integral.

Anything the routes cannot settle is a refusal with its reason; nothing is rounded into agreement.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp
import sympy as sp

from ..latexprint import to_latex
from ..models import Limits, Status
from .contours import (
    Contour,
    build_contour,
    distance_to,
    extent,
    polyline,
    winding_number,
)
from .core import (
    DPS,
    Found,
    Refusal,
    Setup,
    _arg_in,
    complex_number,
    cut_rays,
    read_function,
    require_analytic,
    singular_points,
)
from .models import (
    ComplexPlaneInput,
    ComplexPlaneResult,
    ContourSpec,
    Flag,
    Quadrature,
    ResidueSum,
    ResidueTerm,
    SingularPoint,
    TailEntry,
    Truncation,
    Winding,
)
from .residues import Residue, local_scale, residue_at
from .residues import _decimal as decimal

THROUGH = 1e-9  # distance to a singular point, relative to the contour's size: on the path
CLOSE = 1e-4  # ... too close for the quadrature to be trusted
QUAD_TRUST = 1e-10  # quadrature error estimate, relative
AGREE = 1e-9  # the two routes, relative


class Unreliable(Exception):
    pass


@dataclass
class Context:
    contour: Contour
    setup: Setup | None
    found: list[Found]
    points: list[SingularPoint]
    complete: bool
    flags: list[Flag] = field(default_factory=list)
    breaks: dict[int, list[Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    scale: float = 1.0
    refusal: Refusal | None = None


# --------------------------------------------------------------------------------------- quadrature


def quadrature(
    setup: Setup, c: Contour, breaks: dict[int, list[Any]], method: str = "tanh-sinh", sub: int = 4
) -> tuple[Any, Any]:
    """Sum over the pieces of the integral of f(z(t)) z'(t) dt; (value, error estimate). Raises Unreliable."""
    total, err = mp.mpc(0), mp.mpf(0)
    with mp.workdps(DPS):
        for i, p in enumerate(c.pieces):
            span = p.t1 - p.t0
            us = {mp.mpf(j) / sub for j in range(sub + 1)}
            for t in breaks.get(i, []):
                u = (t - p.t0) / span
                if 0 < u < 1:
                    us.add(u)
            pts = sorted(us)

            def g(u: Any, p: Any = p, span: Any = span) -> Any:
                t = p.t0 + span * u
                try:
                    return setup.fn(p.z(t)) * p.dz(t) * span
                except (ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
                    raise Unreliable("f is not defined at a point of the path") from exc

            try:
                value, e = mp.quad(g, pts, error=True, method=method)
            except (Unreliable, ZeroDivisionError, ValueError, OverflowError) as exc:
                raise Unreliable(str(exc)) from exc
            total += value
            err += e
    return total, err


# --------------------------------------------------------------------------------- checks of the path


def _crossings(setup: Setup, c: Contour) -> list[Flag]:
    """Where the path crosses a cut: the argument of a log, root or power takes a step of more than pi (a step of a
    continuous path cannot, unless it passes through 0)."""
    flags: list[Flag] = []
    per = min(400, max(24, 4000 // max(1, len(c.pieces))))
    with mp.workdps(DPS):
        for key, arg_fn in setup.fn.args_mp:
            top = setup.fn.tops[key]
            prev: float | None = None
            hit = False
            for p in c.pieces:
                for j in range(per + 1):
                    z = p.z(p.t0 + (p.t1 - p.t0) * mp.mpf(j) / per)
                    try:
                        w = mp.mpc(arg_fn(z))
                    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                        prev = None
                        continue
                    if w == 0:
                        prev = None
                        continue
                    ang = float(_arg_in(w, top))
                    if prev is not None and abs(ang - prev) > math.pi:
                        flags.append(
                            Flag(
                                kind="crosses_cut",
                                message=f"the path crosses the cut of a {key} near {complex(z).real:.4g}{complex(z).imag:+.4g}i",
                            )
                        )
                        hit = True
                        break
                    prev = ang
                if hit:
                    break
    return flags


def prepare(data: ComplexPlaneInput, limits: Limits, *, need_function: bool) -> Context:
    if data.contour is None:
        raise Refusal(
            Status.PARSE_ERROR,
            "contour_missing",
            "choose a contour (kind and numbers): it is yours to give",
        )
    started = time.monotonic()
    contour = build_contour(data.contour, limits, data.format)
    *box, scale = extent(contour)
    setup = None
    if data.expression:
        setup = read_function(data, limits)
    elif need_function:
        raise Refusal(Status.PARSE_ERROR, "parse_error", "give the function f(z) to integrate")
    pad = 0.1 * scale
    window = (box[0] - pad, box[1] + pad, box[2] - pad, box[3] + pad)
    found: list[Found] = []
    complete = True
    notes = list(contour.notes)
    if setup is not None:
        if need_function:
            require_analytic(setup, data)
        found, complete, point_notes = singular_points(
            setup, window, zeros=False, deadline=started + 0.45 * limits.timeout_seconds
        )
        notes += [*setup.notes, *point_notes[:4]]
    points = [f.point for f in found]
    for given in data.winding_points:
        z = complex_number(given, limits, "a winding point", "point_invalid")
        points.append(
            SingularPoint(kind="given", re=z.real, im=z.imag, confirmed_by="a point you gave")
        )
    ctx = Context(contour, setup, found, points, complete, notes=notes, scale=scale)
    for idx, pt in enumerate(points):
        d, i, t = distance_to(contour, complex(pt.re, pt.im))
        if d < THROUGH * scale:
            ctx.flags.append(
                Flag(
                    kind="passes_through_pole",
                    point_index=idx,
                    message=f"the path passes through the {pt.kind.replace('_', ' ')} at {pt.re:.4g}{pt.im:+.4g}i",
                )
            )
        elif d < CLOSE * scale:
            ctx.flags.append(
                Flag(
                    kind="too_close",
                    point_index=idx,
                    message=f"the path comes within {d:.2g} of the {pt.kind.replace('_', ' ')} at {pt.re:.4g}{pt.im:+.4g}i",
                )
            )
        if pt.kind != "given":
            ctx.breaks.setdefault(i, []).append(t)
    if setup is not None and setup.branched:
        ctx.flags += _crossings(setup, contour)
    return ctx


def _note(ctx: Context, text: str) -> None:
    if text not in ctx.notes:
        ctx.notes.append(text)


def cuts_outside(ctx: Context) -> tuple[bool, str]:
    """For a closed contour and a branched f: is f holomorphic on the closed region it encloses, apart from poles?
    True when every cut is a ray of an affine argument, its branch point and sampled points along it (out beyond the
    contour) all have winding number 0. Otherwise (False, which cut / why)."""
    assert ctx.setup is not None  # noqa: S101
    rays, other = cut_rays(ctx.setup)
    if other:
        return (
            False,
            "a cut of a non-linear argument is not a ray, so it is not checked against the contour",
        )
    if not rays:
        return False, "no cut could be located"
    reach = max((abs(complex(x, y)) for x, y in polyline(ctx.contour)[0]), default=1.0) + max(
        ctx.scale, 1.0
    )
    for z0, d, key, _node in rays:
        far = (reach + abs(z0)) / abs(d)
        ts = [0.0, *(far * u for u in (0.002, 0.01, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5))]
        for t in ts:
            q = z0 + t * d
            if distance_to(ctx.contour, q)[0] < THROUGH * ctx.scale:
                return False, f"the cut of the {key} meets the contour"
            n = winding_number(ctx.contour, q)
            if n is None or n != 0:
                where = (
                    "its branch point" if t == 0.0 else f"a point {q.real:.4g}{q.imag:+.4g}i of it"
                )
                return (
                    False,
                    f"the cut of the {key} (from {z0.real:.4g}{z0.imag:+.4g}i) has winding number {n} at {where}: it passes through the inside of the contour",
                )
    return True, ""


def _result(ctx: Context, action: str, **extra: Any) -> ComplexPlaneResult:
    path, pieces, arrows = polyline(ctx.contour)
    winding: list[Winding] = []
    if ctx.contour.closed:
        blocked = {f.point_index for f in ctx.flags if f.point_index is not None}
        for idx, pt in enumerate(ctx.points):
            if idx in blocked:
                continue
            n = winding_number(ctx.contour, complex(pt.re, pt.im))
            if n is not None:
                winding.append(Winding(point_index=idx, n=n))
    else:
        _note(ctx, "winding numbers are defined for a closed contour: this one is open")
    _note(
        ctx,
        f"orientation: {ctx.contour.orientation} (a closed contour counted positively goes round its inside anticlockwise)",
    )
    return ComplexPlaneResult(
        action=action,
        expression_latex=ctx.setup.latex if ctx.setup else "",
        points=ctx.points,
        path=path,
        pieces=pieces,
        arrows=arrows,
        closed=ctx.contour.closed,
        winding=winding,
        flags=ctx.flags,
        notes=ctx.notes,
        **extra,
    )


def contour_action(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    ctx = prepare(data, limits, need_function=False)
    result = _result(ctx, "contour", status=Status.OK)
    if ctx.setup is not None and ctx.setup.meromorphic and not ctx.flags:
        result.truncation = _truncation(data, ctx, limits)
    return result


# ---------------------------------------------------------------------------------------- residues


def _refuse(
    ctx: Context, status: Status, reason: str, message: str, action: str = "integrate"
) -> ComplexPlaneResult:
    return _result(ctx, action, status=status, reason=reason, message=message)


def _flag_refusal(ctx: Context) -> ComplexPlaneResult | None:
    for kind, status, reason, text in (
        (
            "passes_through_pole",
            Status.UNSUPPORTED,
            "contour_through_pole",
            "the contour passes through a singular point: the integral is not defined there",
        ),
        (
            "crosses_cut",
            Status.UNSUPPORTED,
            "crosses_branch_cut",
            "the contour crosses a branch cut: f is not continuous along it. Choose another contour or put the cut elsewhere (branch_cuts)",
        ),
        (
            "too_close",
            Status.NOT_VERIFIED,
            "too_close",
            "the contour passes too close to a singular point for a verified value",
        ),
    ):
        hits = [f for f in ctx.flags if f.kind == kind]
        if hits:
            return _refuse(ctx, status, reason, f"{text} ({hits[0].message})")
    return None


def _scaled(spec: ContourSpec, factor: float) -> ContourSpec | None:
    """The same contour with its large size (radius, height or length) multiplied, or None if it has none."""

    def mul(x: str | None) -> str | None:
        return None if x is None else f"({x})*{factor!r}"

    update: dict[str, Any] = {}
    if spec.kind in ("semicircle", "indented_semicircle", "wedge"):
        update["radius"] = mul(spec.radius)
    elif spec.kind == "bromwich":
        if spec.radius is not None:
            update["radius"] = mul(spec.radius)
        else:
            update["height"] = mul(spec.height)
    elif spec.kind == "hankel":
        update["length"] = mul(spec.length)
    else:
        return None
    return spec.model_copy(update=update)


def _truncation(data: ComplexPlaneInput, ctx: Context, limits: Limits) -> Truncation | None:
    """How the part of a large contour that is supposed to vanish (the arc of a semicircle, the end of a Bromwich or
    Hankel path) behaves at growing sizes: a measurement at these sizes, never a bound."""
    spec, setup = data.contour, ctx.setup
    if (
        spec is None
        or setup is None
        or spec.kind not in ("semicircle", "indented_semicircle", "wedge", "bromwich", "hankel")
    ):
        return None
    if (
        spec.kind == "bromwich"
        and spec.close != "none"
        and spec.radius is None
        and spec.height is None
    ):
        return None
    arcs = spec.kind != "hankel" and not (spec.kind == "bromwich" and spec.close == "none")
    tail: list[TailEntry] = []
    previous: Any = None
    base = {
        "semicircle": "radius",
        "indented_semicircle": "radius",
        "wedge": "radius",
        "bromwich": "height",
        "hankel": "length",
    }[spec.kind]
    for factor in (1.0, 2.0, 4.0, 8.0):
        scaled = spec if factor == 1.0 else _scaled(spec, factor)
        if scaled is None:
            return None
        try:
            c = build_contour(scaled, limits, data.format)
            size = _size(c, spec.kind)
            *box, scale = extent(c)
            window = (
                box[0] - 0.1 * scale,
                box[1] + 0.1 * scale,
                box[2] - 0.1 * scale,
                box[3] + 0.1 * scale,
            )
            found, _, _ = singular_points(
                setup, window, zeros=False, deadline=time.monotonic() + 1.5
            )
            if any(distance_to(c, f.z)[0] < CLOSE * scale for f in found):
                continue
            if arcs:
                parts = Contour(c.kind, [p for p in c.pieces if p.name == "arc"], False)
                if not parts.pieces:
                    return None
                value, _ = quadrature(setup, parts, {}, sub=8)
                tail.append(TailEntry(radius=size, value=float(abs(value))))
            else:
                value, _ = quadrature(setup, c, {}, sub=8)
                if previous is not None:
                    tail.append(TailEntry(radius=size, value=float(abs(value - previous))))
                previous = value
        except (Unreliable, Refusal):
            continue
    if len(tail) < 2:
        return None
    note = (
        "|integral over the arc| at growing radii: a measurement at these sizes, never a bound (Jordan's lemma conditions are not assumed)"
        if arcs
        else "the change in the integral when the length of the path doubles: a measurement at these sizes, never a bound"
    )
    return Truncation(radius=tail[0].radius, measured_tail=tail, parameter=base, note=note)


def _size(c: Contour, kind: str) -> float:
    *box, _ = extent(c)
    if kind == "hankel":
        return float(max(abs(box[0]), abs(box[1]), abs(box[2]), abs(box[3])))
    if kind == "bromwich":
        return float(max(abs(box[2]), abs(box[3])))
    return float(max(abs(box[0]), abs(box[1]), abs(box[3]), abs(box[2])))


def _relative(a: Any, b: Any) -> Any:
    return abs(a - b) / max(1, abs(b))


def integrate_action(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    ctx = prepare(data, limits, need_function=True)
    setup = ctx.setup
    assert setup is not None  # noqa: S101
    refused = _flag_refusal(ctx)
    if refused:
        return refused
    with mp.workdps(DPS):
        try:
            q, err = quadrature(setup, ctx.contour, ctx.breaks)
        except Unreliable as exc:
            return _refuse(
                ctx,
                Status.NOT_VERIFIED,
                "quadrature_unreliable",
                f"the quadrature could not be completed: {exc}",
            )
        if not mp.isfinite(abs(q)) or err > QUAD_TRUST * max(1, abs(q)):
            return _refuse(
                ctx,
                Status.NOT_VERIFIED,
                "quadrature_unreliable",
                "the quadrature error estimate is too large for a verified value (a singular point may be very close to the path)",
            )
        quad = Quadrature(
            value_re=float(q.real), value_im=float(q.imag), error_estimate=float(err), digits=DPS
        )
        use_residues = ctx.contour.closed and setup.meromorphic
        cut_reason = ""
        if ctx.contour.closed and not setup.meromorphic and setup.branched:
            use_residues, cut_reason = cuts_outside(ctx)
            if use_residues:
                ctx.notes.append(
                    "every branch cut lies outside the contour (winding number 0 at its branch point and along it): f is holomorphic inside apart from poles, so the sum of residues applies on the chosen branch"
                )
        if not use_residues:
            return _estimate(ctx, data, limits, q, err, quad, cut_reason)
        if not ctx.complete:
            return _refuse(
                ctx,
                Status.NOT_VERIFIED,
                "singularities_unresolved",
                "the singular points inside this contour could not all be listed, so the residue route cannot be completed",
            )
        windings = {w.point_index: w.n for w in _result(ctx, "integrate", status=Status.OK).winding}
        terms: list[ResidueTerm] = []
        total = mp.mpc(0)
        exact_total: sp.Expr | None = sp.Integer(0)
        deadline = time.monotonic() + 0.5 * limits.timeout_seconds
        for idx, f in enumerate(ctx.found):
            n = windings.get(idx)
            if n is None:
                return _refuse(
                    ctx,
                    Status.NOT_VERIFIED,
                    "verification_failed",
                    "a winding number could not be determined",
                )
            if n == 0:
                continue
            res: Residue = residue_at(setup, f.z, f.exact, local_scale(setup, f.z), 0, deadline)
            if not res.verified:
                return _refuse(
                    ctx,
                    Status.NOT_VERIFIED,
                    "essential_singularity_inside"
                    if f.point.kind == "essential"
                    else "residue_unverified",
                    "a residue inside the contour could not be verified: " + res.check.message,
                )
            total += n * mp.mpc(res.value)
            exact_total = (
                None if (res.exact is None or exact_total is None) else exact_total + n * res.exact
            )
            terms.append(
                ResidueTerm(
                    point_index=idx,
                    n=n,
                    residue_latex=to_latex(res.exact)
                    if res.exact is not None
                    else decimal(res.value),
                    residue_re=float(mp.mpc(res.value).real),
                    residue_im=float(mp.mpc(res.value).imag),
                )
            )
        s = 2 * mp.pi * 1j * total
        agree = bool(_relative(q, s) <= AGREE or abs(q - s) <= 20 * err)
        if not agree:
            return _refuse(
                ctx,
                Status.NOT_VERIFIED,
                "routes_disagree",
                "the quadrature and the sum of residues do not agree, so no value is shown",
            )
        exact_value = None if exact_total is None else sp.simplify(2 * sp.pi * sp.I * exact_total)
        if (
            exact_value is not None
            and not _relative(mp.mpc(complex(sp.N(exact_value, 25))), q) <= AGREE
        ):
            exact_value = None
        _note(
            ctx,
            "two routes agree: quadrature of f(z(t)) z'(t) along the path, and 2 pi i times the sum of winding number times residue",
        )
        if any(f.point.kind == "essential" for f in ctx.found):
            ctx.notes.append(
                "an essential singularity inside contributes its Laurent coefficient c_-1, checked at two radii"
            )
        evidence = "symbolic_residues" if exact_value is not None else "checked_numerically"
        return _result(
            ctx,
            "integrate",
            status=Status.OK,
            quadrature=quad,
            residue_sum=ResidueSum(
                value_re=float(s.real),
                value_im=float(s.imag),
                latex=to_latex(exact_value) if exact_value is not None else None,
                terms=terms,
            ),
            agree=True,
            evidence=evidence,
            result_latex=to_latex(exact_value) if exact_value is not None else None,
        )


def _estimate(
    ctx: Context,
    data: ComplexPlaneInput,
    limits: Limits,
    q: Any,
    err: Any,
    quad: Quadrature,
    cut_reason: str = "",
) -> ComplexPlaneResult:
    """No residue route (an open path, or a function that is not meromorphic): two different quadrature rules must
    agree, and the value is labelled a numerical estimate."""
    assert ctx.setup is not None  # noqa: S101
    try:
        other, other_err = quadrature(
            ctx.setup, ctx.contour, ctx.breaks, method="gauss-legendre", sub=16
        )
    except Unreliable as exc:
        return _refuse(
            ctx,
            Status.NOT_VERIFIED,
            "quadrature_unreliable",
            f"the second quadrature rule failed: {exc}",
        )
    if not (_relative(q, other) <= 1e-8 or abs(q - other) <= 20 * (err + other_err)):
        return _refuse(
            ctx,
            Status.NOT_VERIFIED,
            "quadrature_unreliable",
            "two quadrature rules disagree, so no value is shown",
        )
    why = (
        "the contour is open, so there is no sum of residues to compare with"
        if not ctx.contour.closed
        else (
            f"a branch cut is inside or meets the contour ({cut_reason}), so the sum of residues does not apply"
            if cut_reason
            else "the function has a branch point or is not meromorphic, so the sum of residues does not apply"
        )
    )
    ctx.notes.append(f"numerical estimate: two quadrature rules agree; {why}")
    truncation = _truncation(data, ctx, limits)
    return _result(
        ctx,
        "integrate",
        status=Status.OK,
        quadrature=quad,
        agree=True,
        evidence="numerical_estimate",
        truncation=truncation,
    )
