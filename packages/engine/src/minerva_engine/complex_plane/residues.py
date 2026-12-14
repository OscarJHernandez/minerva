"""Residues and Laurent coefficients. SymPy proposes an exact value; it is shown only if an independent
small-circle integral of the ORIGINAL function (mpmath quadrature, a different method) agrees to 1e-12."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp
import sympy as sp

from ..latexprint import to_latex
from ..models import Limits, Status
from .core import (
    DPS,
    Fn,
    Refusal,
    Setup,
    candidates,
    confirm,
    read_function,
    require_analytic,
)
from .models import (
    ComplexPlaneInput,
    ComplexPlaneResult,
    LaurentTerm,
    ResidueCheck,
)

AGREE = 1e-12  # small-circle integral against the claimed residue, relative (absolute when the residue is 0)


def circle_coefficient(fn: Fn, a: Any, k: int, r: Any) -> tuple[Any, Any]:
    """c_k = (1 / 2 pi i) oint f (z - a)^(-k-1) dz on |z - a| = r, by quadrature; (value, error estimate)."""
    with mp.workdps(DPS):
        a, r = mp.mpc(a), mp.mpf(r)

        def g(t: Any) -> Any:
            w = r * mp.expj(t)
            return fn(a + w) * w ** (-k) / (2 * mp.pi)

        pts = [mp.pi * j / 2 for j in range(5)]
        value, err = mp.quad(g, pts, error=True)
        return value, err


def agrees(value: Any, claimed: Any) -> tuple[bool, float]:
    diff = abs(mp.mpc(value) - mp.mpc(claimed))
    return bool(diff <= AGREE * max(1, abs(mp.mpc(claimed)))), float(diff)


def check_residue(fn: Fn, a: Any, claimed: Any, r: Any) -> tuple[bool, float]:
    """Does the small-circle integral of the original function reproduce `claimed`? (agree, difference)"""
    value, err = circle_coefficient(fn, a, -1, r)
    ok, diff = agrees(value, claimed)
    return ok and float(err) <= AGREE, diff


@dataclass
class Residue:
    kind: str  # pole | essential | regular
    order: int | None
    value: Any  # mpc
    exact: sp.Expr | None  # SymPy's exact residue when it passed the check
    check: ResidueCheck
    laurent: list[LaurentTerm] = field(default_factory=list)
    verified: bool = True


def exact_point(pt: Any, limits: Limits) -> tuple[complex, sp.Expr]:
    from .core import _expr, real_number

    if isinstance(pt, list):
        re, im = (_expr(str(p), limits, "the point", "point_invalid") for p in pt)
        exact = re + sp.I * im
    else:
        exact = _expr(str(pt), limits, "the point", "point_invalid")
    z = complex(sp.N(exact, 25))
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise Refusal(
            Status.PARSE_ERROR, "point_invalid", "the point must be a finite complex number"
        )
    del real_number
    return z, exact


def local_scale(setup: Setup, z: complex) -> float:
    """A circle radius small enough that no other singular point is inside, from SymPy's candidates."""
    span = 6.0 * max(1.0, abs(z))
    box = (z.real - span, z.real + span, z.imag - span, z.imag + span)
    found = candidates(setup, box, zeros=False)
    others = [
        abs(q - z) for q, _ in (*found.poles, *found.branch) if abs(q - z) > 1e-9 * max(1.0, abs(z))
    ]
    base = 0.05 * max(1.0, abs(z))
    return min(base, 0.25 * min(others)) if others else base


def _exact_residue(
    expr: sp.Expr, var: sp.Symbol, exact: sp.Expr, deadline: float
) -> sp.Expr | None:
    if time.monotonic() > deadline:
        return None
    try:
        res = sp.residue(expr, var, exact)
    except Exception:
        return None
    if res is None or res.has(sp.nan, sp.zoo, sp.oo, sp.Order) or res.free_symbols:
        return None
    return res


def residue_at(
    setup: Setup,
    z: complex,
    exact: sp.Expr,
    scale: float,
    laurent: int = 0,
    deadline: float | None = None,
) -> Residue:
    """The residue of f at z with its checks. `verified` is False only when no value could be confirmed."""
    fn = setup.fn
    deadline = deadline if deadline is not None else time.monotonic() + 5.0
    point = confirm(fn, z, scale, branch=False)
    if point is None and setup.branched:
        probe = confirm(fn, z, scale, branch=True)
        if probe is not None and probe.kind == "branch_point":
            raise Refusal(
                Status.UNSUPPORTED,
                "residue_unverified",
                "this is a branch point: a residue is not defined there (the function is not single-valued around it)",
            )
    kind = "other" if point is None else ("regular" if point.kind == "zero" else point.kind)
    order = point.order if point is not None and point.kind == "pole" else None
    r1, r2 = scale / 2, scale / 5
    if kind == "essential":
        r1, r2 = scale * 3, scale * 1.5  # e^(1/r) is astronomically large on tiny circles
    value, err1 = circle_coefficient(fn, z, -1, r1)
    other, err2 = circle_coefficient(fn, z, -1, r2)
    consistent, gap = agrees(value, other)
    if not consistent or max(float(err1), float(err2)) > AGREE:
        return Residue(
            kind,
            order,
            value,
            None,
            ResidueCheck(
                agree=False,
                error=gap,
                message="the small-circle integrals at two radii do not agree (another singular point may be inside, or the integral is not reliable)",
            ),
            verified=False,
        )
    if kind == "other" and abs(value) <= AGREE:
        kind = "regular"  # bounded and nonzero nearby, or a zero, with nothing to remove: analytic here
    exact_res = (
        sp.Integer(0)
        if kind == "regular"
        else _exact_residue(setup.expr, setup.var, exact, deadline)
    )
    ok = False
    diff = gap
    exact_value = _number(exact_res)
    if exact_value is not None:
        ok, diff = check_residue(fn, z, exact_value, r1)
    use_exact = exact_res if ok else None
    terms: list[LaurentTerm] = []
    for k in range(-laurent, 0):
        ck, ce = circle_coefficient(fn, z, k, r1)
        ck2, _ = circle_coefficient(fn, z, k, r2)
        if not agrees(ck, ck2)[0] or float(ce) > AGREE:
            continue
        shown = abs(ck) > AGREE
        if shown:
            exact_ck = _exact_laurent(setup, exact, k)
            exact_value_k = _number(exact_ck)
            if exact_value_k is not None and agrees(exact_value_k, ck)[0]:
                terms.append(LaurentTerm(power=k, coefficient_latex=to_latex(exact_ck)))
            else:
                terms.append(LaurentTerm(power=k, coefficient_latex=_decimal(ck)))
    message = (
        "the exact residue agrees with the small-circle integral"
        if use_exact is not None
        else "no exact residue was found that passes the check: the value is the small-circle integral, agreeing at two radii"
    )
    return Residue(
        kind,
        order,
        value,
        use_exact,
        ResidueCheck(agree=True, error=diff if use_exact is not None else gap, message=message),
        terms,
    )


def _number(expr: sp.Expr | None) -> complex | None:
    """An exact candidate as a number, or None when it cannot be evaluated.

    SymPy can return a residue it cannot evaluate, such as `Subs(Derivative(zeta(xi), xi), xi, 2)`.
    That candidate counts as not found, so the small-circle value is used. It is never an error."""
    if expr is None or expr.has(sp.Subs, sp.Derivative, sp.Integral, sp.Limit):
        return None
    try:
        value = complex(sp.N(expr, 25))
    except (TypeError, ValueError, RecursionError, ArithmeticError):
        return None
    return value if math.isfinite(value.real) and math.isfinite(value.imag) else None


NOISE = 1e-25  # a component below this times max(1, |value|) is round-off, shown as 0 (the raw value is kept)


def tidy(re: float, im: float) -> tuple[float, float]:
    scale = max(1.0, math.hypot(re, im))
    return (0.0 if abs(re) < NOISE * scale else re, 0.0 if abs(im) < NOISE * scale else im)


def _decimal(z: Any) -> str:
    z = mp.mpc(z)
    re, im = tidy(float(z.real), float(z.imag))
    if abs(im) < 1e-12 * max(1.0, abs(re)):
        return f"{re:.12g}"
    mag = "" if abs(abs(im) - 1) < 1e-12 else f"{abs(im):.12g} "
    if re == 0:
        return f"{'-' if im < 0 else ''}{mag}i"
    return f"{re:.12g} {'+' if im >= 0 else '-'} {mag}i"


def _exact_laurent(setup: Setup, exact: sp.Expr, k: int) -> sp.Expr | None:
    try:
        w = sp.Symbol("w")
        shifted = setup.expr.subs(setup.var, exact + w)
        series = sp.series(shifted, w, 0, 1).removeO()
        coeff = series.coeff(w, k)
        coeff = sp.simplify(coeff)
    except Exception:
        return None
    if coeff.free_symbols or coeff.has(sp.nan, sp.zoo, sp.oo):
        return None
    return coeff


def residue_action(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    if data.point is None:
        raise Refusal(
            Status.PARSE_ERROR, "point_missing", "give the point where the residue is wanted"
        )
    setup = read_function(data, limits)
    require_analytic(setup, data)
    z, exact = exact_point(data.point, limits)
    scale = local_scale(setup, z)
    res = residue_at(
        setup, z, exact, scale, data.laurent_order, time.monotonic() + 0.5 * limits.timeout_seconds
    )
    notes = [*setup.notes]
    if not res.verified:
        return ComplexPlaneResult(
            status=Status.NOT_VERIFIED,
            reason="residue_unverified",
            message=res.check.message,
            action="residue",
            expression_latex=setup.latex,
            check=res.check,
            notes=notes,
        )
    if res.kind == "essential":
        notes.append(
            "essential singularity: the Laurent series has infinitely many negative powers; the residue is the coefficient c_-1, checked by the circle integral at two radii"
        )
    if res.kind == "regular":
        notes.append("the function is analytic (bounded) at this point: the residue is 0")
    value = mp.mpc(res.value)
    shown = res.exact
    latex = to_latex(shown) if shown is not None else _decimal(value)
    return ComplexPlaneResult(
        status=Status.OK,
        action="residue",
        expression_latex=setup.latex,
        order=res.order
        if res.kind == "pole"
        else (res.kind if res.kind in ("essential", "regular") else None),
        residue_latex=latex,
        residue_re=float(value.real),
        residue_im=float(value.imag),
        laurent=res.laurent,
        check=res.check,
        notes=notes,
        evidence="symbolic_residues" if shown is not None else "checked_numerically",
    )
