"""The value of f at one point the user gives: evaluated with mpmath at 30 and again at 60 digits, shown only if the
two agree. A numerical value ("evaluated numerically"), never a proof, never numbered."""

from __future__ import annotations

import math
from typing import Any

import mpmath as mp
import sympy as sp

from ..models import Limits, Status
from .core import Refusal, Setup, read_function
from .models import ComplexPlaneInput, ComplexPlaneResult, ResidueCheck
from .residues import exact_point, tidy

LOW, HIGH = 30, 60
AGREE = 1e-20  # |v30 - v60| <= AGREE * max(1, |v60|)
ON_CUT = 1e-20  # the argument of a branched part's base is within this (in turns) of its cut angle


def _point(exact: sp.Expr, digits: int) -> Any:
    z = sp.N(exact, digits + 10)
    return mp.mpc(mp.mpf(str(sp.re(z))), mp.mpf(str(sp.im(z))))


def _undefined(message: str) -> Refusal:
    return Refusal(Status.NOT_VERIFIED, "value_undefined", message)


def _cut_check(setup: Setup, exact: sp.Expr) -> None:
    """A point on a cut of log, sqrt or a non-integer power (the user's branch), or at its branch point, has no value."""
    with mp.workdps(HIGH):
        z = _point(exact, HIGH)
        for key, base_fn in setup.fn.args_mp:
            try:
                w = mp.mpc(base_fn(z))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                continue
            if w == 0:
                raise _undefined(
                    f"this point is a branch point of a {key} in the function: f has no single value there"
                )
            top = setup.fn.tops[key]
            turns = (mp.arg(w) - top) / (2 * mp.pi)
            if abs(turns - mp.nint(turns)) < ON_CUT:
                raise _undefined(
                    f"this point is on the cut of a {key} (the cut lies at angle {float(top):.4g}): the two sides "
                    "have different values, so it has none"
                )


def _lambert_cut_check(setup: Setup, exact: sp.Expr) -> None:
    """The principal branch of Lambert W has its cut on the real axis below -1/e (and a branch point at -1/e)."""
    with mp.workdps(HIGH):
        z = _point(exact, HIGH)
        for node in sp.preorder_traversal(setup.expr):
            if not (isinstance(node, sp.LambertW) and node.has(setup.var)):
                continue
            try:
                w = mp.mpc(sp.lambdify(setup.var, node.args[0], modules=["mpmath"])(z))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                continue
            if abs(w.imag) < mp.mpf(10) ** (-HIGH + 5) and w.real <= -1 / mp.e + mp.mpf(10) ** (
                -HIGH + 5
            ):
                raise _undefined(
                    "this point is on the cut of Lambert W (the real axis below -1/e) or at its branch point: "
                    "the two sides have different values, so f has none there"
                )


def _format(z: Any) -> str:
    re, im = tidy(float(mp.re(z)), float(mp.im(z)))
    if im == 0:
        return f"{re:.15g}"
    sign = "-" if im < 0 else "+"
    if re == 0:
        return f"{'-' if im < 0 else ''}{abs(im):.15g} i"
    return f"{re:.15g} {sign} {abs(im):.15g} i"


def value_action(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    if data.point is None:
        raise Refusal(
            Status.PARSE_ERROR, "point_missing", "give the point where f is to be evaluated"
        )
    setup = read_function(data, limits)
    zf, exact = exact_point(data.point, limits)
    _cut_check(setup, exact)
    _lambert_cut_check(setup, exact)
    values = []
    for digits in (LOW, HIGH):
        with mp.workdps(digits):
            try:
                v = mp.mpc(setup.fn(_point(exact, digits)))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
                raise _undefined(
                    "f is not defined at this point (a pole, or outside the domain of a function in it)"
                ) from exc
            if not (mp.isfinite(v.real) and mp.isfinite(v.imag)):
                raise _undefined("f is infinite or undefined at this point (a pole)")
            values.append(v)
    low, high = values
    with mp.workdps(HIGH):
        gap = abs(low - high)
        scale = max(mp.mpf(1), abs(high))
        if gap > AGREE * scale:
            return ComplexPlaneResult(
                status=Status.NOT_VERIFIED,
                reason="verification_failed",
                message="the values at 30 and 60 digits do not agree, so none is shown (the point may be too close to a singularity, or the evaluation is not reliable here)",
                action="value",
                expression_latex=setup.latex,
                check=ResidueCheck(agree=False, error=float(gap)),
            )
        modulus = float(abs(high))
        argument = float(mp.arg(high)) if high != 0 else 0.0
    re, im = tidy(float(high.real), float(high.imag))
    notes = [*setup.notes]
    if setup.branched:
        notes.append(
            "the value is on the branch stated above (principal unless you chose another cut)"
        )
    return ComplexPlaneResult(
        status=Status.OK,
        action="value",
        expression_latex=setup.latex,
        value_at=(zf.real, zf.imag),
        value_re=re,
        value_im=im,
        value_latex=_format(high),
        value_modulus=modulus,
        value_argument=argument if math.isfinite(argument) else None,
        value_digits=(LOW, HIGH),
        check=ResidueCheck(
            agree=True,
            error=float(gap),
            message=f"evaluated at {LOW} and at {HIGH} digits; they agree to {float(gap):.1e}",
        ),
        notes=notes,
        evidence="checked_numerically",
    )
