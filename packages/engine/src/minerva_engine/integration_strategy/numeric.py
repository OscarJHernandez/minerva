"""Numerical fallback for a definite integral without free symbols: an estimate, never a formula.

Two independent rules (tanh-sinh and Gauss-Legendre, both from mpmath) must agree to the reported
error. A number is returned only if they do and the tail does not keep
growing; otherwise the integral is reported as divergent or unreliable, and no number is shown.

Gauss-Legendre does not converge to an integrable endpoint singularity (`x^(-3/4)` at 0), so on a finite interval
where the two mpmath rules disagree the second rule is SciPy's QUADPACK `quad` (adaptive, with extrapolation for
endpoint singularities: a different algorithm, not a rerun of the first). The value is still shown only if the two
agree to the tolerance and QUADPACK's own error estimate is small; a divergent integral (`1/x` at 0) makes
neither converge and stays refused.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import mpmath
import sympy as sp
from scipy import integrate as sci_integrate

DPS = 30
REL_TOL = mpmath.mpf("1e-9")


@dataclass(frozen=True)
class Estimate:
    value: str  # decimal text, 15 significant digits
    error: str  # the rules' disagreement, as decimal text
    real: bool


def _mp(bound: sp.Expr) -> mpmath.mpf:
    if bound is sp.oo:
        return mpmath.inf
    if bound is -sp.oo:
        return -mpmath.inf
    return mpmath.mpf(str(sp.N(bound, DPS + 5)))


def estimate(f: sp.Expr, x: sp.Symbol, lower: sp.Expr, upper: sp.Expr) -> Estimate | str:
    """An `Estimate`, or the reason (a fixed code) why none is given."""
    if f.free_symbols - {x} or lower.free_symbols or upper.free_symbols:
        return "free_symbols"
    mpmath.mp.dps = DPS
    fn = sp.lambdify(x, f, "mpmath")
    a, b = _mp(lower), _mp(upper)
    points = [a, 0, b] if a < 0 < b else [a, b]
    try:
        first, first_error = mpmath.quad(lambda t: fn(t), points, error=True)
        second = mpmath.quad(lambda t: fn(t), points, method="gauss-legendre")
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return "numerical_failure"
    error = max(mpmath.mpf(first_error), abs(first - second))
    value = first
    scale = max(mpmath.mpf(1), abs(first))
    if error > REL_TOL * scale or first_error > REL_TOL * scale:
        # An endpoint singularity (`x^(-3/4)`): Gauss-Legendre does not converge to it, and tanh-sinh at a fixed
        # working precision stops short of the end point (its own error estimate can be off). Take the value of
        # the exponentially mapped ends and confirm it with QUADPACK, an unrelated adaptive rule.
        confirmed = _singular_ends(fn, a, b)
        if confirmed is not None:
            value, error = confirmed
    if not mpmath.isfinite(value) or mpmath.isnan(value):
        return "divergent_or_unreliable"
    scale = max(mpmath.mpf(1), abs(value))
    if error > REL_TOL * scale:
        return "divergent_or_unreliable"
    if (a == -mpmath.inf or b == mpmath.inf) and not _tail_small(fn, a, b, value, scale):
        return "divergent_or_unreliable"
    real = abs(mpmath.im(value)) <= REL_TOL * scale
    shown = mpmath.re(value) if real else value
    return Estimate(mpmath.nstr(shown, 15), mpmath.nstr(error, 3), real)


def _tail_small(fn, a, b, value, scale) -> bool:  # type: ignore[no-untyped-def]
    """The part of the integral beyond a large cutoff must be negligible and keep shrinking."""
    try:
        tails = []
        for cutoff in (mpmath.mpf(50), mpmath.mpf(200)):
            if b == mpmath.inf:
                tails.append(abs(mpmath.quad(fn, [cutoff, mpmath.inf])))
            if a == -mpmath.inf:
                tails.append(abs(mpmath.quad(fn, [-mpmath.inf, -cutoff])))
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return False
    return all(t <= REL_TOL * scale * 1000 for t in tails)


def _singular_ends(fn, a: mpmath.mpf, b: mpmath.mpf) -> tuple[mpmath.mpf, mpmath.mpf] | None:  # type: ignore[no-untyped-def]
    """The integral over a finite interval with x = end -+ h e^(-u) from each end (a power or log singularity then
    decays like e^(-cu)) at 30 digits, with the QUADPACK value of the same integral. None unless both are finite
    and agree; the error is their disagreement together with the mapped rule's own estimate."""
    if not (mpmath.isfinite(a) and mpmath.isfinite(b)) or a == b:
        return None
    half = (b - a) / 2

    def piece(sign: int):  # type: ignore[no-untyped-def]
        end = a if sign > 0 else b

        def mapped(u: mpmath.mpf) -> mpmath.mpf:
            w = half * mpmath.exp(-u)
            point = end + sign * w
            if point == end:
                return mpmath.mpf(0)
            return fn(point) * w

        return mapped

    try:
        total = mpmath.mpf(0)
        err = mpmath.mpf(0)
        for sign in (1, -1):
            v, e = mpmath.quad(piece(sign), [0, 1, 10, mpmath.inf], error=True)
            total += v
            err += e
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if not mpmath.isfinite(total):
        return None
    other = _quadpack(fn, a, b)
    if other is None:
        return None
    other_value, other_error = other
    return total, max(err, abs(total - other_value), mpmath.mpf(other_error))


def _quadpack(fn, a: mpmath.mpf, b: mpmath.mpf) -> tuple[mpmath.mpf, float] | None:  # type: ignore[no-untyped-def]
    """SciPy's adaptive QUADPACK rule on a finite interval (a real integrand), or None if it is unusable."""

    def real(t: float) -> float:
        value = complex(fn(mpmath.mpf(t)))
        if abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
            raise ValueError("not real")
        return value.real

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value, err = sci_integrate.quad(
                real, float(a), float(b), epsabs=1e-13, epsrel=1e-12, limit=400
            )
    except (ValueError, ZeroDivisionError, OverflowError, TypeError, ArithmeticError):
        return None
    if value != value or err != err:
        return None
    return mpmath.mpf(value), err
