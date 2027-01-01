"""Terms of a sum or product that are undefined although reading cancelled the reason.

`\\sum_{j=1}^{3} (j - 2)/(j - 2)` is read as a sum of ones, and its second term is 0/0. The parser records every
denominator with the ranges of the indices in it; here each one is looked at where it has a number.
"""

from __future__ import annotations

from collections.abc import Iterable

import mpmath
import sympy as sp

from ..build import RangedDenominator
from ..errors import MinervaMathError, ParseError
from .instantiate import explicit

MAX_SCAN = 100_000  # terms looked at (an infinite range is looked at up to here only)
INFINITE_SCAN = 2000
MAX_CANDIDATES = 50


def undefined_term() -> ParseError:
    return ParseError(
        "a term of the sum is undefined (a division by zero): a denominator vanishes inside the range, also where "
        "it would cancel. There is no number to give"
    )


def _vanishes(value: sp.Expr) -> bool:
    """Whether a denominator without symbols is zero (or has no value)."""
    if value.has(sp.Sum, sp.Product):
        try:
            value = explicit(value)
        except MinervaMathError:
            return False  # too long to write out: nothing is claimed about it
    if value.free_symbols or value.has(sp.Indexed):
        return False
    if value.has(sp.zoo, sp.nan):
        return True
    if value.is_Rational or value.is_zero is not None:
        return bool(value.is_zero)
    return bool(abs(sp.N(value, 60)) < sp.Float("1e-50", 60))


def _factors(expr: sp.Expr) -> list[sp.Expr]:
    return [f.base if isinstance(f, sp.Pow) else f for f in sp.Mul.make_args(expr)]


def _scan(factor: sp.Expr, index: sp.Symbol, lower: int, upper: int) -> bool:
    if index not in factor.free_symbols:
        return _vanishes(factor)
    if factor.has(sp.Sum, sp.Product):
        if upper - lower >= MAX_CANDIDATES:
            return False
        return any(_vanishes(factor.subs(index, k)) for k in range(lower, upper + 1))
    try:
        poly = sp.Poly(factor, index)
        if poly.domain in (sp.ZZ, sp.QQ) and poly.degree() <= 12:
            return any(r.is_Integer and lower <= r <= upper for r in poly.ground_roots())
    except sp.PolynomialError:
        pass
    terms = sp.lambdify(index, list(sp.Add.make_args(factor)), "mpmath")
    near = []
    with mpmath.workdps(50):
        for k in range(lower, upper + 1):
            try:
                parts = terms(mpmath.mpf(k))
                small = abs(mpmath.fsum(parts)) <= mpmath.mpf(10) ** -25 * max(map(abs, parts))
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                small = True
            if small:
                near.append(k)
                if len(near) > MAX_CANDIDATES:
                    break
    return any(_vanishes(factor.subs(index, k)) for k in near)


def _somewhere(expr: sp.Expr, limits: tuple[sp.Tuple, ...]) -> bool:
    if not limits:
        return _vanishes(expr)
    *inner, (index, lower, upper) = limits  # the outermost index is the last one
    if upper is sp.oo and lower.is_Integer:
        upper = lower + INFINITE_SCAN
    if not (lower.is_Integer and upper.is_Integer) or upper - lower >= MAX_SCAN:
        return False
    if not inner:
        return any(_scan(f, index, int(lower), int(upper)) for f in _factors(expr))
    return any(
        _somewhere(expr.subs(index, k), tuple(limit.subs(index, k) for limit in inner))
        for k in range(int(lower), int(upper) + 1)
    )


def has_undefined_term(
    denominators: Iterable[sp.Expr], ranged: Iterable[RangedDenominator]
) -> bool:
    """Whether a recorded denominator is certainly zero somewhere. One that still has a symbol is left alone."""
    return any(not d.free_symbols and _vanishes(d) for d in denominators) or any(
        not r.free_symbols and _somewhere(r.expr, r.limits) for r in ranged
    )
