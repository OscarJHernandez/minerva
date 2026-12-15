"""Moments of a probability family, derived by integration or summation and checked by quadrature.

The derivation uses SymPy's `integrate` (continuous) and `summation` (discrete), never a stored formula.
A binomial-type size parameter (symbolic upper limit) is handled by fitting the polynomial in the size
from exact sums at small sizes, which is justified because the k-th raw moment is a polynomial of degree
k in the size, and verified at further sizes. Before anything is derived, absolute convergence of the
moment is established numerically (`Numeric.absolute_moment_exists`): a moment of the Cauchy family is
`convergence_not_established`, whatever a principal value would say.
"""

from __future__ import annotations

import time

import sympy as sp

from ..errors import LimitError
from .families import Family, x

t = sp.Symbol("t", integer=True, nonnegative=True)


class NoClosedForm(Exception):
    """SymPy returned no closed form (an unevaluated integral or sum, or a Piecewise)."""


def _clean(expr: sp.Expr) -> sp.Expr:
    expr = _first_branch(expr)
    result = sp.simplify(sp.gammasimp(expr))
    if result.has(sp.cos, sp.sin):
        # SymPy writes some Student-t moments with trigonometric reflection factors that are 0/0 at
        # integer parameters; the exponential form cancels them. The result is checked numerically anyway.
        result = sp.simplify(sp.gammasimp(result.rewrite(sp.exp)))
    if result.has(sp.Integral, sp.Sum, sp.Piecewise, sp.zoo, sp.nan):
        raise NoClosedForm
    return result


def _first_branch(expr: sp.Expr) -> sp.Expr:
    """SymPy answers a series such as sum t q^t as Piecewise((closed form, |q| < 1), (Sum(...), True)).

    The first branch is only a *candidate*: the parameter space of the family (0 < p < 1) lies inside the
    convergence condition, and the candidate is checked against summation of the density afterwards.
    """
    if isinstance(expr, sp.Piecewise) and len(expr.args) == 2:
        (value, _), (rest, last) = expr.args
        if last == sp.true and rest.has(sp.Sum, sp.Integral):
            return value
    if expr.has(sp.Piecewise):
        return expr.replace(
            lambda e: isinstance(e, sp.Piecewise) and len(e.args) == 2, _first_branch
        )
    return expr


def _size_symbol(upper: sp.Expr) -> sp.Symbol | None:
    for s in upper.free_symbols:
        if isinstance(s, sp.Symbol) and s.is_integer:
            return s
    return None


def raw_moment(family: Family, parametrization: str | None, k: int, deadline: float) -> sp.Expr:
    symbols = {p.name: family.symbols[p.name] for p in family.params(parametrization)}
    variable = t if family.discrete else x
    density = family.density(symbols, variable)
    lower, upper = family.support(symbols)
    if time.monotonic() > deadline:
        raise LimitError("time budget exhausted")
    if family.discrete:
        size = _size_symbol(upper)
        if size is not None:
            return _polynomial_in_size(density, variable, lower, upper, size, k)
        count = _count_symbol(density, variable)
        if count is not None:
            return _polynomial_in_count(density, variable, lower, count, k)
        return _clean(sp.summation(variable**k * density, (variable, lower, upper)))
    if family.log_scale:
        u = sp.Symbol("u", real=True)
        integrand = sp.exp(k * u) * density.subs(variable, sp.exp(u)) * sp.exp(u)
        integrand = sp.expand(
            sp.expand_log(sp.powsimp(sp.expand(integrand), force=True), force=True)
        )
        return _clean(sp.integrate(integrand, (u, -sp.oo, sp.oo), conds="none"))
    pieces = _split_at_abs(density, variable)
    if pieces is not None:
        # an absolute value (Laplace): integrate each side of its kink, never SymPy's Piecewise
        total: sp.Expr = sp.Integer(0)
        for branch, lo, hi in ((pieces[0], lower, pieces[2]), (pieces[1], pieces[2], upper)):
            total += sp.integrate(variable**k * branch, (variable, lo, hi), conds="none")
        return _clean(total)
    return _clean(sp.integrate(variable**k * density, (variable, lower, upper), conds="none"))


def _split_at_abs(density: sp.Expr, variable: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """(density left of the kink, density right of it, the kink) for one linear Abs(a x + c)."""
    absolutes = list(density.atoms(sp.Abs))
    if len(absolutes) != 1:
        return None
    inner = absolutes[0].args[0]
    poly = sp.Poly(inner, variable)
    if poly.degree() != 1:
        return None
    a, c = poly.all_coeffs()
    kink = -c / a
    left, right = (inner, -inner) if a < 0 else (-inner, inner)
    return density.subs(absolutes[0], left), density.subs(absolutes[0], right), kink


def _count_symbol(density: sp.Expr, variable: sp.Symbol) -> sp.Symbol | None:
    """A positive-integer parameter inside a binomial coefficient of an infinite series (negative binomial)."""
    for s in density.free_symbols:
        if s != variable and isinstance(s, sp.Symbol) and s.is_integer and s.is_positive:
            return s
    return None


def _series_sum(density: sp.Expr, variable: sp.Symbol, lower: sp.Expr, k: int) -> sp.Expr:
    """sum_{t >= lower} t^k * (polynomial in t) * q^t, by differentiating the geometric series.

    With S_0 = sum q^t = 1/(1-q) and S_{j+1} = q dS_j/dq = sum t^{j+1} q^t, every term t^j q^t is known
    exactly; nothing is looked up. `lower` must be 0.
    """
    if lower != 0:
        raise NoClosedForm
    ratio = [b for b in density.atoms(sp.Pow) if b.exp == variable]
    if len(ratio) != 1:
        raise NoClosedForm
    q = ratio[0].base
    poly_part = sp.simplify(density / ratio[0])
    try:
        poly = sp.Poly(sp.expand(variable**k * poly_part), variable)
    except sp.PolynomialError as exc:
        raise NoClosedForm from exc
    qs = sp.Dummy("q", positive=True)
    series = [1 / (1 - qs)]
    for _ in range(poly.degree()):
        series.append(sp.simplify(qs * sp.diff(series[-1], qs)))
    total = sum((c * series[m[0]] for m, c in poly.terms()), sp.Integer(0))
    return _clean(total.subs(qs, q))


def _polynomial_in_count(
    density: sp.Expr, variable: sp.Symbol, lower: sp.Expr, count: sp.Symbol, k: int
) -> sp.Expr:
    """E[X^k] of an infinite series with a positive-integer count r: a polynomial of degree k in r.

    Fitted from exact sums at r = 1..k+1 and verified at two further values, as for a binomial size.
    """

    def exact(r: int) -> sp.Expr:
        return _series_sum(sp.expand_func(density.subs(count, r)), variable, lower, k)

    points = [(r, exact(r)) for r in range(1, k + 2)]
    fitted = sp.expand(sp.interpolate(points, count))
    for r in (k + 2, k + 3):
        if sp.simplify(fitted.subs(count, r) - exact(r)) != 0:
            raise NoClosedForm
    return sp.factor(fitted)


def _polynomial_in_size(
    density: sp.Expr, variable: sp.Symbol, lower: sp.Expr, upper: sp.Expr, size: sp.Symbol, k: int
) -> sp.Expr:
    """E[X^k] for a size parameter n: a polynomial of degree k in n, fitted and then verified."""

    def exact(n: int) -> sp.Expr:
        terms = [
            sp.expand((j**k * density).subs({variable: j, size: n}))
            for j in range(int(lower), n + 1)
        ]
        return sp.expand(sp.Add(*terms))

    points = [(n, exact(n)) for n in range(1, k + 2)]
    fitted = sp.expand(sp.interpolate(points, size))
    for n in (k + 2, k + 3):
        if sp.simplify(fitted.subs(size, n) - exact(n)) != 0:
            raise NoClosedForm
    return sp.factor(fitted)
