"""Where an integrand needs short panels, read from the exact expression and not from samples of it.

Every quadrature rule and every integrator samples, so a feature narrower than the distance of its points is not seen
by any of them, and two rules that both miss it agree. `panels` finds such features first: it halves the interval
until, on every panel, a ball enclosure (Arb) of the expression over the ellipse with foci at the ends of the
panel shows that it is holomorphic there and small enough for a Gauss rule on that panel to have converged,

    |error of n nodes| <= (64/15) M rho^(-2n) / (1 - rho^-2) * half-width,    M = max |f| on the ellipse rho = 2.

A bump of width 10^-7, a boundary layer, a pole next to the real axis or a fast oscillation all make M large, so the
panels shrink around them by themselves; nothing here knows such a function by name. The ends of the interval may be
singular (or rest points where a difference vanishes): towards them the panels are graded down to `FLOOR`, and the
part next to an end where the size follows one power of the distance is left whole, because the callers take that
power out by a substitution.

The enclosures choose the panels and nothing else: they are never shown and prove nothing about a result.
"""

from __future__ import annotations

import heapq
import importlib
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import mpmath
import sympy as sp

from .certified import _precision
from .errors import UnsupportedInput

BITS = 360  # the cancellation next to a rest point or a singular end costs digits
SLACK = 64.0  # M * width allowed, relative to the integral of |f|
FLOOR = 2.0**-60  # panels next to a singular end stop here, relative to the interval
ALMOST = 2.0**-20  # ... or here, where a difference has lost all its digits
MAX_EVALUATIONS = 12000
FIRST_TRY = (
    1500  # evaluations before the expression is rewritten without its removable cancellations
)
MAX_REWRITE = 300  # operations of an expression that is rewritten
FEW = 1 / 16  # panels no narrower than this are left to the callers' own rules
SAME_POWER = 0.15  # neighbouring slopes of log|f| that count as one power of the distance


class Unresolved(UnsupportedInput):
    """No set of panels was found on which the integrand is resolved."""


class _Undefined(Exception):
    """The enclosure over a panel is not finite or not holomorphic (a pole or a branch cut may be in it)."""


class _NoRule(Exception):
    """The expression contains a function with no enclosure here."""


@dataclass(frozen=True)
class _Ball:
    """Enclosures of a value and of its derivative, and a lower bound of |value| (sharper than the box for exp)."""

    value: Any
    slope: Any
    least: Any


class _Enclosure:
    """An expression of one variable as a list of steps on balls."""

    def __init__(self, expr: sp.Expr, p: sp.Symbol) -> None:
        self.flint = importlib.import_module("flint")
        self.p = p
        self.steps: list[Callable[[list[_Ball], _Ball], _Ball]] = []
        self.where: dict[sp.Expr, int] = {}
        with _precision(self.flint, BITS):
            self.root = self._add(expr)

    # -- building
    def _add(self, e: sp.Expr) -> int:
        if e not in self.where:
            step = self._step(e)
            self.steps.append(step)
            self.where[e] = len(self.steps) - 1
        return self.where[e]

    def _constant(self, e: sp.Expr) -> Any:
        if e.is_Rational:
            return self.flint.acb(self.flint.arb(int(e.p)) / self.flint.arb(int(e.q)))
        re, im = sp.N(e, 110).as_real_imag()
        if not (re.is_Float or re.is_Rational) or not (im.is_Float or im.is_Rational):
            raise _NoRule
        return self.flint.acb(self.flint.arb(str(re)), self.flint.arb(str(im)))

    def _step(self, e: sp.Expr) -> Callable[[list[_Ball], _Ball], _Ball]:
        if e == self.p:
            return lambda done, x: x
        if not e.has(self.p):
            value = self._constant(e)
            constant = _Ball(value, self.flint.acb(0), value.abs_lower())
            return lambda done, x: constant
        rule = _RULES.get(e.func)
        if rule is None and not isinstance(e, sp.Add | sp.Mul | sp.Pow):
            raise _NoRule
        k = [self._add(a) for a in e.args]
        if isinstance(e, sp.Add):
            return lambda done, x: _sum([done[i] for i in k])
        if isinstance(e, sp.Mul):
            return lambda done, x: _product([done[i] for i in k])
        if isinstance(e, sp.Pow) and e.exp.is_Integer:
            n = int(e.exp)
            return lambda done, x: _whole_power(done[k[0]], n)
        if isinstance(e, sp.Pow):
            return lambda done, x: _power(done[k[0]], done[k[1]])
        assert rule is not None  # noqa: S101 - refused above
        return lambda done, x: _chain(rule, done[k[0]])

    # -- evaluating
    def _run(self, x: _Ball, centre: list[_Ball] | None, away: Any) -> list[_Ball]:
        done: list[_Ball] = []
        for i, step in enumerate(self.steps):
            b = step(done, x)
            if centre is not None:  # the mean value form: small where a difference nearly vanishes
                b = _Ball(_narrower(b.value, centre[i].value + b.slope * away), b.slope, b.least)
            if not b.value.is_finite():
                raise _Undefined
            done.append(b)
        return done

    def sizes(self, a: Any, b: Any) -> tuple[float, float]:
        """(|f| in the middle of [a, b], a bound of |f| on the ellipse): NaN where undefined, infinite where the
        enclosure does not show f holomorphic."""
        flint = self.flint
        middle, half = flint.acb((a + b) / 2), (b - a) / 2
        one = flint.acb(1)
        try:
            centre = self._run(_Ball(middle, one, middle.abs_lower()), None, None)
        except (_Undefined, ZeroDivisionError):
            return math.nan, math.inf
        there = _upper(centre[self.root].value)
        away = flint.acb(flint.arb(0, 1.25 * half), flint.arb(0, 0.75 * half))
        x = middle + away
        try:
            over = self._run(_Ball(x, one, x.abs_lower()), centre, away)
        except (_Undefined, ZeroDivisionError):
            return there, math.inf
        return there, _upper(over[self.root].value)


def _upper(z: Any) -> float:
    try:
        return float(z.abs_upper())
    except OverflowError:
        return math.inf


def _narrower(x: Any, y: Any) -> Any:
    """The narrower of two enclosures of one value, for the real and the imaginary part separately."""
    re = y.real if y.real.rad() < x.real.rad() else x.real
    im = y.imag if y.imag.rad() < x.imag.rad() else x.imag
    return type(x)(re, im)


def _off_cut(z: Any) -> Any:
    if z.imag.contains(0) and not z.real > 0:
        raise _Undefined
    return z


def _larger(x: Any, y: Any) -> Any:
    return y if y > x else x


def _sum(terms: list[_Ball]) -> _Ball:
    value, slope = terms[0].value, terms[0].slope
    for b in terms[1:]:
        value, slope = value + b.value, slope + b.slope
    least = value.abs_lower()
    ups = [b.value.abs_upper() for b in terms]
    for k, b in enumerate(terms):  # one term may outweigh all the others
        least = _larger(least, b.least - sum(up for j, up in enumerate(ups) if j != k))
    return _Ball(value, slope, least)


def _product(factors: list[_Ball]) -> _Ball:
    value, slope, least = factors[0].value, factors[0].slope, factors[0].least
    for b in factors[1:]:
        value, slope, least = value * b.value, slope * b.value + value * b.slope, least * b.least
    return _Ball(value, slope, least)


def _whole_power(b: _Ball, n: int) -> _Ball:
    if n > 0:
        return _Ball(b.value**n, n * b.value ** (n - 1) * b.slope, b.least**n)
    if not b.least > 0:
        raise _Undefined
    if b.value.contains(0):  # only the modulus is known: the disc of radius 1/least
        r = type(b.least)(0, (1 / b.least).abs_upper())
        inverse = type(b.value)(r, r)
    else:
        inverse = 1 / b.value
    return _Ball(inverse**-n, n * inverse ** (1 - n) * b.slope, 1 / b.value.abs_upper() ** -n)


def _power(b: _Ball, q: _Ball) -> _Ball:
    log = _off_cut(b.value).log()
    value = (q.value * log).exp()
    slope = value * (q.slope * log + q.value * b.slope / b.value)
    return _Ball(value, slope, value.abs_lower())


def _chain(rule: Callable[[Any], tuple[Any, Any]], b: _Ball) -> _Ball:
    value, slope = rule(b.value)
    if rule is _RULES[sp.exp]:
        least = _larger(value.abs_lower(), b.value.real.lower().exp())
    elif rule in (_RULES[sp.sinh], _RULES[sp.cosh]):  # both are at least sinh |Re u|
        least = _larger(value.abs_lower(), b.value.real.abs_lower().sinh())
    else:
        least = value.abs_lower()
    return _Ball(value, slope * b.slope, least)


def _exp(u: Any) -> tuple[Any, Any]:
    value = u.exp()
    return value, value


def _of_square(f: str, sign: int, way: int) -> Callable[[Any], tuple[Any, Any]]:
    """asin, acos, asinh (derivative +-1/sqrt(1 +- u^2)): off their cuts exactly where the root is off its own."""

    def rule(u: Any) -> tuple[Any, Any]:
        root = _off_cut(1 + sign * u * u).sqrt()
        return getattr(u, f)(), way / root

    return rule


def _of_quotient(f: str, sign: int) -> Callable[[Any], tuple[Any, Any]]:
    """atan, atanh: 1/(1 +- u^2)."""

    def rule(u: Any) -> tuple[Any, Any]:
        under = _off_cut(1 + sign * u * u)
        return getattr(u, f)(), 1 / under

    return rule


def _acosh(u: Any) -> tuple[Any, Any]:
    return u.acosh(), 1 / (_off_cut(u - 1).sqrt() * (u + 1).sqrt())


_RULES: dict[Any, Callable[[Any], tuple[Any, Any]]] = {
    sp.exp: _exp,
    sp.log: lambda u: (_off_cut(u).log(), 1 / u),
    sp.sin: lambda u: (u.sin(), u.cos()),
    sp.cos: lambda u: (u.cos(), -u.sin()),
    sp.tan: lambda u: (u.tan(), 1 + u.tan() ** 2),
    sp.cot: lambda u: (u.cot(), -1 - u.cot() ** 2),
    sp.sec: lambda u: (u.sec(), u.sec() * u.tan()),
    sp.csc: lambda u: (u.csc(), -u.csc() * u.cot()),
    sp.sinh: lambda u: (u.sinh(), u.cosh()),
    sp.cosh: lambda u: (u.cosh(), u.sinh()),
    sp.tanh: lambda u: (u.tanh(), 1 - u.tanh() ** 2),
    sp.coth: lambda u: (u.coth(), 1 - u.coth() ** 2),
    sp.asin: _of_square("asin", -1, 1),
    sp.acos: _of_square("acos", -1, -1),
    sp.asinh: _of_square("asinh", 1, 1),
    sp.acosh: _acosh,
    sp.atan: _of_quotient("atan", 1),
    sp.atanh: _of_quotient("atanh", -1),
    sp.erf: lambda u: (u.erf(), 2 * (-u * u).exp() / u.pi().sqrt()),
    sp.erfc: lambda u: (u.erfc(), -2 * (-u * u).exp() / u.pi().sqrt()),
    sp.gamma: lambda u: (u.gamma(), u.gamma() * u.digamma()),
}


@dataclass(frozen=True)
class _Panel:
    a: Fraction  # the ends as fractions of the interval
    b: Fraction
    there: float  # |f| in the middle
    size: float  # its bound on the ellipse; infinite for a panel next to a singular end

    @property
    def middle(self) -> Fraction:
        return (self.a + self.b) / 2


def panels(
    expr: sp.Expr,
    p: sp.Symbol,
    lower: Any,
    upper: Any,
    tick: Callable[[], None] | None = None,
    *,
    most: int = MAX_EVALUATIONS,
) -> list[Any] | None:
    """Break points (mpf, increasing, without the ends) of an interval on which `expr` is resolved between them.

    Empty when the callers' own rules resolve it, None when the expression has a function with no enclosure here.
    Raises `Unresolved` where the integrand is singular or undefined inside the interval, or has too much structure.
    """
    try:
        found = _resolved(expr, p, lower, upper, tick, most)
    except _NoRule:
        return None
    first, last = _one_power(found), _one_power(_mirrored(found))
    cuts = [q.a for q in found[1:]]
    cuts = cuts[first : len(cuts) - last]
    ends = [Fraction(0), *cuts, Fraction(1)]
    if all(b - a >= FEW for a, b in itertools.pairwise(ends)):
        return []
    return [_at(lower, upper, c) for c in cuts]


def _resolved(
    expr: sp.Expr, p: sp.Symbol, lower: Any, upper: Any, tick: Callable[[], None] | None, most: int
) -> list[_Panel]:
    """The panels of `expr`, or of the same function with its common factors cancelled.

    A difference of two terms that are both singular at an end (the slope of `acos(1 - y) - sqrt(2y - y^2)`) makes
    every enclosure near it wide; the cancelled form has the same values and none of that width.
    """
    ball = _Enclosure(expr, p)
    try:
        return _halved(ball, lower, upper, tick, min(most, FIRST_TRY))
    except Unresolved:
        if most <= FIRST_TRY:
            raise
    if sp.count_ops(expr) <= MAX_REWRITE:
        shorter = _cancelled(expr, p)
        if shorter != expr:
            try:
                return _halved(_Enclosure(shorter, p), lower, upper, tick, most)
            except (Unresolved, _NoRule):
                pass
    return _halved(ball, lower, upper, tick, most)


def _cancelled(e: sp.Expr, p: sp.Symbol) -> sp.Expr:
    if not e.args or not e.has(p):
        return e
    e = e.func(*[_cancelled(a, p) for a in e.args])
    return sp.factor(e) if isinstance(e, sp.Add | sp.Mul) else e


def _at(lower: Any, upper: Any, s: Fraction) -> Any:
    return lower + (upper - lower) * mpmath.mpf(s.numerator) / s.denominator


def _halved(
    ball: _Enclosure, lower: Any, upper: Any, tick: Callable[[], None] | None, most: int
) -> list[_Panel]:
    flint = ball.flint
    with mpmath.workdps(130), _precision(flint, BITS):
        start = flint.arb(mpmath.nstr(mpmath.mpf(lower), 120))
        width = flint.arb(mpmath.nstr(mpmath.mpf(upper) - mpmath.mpf(lower), 120))

        def panel(a: Fraction, b: Fraction) -> _Panel:
            x, y = (start + width * int(s.numerator) / int(s.denominator) for s in (a, b))
            return _Panel(a, b, *ball.sizes(x, y))

        whole = panel(Fraction(0), Fraction(1))
        heap = [(_rank(whole), 0, whole)]
        done: list[_Panel] = []
        total = _amount(whole)
        count = 1
        while heap:
            _, _, q = heapq.heappop(heap)
            share = float(q.b - q.a)
            if q.size * share <= SLACK * total:
                done += [q, *(r for _, _, r in heap)]
                break
            at_end = q.a == 0 or q.b == 1
            if at_end and math.isinf(q.size):
                if share <= (ALMOST if math.isnan(q.there) else FLOOR):
                    done.append(q)
                    continue
            else:
                smallest = FLOOR * float(min(q.a, 1 - q.b) or 1)
                if math.isnan(q.there) or share <= smallest or count >= most:
                    raise Unresolved(_message(ball, lower, upper, q))
            if tick is not None and count % 64 == 0:
                tick()
            total -= _amount(q)
            for a, b in ((q.a, q.middle), (q.middle, q.b)):
                part = panel(a, b)
                count += 1
                total += _amount(part)
                heapq.heappush(heap, (_rank(part), count, part))
    return sorted(done, key=lambda q: q.a)


def _amount(q: _Panel) -> float:
    return 0.0 if math.isnan(q.there) or math.isinf(q.there) else q.there * float(q.b - q.a)


def _rank(q: _Panel) -> tuple[int, float]:
    """Panels not enclosed first, the widest of them first; then by the size of what they may hide."""
    share = float(q.b - q.a)
    return (0, -share) if math.isinf(q.size) else (1, -q.size * share)


def _message(ball: _Enclosure, lower: Any, upper: Any, q: _Panel) -> str:
    with mpmath.workdps(30):
        where = mpmath.nstr(_at(lower, upper, q.middle), 8)
    return (
        f"the integrand could not be resolved near {ball.p} = {where}: it is singular or not real there, or it "
        "varies too fast for the quadrature"
    )


def _mirrored(found: list[_Panel]) -> list[_Panel]:
    return [_Panel(1 - q.b, 1 - q.a, q.there, q.size) for q in reversed(found)]


def _one_power(found: list[_Panel]) -> int:
    """How many cuts next to the lower end to leave out: where |f| follows one power of the distance."""
    if len(found) < 4 or not math.isinf(found[0].size):
        return 0
    slopes = []
    for q, r in itertools.pairwise(found):
        if not (q.there > 0 and r.there > 0) or r.middle > Fraction(1, 2):
            break
        slopes.append(math.log(r.there / q.there) / math.log(float(r.middle / q.middle)))
    kept = 0
    while kept < len(slopes) and abs(slopes[kept] - slopes[0]) <= SAME_POWER:
        kept += 1
    return kept
