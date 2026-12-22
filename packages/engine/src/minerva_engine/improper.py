"""Improper integrals: where an integrand is singular, whether the integral converges, and its principal value.

Quadrature returns a finite number for the integral of 1/x over (0, 1] and for 1/(x log x) near 0, so convergence
is never read off a numerical value. The verdict comes from an exact argument and quadrature only checks a value
afterwards:

1. Singular points. Every base of a negative or fractional power, every argument of a logarithm and (after
   rewriting tan, cot, sec, csc) every denominator is located exactly: real roots of a polynomial with exact root
   isolation, or SymPy's `solveset` when it returns a finite set. A base whose zeros cannot be located exactly
   (a transcendental equation with no finite solution set) is `not_verified`, never skipped. The integrand must
   also be real and finite at an exact sample point of every piece between consecutive singular points.
2. Leading behaviour. At a singular point `c` (from each side) and at an infinite end the leading term of the
   integrand is computed with SymPy (`as_leading_term`) as `C |x - c|^a |log|x - c||^b` (at infinity
   `C x^a (log x)^b`); the ratio of the integrand to that term must tend to 1 (SymPy limit, cross-checked at two
   tiny scales). The comparison test then decides: at a finite point it converges iff `a > -1` or `a = -1, b < -1`;
   at infinity iff `a < -1` or `a = -1, b < -1`. The integrand has one sign near the point (it is asymptotic to a
   term with one sign), so convergence and absolute convergence coincide there. When the leading term is not of
   that form (exponentials), limit tests with exact SymPy limits decide only the cases they prove.
3. Oscillatory tails `g(x) sin(p x + q)` (or `cos`), `g` built from algebraic, exponential and logarithmic
   functions: `|g|` integrable gives absolute convergence; `g -> 0` with `|g|` not integrable gives conditional
   convergence (Dirichlet: `g` is eventually monotone and `sin` has a bounded antiderivative) and for `|sin|` it
   diverges (`|sin| >= sin^2`); `g` not tending to 0 diverges (the Cauchy criterion fails on every period).
4. A parameter in the exponent is a conditional verdict only when the parameter is declared real; the condition is
   stated (`converges iff a > -1`).
5. Principal value (finite interval, finitely many simple interior poles): the residue `R` at each pole is an
   exact limit and the same from both sides, the remainder `f - R/(x - c)` must be integrable, and the value is
   `PV = integral of the remainder + R log((b - c)/(c - a))`. A numerical value from the symmetric excision
   `integral over u of f(c + u) + f(c - u)` (no residue used) must agree at 30 digits before a value is shown.

Anything outside this class is `not_verified` with the reason.
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .clock import TimeUp, stop_at
from .latexprint import to_latex
from .models import ExpressionInput, Limits

if TYPE_CHECKING:
    from .integrate import IntegrateResult

Verdict = Literal[
    "converges_absolutely",
    "converges_conditionally",
    "diverges",
    "pv_only",
    "conditional",
    "not_verified",
]
IntegralKind = Literal["ordinary", "improper", "principal_value"]
Role = Literal["lower_end", "upper_end", "interior", "minus_infinity", "plus_infinity"]

CLASSIFY_SECONDS = (
    25.0  # the share of the clock for the exact classification (a test sets it below 0)
)
VALUE_DPS = 30
VALUE_TOL = sp.Rational(1, 10**20)
ERROR_TOL = 1e-22
SANITY_SCALES = ("1e-40", "1e-80")


class PointReport(BaseModel):
    """One singular point (or infinite end) and the exact argument made there."""

    location_latex: str
    role: Role
    verdict: Verdict
    leading_latex: str | None = None
    exponent_latex: str | None = None
    log_exponent_latex: str | None = None
    test: str = ""


class ImproperReport(BaseModel):
    """What was established about the convergence of an integral, and by which test."""

    requested_kind: IntegralKind | None = None
    verdict: Verdict
    ordinary_verdict: Verdict | None = (
        None  # the ordinary improper integral, beside a principal value
    )
    condition_latex: str | None = None  # `converges iff ...` for a verdict `conditional`
    points: list[PointReport] = Field(default_factory=list)
    reason_code: str | None = None
    reason: str = ""
    method: str = "exact singular points, leading term C|x-c|^a|log|x-c||^b with its ratio limit, comparison test"


class _Refuse(Exception):
    """A step that cannot be decided: the integral is `not_verified` (or a typed refusal) with this reason."""

    def __init__(self, reason: str, code: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


@dataclass
class _Local:
    verdict: Literal["abs", "cond", "div", "param", "unknown"]
    test: str
    alpha: sp.Expr | None = None
    beta: sp.Expr | None = None
    coeff: sp.Expr | None = None
    condition: sp.Basic | None = None
    exact_form: bool = True


@dataclass
class _Point:
    c: sp.Expr  # a finite number, or +-oo
    role: Role


@dataclass
class Scan:
    """Where the integrand is singular on the interval and the structure of its pieces."""

    f: sp.Expr
    points: list[_Point]
    lower: sp.Expr
    upper: sp.Expr
    params: set[sp.Symbol]
    orientation: int = (
        1  # -1 when the bounds were given reversed: values are negated, convergence is not
    )

    @property
    def trivial(self) -> bool:
        return not self.points


# --- exact numbers --------------------------------------------------------------------------------
def _num(value: sp.Expr, digits: int = 60) -> sp.Expr:
    return sp.N(value, digits)


def _sign(e: sp.Expr) -> int:
    """The exact sign of a real number given by closed form; a refusal when it cannot be decided."""
    e = sp.sympify(e)
    if e is sp.oo:
        return 1
    if e is -sp.oo:
        return -1
    if e.is_zero:
        return 0
    if e.is_positive:
        return 1
    if e.is_negative:
        return -1
    v = _num(e)
    if v.is_real is False or abs(sp.im(v)) > sp.Float("1e-40"):
        raise _Refuse("a singular point is not a real number")
    r = sp.re(v)
    if abs(r) > sp.Float("1e-40"):
        return 1 if r > 0 else -1
    if sp.simplify(e) == 0:
        return 0
    raise _Refuse("two numbers that are close could not be compared exactly")


def _in_closed(c: sp.Expr, lo: sp.Expr, hi: sp.Expr) -> bool:
    if lo is not -sp.oo and _sign(c - lo) < 0:
        return False
    return not (hi is not sp.oo and _sign(hi - c) < 0)


# --- reading the integrand --------------------------------------------------------------------------
_ALLOWED: tuple[type, ...] = (
    sp.Add,
    sp.Mul,
    sp.Pow,
    sp.Integer,
    sp.Rational,
    sp.Symbol,
    sp.NumberSymbol,
    sp.exp,
    sp.log,
    sp.sin,
    sp.cos,
    sp.sinh,
    sp.cosh,
    sp.tanh,
    sp.atan,
    sp.Abs,
)


def prepare(f: sp.Expr, x: sp.Symbol) -> sp.Expr:
    """The integrand with `tan`, `cot`, `sec`, `csc` as ratios of sine and cosine and decimals as fractions."""
    if f.has(sp.Float):
        f = f.xreplace({fl: sp.Rational(str(fl)) for fl in f.atoms(sp.Float)})
    f = f.replace(sp.tan, lambda u: sp.sin(u) / sp.cos(u))
    f = f.replace(sp.cot, lambda u: sp.cos(u) / sp.sin(u))
    f = f.replace(sp.sec, lambda u: 1 / sp.cos(u))
    f = f.replace(sp.csc, lambda u: 1 / sp.sin(u))
    for node in sp.preorder_traversal(f):
        if isinstance(node, sp.Pow) and node.exp.has(x) and node.base.has(x):
            raise _Refuse(
                "a variable in both the base and the exponent is not in the class decided here",
                "outside_class",
            )
        if not isinstance(node, _ALLOWED):
            if node is sp.I or node.is_number:
                raise _Refuse(
                    "a complex or special constant is not in the class decided here",
                    "outside_class",
                )
            raise _Refuse(
                f"the function {type(node).__name__} is outside the class whose singular points are located",
                "outside_class",
            )
    return f


def _bases(f: sp.Expr, x: sp.Symbol) -> list[sp.Expr]:
    out: list[sp.Expr] = []
    for node in sp.preorder_traversal(f):
        base: sp.Expr | None = None
        if isinstance(node, sp.Pow):
            if node.exp.is_Integer and node.exp >= 0:
                continue
            base = node.base
        elif isinstance(node, sp.log):
            base = node.args[0]
        if base is not None and base.has(x) and base not in out:
            out.append(base)
    return out


def _zeros(base: sp.Expr, x: sp.Symbol, lo: sp.Expr, hi: sp.Expr) -> list[sp.Expr]:
    """The real zeros of `base` in the closed interval [lo, hi], exactly, or a refusal."""
    if base.free_symbols - {x}:
        raise _Refuse(
            "a base that contains a parameter has zeros that cannot be located exactly (with a numeric value for the parameter, such as an exponent of 1/2, they can; "
            "in a Bose or Fermi factor 1/(exp(a x) - 1) it is enough to declare a positive)",
            "unlocatable",
        )
    found: list[sp.Expr] = []
    if base.is_polynomial(x):
        poly = sp.Poly(base, x)
        if poly.degree() == 0:
            return []
        if all(coef.is_Rational for coef in poly.all_coeffs()):
            found = [r for r in sp.real_roots(poly)]
        else:
            roots = sp.roots(poly)
            if sum(roots.values()) != poly.degree():
                raise _Refuse(
                    "the real roots of a polynomial denominator could not be isolated exactly",
                    "unlocatable",
                )
            found = [r for r in roots if abs(sp.im(_num(r))) < sp.Float("1e-40")]
    else:
        domain = sp.Interval(
            -sp.oo if lo is -sp.oo else lo,
            sp.oo if hi is sp.oo else hi,
        )
        try:
            solved = sp.solveset(base, x, domain)
        except Exception as exc:
            raise _Refuse(
                "the zeros of a singular factor could not be located exactly", "unlocatable"
            ) from exc
        if solved is sp.S.EmptySet:
            return []
        if not isinstance(solved, sp.FiniteSet):
            raise _Refuse(
                "the zeros of a singular factor could not be located exactly "
                "(not a finite set of closed-form points)",
                "unlocatable",
            )
        found = list(solved)
    out: list[sp.Expr] = []
    for r in found:
        if _in_closed(r, lo, hi) and not any(_sign(r - o) == 0 for o in out):
            out.append(r)
    return out


def scan(f: sp.Expr, x: sp.Symbol, lower: sp.Expr, upper: sp.Expr, *, locate: bool = True) -> Scan:
    """Singular points of `f` on [lower, upper]: exact, or a refusal. Infinite ends are always listed."""
    f = prepare(f, x)
    params = f.free_symbols - {x}
    reversed_bounds = _sign(upper - lower) < 0
    lo, hi = (upper, lower) if reversed_bounds else (lower, upper)
    pts: list[sp.Expr] = []
    if locate:
        for base in _bases(f, x):
            for z in _zeros(base, x, lo, hi):
                if not any(_sign(z - o) == 0 for o in pts):
                    pts.append(z)
    if lo is not -sp.oo and hi is not sp.oo:
        pass
    ordered = sorted(pts, key=lambda p: float(sp.re(_num(p, 30))))
    points: list[_Point] = []
    if lo is -sp.oo:
        points.append(_Point(-sp.oo, "minus_infinity"))
    for p in ordered:
        if lo is not -sp.oo and _sign(p - lo) == 0:
            points.append(_Point(p, "lower_end"))
        elif hi is not sp.oo and _sign(p - hi) == 0:
            points.append(_Point(p, "upper_end"))
        else:
            points.append(_Point(p, "interior"))
    if hi is sp.oo:
        points.append(_Point(sp.oo, "plus_infinity"))
    return Scan(
        f=f,
        points=points,
        lower=lo,
        upper=hi,
        params=params,
        orientation=-1 if reversed_bounds else 1,
    )


def check_real_pieces(sc: Scan, x: sp.Symbol) -> None:
    """The integrand is a finite real number at an exact sample point of every piece between singular points."""
    if sc.params:
        return
    cuts: list[sp.Expr] = [p.c for p in sc.points if p.c.is_finite]
    lo, hi = sc.lower, sc.upper
    edges: list[sp.Expr] = [lo] if lo is not -sp.oo else []
    edges += [c for c in cuts if not any(_sign(c - e) == 0 for e in edges)]
    if hi is not sp.oo and not any(_sign(hi - e) == 0 for e in edges):
        edges.append(hi)
    edges.sort(key=lambda p: float(sp.re(_num(p, 30))))
    samples: list[sp.Expr] = []
    for left, right in itertools.pairwise(edges):
        mid = (left + right) / 2
        samples += [mid, (3 * left + right) / 4]
    if lo is -sp.oo:
        first = edges[0] if edges else sp.Integer(0)
        samples.append(first - 1)
    if hi is sp.oo:
        last = edges[-1] if edges else sp.Integer(0)
        samples.append(last + 1)
    for s in samples:
        try:
            v = sp.N(sc.f.subs(x, s), 30)
        except Exception as exc:
            raise _Refuse(
                "the integrand could not be evaluated between its singular points"
            ) from exc
        if v.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or abs(sp.im(v)) > sp.Float("1e-20"):
            raise _Refuse(
                "the integrand is not a finite real number on part of the interval "
                "(a root or logarithm of a negative number, or an undefined point)",
                "not_real",
            )


# --- leading behaviour -------------------------------------------------------------------------------
_T = sp.Dummy("t", positive=True)


def _at(f: sp.Expr, x: sp.Symbol, c: sp.Expr, direction: int) -> sp.Expr:
    """`f` as a function of t > 0 approaching c (direction +1: from the right, -1: from the left)."""
    if c is sp.oo:
        return f.subs(x, 1 / _T)
    if c is -sp.oo:
        return f.subs(x, -1 / _T)
    return f.subs(x, c + direction * _T)


def _decompose(lead: sp.Expr, t: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """`lead = C t^a (-log t)^b` as (C, a, b), or None when it has another shape."""
    coeff: sp.Expr = sp.Integer(1)
    alpha: sp.Expr = sp.Integer(0)
    beta: sp.Expr = sp.Integer(0)
    lt = sp.log(t)
    for factor in sp.Mul.make_args(sp.powsimp(sp.expand_power_base(lead, force=True), force=True)):
        if not factor.has(t):
            coeff *= factor
            continue
        base, exp = factor.as_base_exp()
        if base == t:
            alpha += exp
        elif base.has(lt) and not base.subs(lt, sp.Symbol("L_")).has(t):
            poly = sp.Poly(base.subs(lt, sp.Symbol("L_")), sp.Symbol("L_"))
            if poly.degree() != 1:
                return None
            a1 = poly.all_coeffs()[0]
            if a1.has(t):
                return None
            beta += exp
            sign_factor = (-a1) ** exp
            if sign_factor.is_real is False or sign_factor.has(sp.I):
                return None
            coeff *= sign_factor
        else:
            return None
    return coeff, alpha, beta


def _model(coeff: sp.Expr, alpha: sp.Expr, beta: sp.Expr, t: sp.Symbol) -> sp.Expr:
    return coeff * t**alpha * (-sp.log(t)) ** beta


def _sanity(g: sp.Expr, model: sp.Expr, t: sp.Symbol, tolerance: float) -> bool:
    """Numerical cross-check of the ratio at tiny scales (a check of the symbolic limit, never its source)."""
    if (g.free_symbols | model.free_symbols) - {t}:
        return True
    try:
        with mpmath.workdps(220):
            fn = sp.lambdify(t, g / model, "mpmath")
            for scale in SANITY_SCALES:
                ratio = fn(mpmath.mpf(scale))
                if abs(ratio - 1) > tolerance:
                    return False
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, NameError):
        return False
    return True


def _lead(g: sp.Expr, t: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """(C, a, b) with g ~ C t^a (-log t)^b as t -> 0+, the ratio limit being 1; None when not established."""
    try:
        lead = g.as_leading_term(t)
    except Exception:
        return None
    if lead == 0 or lead.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    parts = _decompose(lead, t)
    if parts is None:
        return None
    coeff, alpha, beta = parts
    if (
        coeff == 0
        or coeff.is_real is not True
        or coeff.has(t)
        or beta.has(t)
        or alpha.has(t)
        or beta.free_symbols
        or beta.is_real is not True
        or alpha.is_real is not True
    ):
        return None
    if coeff.free_symbols:
        return None
    model = _model(coeff, alpha, beta, t)
    try:
        ratio = sp.limit(g / model, t, 0, "+")
    except Exception:
        return None
    if ratio != 1:
        return None
    tolerance = 0.5 if beta != 0 else 1e-4
    if not _sanity(g, model, t, tolerance):
        return None
    return coeff, alpha, beta


def _converges(alpha: sp.Expr, beta: sp.Expr, at_infinity: bool) -> sp.Basic:
    """The comparison test for `x^a |log|^b` at 0+ (`a > -1`, or `a = -1, b < -1`) or at infinity (`a < -1`, ...)."""
    if beta < -1:
        return sp.Ge(alpha, -1) if not at_infinity else sp.Le(alpha, -1)
    return sp.Gt(alpha, -1) if not at_infinity else sp.Lt(alpha, -1)


def _from_lead(
    coeff: sp.Expr, alpha: sp.Expr, beta: sp.Expr, at_infinity: bool, *, oscillatory: bool = False
) -> _Local:
    # `alpha` is the exponent of t (= 1/x at infinity): in x it is -alpha.
    a_x = -alpha if at_infinity else alpha
    cond = _converges(a_x, beta, at_infinity)
    shown = f"|x-c|^{{{to_latex(alpha)}}}" if not at_infinity else f"x^{{{to_latex(a_x)}}}"
    verdict_test = (
        f"leading term, comparison with {shown} and (log)^{{{to_latex(beta)}}}: converges iff "
        f"{to_latex(cond) if cond.free_symbols else ('true' if cond == sp.true else 'false')}"
    )
    if cond == sp.true:
        return _Local("abs", verdict_test, a_x, beta, coeff)
    if cond == sp.false:
        return _Local("div", verdict_test, a_x, beta, coeff)
    return _Local("param", verdict_test, a_x, beta, coeff, condition=cond)


def _finite_limit(expr: sp.Expr, t: sp.Symbol) -> sp.Expr | None:
    try:
        v = sp.limit(expr, t, 0, "+")
    except Exception:
        return None
    if v.has(sp.Limit, sp.AccumBounds, sp.nan, sp.zoo) or v.free_symbols:
        return None
    return v


def _from_limits(g: sp.Expr, t: sp.Symbol, at_infinity: bool) -> _Local:
    """Exact limit tests when the leading term is not a power with logarithms (exponentials)."""
    absg = sp.Abs(g)
    if not at_infinity:
        bound = _finite_limit(absg, t)
        if bound is not None and bound.is_finite:
            return _Local(
                "abs",
                f"the integrand tends to {to_latex(bound)} at the point: it is bounded",
                exact_form=False,
            )
        grow = _finite_limit(t * absg, t)
        if grow is not None and grow.is_extended_positive:
            return _Local(
                "div", "t |f| does not tend to 0, so |f| >= c/t near the point", exact_form=False
            )
        mild = _finite_limit(sp.sqrt(t) * absg, t)
        if mild is not None and mild.is_finite:
            return _Local("abs", "sqrt(t) |f| is bounded, so |f| <= K t^(-1/2)", exact_form=False)
        return _Local("unknown", "the behaviour at the point is outside the cases decided exactly")
    level = _finite_limit(absg, t)
    if level is not None and level.is_extended_positive:
        return _Local(
            "div", "|f| tends to a positive limit or infinity at the end", exact_form=False
        )
    if level is not None and level == 0:
        slow = _finite_limit(absg / t, t)
        if slow is not None and slow.is_extended_positive:
            return _Local(
                "div", "x |f| does not tend to 0, so |f| >= c/x at the end", exact_form=False
            )
        fast = _finite_limit(absg / t**2, t)
        if fast is not None and fast.is_finite:
            return _Local("abs", "x^2 |f| is bounded, so |f| <= K/x^2", exact_form=False)
    return _Local("unknown", "the behaviour at the end is outside the cases decided exactly")


def _leading(expr: sp.Expr, x: sp.Symbol) -> tuple[int, sp.Expr] | None:
    """(degree, leading coefficient) of a polynomial in x whose coefficients are real, else None."""
    poly = expr.as_poly(x)
    if poly is None or any(a.has(x) or a.is_real is not True for a in poly.all_coeffs()):
        return None
    return (0, sp.Integer(0)) if poly.is_zero else (int(poly.degree()), poly.LC())


def _decays(f: sp.Expr, x: sp.Symbol, end: int) -> bool:
    """True when every term of f is `exp(q(x))` with q a polynomial that provably tends to -infinity at the end
    (`end` is +1 or -1), times factors bounded there by a power of |x|: a constant, a power of a polynomial, a
    logarithm of one, an exponential that does not grow, a sine or cosine of a real polynomial. Everything is read
    from the declared signs of the parameters; an undecided sign is False, never assumed."""

    def tends(q: sp.Expr) -> int | None:
        """-1, 0 or 1: q tends to -infinity, is constant, or tends to +infinity; None if not decided."""
        led = _leading(sp.expand(q), x)
        if led is None:
            return None
        degree, coeff = led
        if degree == 0:
            return 0
        towards = coeff if end == 1 or degree % 2 == 0 else -coeff
        return 1 if towards.is_positive else -1 if towards.is_negative else None

    def tame(factor: sp.Expr) -> bool:
        if not factor.has(x):
            return factor.is_finite is not False
        if isinstance(factor, sp.sin | sp.cos):
            return _leading(sp.expand(factor.args[0]), x) is not None
        if isinstance(factor, sp.log):
            inner = factor.args[0]
            if isinstance(inner, sp.exp):
                return tends(inner.args[0]) is not None
            return tends(inner) == 1
        if isinstance(factor, sp.Abs):
            return tame(factor.args[0])
        base, exponent = factor.as_base_exp()
        if exponent.has(x) or exponent.is_real is not True:
            return False
        if isinstance(base, sp.log | sp.sin | sp.cos | sp.Abs) and base is not factor:
            return bool(exponent.is_nonnegative) and tame(base)
        # a polynomial that tends to an infinity (or -infinity) is not 0 there, so a negative power is bounded
        return tends(base) in (1, -1)

    for term in sp.Add.make_args(sp.expand(f)):
        exponent: sp.Expr = sp.Integer(0)
        for factor in sp.Mul.make_args(term):
            if isinstance(factor, sp.exp):
                exponent += factor.args[0]
            elif not tame(factor):
                return False
        if tends(exponent) != -1:
            return False
    return True


def local(f: sp.Expr, x: sp.Symbol, c: sp.Expr, direction: int) -> _Local:
    """The convergence of the integral next to `c`, from one side (or at an infinite end)."""
    at_infinity = c is sp.oo or c is -sp.oo
    g = _at(f, x, c, direction)
    if at_infinity and g.free_symbols - {_T} and _decays(f, x, 1 if c is sp.oo else -1):
        return _Local(
            "abs",
            "every term is an exponential that decays, by the declared signs of its parameters, times factors that "
            "grow at most like a power, so |f| <= K/x^2",
            exact_form=False,
        )
    if at_infinity and g.has(sp.sin, sp.cos):
        return _oscillatory(f, x, c)
    parts = _lead(g, _T)
    if parts is not None:
        return _from_lead(*parts, at_infinity)
    if g.free_symbols - {_T}:
        parameters = sorted(g.free_symbols - {_T}, key=lambda s: s.name)
        not_real = ", ".join(s.name for s in parameters if s.is_real is not True)
        if not_real:
            return _Local(
                "unknown",
                f"a parameter in an exponent or coefficient ({not_real}) must be declared real, for example positive "
                "(and the leading behaviour is then decided only for a power of the variable)",
            )
        names = ", ".join(s.name for s in parameters)
        return _Local(
            "unknown",
            f"the declared assumptions on the parameters ({names}) do not decide the behaviour at this point: it is "
            "decided for a power of the variable, and at infinity for an exponential whose rate has a declared sign",
        )
    return _from_limits(g, _T, at_infinity)


def _oscillatory(f: sp.Expr, x: sp.Symbol, c: sp.Expr) -> _Local:
    """`g(x) sin(p x + q)`: Dirichlet's test, or the comparison test on `|g|`, at an infinite end."""
    factors = sp.Mul.make_args(f)
    osc = [a for a in factors if a.has(sp.sin, sp.cos)]
    if len(osc) != 1:
        return _Local(
            "unknown",
            "an oscillating factor that is not a single sine or cosine is outside the cases decided",
        )
    w = osc[0]
    absolute = isinstance(w, sp.Abs)
    if absolute:
        w = w.args[0]
    if not isinstance(w, sp.sin | sp.cos):
        return _Local(
            "unknown",
            "an oscillating factor that is not a single sine or cosine is outside the cases decided",
        )
    slope = sp.diff(w.args[0], x)
    if slope.has(x) or slope.free_symbols or slope == 0 or slope.is_real is not True:
        return _Local(
            "unknown",
            "the argument of the oscillating factor must be linear in x with a numeric slope",
        )
    g = sp.Mul(*[a for a in factors if a is not osc[0]])
    if g.has(sp.sin, sp.cos):
        return _Local("unknown", "more than one oscillating factor is outside the cases decided")
    t_g = _at(g, x, c, 1)
    parts = _lead(t_g, _T)
    if parts is not None:
        _, alpha, beta = parts
        a_x = -alpha
        integrable = bool(_converges(a_x, beta, True) == sp.true)
        to_zero = bool(a_x < 0 or (a_x == 0 and beta < 0))
        note = f"amplitude g ~ C x^{{{to_latex(a_x)}}} (log x)^{{{to_latex(beta)}}}"
    else:
        lim = _finite_limit(sp.Abs(t_g), _T)
        if lim is None:
            return _Local(
                "unknown", "the amplitude of the oscillation is outside the cases decided exactly"
            )
        if lim.is_extended_positive:
            integrable, to_zero, a_x, beta, _unused = (
                False,
                False,
                sp.Integer(0),
                sp.Integer(0),
                sp.Integer(1),
            )
            note = "the amplitude does not tend to 0"
        else:
            fast = _finite_limit(sp.Abs(t_g) / _T**2, _T)
            if fast is not None and fast.is_finite:
                integrable, to_zero, a_x, beta, _unused = (
                    True,
                    True,
                    sp.Integer(-2),
                    sp.Integer(0),
                    sp.Integer(1),
                )
                note = "the amplitude is bounded by K/x^2"
            else:
                return _Local(
                    "unknown",
                    "the amplitude of the oscillation is outside the cases decided exactly",
                )
    if integrable:
        return _Local(
            "abs", f"|f| <= |g|, and {note}: integrable by the comparison test", a_x, beta
        )
    if to_zero:
        if absolute:
            return _Local(
                "div",
                f"{note}; |sin| >= sin^2 = (1 - cos 2u)/2 and the cosine part converges (Dirichlet), "
                "while |g| is not integrable",
                a_x,
                beta,
            )
        return _Local(
            "cond",
            f"{note}: g tends to 0 and is eventually monotone, the antiderivative of the sine is bounded "
            "(Dirichlet), while |g| is not integrable by the comparison test",
            a_x,
            beta,
        )
    return _Local(
        "div",
        f"{note}: |g| stays above a positive constant, so the integral over one half-period does not tend to 0 "
        "(Cauchy criterion)",
        a_x,
        beta,
    )


_VERDICT_OF: dict[str, Verdict] = {
    "abs": "converges_absolutely",
    "cond": "converges_conditionally",
    "div": "diverges",
    "param": "conditional",
    "unknown": "not_verified",
}


# --- classification of the whole integral -------------------------------------------------------------
def _location(p: _Point) -> str:
    return str(to_latex(p.c))


def _point_report(p: _Point, loc: _Local, merged: Verdict) -> PointReport:
    return PointReport(
        location_latex=_location(p),
        role=p.role,
        verdict=merged,
        leading_latex=(
            None
            if loc.alpha is None
            else (
                f"{to_latex(loc.coeff)}\\,|x - c|^{{{to_latex(loc.alpha)}}}"
                if p.role in ("lower_end", "upper_end", "interior")
                else f"{to_latex(loc.coeff)}\\,x^{{{to_latex(loc.alpha)}}}"
            )
            if loc.coeff is not None
            else None
        ),
        exponent_latex=None if loc.alpha is None else str(to_latex(loc.alpha)),
        log_exponent_latex=None if loc.beta is None or loc.beta == 0 else str(to_latex(loc.beta)),
        test=loc.test,
    )


def _merge_sides(sides: list[_Local]) -> _Local:
    for s in sides:
        if s.verdict == "div":
            return s
    for s in sides:
        if s.verdict == "unknown":
            return s
    params = [s for s in sides if s.verdict == "param"]
    if params:
        cond: sp.Basic = sp.And(*[s.condition for s in params])
        return _Local(
            "param",
            params[0].test,
            params[0].alpha,
            params[0].beta,
            params[0].coeff,
            condition=cond,
        )
    for s in sides:
        if s.verdict == "cond":
            return s
    return sides[0]


@dataclass
class Classification:
    verdict: Verdict
    points: list[PointReport]
    condition: sp.Basic | None
    interior_divergent: list[_Point]
    other_divergent: bool
    reason: str
    locals: dict[int, list[_Local]]
    scan: Scan


def classify(sc: Scan, x: sp.Symbol, *, deadline: float | None = None) -> Classification:
    """The verdict for the ordinary improper integral over the scanned interval."""
    reports: list[PointReport] = []
    locs: dict[int, list[_Local]] = {}
    merged_all: list[_Local] = []
    interior_div: list[_Point] = []
    other_div = False
    for i, p in enumerate(sc.points):
        if p.role == "lower_end":
            sides = [local(sc.f, x, p.c, 1)]
        elif p.role == "upper_end":
            sides = [local(sc.f, x, p.c, -1)]
        elif p.role == "interior":
            sides = [local(sc.f, x, p.c, 1), local(sc.f, x, p.c, -1)]
        else:
            sides = [local(sc.f, x, p.c, 1)]
        locs[i] = sides
        merged = _merge_sides(sides)
        merged_all.append(merged)
        verdict_of: Verdict = _VERDICT_OF[merged.verdict]
        reports.append(_point_report(p, merged, verdict_of))
        if merged.verdict == "div":
            if p.role == "interior":
                interior_div.append(p)
            else:
                other_div = True
    if any(m.verdict == "div" for m in merged_all):
        return Classification(
            "diverges",
            reports,
            None,
            interior_div,
            other_div,
            "a singular point or end diverges",
            locs,
            sc,
        )
    unknown = [m for m in merged_all if m.verdict == "unknown"]
    if unknown:
        return Classification("not_verified", reports, None, [], False, unknown[0].test, locs, sc)
    params = [m for m in merged_all if m.verdict == "param"]
    if params:
        bad = [
            s
            for s in set().union(
                *[m.condition.free_symbols for m in params if m.condition is not None]
            )
            if s.is_real is not True
        ]
        if bad:
            return Classification(
                "not_verified",
                reports,
                None,
                [],
                False,
                "a parameter in an exponent must be declared real to state when the integral converges: "
                f"declare {', '.join(sorted(s.name for s in bad))} real (or give its sign, for example positive)",
                locs,
                sc,
            )
        cond = sp.And(*[m.condition for m in params if m.condition is not None])
        return Classification(
            "conditional",
            reports,
            cond,
            [],
            False,
            "converges exactly under the stated condition",
            locs,
            sc,
        )
    if any(m.verdict == "cond" for m in merged_all):
        return Classification("converges_conditionally", reports, None, [], False, "", locs, sc)
    return Classification("converges_absolutely", reports, None, [], False, "", locs, sc)


# --- the numerical value of a convergent integral (a check, never the decision) ---------------------------
def _mp(value: sp.Expr) -> mpmath.mpf:
    if value is sp.oo:
        return mpmath.inf
    if value is -sp.oo:
        return -mpmath.inf
    return mpmath.mpf(str(sp.N(value, mpmath.mp.dps + 10)))


def _pieces(sc: Scan) -> list[sp.Expr]:
    cuts = [p.c for p in sc.points]
    ends = [sc.lower, *cuts, sc.upper]
    uniq: list[sp.Expr] = []
    for e in ends:
        if not any((e is o) or (e.is_finite and o.is_finite and _sign(e - o) == 0) for o in uniq):
            uniq.append(e)
    return sorted(
        uniq,
        key=lambda p: (
            float("-inf")
            if p is -sp.oo
            else float("inf")
            if p is sp.oo
            else float(sp.re(_num(p, 30)))
        ),
    )


def _neg(value: mpmath.mpf) -> mpmath.mpf:
    """-value without rounding to the working precision of the caller (mpmath rounds a negation to it)."""
    with mpmath.workdps(VALUE_DPS + 10):
        return -value


def numeric_value(
    sc: Scan, x: sp.Symbol, *, oscillation: sp.Expr | None = None
) -> tuple[mpmath.mpf, float] | None:
    """The integral by tanh-sinh quadrature with each singular point an endpoint, split at interior ones.

    Returns (value, error estimate) at 30 digits, or None when mpmath cannot evaluate it. `oscillation` is
    the angular frequency of a sine or cosine factor on an infinite tail, which uses `quadosc`.
    """
    pieces = _pieces(sc)
    fn = sp.lambdify(x, sc.f, "mpmath")
    total = mpmath.mpf(0)
    err = mpmath.mpf(0)
    try:
        with mpmath.workdps(VALUE_DPS + 10):
            for left, right in itertools.pairwise(pieces):
                a, b = _mp(left), _mp(right)
                if oscillation is not None and (b == mpmath.inf or a == -mpmath.inf):
                    omega = mpmath.mpf(str(sp.N(abs(oscillation), VALUE_DPS + 10)))
                    value = mpmath.quadosc(fn, [a, b], omega=omega)
                    total += value
                    err += abs(value) * mpmath.mpf(10) ** (-(VALUE_DPS - 4))
                    continue
                value, e = mpmath.quad(fn, [a, b], error=True)
                if (
                    e > ERROR_TOL * max(1.0, float(abs(value)))
                    and mpmath.isfinite(a)
                    and mpmath.isfinite(b)
                ):
                    value, e = _exp_ends(fn, a, b)
                total += value
                err += e
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None
    if total != total or err != err:
        return None
    return total, float(err)


def _exp_ends(fn, a: mpmath.mpf, b: mpmath.mpf) -> tuple[mpmath.mpf, mpmath.mpf]:  # type: ignore[no-untyped-def]
    """A finite piece with endpoint singularities of logarithmic strength: each half by x = end -+ h e^(-u), u in
    [0, oo), which turns a power or log singularity into a decaying integrand that tanh-sinh handles at full precision."""
    half = (b - a) / 2

    def safe(x: mpmath.mpf) -> mpmath.mpf:
        try:
            return fn(x)
        except (ZeroDivisionError, ValueError, OverflowError):
            return mpmath.mpf(0)

    def left(u: mpmath.mpf) -> mpmath.mpf:
        w = half * mpmath.exp(-u)
        return safe(a + w) * w if a + w != a else mpmath.mpf(0)

    def right(u: mpmath.mpf) -> mpmath.mpf:
        w = half * mpmath.exp(-u)
        return safe(b - w) * w if b - w != b else mpmath.mpf(0)

    v1, e1 = mpmath.quad(left, [0, mpmath.inf], error=True)
    v2, e2 = mpmath.quad(right, [0, mpmath.inf], error=True)
    return v1 + v2, e1 + e2


# --- principal value -----------------------------------------------------------------------------------
@dataclass
class PrincipalValue:
    ok: bool
    code: str | None
    reason: str
    residues: list[tuple[sp.Expr, sp.Expr]]  # (pole, residue)
    remainder: sp.Expr | None
    value: sp.Expr | None
    numeric: mpmath.mpf | None


def _residue(f: sp.Expr, x: sp.Symbol, c: sp.Expr) -> sp.Expr:
    """The common limit of (x - c) f(x) from both sides, or a typed refusal (not a simple pole)."""
    t = _T
    right = sp.limit(t * f.subs(x, c + t), t, 0, "+")
    left = sp.limit(-t * f.subs(x, c - t), t, 0, "+")
    for v in (right, left):
        if (
            v.has(sp.Limit, sp.AccumBounds, sp.nan, sp.zoo, sp.oo, -sp.oo)
            or v.free_symbols
            or v == 0
        ):
            raise _Refuse(
                "the singularity is not a simple pole (the residue does not exist as a nonzero finite limit)",
                "pv_not_simple_pole",
            )
    if sp.simplify(right - left) != 0:
        raise _Refuse(
            "the two sides of the singularity do not cancel (it is not a simple pole)",
            "pv_not_simple_pole",
        )
    return sp.simplify(right)


def _symmetric_numeric(sc: Scan, x: sp.Symbol, poles: list[sp.Expr]) -> mpmath.mpf | None:
    """The principal value by symmetric excision, with no residue: the poles cancel in f(c + u) + f(c - u)."""
    fn = sp.lambdify(x, sc.f, "mpmath")
    a, b = sc.lower, sc.upper
    ordered = sorted(poles, key=lambda p: float(_num(p, 30)))
    others = [p.c for p in sc.points if p.role == "interior" and p.c not in ordered]
    bounds: list[sp.Expr] = [a]
    for p, q in itertools.pairwise(ordered):
        bounds.append((p + q) / 2)
    bounds.append(b)
    total = mpmath.mpf(0)
    tiny = mpmath.mpf(10) ** (-(3 * VALUE_DPS))
    try:
        with mpmath.workdps(3 * VALUE_DPS + 20):
            for (lo, hi), c in zip(itertools.pairwise(bounds), ordered, strict=True):
                cm, lm, hm = _mp(c), _mp(lo), _mp(hi)
                radius = min(cm - lm, hm - cm)

                def pair(u: mpmath.mpf, cm: mpmath.mpf = cm) -> mpmath.mpf:
                    if abs(u) < tiny:
                        return mpmath.mpf(0)
                    return fn(cm + u) + fn(cm - u)

                cuts = [mpmath.mpf(0)]
                for s in others:
                    d = abs(_mp(s) - cm)
                    if 0 < d < radius:
                        cuts.append(d)
                cuts = sorted({*cuts, radius})
                total += mpmath.quad(pair, cuts)
                if hm - cm > radius:
                    edge = [cm + radius, hm]
                    inner = [_mp(s) for s in others if cm + radius < _mp(s) < hm]
                    total += mpmath.quad(fn, sorted([edge[0], *inner, edge[1]]))
                elif cm - lm > radius:
                    inner = [_mp(s) for s in others if lm < _mp(s) < cm - radius]
                    total += mpmath.quad(fn, sorted([lm, *inner, cm - radius]))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None
    return total


def principal_value(
    sc: Scan, x: sp.Symbol, poles: list[_Point], want_value: bool
) -> PrincipalValue:
    """The Cauchy principal value over a finite interval with simple interior poles, or the reason it is refused."""
    f = sc.f
    if sc.lower is -sp.oo or sc.upper is sp.oo:
        return PrincipalValue(
            False,
            "pv_at_infinity_unsupported",
            "a principal value at infinite ends (a symmetric limit) is not an improper integral and is not "
            "offered here",
            [],
            None,
            None,
            None,
        )
    pole_points = [p.c for p in poles]
    try:
        residues = [(c, _residue(f, x, c)) for c in pole_points]
    except _Refuse as exc:
        # a higher-order pole: the leading exponent is below -1
        code = exc.code or "pv_not_simple_pole"
        for p in poles:
            loc = local(f, x, p.c, 1)
            if loc.alpha is not None and loc.alpha < -1 and code == "pv_not_simple_pole":
                code = "pv_not_defined_higher_order_pole"
        reason = (
            "a pole of order 2 or more has no principal value (1/x^2 needs a Hadamard finite part, which is a "
            "different object)"
            if code == "pv_not_defined_higher_order_pole"
            else exc.reason
        )
        return PrincipalValue(False, code, reason, [], None, None, None)
    pole_sum = sum((r / (x - c) for c, r in residues), sp.Integer(0))
    remainder = (
        sp.cancel(sp.together(f - pole_sum))
        if f.is_rational_function(x)
        else sp.simplify(f - pole_sum)
    )
    rem_scan = scan(remainder, x, sc.lower, sc.upper)
    check_real_pieces(rem_scan, x)
    rem_class = classify(rem_scan, x)
    if rem_class.verdict not in ("converges_absolutely", "converges_conditionally"):
        return PrincipalValue(
            False,
            "pv_not_simple_pole",
            "after removing the simple poles the rest of the integrand is not integrable",
            residues,
            remainder,
            None,
            None,
        )
    symmetric = _symmetric_numeric(sc, x, pole_points)
    if symmetric is None:
        return PrincipalValue(True, None, "", residues, remainder, None, None)
    numeric = symmetric
    if not want_value:
        return PrincipalValue(True, None, "", residues, remainder, None, numeric)
    value: sp.Expr | None = None
    try:
        inner = (
            sp.integrate(remainder, (x, sc.lower, sc.upper)) if remainder != 0 else sp.Integer(0)
        )
    except Exception:
        inner = None
    if inner is not None and not inner.has(sp.Integral, sp.oo, -sp.oo, sp.zoo, sp.nan, sp.I):
        logs = sum(
            (r * sp.log((sc.upper - c) / (c - sc.lower)) for c, r in residues), sp.Integer(0)
        )
        candidate = sp.simplify(inner + logs)
        with mpmath.workdps(VALUE_DPS + 10):
            cand = mpmath.mpf(str(sp.N(candidate, VALUE_DPS + 10)))
        if abs(cand - symmetric) <= mpmath.mpf(str(float(VALUE_TOL))) * max(1, abs(symmetric)):
            value = candidate
    return PrincipalValue(True, None, "", residues, remainder, value, numeric)


def run_with_clock(deadline: float | None, fn):  # type: ignore[no-untyped-def]
    """Run `fn` under the classification clock; `TimeUp` is a refusal, never a verdict."""
    stop = (
        (time.monotonic() + CLASSIFY_SECONDS)
        if deadline is None
        else min(deadline, time.monotonic() + CLASSIFY_SECONDS)
    )
    try:
        with stop_at(stop):
            return fn()
    except TimeUp as exc:
        raise _Refuse(
            "the time budget ended before the singular points could be classified exactly: nothing is concluded",
            "clock",
        ) from exc


# --- the gate: what `integrate` calls before its ordinary routes --------------------------------------------
ClaimVerdict = Literal["confirmed", "differs", "not_confirmed"]


def _slope(f: sp.Expr, x: sp.Symbol) -> sp.Expr | None:
    for node in sp.preorder_traversal(f):
        if isinstance(node, sp.sin | sp.cos):
            d = sp.diff(node.args[0], x)
            if not d.has(x) and not d.free_symbols and d != 0:
                return d
    return None


def _read_target(text: str, data: ExpressionInput, limits: Limits) -> sp.Expr | None:
    from .models import ExpressionInput
    from .ops import parse_expression

    try:
        value = parse_expression(
            ExpressionInput(
                input=text,
                format=data.format,
                assumptions=data.assumptions,
            ),
            limits,
        )
    except Exception:
        return None
    return value if not value.free_symbols and value.is_real is not False else None


_DECIMAL = re.compile(r"^\s*[+-]?\d*\.(\d+)\s*$")


def _claim(
    target: sp.Expr | None, text: str, value: mpmath.mpf | None, err: float | None
) -> ClaimVerdict:
    """The user's value against the verified number: an exact value to 20 digits, a decimal to its stated digits (at
    least 6, so that a rough number is never taken as confirmation)."""
    if target is None or value is None:
        return "not_confirmed"
    if err is not None and err > ERROR_TOL * max(1.0, float(abs(value))):
        return "not_confirmed"
    decimal = _DECIMAL.match(text)
    with mpmath.workdps(VALUE_DPS + 10):
        want = mpmath.mpf(str(sp.N(target, VALUE_DPS + 10)))
        gap = abs(want - value)
        if decimal is not None:
            digits = len(decimal.group(1))
            if digits < 6:
                return "not_confirmed"
            return (
                "confirmed" if gap <= mpmath.mpf(5) * mpmath.mpf(10) ** (-digits - 1) else "differs"
            )
        return (
            "confirmed"
            if gap <= mpmath.mpf(str(float(VALUE_TOL))) * max(1, abs(value))
            else "differs"
        )


class Thermal(NamedTuple):
    """`const x^power e^{m rate x} / (e^{rate x} + sign)^m` with m = 1 (an occupation) or m = 2 (its derivative)."""

    const: sp.Expr
    power: sp.Rational
    rate: sp.Expr
    sign: int  # -1 for a Bose factor, +1 for a Fermi factor
    order: int

    def core(self, u: sp.Symbol) -> sp.Expr:
        """The integrand in u = rate x without its constant: it has no parameter."""
        top = u**self.power * (sp.exp(u) if self.order == 2 else 1)
        return top / (sp.exp(u) + self.sign) ** self.order

    def value(self) -> sp.Expr | None:
        """The integral over (0, oo): Gamma(s) zeta(s) for Bose, with the factor 1 - 2^(1-s) for Fermi, None if divergent."""
        s = self.power + 2 - self.order  # one integration by parts takes order 2 to order 1
        scale = self.const / self.rate ** (self.power + 1)
        if self.power <= -1 or (self.sign == -1 and s <= 1):
            return None
        head = sp.gamma(self.power + 1)
        if self.sign == -1:
            return scale * head * sp.zeta(s)
        if s == 1:
            return scale * head * sp.log(2)
        return scale * head * (1 - 2 ** (1 - s)) * sp.zeta(s)


def thermal(f: sp.Expr, x: sp.Symbol) -> Thermal | None:
    """Read `f` as a Bose or Fermi integrand, or None. The rate must be provably positive; nothing is guessed."""
    const: sp.Expr = sp.Integer(1)
    power: sp.Expr = sp.Integer(0)
    growth: sp.Expr = sp.Integer(0)  # the coefficient of x in the exponentials of the numerator
    bracket: tuple[sp.Expr, sp.Expr, sp.Expr, int] | None = None  # (p e^{r x} + q)^-m
    for factor in sp.Mul.make_args(sp.powsimp(sp.powdenest(f))):
        base, exponent = factor.as_base_exp()
        if not factor.has(x):
            const *= factor
        elif base == x and exponent.is_Rational:
            power += exponent
        elif isinstance(factor, sp.exp):
            slope = sp.expand(factor.args[0]).coeff(x, 1)
            if sp.simplify(factor.args[0] - slope * x) != 0:
                return None
            growth += slope
        elif bracket is None and exponent in (-1, -2) and base.is_Add:
            grown = [t for t in base.args if t.has(x)]
            if len(grown) != 1:
                return None
            scale, waves = grown[0].as_independent(x)
            if not isinstance(waves, sp.exp):
                return None
            rate = sp.expand(waves.args[0]).coeff(x, 1)
            if sp.simplify(waves.args[0] - rate * x) != 0:
                return None
            bracket = (scale, base - grown[0], rate, -int(exponent))
        else:
            return None
    if bracket is None or not power.is_Rational:
        return None
    lead, rest, rate, order = bracket
    if rate.is_negative:  # (p e^{-a x} + q) = e^{-a x} (q e^{a x} + p)
        growth -= order * rate
        lead, rest, rate = rest, lead, -rate
    sign = next((s for s in (-1, 1) if sp.simplify(rest - s * lead) == 0), None)
    if sign is None or lead.is_zero is not False or rate.is_positive is not True:
        return None
    if sp.simplify(growth - (order - 1) * rate) != 0:
        return None
    return Thermal(const / lead**order, sp.Rational(power), rate, sign, order)


def _parameter_free(f: sp.Expr, x: sp.Symbol, lower: sp.Expr, upper: sp.Expr) -> sp.Expr:
    """The same convergence question with no parameter: u = a x in a Bose or Fermi integral over (0, oo)."""
    if not f.free_symbols - {x} or lower != 0 or upper is not sp.oo:
        return f
    read = thermal(f, x)
    return f if read is None or read.const.is_zero is not False else read.core(x)


def gate(
    f: sp.Expr,
    symbol: sp.Symbol,
    low: sp.Expr | None,
    high: sp.Expr | None,
    *,
    kind: IntegralKind | None,
    target: str | None,
    verdict_only: bool,
    data: ExpressionInput,
    limits: Limits,
    base: dict[str, object],
    notation: str,
    deadline: float,
) -> tuple[IntegrateResult | None, ImproperReport | None]:
    """(result, report): a finished `IntegrateResult`, or None to continue with the ordinary routes, and the report
    to attach to what they return. Nothing here runs unless the integrand has a singular point or an infinite end."""
    from .integrate import IntegrateResult, QuadratureVerification, target_note
    from .models import Status
    from .notation.models import InputCode, InputDiagnostic

    if low is None or high is None or low.free_symbols or high.free_symbols:
        return None, None
    param_mode = bool(f.free_symbols - {symbol})
    common: dict[str, object] = {
        **base,
        "definite": True,
        "lower_latex": to_latex(low),
        "upper_latex": to_latex(high),
        "notation_latex": notation,
    }

    def refuse(
        status: Status, message: str, report: ImproperReport, code: InputCode | None = None
    ) -> IntegrateResult:
        diag = (
            InputDiagnostic(code=code, field="kind", symbols=[], recoverable=False)
            if code is not None
            else None
        )
        return IntegrateResult(
            status=status,
            message=message,
            improper=report,
            diagnostic=diag,
            integral_kind=None,
            **common,
        )

    def undecided(
        reason: str, code: str | None
    ) -> tuple[IntegrateResult | None, ImproperReport | None]:
        report = ImproperReport(
            requested_kind=kind, verdict="not_verified", reason=reason, reason_code=code
        )
        if param_mode or code == "outside_class":
            return None, report if code != "outside_class" else None
        return (
            refuse(
                Status.NOT_VERIFIED,
                f"Convergence is not verified: {reason}. Nothing is concluded from quadrature.",
                report,
            ),
            report,
        )

    try:
        sc = run_with_clock(
            deadline, lambda: scan(_parameter_free(f, symbol, low, high), symbol, low, high)
        )
        if sc.trivial:
            return None, None
        if _sign(high - low) == 0:
            # a zero-width interval is 0 by definition, whatever the integrand does at that point (the measure of a
            # point is 0): no singular point is classified, and no divergence or principal value arises
            zero_report = ImproperReport(
                requested_kind=kind,
                verdict="converges_absolutely",
                reason="The interval has zero width, so the integral is 0 by definition.",
            )
            return (
                IntegrateResult(
                    status=Status.OK,
                    result_latex="0",
                    result_text="0",
                    numeric="0",
                    notes=[
                        "A zero-width interval: the integral is 0 by definition, not by quadrature."
                    ],
                    message="The interval has zero width, so the integral is 0 by definition.",
                    improper=zero_report,
                    integral_kind=None,
                    **common,
                ),
                zero_report,
            )
        run_with_clock(deadline, lambda: check_real_pieces(sc, symbol))
        cls = run_with_clock(deadline, lambda: classify(sc, symbol))
    except _Refuse as exc:
        return undecided(exc.reason, exc.code)
    except Exception:  # SymPy raises many things for what it cannot do
        return undecided("the singular points could not be analysed exactly", "unlocatable")

    ordinary = cls.verdict
    report = ImproperReport(
        requested_kind=kind,
        verdict=ordinary,
        condition_latex=None if cls.condition is None else str(to_latex(cls.condition)),
        points=cls.points,
        reason=cls.reason,
    )
    if ordinary == "not_verified":
        if param_mode:
            return None, report
        return refuse(
            Status.NOT_VERIFIED, f"Convergence is not verified: {cls.reason}.", report
        ), report

    only_interior = (
        ordinary == "diverges" and bool(cls.interior_divergent) and not cls.other_divergent
    )
    infinite = any(p.role in ("minus_infinity", "plus_infinity") for p in sc.points)

    # a principal value was asked for
    if kind == "principal_value":
        if infinite:
            report.reason_code = "pv_at_infinity_unsupported"
            report.reason = (
                "A principal value over an infinite range is a symmetric limit, not an improper integral; "
                "it is not offered."
            )
            return (
                refuse(
                    Status.UNSUPPORTED,
                    report.reason,
                    report,
                    InputCode.PV_AT_INFINITY_UNSUPPORTED,
                ),
                report,
            )
        if ordinary == "diverges" and not only_interior:
            report.reason = (
                "The integral diverges at an end point or a point that is not an interior pole; a principal "
                "value cannot repair that."
            )
            return refuse(Status.UNSUPPORTED, report.reason, report), report
        if only_interior:
            return _principal_value_result(
                sc, symbol, cls, report, common, target, verdict_only, data, limits, deadline
            ), report
        report.reason = (
            "The ordinary improper integral converges, so the principal value is the same number."
        )

    if ordinary == "diverges":
        if only_interior and kind in (None, "ordinary"):
            report.reason_code = "improper_kind_missing"
            report.reason = (
                "The integrand has a non-integrable singularity at an interior point, so the ordinary integral "
                "diverges. Say whether you mean the Cauchy principal value."
            )
            return (
                refuse(
                    Status.NOT_VERIFIED,
                    report.reason,
                    report,
                    InputCode.IMPROPER_KIND_MISSING,
                ),
                report,
            )
        report.reason = report.reason or "The integral diverges."
        return (
            refuse(
                Status.NOT_VERIFIED,
                "The integral diverges (verified by the comparison test). It has no value, so none is shown.",
                report,
            ),
            report,
        )
    if ordinary == "conditional":
        if kind == "principal_value":
            return None, report
        return (
            IntegrateResult(
                status=Status.OK,
                message=(
                    f"Convergence depends on the parameter: it converges exactly when "
                    f"{sp.sstr(cls.condition)} (and diverges otherwise). The parameter is declared real."
                ),
                improper=report,
                integral_kind="improper",
                **common,
            ),
            report,
        )
    if param_mode:
        return None, report  # the ordinary routes give the value; the verdict is attached

    # a convergent improper integral
    slope = _slope(f, symbol) if infinite else None
    pair = run_numeric(sc, symbol, slope)
    if pair is not None and sc.orientation < 0:
        pair = (_neg(pair[0]), pair[1])  # the scan integrates over the sorted interval
    value_text: tuple[sp.Expr | None, str | None] = (None, None)
    if not verdict_only and target is None:
        value_text = (_closed_form(sc, symbol, pair, deadline), None)
        # no verified closed form: the verdict stands (exact), the value is simply not shown
    claim: ClaimVerdict | None = None
    claimed_latex: str | None = None
    note: str | None = None
    if target is not None:
        read = _read_target(target, data, limits)
        claimed_latex = None if read is None else str(to_latex(read))
        note = target_note(target, data, limits, set()) if read is None else None
        claim = _claim(read, target, pair[0] if pair else None, pair[1] if pair else None)
    quad = QuadratureVerification(
        method=(
            f"tanh-sinh quadrature (mpmath, {VALUE_DPS} digits) with every singular point an end point of its "
            "piece, split at interior singular points"
        ),
        points_checked=1,
        points_agreed=1
        if (pair is not None and pair[1] <= ERROR_TOL * max(1.0, float(abs(pair[0]))))
        else 0,
        passed=pair is not None and pair[1] <= ERROR_TOL * max(1.0, float(abs(pair[0]))),
        note="the value agrees with quadrature that treats the singularity as an end point",
    )
    value = value_text[0]
    shown_value = value if claim in (None, "confirmed") else None
    numeric = None
    if shown_value is not None and not shown_value.free_symbols:
        numeric = str(sp.N(shown_value, 15))
    kind_out: IntegralKind = "improper"
    message = {
        "converges_absolutely": "The integral converges absolutely (comparison test at every singular point or end).",
        "converges_conditionally": (
            "The integral converges conditionally: the improper integral exists, but the integral of the "
            "absolute value diverges."
        ),
    }[ordinary]
    if value is None and claim is None and not verdict_only:
        message += (
            " No closed-form value could be verified against quadrature, so no value is shown."
        )
    if claim == "confirmed":
        message += " Your value agrees with the verified value."
    elif claim == "differs":
        message += " Your value differs from the verified value; the verified value is not shown."
    elif claim == "not_confirmed":
        message += (
            " Your value could not be confirmed: it could not be read as an exact number or a decimal with at "
            "least 6 digits, or the numerical check was not reliable here."
        )
    result = IntegrateResult(
        status=Status.OK,
        result_latex=None if shown_value is None else to_latex(shown_value),
        result_text=None if shown_value is None else str(shown_value),
        numeric=numeric,
        quadrature=quad if shown_value is not None or claim is not None else None,
        notes=["Convergence was decided by an exact argument; quadrature only checks the value."],
        message=message,
        improper=report,
        integral_kind=kind_out,
        claimed_latex=claimed_latex,
        claim_verdict=claim,
        claim_note=note if claim == "not_confirmed" else None,
        **common,
    )
    return result, report


def run_numeric(sc: Scan, x: sp.Symbol, slope: sp.Expr | None) -> tuple[mpmath.mpf, float] | None:
    try:
        return numeric_value(sc, x, oscillation=slope)
    except Exception:
        return None


def _closed_form(
    sc: Scan, x: sp.Symbol, pair: tuple[mpmath.mpf, float] | None, deadline: float
) -> sp.Expr | None:
    """SymPy's value of a convergent integral, kept only if it agrees with the quadrature at 20 digits."""
    if pair is None or pair[1] > ERROR_TOL * max(1.0, float(abs(pair[0]))):
        return None
    try:
        known = thermal(sc.f, x) if sc.lower == 0 and sc.upper is sp.oo else None
        proposed = None if known is None else known.value()
        with stop_at(min(deadline, time.monotonic() + CLASSIFY_SECONDS)):
            raw = (
                proposed
                if proposed is not None
                else sp.integrate(sc.f, (x, sc.lower, sc.upper), conds="separate")
            )
    except Exception:
        return None
    value, cond = raw if isinstance(raw, tuple) else (raw, sp.true)
    if (cond is not sp.true and cond is not True) or value.has(
        sp.Integral, sp.oo, -sp.oo, sp.zoo, sp.nan
    ):
        value = _by_antiderivative(sc, x, deadline)
        if value is None:
            return None
    if sc.orientation < 0:
        value = -value  # integrated over the sorted interval
    try:
        with mpmath.workdps(VALUE_DPS + 10):
            cand = sp.N(value, VALUE_DPS + 10)
            if abs(sp.im(cand)) > sp.Float("1e-25"):
                return None
            gap = abs(mpmath.mpf(str(sp.re(cand))) - pair[0])
            if gap > mpmath.mpf(str(float(VALUE_TOL))) * max(1, abs(pair[0])):
                return None
    except (TypeError, ValueError):
        return None
    try:
        tidy = sp.simplify(value) if sp.count_ops(value) < 60 else value
    except Exception:
        tidy = value
    return tidy


def _by_antiderivative(sc: Scan, x: sp.Symbol, deadline: float) -> sp.Expr | None:
    """A candidate value as the difference of one-sided limits of an antiderivative, piece by piece (a candidate only:
    the caller compares it with quadrature)."""
    try:
        with stop_at(min(deadline, time.monotonic() + CLASSIFY_SECONDS)):
            anti = sp.integrate(sc.f, x)
            if anti.has(sp.Integral):
                return None
            pieces = _pieces(sc)
            total: sp.Expr = sp.Integer(0)
            for left, right in itertools.pairwise(pieces):
                branch = _branch(anti, x, left, right)
                if branch is None:
                    return None
                upper = sp.limit(branch, x, right, "-")
                lower = sp.limit(branch, x, left, "+")
                total += upper - lower
            if total.has(sp.oo, -sp.oo, sp.zoo, sp.nan, sp.Integral):
                return None
            return sp.simplify(total)
    except Exception:
        return None


def _branch(anti: sp.Expr, x: sp.Symbol, left: sp.Expr, right: sp.Expr) -> sp.Expr | None:
    """The expression of a Piecewise antiderivative whose condition holds at sample points across the piece."""
    if not isinstance(anti, sp.Piecewise):
        return anti
    lo = left if left is not -sp.oo else (right - 10 if right is not sp.oo else sp.Integer(-10))
    hi = right if right is not sp.oo else lo + 10
    samples = [lo + (hi - lo) * sp.Rational(k, 10) for k in (1, 3, 5, 7, 9)]
    for expr, cond in anti.args:
        try:
            if all(bool(cond.subs(x, s)) for s in samples):
                return expr
        except Exception:  # noqa: S112 - a condition SymPy cannot evaluate rules the branch out
            continue
    return None


def _principal_value_result(
    sc: Scan,
    x: sp.Symbol,
    cls: Classification,
    report: ImproperReport,
    common: dict[str, object],
    target: str | None,
    verdict_only: bool,
    data: ExpressionInput,
    limits: Limits,
    deadline: float,
) -> IntegrateResult:
    from .integrate import IntegrateResult, QuadratureVerification, target_note
    from .models import Status
    from .notation.models import InputCode, InputDiagnostic

    try:
        pv = run_with_clock(
            deadline,
            lambda: principal_value(
                sc, x, cls.interior_divergent, not verdict_only and target is None
            ),
        )
    except _Refuse as exc:
        pv = PrincipalValue(
            False, exc.code or "pv_not_simple_pole", exc.reason, [], None, None, None
        )
    except Exception:
        pv = PrincipalValue(
            False,
            "pv_not_simple_pole",
            "the principal value could not be established exactly",
            [],
            None,
            None,
            None,
        )
    if not pv.ok:
        code = {
            "pv_not_defined_higher_order_pole": InputCode.PV_NOT_DEFINED_HIGHER_ORDER_POLE,
            "pv_at_infinity_unsupported": InputCode.PV_AT_INFINITY_UNSUPPORTED,
        }.get(pv.code or "", InputCode.PV_NOT_SIMPLE_POLE)
        report.reason_code = code.value
        report.reason = pv.reason
        return IntegrateResult(
            status=Status.UNSUPPORTED,
            message=(
                f"The ordinary integral diverges, and it has no Cauchy principal value here: {pv.reason}."
            ),
            improper=report,
            diagnostic=InputDiagnostic(code=code, field="kind", symbols=[], recoverable=False),
            **common,
        )
    report.verdict = "pv_only"
    report.ordinary_verdict = "diverges"
    numeric_pv = pv.numeric
    pv_value = pv.value
    if sc.orientation < 0:  # the principal value was taken over the sorted interval
        numeric_pv = None if numeric_pv is None else _neg(numeric_pv)
        pv_value = None if pv_value is None else -pv_value
    claim: ClaimVerdict | None = None
    claimed_latex: str | None = None
    note: str | None = None
    if target is not None:
        read = _read_target(target, data, limits)
        claimed_latex = None if read is None else str(to_latex(read))
        note = target_note(target, data, limits, set()) if read is None else None
        claim = _claim(read, target, numeric_pv, None)
    shown = pv_value if claim in (None, "confirmed") and not verdict_only else None
    message = (
        "The ordinary improper integral diverges, but the Cauchy principal value exists "
        "(symmetric excision of simple poles)."
    )
    if shown is not None:
        message += " The value below is the principal value, not the integral."
    if claim == "confirmed":
        message += " Your value agrees with the principal value."
    elif claim == "differs":
        message += " Your value differs from the principal value; it is not shown."
    elif claim == "not_confirmed":
        message += (
            " Your value could not be confirmed: it could not be read as an exact number or a decimal with at "
            "least 6 digits."
        )
    if shown is None and not verdict_only and target is None:
        message += " No verified closed form was found, so no value is shown."
    quad = None
    if shown is not None or claim is not None:
        quad = QuadratureVerification(
            method=(
                f"symmetric excision integral of f(c+u)+f(c-u) (mpmath, {VALUE_DPS} digits), independent of the residues"
            ),
            points_checked=1,
            points_agreed=1 if (shown is not None or claim == "confirmed") else 0,
            passed=shown is not None or claim == "confirmed",
            note="the principal value agrees with the symmetric excision quadrature",
        )
    return IntegrateResult(
        status=Status.OK,
        result_latex=None if shown is None else to_latex(shown),
        result_text=None if shown is None else str(shown),
        numeric=None if shown is None else str(sp.N(shown, 15)),
        quadrature=quad,
        message=message,
        improper=report,
        integral_kind="principal_value",
        claimed_latex=claimed_latex,
        claim_verdict=claim,
        claim_note=note if claim == "not_confirmed" else None,
        **common,
    )
