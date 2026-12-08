"""Is the user's step from one equation to another valid? The solution sets on the user's domain, compared exactly.

This is NOT an expression-equality check. `check_identity` asks whether two expressions agree as functions; this
asks whether two EQUATIONS have the same set of solutions on a domain, and it is directional: squaring both sides
keeps every solution and may add some (`forward_only`), dividing by an expression that vanishes somewhere may lose
some (`backward_only`). Solution sets have measure zero, so sampling can never decide it: every verdict here comes
from an exact symbolic route, and anything outside the classes below is `not_verified` with the reason.

Inputs, all the user's: `before` and `after` (one equation each, text or LaTeX), the one `variable`, the domain
(`real`, `complex` or one interval of the variable; NEVER defaulted: none given is the verdict `domain_missing`), the
declared parameters (a symbol other than the variable must be declared; one parameter at most) and whether root
multiplicity matters (`multiplicity`, default no: `x^2 = 0` and `x = 0` have the same solutions).

Verdicts (closed): `equivalent` (the same solution set), `forward_only` (every solution of `before` solves `after`,
`after` may have more), `backward_only` (every solution of `after` solves `before`, solutions were lost), `neither`,
`conditional` (it depends on the parameter: the cases are listed), `domain_missing`, `not_verified`, `unsupported`.

The classes decided (each equation `lhs = rhs` becomes `F = lhs - rhs = 0`):

* rational: `F = P / Q`; the solutions are the roots of `P` on the domain that are not zeros of a denominator
  (a denominator that cancels against the numerator still excludes its zero, `(x^2-1)/(x-1) = 0` has no solution
  at 1). Roots are compared factor by factor with exact irreducible factors over the rationals; a real domain
  isolates the real roots exactly (`Poly.intervals`) and decides a bound or a sign with exact rational interval
  arithmetic.
* one square root `F = A + B sqrt(u)` (a real domain): exact squaring `A^2 - B^2 u = 0` with the recorded conditions
  `u >= 0` and `A B <= 0` (the sign condition that squaring forgets). A value for which `sqrt(u)` is not real is not
  a solution.
* logarithms `sum c_i log(u_i) = 0` with rational `c_i` (a real domain): `prod u_i^(n_i) = 1` with every `u_i > 0`.
* one rational parameter: the verdict is evaluated exactly at one rational point of every cell that the
  coefficients, discriminants, resultants and the domain ends cut the parameter line into, and at each special
  value; if they differ the verdict is `conditional` and the cases are listed.

Everything else (periodic or transcendental equations, several radicals, higher roots, a complex domain with a
root or a logarithm, several parameters, irrational coefficients) is `not_verified` or `unsupported` with its
reason; a clock cut or a size cap is `not_verified` (`incomplete`), never `equivalent`.

Disclosure. The result always carries the verdict, a reason category and, where the step is the user's own, the
factor or operation (`divided by x - 1`). The lost or introduced solution VALUES are computed and confirmed by exact
substitution into both equations but returned only when `show_witness` is true. The user's expressions are returned
to the caller and never logged.
"""

from __future__ import annotations

import contextvars
import itertools
import math
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .claims import clean_assumptions
from .errors import MinervaMathError, diagnostic_of
from .inequality_check import DomainInterval, _between
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status
from .notation.models import InputAware
from .textparse import parse_text

Verdict = Literal[
    "equivalent",
    "forward_only",
    "backward_only",
    "neither",
    "conditional",
    "domain_missing",
    "not_verified",
    "unsupported",
]
Reason = Literal[
    "squared_both_sides",
    "divided_by_possibly_zero",
    "multiplied_by_possibly_zero",
    "cancelled_common_factor",
    "domain_changed",
    "branch_restriction",
    "noninvertible_substitution",
    "multiplicity_changed",
    "parameter_degenerate",
    "other",
]
PROVED_VERDICTS = ("equivalent", "forward_only", "backward_only", "neither")

WORK_SECONDS = (
    6.0  # a safety stop checked in every loop: reaching it is `not_verified`, never a verdict
)
MAX_DEGREE = 40
MAX_FACTORS = 40
MAX_SPECIALS = 40
MAX_REFINEMENTS = 1200
SUPPORTED_PARAMETER_FLAGS = {
    "real",
    "positive",
    "negative",
    "nonnegative",
    "nonpositive",
    "nonzero",
}

REASON_TEXT: dict[str, str] = {
    "squared_both_sides": (
        "Squaring both sides keeps every solution but can add solutions that make the two sides of the original "
        "equation opposite in sign. Check every solution of the squared equation in the original."
    ),
    "divided_by_possibly_zero": (
        "A factor was divided out. Where that factor is zero on your domain, the first equation can have "
        "solutions that the second does not."
    ),
    "multiplied_by_possibly_zero": (
        "Both sides were multiplied by an expression that is zero somewhere on your domain, which can add "
        "solutions of the second equation that do not solve the first."
    ),
    "cancelled_common_factor": (
        "A factor common to both sides was cancelled. Where that factor is zero on your domain, the first "
        "equation has solutions that the second does not."
    ),
    "domain_changed": (
        "The two equations are defined on different sets (a denominator that vanishes, or a logarithm that "
        "needs a positive argument), so their solutions differ there."
    ),
    "branch_restriction": (
        "A root or a sign condition restricts the second equation to one branch, so its solutions are not the "
        "same as those of the first."
    ),
    "noninvertible_substitution": (
        "The second equation is written in a new unknown. A substitution is a valid step only if it is "
        "invertible on your domain, which is not decided here."
    ),
    "multiplicity_changed": (
        "The two equations have the same solutions as sets, but a root occurs with a different multiplicity."
    ),
    "parameter_degenerate": (
        "For some values of the parameter the step is not valid (for example a factor that contains the "
        "parameter becomes zero)."
    ),
    "other": "The two equations do not have the same solutions on your domain.",
}
DOMAIN_POLE_TEXT = (
    "The two equations are not defined at the same points: a denominator vanishes at a point for one of them "
    "and not for the other, so their solutions differ there."
)
DOMAIN_LOG_TEXT = (
    "The two equations are defined on different sets (a logarithm needs a positive argument), so their "
    "solutions differ there."
)
VERDICT_TEXT: dict[str, str] = {
    "equivalent": "The two equations have exactly the same solutions on your domain.",
    "forward_only": (
        "Every solution of the first equation is a solution of the second, but the second can have solutions "
        "that the first does not (extra solutions)."
    ),
    "backward_only": (
        "Every solution of the second equation is a solution of the first, but a solution of the first "
        "equation is not a solution of the second (a solution was lost)."
    ),
    "neither": (
        "A solution of the first equation is not a solution of the second, and a solution of the second is "
        "not a solution of the first."
    ),
}
# Only the multiplicity differs (the solution SETS are equal): no solution was lost or added, so the text
# says which way the multiplicity moved. The verdict keeps its direction (`backward_only`: the second equation
# has the lower multiplicity somewhere; `forward_only`: the higher; `neither`: both).
MULTIPLICITY_TEXT: dict[str, str] = {
    "forward_only": (
        "The two equations have the same solutions, but a root has a higher multiplicity in the second "
        "equation than in the first."
    ),
    "backward_only": (
        "The two equations have the same solutions, but a root has a lower multiplicity in the second "
        "equation than in the first."
    ),
    "neither": (
        "The two equations have the same solutions, but the multiplicity of a root is higher in the second "
        "equation for some roots and lower for others."
    ),
}
EQUATION_NOT_EXPRESSION = " This compares the solution sets of two equations, not whether two expressions are equal as functions."
INCOMPLETE_MESSAGE = (
    "Not decided: the check was cut short by the time limit (or a size cap), which says nothing about the two "
    "equations. Asking again may complete it."
)


class StepDomain(BaseModel):
    """The domain as used (the user's), for the card."""

    variable: str
    kind: Literal["real", "complex", "interval"]
    interval_latex: str | None = None
    source: Literal["stated"] = "stated"


class StepWitness(BaseModel):
    """Exact values, present ONLY when the caller asked to see them (`show_witness`)."""

    lost: str | None = (
        None  # LaTeX: a solution of the first equation that is not a solution of the second
    )
    introduced: str | None = (
        None  # LaTeX: a solution of the second equation that does not solve the first
    )


class ParameterCase(BaseModel):
    condition_latex: str
    verdict: Verdict


class EquationStepResult(InputAware):
    status: Status
    verdict: Verdict | None = None
    reason: Reason | None = None
    offending_latex: str | None = (
        None  # the user's own factor, only where it is literally in the user's equations
    )
    operation_text: str | None = None
    route: str | None = None  # rational_roots | radical_squaring | log_domain | parameter_cells
    before_latex: str | None = None
    after_latex: str | None = None
    domain: StepDomain | None = None
    parameters: list[str] = Field(default_factory=list)
    multiplicity: bool = False
    parameter_cases: list[ParameterCase] = Field(default_factory=list)
    solution_lost: bool | None = (
        None  # confirmed: a solution of the first equation is not a solution of the second
    )
    solution_introduced: bool | None = None  # confirmed: the converse
    witness: StepWitness | None = None
    notes: list[str] = Field(default_factory=list)
    incomplete: bool = False
    message: str = ""
    duration_ms: int = 0


# ---------------------------------------------------------------------------------------------------------
# The clock and the refusals


class _Cut(Exception):
    """The work stopped at its time limit or a size cap."""


class _Unsupported(Exception):
    def __init__(
        self, message: str, reason: Reason = "other", status: Status = Status.NOT_VERIFIED
    ):
        super().__init__(message)
        self.message = message
        self.reason: Reason = reason
        self.status = status


class _Irrational(_Unsupported):
    """A coefficient is not rational and not a rational multiple of one constant: the algebraic route may decide."""


_deadline: contextvars.ContextVar[float] = contextvars.ContextVar("equation_step_deadline")


def _tick() -> None:
    if time.monotonic() > _deadline.get(float("inf")):
        raise _Cut


# ---------------------------------------------------------------------------------------------------------
# Exact tools: polynomials over the rationals, real roots, signs at a root


def _frac(value: Any) -> Fraction:
    r = sp.Rational(value)
    return Fraction(int(r.p), int(r.q))


def _poly(expr: sp.Expr, x: sp.Symbol) -> sp.Poly:
    """`expr` as a polynomial in `x` with integer coefficients (denominators cleared), or a refusal."""
    try:
        p = sp.Poly(expr, x)
    except sp.PolynomialError as exc:
        raise _Unsupported(
            "Not decided: an expression is not a polynomial or rational function of the unknown."
        ) from exc
    if not (p.domain.is_ZZ or p.domain.is_QQ):
        p = _clear_constant(p, x)
    if p.degree() > MAX_DEGREE:
        raise _Cut
    if p.domain.is_QQ:
        _, p = p.clear_denoms(convert=True)
    return p.set_domain(sp.ZZ)


def _clear_constant(p: sp.Poly, x: sp.Symbol) -> sp.Poly:
    """`p = c G` with `c > 0` an exact constant (`e`, `pi`, `sqrt(2)`...) and `G` rational: return `G`.

    Dividing by a positive constant keeps every root and every sign, so the solution set and the sign conditions
    of `p` are those of `G`. Anything else (a symbolic coefficient, an irrational ratio between coefficients) is a
    refusal, `_Irrational` when the coefficients are plain numbers.
    """
    coeffs = p.all_coeffs()
    if any(c.free_symbols for c in coeffs) or any(c.has(sp.I) for c in coeffs):
        raise _Unsupported(
            "Not decided: the coefficients must be rational numbers (a symbolic or complex coefficient is not "
            "handled by the exact route)."
        )
    lead = next((c for c in coeffs if c != 0), None)
    if lead is None:
        return sp.Poly(0, x, domain=sp.ZZ)
    positive = lead.is_positive
    if positive is None:
        raise _Irrational(_IRRATIONAL_REFUSAL)
    scale = lead if positive else -lead
    ratios = [sp.simplify(c / scale) for c in coeffs]
    if not all(r.is_Rational for r in ratios):
        raise _Irrational(_IRRATIONAL_REFUSAL)
    return sp.Poly(ratios, x, domain=sp.QQ)


_IRRATIONAL_REFUSAL = (
    "Not decided: the coefficients must be rational numbers (an irrational coefficient is not handled by the "
    "exact route)."
)


def _coeffs(p: sp.Poly) -> list[Fraction]:
    return [_frac(c) for c in p.all_coeffs()]


def _eval_exact(p: sp.Poly, point: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in _coeffs(p):
        acc = acc * point + c
    return acc


def _eval_interval(p: sp.Poly, lo: Fraction, hi: Fraction) -> tuple[Fraction, Fraction]:
    rlo = rhi = Fraction(0)
    for c in _coeffs(p):
        cands = (rlo * lo, rlo * hi, rhi * lo, rhi * hi)
        rlo, rhi = min(cands) + c, max(cands) + c
    return rlo, rhi


def _sgn(value: Fraction) -> int:
    return (value > 0) - (value < 0)


def _divides(q: sp.Poly, p: sp.Poly) -> bool:
    """Whether the irreducible polynomial `q` divides `p` (a zero `p` is divisible by everything)."""
    return bool(p.is_zero or p.rem(q).is_zero)


def _multiplicity(q: sp.Poly, p: sp.Poly) -> int:
    m = 0
    while not p.is_zero and p.rem(q).is_zero:
        p = p.quo(q)
        m += 1
        _tick()
        if m > MAX_DEGREE + 2:
            break
    return m


@dataclass
class _Dom:
    kind: Literal["real", "complex", "interval"]
    lo: Fraction | None = None
    hi: Fraction | None = None
    lo_closed: bool = False
    hi_closed: bool = False

    @property
    def is_complex(self) -> bool:
        return self.kind == "complex"

    def contains_point(self, c: Fraction) -> bool:
        if self.lo is not None and (c < self.lo or (c == self.lo and not self.lo_closed)):
            return False
        return not (self.hi is not None and (c > self.hi or (c == self.hi and not self.hi_closed)))

    def latex(self) -> str:
        lo = (
            "-\\infty"
            if self.lo is None
            else str(to_latex(sp.Rational(self.lo.numerator, self.lo.denominator)))
        )
        hi = (
            "\\infty"
            if self.hi is None
            else str(to_latex(sp.Rational(self.hi.numerator, self.hi.denominator)))
        )
        return f"{'[' if self.lo_closed else '('}{lo}, {hi}{']' if self.hi_closed else ')'}"


@dataclass
class _Root:
    """A real root of the irreducible polynomial `q`: exact (a rational) or isolated in `[lo, hi]`."""

    q: sp.Poly
    exact: Fraction | None
    lo: Fraction = Fraction(0)
    hi: Fraction = Fraction(0)
    sign_lo: int = 0
    complex_root: bool = False

    def refine(self) -> None:
        _tick()
        mid = (self.lo + self.hi) / 2
        s = _sgn(_eval_exact(self.q, mid))
        if s == 0:
            self.exact = mid
            return
        if s == self.sign_lo:
            self.lo = mid
        else:
            self.hi = mid


def _real_roots(q: sp.Poly) -> list[_Root]:
    roots: list[_Root] = []
    for (a, b), _m in q.intervals():
        _tick()
        lo, hi = _frac(a), _frac(b)
        if lo == hi:
            roots.append(_Root(q, lo))
        elif q.degree() == 1:
            c = q.all_coeffs()
            roots.append(_Root(q, -_frac(c[1]) / _frac(c[0])))
        else:
            roots.append(_Root(q, None, lo, hi, _sgn(_eval_exact(q, lo))))
    return roots


def _side_of(root: _Root, c: Fraction) -> int:
    """-1 if the root is below the rational `c`, 0 if equal, +1 if above."""
    if root.exact is not None:
        return _sgn(root.exact - c)
    for _ in range(MAX_REFINEMENTS):
        if root.exact is not None:
            return _sgn(root.exact - c)
        if c <= root.lo:
            return 1
        if c >= root.hi:
            return -1
        root.refine()
    raise _Cut


def _in_domain(root: _Root, dom: _Dom) -> bool:
    if dom.lo is not None:
        s = _side_of(root, dom.lo)
        if s < 0 or (s == 0 and not dom.lo_closed):
            return False
    if dom.hi is not None:
        s = _side_of(root, dom.hi)
        if s > 0 or (s == 0 and not dom.hi_closed):
            return False
    return True


def _roots_in_domain(q: sp.Poly, dom: _Dom) -> list[_Root]:
    if dom.is_complex:
        return [_Root(q, None, complex_root=True)] if q.degree() >= 1 else []
    return [r for r in _real_roots(q) if _in_domain(r, dom)]


def _sign_at(p: sp.Poly, root: _Root) -> int:
    """The exact sign of the polynomial `p` at a real root (0 only when the root's polynomial divides `p`)."""
    if p.is_zero:
        return 0
    if p.degree() <= 0:
        return _sgn(_frac(p.all_coeffs()[0]))
    if root.exact is not None:
        return _sgn(_eval_exact(p, root.exact))
    if p.rem(root.q).is_zero:
        return 0
    for _ in range(MAX_REFINEMENTS):
        lo, hi = _eval_interval(p, root.lo, root.hi)
        if lo > 0:
            return 1
        if hi < 0:
            return -1
        if root.exact is not None:
            return _sgn(_eval_exact(p, root.exact))
        root.refine()
    raise _Cut


def _factors(p: sp.Poly) -> list[tuple[sp.Poly, int]]:
    _tick()
    _, fl = p.factor_list()
    if len(fl) > MAX_FACTORS:
        raise _Cut
    return [(q, m) for q, m in fl if q.degree() >= 1]


# ---------------------------------------------------------------------------------------------------------
# One equation as a solution-set description


@dataclass
class _Cons:
    num: sp.Poly
    den: sp.Poly
    op: Literal[">0", ">=0", "<=0"]


@dataclass
class _Eq:
    """The solution set `S = {x in domain : numer(x) = 0, denom(x) != 0, every constraint holds}`."""

    kind: Literal["rational", "radical", "log"]
    numer: sp.Poly
    denom: sp.Poly
    cons: list[_Cons] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _numden(expr: sp.Expr, x: sp.Symbol) -> tuple[sp.Poly, sp.Poly]:
    n, d = sp.fraction(sp.together(expr))
    return _poly(n, x), _poly(d, x)


def _product(polys: list[sp.Poly], x: sp.Symbol) -> sp.Poly:
    out = sp.Poly(1, x, domain=sp.ZZ)
    for p in polys:
        if p.degree() >= 1:
            out = out * p
    return out


def _pole_polys(
    expr: sp.Expr, x: sp.Symbol, skip_bases: set[sp.Expr] | None = None
) -> list[sp.Poly]:
    """The zeros of every base raised to a negative integer power: the points where `expr` is undefined."""
    out: list[sp.Poly] = []
    for pw in expr.atoms(sp.Pow):
        if pw.exp.is_Integer and pw.exp < 0 and pw.base.has(x):
            if skip_bases and pw.base in skip_bases:
                continue
            n, d = sp.fraction(sp.together(pw.base))
            out += [_poly(n, x), _poly(d, x)]
    return out


def _written_poles(poles: list[sp.Expr], x: sp.Symbol, F: sp.Expr) -> list[sp.Poly]:
    """The zeros of every denominator AS WRITTEN (before SymPy cancelled it): `x/x = 1` is undefined at 0.

    A denominator that is not a rational function of the unknown is accepted only when it is a root of one
    (zero where its radicand is) or is still a denominator of `F`; anything else is a refusal, never skipped.
    """
    out: list[sp.Poly] = []
    still_there = {
        pw.base for pw in F.atoms(sp.Pow) if pw.exp.is_Integer and pw.exp < 0 and pw.base.has(x)
    }
    for p in poles:
        if not p.has(x):
            continue
        p = _rationalize_floats(p)
        if p.is_rational_function(x):
            n, d = sp.fraction(sp.together(p))
            out += [_poly(n, x), _poly(d, x)]
        elif isinstance(p, sp.Pow) and p.exp.is_Rational and p.exp > 0 and p.base.has(x):
            if not p.base.is_rational_function(x):
                raise _Unsupported(_CANCELLED_REFUSAL)
            n, d = sp.fraction(sp.together(p.base))
            out += [_poly(n, x), _poly(d, x)]
        elif p in still_there:
            continue
        else:
            raise _Unsupported(_CANCELLED_REFUSAL)
    return out


_CANCELLED_REFUSAL = (
    "Not decided: a denominator of your equation involves a root or a logarithm in a way that cannot be "
    "read before simplification, so where the equation is defined is not decided."
)


def _rationalize_floats(expr: sp.Expr) -> sp.Expr:
    floats = expr.atoms(sp.Float)
    return expr.xreplace({f: sp.nsimplify(f, rational=True) for f in floats}) if floats else expr


_TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh)


def _check_atoms(expr: sp.Expr, x: sp.Symbol) -> None:
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I):
        raise _Unsupported(
            "Not decided: the equation contains an undefined value or a complex constant."
        )
    if expr.atoms(sp.Derivative, sp.Integral, sp.Sum, sp.Product):
        raise _Unsupported(
            "Not decided: a derivative, integral or sum is not an equation of this kind."
        )
    for fn in expr.atoms(sp.Function):
        if isinstance(fn, sp.log):
            continue
        if isinstance(fn, sp.exp) and fn.has(x):
            raise _Unsupported(
                "Not decided: an exponential of the unknown is outside the polynomial, rational, "
                "square-root and logarithm equations this check compares."
            )
        if isinstance(fn, _TRIG) and fn.has(x):
            raise _Unsupported(
                "Not decided: a periodic (trigonometric) equation has infinitely many solutions and its "
                "solution set is not compared by this check. Nothing is claimed about the step."
            )
        raise _Unsupported(
            "Not decided: the equation contains a function (other than a logarithm or a square root) whose "
            "solution set this check does not compare."
        )
    for pw in expr.atoms(sp.Pow):
        if pw.exp.has(x) or (pw.base.has(x) and not pw.exp.is_Rational):
            raise _Unsupported(
                "Not decided: an exponential or a non-rational power of the unknown is outside the "
                "polynomial, rational, square-root and logarithm equations this check compares."
            )


def _compile(F: sp.Expr, x: sp.Symbol, dom: _Dom, multiplicity: bool, poles: list[sp.Expr]) -> _Eq:
    F = _rationalize_floats(F)
    _check_atoms(F, x)
    logs = [lg for lg in F.atoms(sp.log) if lg.has(x)]
    rads = [p for p in F.atoms(sp.Pow) if p.has(x) and p.exp.is_Rational and not p.exp.is_Integer]
    if logs and rads:
        raise _Unsupported(
            "Not decided: an equation with both a logarithm and a root is not compared."
        )
    if logs or rads:
        if dom.is_complex:
            raise _Unsupported(
                "Not decided: over the complex numbers a root or a logarithm has branches, and the solutions "
                "depend on the branch; only the real line or an interval is compared for such equations.",
                reason="branch_restriction",
            )
        if multiplicity:
            raise _Unsupported(
                "Not decided: root multiplicity is not compared for an equation with a root or a logarithm."
            )
    written = _written_poles(poles, x, F)
    if logs:
        return _compile_log(F, x, written)
    if rads:
        return _compile_radical(F, x, rads, written)
    if not F.is_rational_function(x):
        raise _Unsupported(
            "Not decided: the equation is not a polynomial or rational function of the unknown."
        )
    numer, denom = _numden(F, x)
    excluded = _pole_polys(F, x)
    return _Eq("rational", numer, _product([denom, *excluded, *written], x))


def _compile_radical(F: sp.Expr, x: sp.Symbol, rads: list[sp.Pow], written: list[sp.Poly]) -> _Eq:
    if any(p.exp.q != 2 for p in rads):
        raise _Unsupported(
            "Not decided: only square roots are compared (not a cube or higher root)."
        )
    base = rads[0].base
    for p in rads[1:]:
        if sp.cancel(sp.together(p.base - base)) != 0:
            raise _Unsupported("Not decided: more than one different square root is not compared.")
    s = sp.Dummy("s")
    G = F.xreplace({p: base ** ((int(p.exp.p) - 1) // 2) * s for p in rads})
    Ns, Ds = sp.fraction(sp.together(G))
    if Ds.has(s):
        raise _Unsupported("Not decided: a square root in a denominator is not compared.")
    try:
        coeffs = sp.Poly(sp.expand(Ns), s).all_coeffs()[::-1]
    except sp.PolynomialError as exc:
        raise _Unsupported("Not decided: the equation is not of the form A + B*sqrt(u).") from exc
    n0 = sum((c * base**j for j, c in enumerate(coeffs[0::2])), sp.Integer(0))
    n1 = sum((c * base**j for j, c in enumerate(coeffs[1::2])), sp.Integer(0))
    pu, qu = _numden(base, x)
    squared = sp.together(n0**2 - n1**2 * base)
    numer = _poly(sp.fraction(squared)[0], x)
    if numer.is_zero:
        raise _Unsupported(
            "Not decided: the equation holds on a whole interval (a root cancels), which is not compared."
        )
    cn, cd = (
        _numden(sp.expand(n0 * n1), x)
        if (n0 != 0 and n1 != 0)
        else (sp.Poly(0, x, domain=sp.ZZ), sp.Poly(1, x, domain=sp.ZZ))
    )
    skip = {p.base for p in rads}
    excluded = [qu, _poly(Ds, x), *_pole_polys(F, x, skip), *written]
    excluded += _pole_polys(sp.together(n0) + sp.together(n1), x)
    if any(p.exp < 0 for p in rads):
        excluded.append(pu)
    cons = [_Cons(pu, qu, ">=0"), _Cons(cn, cd, "<=0")]
    eq = _Eq("radical", numer, _product(excluded, x), cons)
    eq.notes.append("squared: A^2 - B^2 u = 0 with u >= 0 and A B <= 0 recorded")
    return eq


def _compile_log(F: sp.Expr, x: sp.Symbol, written: list[sp.Poly]) -> _Eq:
    terms: dict[sp.Expr, sp.Rational] = {}
    for term in sp.Add.make_args(sp.expand(F, log=False, power_base=False, multinomial=False)):
        c, rest = term.as_coeff_Mul()
        if not (isinstance(rest, sp.log) and c.is_Rational):
            raise _Unsupported(
                "Not decided: only equations made of logarithms alone (for example `\\log(x^2) = \\log 4`) are "
                "compared; a logarithm mixed with other terms is not."
            )
        terms[rest.args[0]] = terms.get(rest.args[0], sp.Integer(0)) + c
    scale = math.lcm(*[int(c.q) for c in terms.values()]) if terms else 1
    exps = {arg: int(c * scale) for arg, c in terms.items()}
    prod = sp.Mul(*[arg**n for arg, n in exps.items()])
    numer = _poly(sp.fraction(sp.together(prod - 1))[0], x)
    if numer.is_zero:
        raise _Unsupported(
            "Not decided: the equation holds wherever the logarithms are defined, which is not compared."
        )
    cons: list[_Cons] = []
    excluded: list[sp.Poly] = []
    for arg in exps:
        n, d = _numden(arg, x)
        cons.append(_Cons(n, d, ">0"))
        excluded += [d, n]
    excluded.append(_poly(sp.fraction(sp.together(prod - 1))[1], x))
    excluded += [*_pole_polys(F, x), *written]
    eq = _Eq("log", numer, _product(excluded, x), cons)
    eq.notes.append("logarithms: prod u_i^n_i = 1 with every u_i > 0 recorded")
    return eq


# ---------------------------------------------------------------------------------------------------------
# Membership and difference of solution sets


def _cons_hold(eq: _Eq, q: sp.Poly, root: _Root) -> bool:
    for c in eq.cons:
        if not c.den.is_zero and c.den.degree() >= 1 and _divides(q, c.den):
            return False
        s = _sign_at(c.num, root) * _sign_at(c.den, root)
        if (c.op == ">0" and s <= 0) or (c.op == ">=0" and s < 0) or (c.op == "<=0" and s > 0):
            return False
    return True


def _member(eq: _Eq, q: sp.Poly, root: _Root) -> bool:
    """Whether the root of the irreducible `q` is a solution of `eq` (the root is already in the domain)."""
    if not _divides(q, eq.numer) or (eq.denom.degree() >= 1 and _divides(q, eq.denom)):
        return False
    return root.complex_root or _cons_hold(eq, q, root)


@dataclass
class _Diff:
    q: sp.Poly | None = None
    root: _Root | None = None
    point: Fraction | None = None  # a rational point (a solution set that is a whole domain)
    by_multiplicity: bool = False


def _candidate_points(dom: _Dom) -> list[Fraction]:
    seeds = [Fraction(n, d) for d in (1, 2, 3, 5, 7) for n in range(-12, 13)]
    if dom.lo is not None and dom.hi is not None:
        w = dom.hi - dom.lo
        seeds = [dom.lo + w * Fraction(k, 17) for k in range(1, 17)] + [dom.lo, dom.hi]
        seeds += [dom.lo + w * Fraction(k, 101) for k in range(1, 101)]
    elif dom.lo is not None:
        seeds = [dom.lo + Fraction(k, 3) for k in range(0, 40)]
    elif dom.hi is not None:
        seeds = [dom.hi - Fraction(k, 3) for k in range(0, 40)]
    return [c for c in seeds if dom.contains_point(c)]


def _diff(a: _Eq, b: _Eq, dom: _Dom, multiplicity: bool) -> _Diff | None:
    """A solution of `a` that is not a solution of `b` (or, with `multiplicity`, has a larger multiplicity there)."""
    if a.numer.is_zero:
        if b.numer.is_zero:
            if b.denom.degree() < 1:
                return None
            for q, _m in _factors(b.denom):
                if _divides(q, a.denom):
                    continue
                roots = _roots_in_domain(q, dom)
                if roots:
                    return _Diff(q, roots[0])
            return None
        for c in _candidate_points(dom):
            _tick()
            if _eval_exact(a.denom, c) != 0 and _eval_exact(b.numer, c) != 0:
                return _Diff(point=c)
        raise _Cut
    for q, m in _factors(a.numer):
        if a.denom.degree() >= 1 and _divides(q, a.denom):
            continue
        for root in _roots_in_domain(q, dom):
            if not (root.complex_root or _cons_hold(a, q, root)):
                continue
            if not _member(b, q, root):
                return _Diff(q, root)
            if multiplicity and not b.numer.is_zero and _multiplicity(q, b.numer) < m:
                return _Diff(q, root, by_multiplicity=True)
    return None


# ---------------------------------------------------------------------------------------------------------
# Witnesses: exact values, confirmed by substitution into both equations


def _root_value(q: sp.Poly, root: _Root) -> sp.Expr:
    if root.exact is not None:
        return sp.Rational(root.exact.numerator, root.exact.denominator)
    expr = q.as_expr()
    x = q.gens[0]
    if root.complex_root:
        candidates = sp.Poly(expr, x).all_roots()
        if q.degree() <= 4:
            try:
                closed = [r for r in sp.roots(expr, x) if r.is_number]
                if len(closed) == q.degree():
                    candidates = closed
            except (sp.PolynomialError, NotImplementedError):
                pass
        return min(candidates, key=lambda r: (abs(complex(sp.N(r, 30))), complex(sp.N(r, 30)).imag))
    mid = (root.lo + root.hi) / 2
    target = sp.Rational(mid.numerator, mid.denominator)
    reals = sp.Poly(expr, x).real_roots()
    if q.degree() <= 4:
        try:
            closed = [r for r in sp.roots(expr, x) if r.is_real]
            if len(closed) == len(reals):
                reals = closed
        except (sp.PolynomialError, NotImplementedError):
            pass
    return min(reals, key=lambda r: abs(sp.N(r - target, 30)))


def _undefined_at(poles: list[sp.Expr], x: sp.Symbol, value: sp.Expr) -> bool | None:
    """Whether a denominator, as written, is zero (or itself undefined) at `x = value`; None if undecided."""
    for p in poles:
        if not p.has(x):
            continue
        v = p.subs(x, value)
        if v.has(sp.zoo, sp.nan):
            return True
        zero = sp.simplify(v).is_zero
        if zero is True:
            return True
        if zero is None:
            try:
                with mpmath.workdps(80):
                    if abs(sp.N(v, 60)) < sp.Float(10) ** (-40):
                        return True
            except (TypeError, ValueError, ArithmeticError):
                return None
    return False


def _solves(
    lhs: sp.Expr,
    rhs: sp.Expr,
    x: sp.Symbol,
    value: sp.Expr,
    exact: bool,
    poles: list[sp.Expr],
) -> bool | None:
    """Whether `lhs = rhs` holds at `x = value`: True/False when decided, None otherwise."""
    hit = _undefined_at(poles, x, value)
    if hit is None:
        return None
    if hit:
        return False
    diff = (lhs - rhs).subs(x, value)
    if diff.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return False
    if exact:
        simplified = sp.simplify(diff)
        if simplified.is_zero is True:
            return True
        if simplified.is_zero is False:
            return False
    verdicts = []
    for dps in (60, 120):
        with mpmath.workdps(dps + 10):
            try:
                v = complex(0) if False else sp.N(diff, dps)
            except (TypeError, ValueError, ArithmeticError):
                return None
        if v.has(sp.nan, sp.zoo):
            return False
        mag = abs(v)
        if mag < sp.Float(10) ** (-(dps // 2 + 5)):
            verdicts.append(True)
        elif mag > sp.Float(10) ** (-20):
            verdicts.append(False)
        else:
            return None
    return verdicts[0] if verdicts[0] == verdicts[1] else None


def _confirm(
    value: sp.Expr,
    in_first: tuple[sp.Expr, sp.Expr],
    not_in_second: tuple[sp.Expr, sp.Expr],
    x: sp.Symbol,
    poles_first: list[sp.Expr],
    poles_second: list[sp.Expr],
) -> bool | None:
    """True if `value` solves the first equation and not the second; False on a contradiction; None if undecided."""
    exact = value.is_Rational
    a = _solves(*in_first, x, value, exact, poles_first)
    b = _solves(*not_in_second, x, value, exact, poles_second)
    if a is None or b is None:
        return None
    return a and not b


def _point_for(diff: _Diff) -> sp.Expr:
    if diff.point is not None:
        return sp.Rational(diff.point.numerator, diff.point.denominator)
    if diff.q is None or diff.root is None:
        raise _Cut
    return _root_value(diff.q, diff.root)


# ---------------------------------------------------------------------------------------------------------
# Reading


# Relation tokens as whole tokens: `\\le` must not match the start of `\\left`, nor `\\ne` the start of `\\neg`.
_INEQUALITY = re.compile(
    r"[<>]|\\(?:leqslant|geqslant|leqq|geqq|leq|geq|neq|lneq|gneq|le|ge|ne|lt|gt|ll|gg)(?![A-Za-z])"
)


def _split_equation(text: str) -> tuple[str, str] | str:
    """`(left, right)` at the single top-level `=`, or an error message."""
    text = text.strip().rstrip(" ,;.")
    depth = 0
    cut: list[int] = []
    for i, ch in enumerate(text):
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if prev in "<>!:=" or nxt == "=":
                continue
            cut.append(i)
    if _INEQUALITY.search(text):
        return "Send one equation with a single `=`; an inequality goes to check_inequality."
    if len(cut) != 1:
        return "Send exactly one equation with a single `=` for each of the two steps."
    left, right = text[: cut[0]].strip(), text[cut[0] + 1 :].strip()
    if not left or not right:
        return "Both sides of each equation are needed."
    return left, right


def _read_side(
    text: str, assumptions: dict[str, list[str]], limits: Limits
) -> tuple[sp.Expr, list[sp.Expr]]:
    """The side as SymPy has it, and every denominator exactly as written (the parser's own record).

    SymPy cancels `x/x` and `x^2/x` while it builds the tree, so the poles of the written expression cannot be
    read from the result; the parsers hand over each denominator (and the base of each negative power) as it was
    read, before any cancellation.
    """
    sink: list[sp.Expr] = []
    try:
        return parse_latex(text, assumptions, limits, denominators=sink), sink
    except MinervaMathError as first:
        if "\\" in text:
            raise
        sink = []
        try:
            return parse_text(text, assumptions, limits, denominators=sink), sink
        except MinervaMathError:
            raise first from None


_RADICAL_TEXT = re.compile(r"sqrt|root|\^\s*[({]\s*(?:\\frac|\d+\s*/)")


def _radical_lost(text: str, expr: sp.Expr, sink: list[sp.Expr]) -> bool:
    """A root was written but none is left after parsing (`sqrt(x)*sqrt(x)` became `x`): its sign condition is lost."""
    if not _RADICAL_TEXT.search(text):
        return False
    if expr.atoms(sp.Abs) or not (expr.free_symbols or sink):
        return False
    return not any(p.exp.is_Rational and not p.exp.is_Integer for p in expr.atoms(sp.Pow))


@dataclass
class _Read:
    lhs1: sp.Expr
    rhs1: sp.Expr
    lhs2: sp.Expr
    rhs2: sp.Expr
    x: sp.Symbol
    params: list[sp.Symbol]
    poles1: list[sp.Expr] = field(default_factory=list)  # denominators as written, equation 1
    poles2: list[sp.Expr] = field(default_factory=list)
    undefined1: bool = (
        False  # a parameter value made a written denominator zero: no solutions at all
    )
    undefined2: bool = False


def _clean(name: str) -> str:
    return "".join(ch for ch in name if ch not in "{}\\ ")


# ---------------------------------------------------------------------------------------------------------
# Reasons: which step the user took


def _nodes(*exprs: sp.Expr) -> list[sp.Expr]:
    seen: list[sp.Expr] = []
    for e in exprs:
        for node in sp.preorder_traversal(e):
            if isinstance(node, sp.Expr) and not node.is_Number and node not in seen:
                seen.append(node)
            if len(seen) > 300:
                return seen
    return seen


def _same_up_to_scalar(a: sp.Expr, b: sp.Expr) -> bool:
    try:
        ratio = sp.cancel(sp.together(a / b))
    except (ZeroDivisionError, sp.PolynomialError):
        return False
    return bool(ratio.is_Rational and ratio != 0)


def _user_factor(h: sp.Expr, nodes: list[sp.Expr], x: sp.Symbol) -> sp.Expr | None:
    """The node of the user's own equations that equals the polynomial `h` up to a constant, if there is one."""
    for node in nodes:
        if ((node.has(x) and not node.is_Symbol) or node == x) and _same_up_to_scalar(node, h):
            return node
    return None


def _ratio(F1: sp.Expr, F2: sp.Expr) -> tuple[sp.Expr, sp.Expr] | None:
    """`F2 / F1` as a reduced `(numerator, denominator)` pair when it is a rational function."""
    if F1 == 0:
        return None
    try:
        h = sp.cancel(sp.together(F2 / F1))
    except (ZeroDivisionError, sp.PolynomialError):
        return None
    num, den = sp.fraction(h)
    return num, den


def _at_a_pole(diff: _Diff | None, other: _Eq) -> bool:
    """Whether the difference is a point the OTHER equation excludes because a denominator vanishes there."""
    return bool(
        diff is not None
        and diff.q is not None
        and not diff.by_multiplicity
        and other.denom.degree() >= 1
        and _divides(diff.q, other.denom)
    )


def _reason(
    r: _Read,
    e1: _Eq,
    e2: _Eq,
    lost: bool,
    introduced: bool,
    multiplicity_only: bool,
    lost_diff: _Diff | None = None,
    intro_diff: _Diff | None = None,
) -> tuple[Reason, sp.Expr | None, str]:
    """`(category, the user's own factor, operation text)` for the step."""
    x = r.x
    if (r.undefined1 or r.undefined2) and (lost or introduced):
        return "domain_changed", None, "where an equation is defined"
    F1, F2 = sp.expand(r.lhs1 - r.rhs1), sp.expand(r.lhs2 - r.rhs2)
    nodes = _nodes(r.lhs1, r.rhs1, r.lhs2, r.rhs2)
    if multiplicity_only:
        return "multiplicity_changed", None, "a root changes multiplicity"
    if introduced and e1.kind == "radical" and e2.kind == "rational":
        return "squared_both_sides", None, "squared both sides"
    rat = _ratio(F1, F2) if e1.kind == "rational" and e2.kind == "rational" else None
    if introduced and rat is not None:
        num, den = rat
        if den.is_Number and num.has(x) and sp.Poly(num, x).degree() >= 1:
            node = _user_factor(num, nodes, x)
            if (
                node is not None
            ):  # only when the factor is the user's own: otherwise no operation is named
                return "multiplied_by_possibly_zero", node, "multiplied by a factor"
    if lost and rat is not None:
        num, den = rat
        if num.is_Number and den.has(x) and sp.Poly(den, x).degree() >= 1:
            node = _user_factor(den, nodes, x)
            common = False
            try:
                for side in () if node is None else (r.lhs1, r.rhs1):
                    if side != 0:
                        q = sp.cancel(sp.together(side / den))
                        _n2, d2 = sp.fraction(q)
                        if d2.has(x):
                            common = False
                            break
                        common = True
            except (ZeroDivisionError, sp.PolynomialError):
                common = False
            if common:
                return "cancelled_common_factor", node, "cancelled a common factor"
            if node is not None:
                return "divided_by_possibly_zero", node, "divided by a factor"
    if "log" in (e1.kind, e2.kind) and (lost or introduced):
        return "domain_changed", None, "a logarithm's domain"
    if "radical" in (e1.kind, e2.kind) and (lost or introduced):
        return "branch_restriction", None, "a square root's sign condition"
    if _at_a_pole(lost_diff, e2) or _at_a_pole(intro_diff, e1):
        return "domain_changed", None, "where an equation is defined"
    return "other", None, ""


# ---------------------------------------------------------------------------------------------------------
# Deciding one instance (no free parameter left)


@dataclass
class _Decision:
    verdict: Verdict
    reason: Reason | None = None
    offending: sp.Expr | None = None
    operation: str = ""
    route: str = "rational_roots"
    lost: sp.Expr | None = None
    introduced: sp.Expr | None = None
    lost_confirmed: bool = False
    introduced_confirmed: bool = False
    notes: list[str] = field(default_factory=list)
    message: str = ""
    status: Status = Status.OK
    contradiction: bool = False


def _decide(r: _Read, dom: _Dom, multiplicity: bool) -> _Decision:
    try:
        return _decide_rational(r, dom, multiplicity)
    except _Irrational:
        pass
    except _Unsupported as exc:
        return _refusal(exc)
    try:
        return _decide_algebraic(r, dom, multiplicity)
    except _Unsupported as exc:
        return _refusal(exc)


def _refusal(exc: _Unsupported) -> _Decision:
    return _Decision(
        "unsupported" if exc.status is Status.UNSUPPORTED else "not_verified",
        reason=exc.reason if exc.reason != "other" else None,
        message=exc.message,
        status=exc.status,
    )


def _decide_rational(r: _Read, dom: _Dom, multiplicity: bool) -> _Decision:
    x = r.x
    F1, F2 = r.lhs1 - r.rhs1, r.lhs2 - r.rhs2
    if dom.is_complex and (F1.has(sp.I) or F2.has(sp.I)):
        return _decide_gaussian(r, multiplicity)
    e1 = _compile(F1, x, dom, multiplicity, r.poles1)
    e2 = _compile(F2, x, dom, multiplicity, r.poles2)
    lost = _diff(e1, e2, dom, multiplicity)
    introduced = _diff(e2, e1, dom, multiplicity)
    multiplicity_only = False
    if multiplicity and (
        (lost and lost.by_multiplicity) or (introduced and introduced.by_multiplicity)
    ):
        set_lost = _diff(e1, e2, dom, False)
        set_intro = _diff(e2, e1, dom, False)
        multiplicity_only = set_lost is None and set_intro is None
    route = {"rational": "rational_roots", "radical": "radical_squaring", "log": "log_domain"}[
        "radical"
        if "radical" in (e1.kind, e2.kind)
        else "log"
        if "log" in (e1.kind, e2.kind)
        else "rational"
    ]
    if lost is None and introduced is None:
        return _Decision("equivalent", route=route, notes=[*e1.notes, *e2.notes])
    verdict: Verdict = (
        "neither" if lost and introduced else "backward_only" if lost else "forward_only"
    )
    reason, offending, operation = _reason(
        r, e1, e2, lost is not None, introduced is not None, multiplicity_only, lost, introduced
    )
    dec = _Decision(
        verdict,
        reason=reason,
        offending=offending,
        operation=operation,
        route=route,
        notes=[*e1.notes, *e2.notes],
    )
    first, second = (r.lhs1, r.rhs1), (r.lhs2, r.rhs2)
    if lost is not None and not lost.by_multiplicity:
        value = _point_for(lost)
        ok = _confirm(value, first, second, x, r.poles1, r.poles2)
        if ok is False:
            return _Decision(
                "not_verified",
                message="Not decided: the exact comparison and a substitution of the solution into the two "
                "equations disagree. This is a defect of the check, not a statement about the step.",
                status=Status.NOT_VERIFIED,
                contradiction=True,
            )
        dec.lost, dec.lost_confirmed = value, ok is True
    if introduced is not None and not introduced.by_multiplicity:
        value = _point_for(introduced)
        ok = _confirm(value, second, first, x, r.poles2, r.poles1)
        if ok is False:
            return _Decision(
                "not_verified",
                message="Not decided: the exact comparison and a substitution of the solution into the two "
                "equations disagree. This is a defect of the check, not a statement about the step.",
                status=Status.NOT_VERIFIED,
                contradiction=True,
            )
        dec.introduced, dec.introduced_confirmed = value, ok is True
    if multiplicity_only:
        dec.lost = dec.introduced = None
    return dec


# ---------------------------------------------------------------------------------------------------------
# Constants that are not rational: algebraic coefficients (a real domain) and Gaussian rationals (the complex domain)


def _plain_rational(F: sp.Expr, x: sp.Symbol, what: str) -> None:
    """Refuse everything but a rational function of `x` (no root of, logarithm of or exponential of the unknown)."""
    _rational_atoms(F, x)
    if F.atoms(sp.log) and any(lg.has(x) for lg in F.atoms(sp.log)):
        raise _Unsupported(f"Not decided: a logarithm is not compared with {what}.")
    for pw in F.atoms(sp.Pow):
        if pw.has(x) and not (pw.exp.is_Integer and not pw.exp.has(x)):
            raise _Unsupported(
                f"Not decided: a root or a power of the unknown is not compared with {what}."
            )
    if not F.is_rational_function(x):
        raise _Unsupported(
            "Not decided: the equation is not a polynomial or rational function of the unknown."
        )


def _rational_atoms(F: sp.Expr, x: sp.Symbol) -> None:
    if F.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise _Unsupported("Not decided: the equation contains an undefined value.")
    if F.atoms(sp.Derivative, sp.Integral, sp.Sum, sp.Product):
        raise _Unsupported(
            "Not decided: a derivative, integral or sum is not an equation of this kind."
        )
    for fn in F.atoms(sp.Function):
        if fn.has(x) or not isinstance(fn, sp.log | sp.exp):
            raise _Unsupported(
                "Not decided: the equation contains a function whose solution set this check does not compare."
            )


def _pole_exprs(F: sp.Expr, poles: list[sp.Expr], x: sp.Symbol) -> list[sp.Expr]:
    """Polynomials (as expressions in `x`) whose zeros the equation excludes: its denominator and every written one."""
    d = sp.fraction(sp.together(F))[1]
    out: list[sp.Expr] = [d]
    for pw in F.atoms(sp.Pow):
        if pw.exp.is_Integer and pw.exp < 0 and pw.base.has(x):
            out += list(sp.fraction(sp.together(pw.base)))
    still_there = {
        pw.base for pw in F.atoms(sp.Pow) if pw.exp.is_Integer and pw.exp < 0 and pw.base.has(x)
    }
    for p in poles:
        if not p.has(x):
            continue
        p = _rationalize_floats(p)
        if p.is_rational_function(x):
            out += list(sp.fraction(sp.together(p)))
        elif p in still_there:
            continue
        else:
            raise _Unsupported(_CANCELLED_REFUSAL)
    return [e for e in out if e.has(x)]


def _sign_of(v: sp.Expr) -> int:
    """The exact sign of an algebraic real number: zero by its minimal polynomial, otherwise by evaluation at a
    precision far finer than the size of any nonzero number of this size (and a cut if that does not decide)."""
    for dps in (40, 120):
        _tick()
        n = sp.N(v, dps)
        if n.has(sp.nan, sp.zoo) or n.has(sp.I):
            raise _Unsupported("Not decided: a root is not a real number here.")
        if abs(n) > sp.Float(10) ** (-(dps // 2)):
            return 1 if n > 0 else -1
    t = sp.Dummy("t")
    try:
        zero = sp.minimal_polynomial(v, t) == t
    except (sp.PolynomialError, NotImplementedError, ValueError, TypeError) as exc:
        raise _Unsupported("Not decided: a root could not be compared exactly.") from exc
    if zero:
        return 0
    raise _Cut


def _alg_equal(a: sp.Expr, b: sp.Expr) -> bool:
    return a == b or _sign_of(a - b) == 0


def _alg_roots(expr: sp.Expr, x: sp.Symbol) -> list[sp.Expr]:
    """Every real root of a polynomial whose coefficients are algebraic numbers, as exact numbers.

    The polynomial is factored over the field its coefficients generate: a factor of degree one has the root
    `-b / a` in that field, a factor of higher degree is irreducible over it and must then have rational
    coefficients (up to a scalar), so its real roots are isolated exactly over the rationals. A higher factor with
    irrational coefficients is not handled.
    """
    try:
        p = sp.Poly(expr, x, extension=True)
    except (sp.PolynomialError, sp.CoercionFailed, NotImplementedError) as exc:
        raise _Unsupported(_IRRATIONAL_REFUSAL) from exc
    if p.is_zero:
        raise _Unsupported(
            "Not decided: an equation with irrational coefficients holds on a whole interval."
        )
    if p.degree() > MAX_DEGREE:
        raise _Cut
    _tick()
    _, fl = p.factor_list()
    if len(fl) > MAX_FACTORS:
        raise _Cut
    roots: list[sp.Expr] = []
    for f, _m in fl:
        if f.degree() < 1:
            continue
        cs = list(f.all_coeffs())
        if any(c.has(sp.I) for c in cs):
            raise _Unsupported(_IRRATIONAL_REFUSAL)
        if f.degree() == 1:
            roots.append(sp.radsimp(-cs[1] / cs[0]))
            continue
        ratios = [sp.simplify(c / cs[0]) for c in cs]
        if not all(rt.is_Rational for rt in ratios):
            raise _Unsupported(
                "Not decided: a factor of degree two or more with irrational coefficients is not compared."
            )
        roots += sp.Poly(ratios, x, domain=sp.QQ).real_roots()
    return roots


def _alg_in_domain(v: sp.Expr, dom: _Dom) -> bool:
    if dom.lo is not None:
        s = _sign_of(v - sp.Rational(dom.lo.numerator, dom.lo.denominator))
        if s < 0 or (s == 0 and not dom.lo_closed):
            return False
    if dom.hi is not None:
        s = _sign_of(v - sp.Rational(dom.hi.numerator, dom.hi.denominator))
        if s > 0 or (s == 0 and not dom.hi_closed):
            return False
    return True


def _alg_solutions(F: sp.Expr, poles: list[sp.Expr], x: sp.Symbol, dom: _Dom) -> list[sp.Expr]:
    F = _rationalize_floats(F)
    _plain_rational(F, x, "irrational coefficients")
    n, _d = sp.fraction(sp.together(F))
    if not n.has(x):
        if sp.simplify(n).is_zero is True:
            raise _Unsupported(
                "Not decided: an equation with irrational coefficients holds wherever it is defined, which is "
                "not compared."
            )
        return []
    candidates = [v for v in _alg_roots(n, x) if _alg_in_domain(v, dom)]
    excluded: list[sp.Expr] = []
    for e in _pole_exprs(F, poles, x):
        excluded += _alg_roots(e, x)
    out: list[sp.Expr] = []
    for v in candidates:
        if any(_alg_equal(v, q) for q in excluded) or any(_alg_equal(v, w) for w in out):
            continue
        out.append(v)
    return out


def _dummy_eq() -> _Eq:
    one = sp.Poly(1, sp.Symbol("x"), domain=sp.ZZ)
    return _Eq("rational", one, one)


def _decide_algebraic(r: _Read, dom: _Dom, multiplicity: bool) -> _Decision:
    """Both equations as finite sets of exact real algebraic numbers (a real domain or an interval)."""
    if dom.is_complex:
        raise _Unsupported(
            "Not decided: irrational coefficients are compared over the real numbers or an interval only."
        )
    if multiplicity:
        raise _Unsupported(
            "Not decided: root multiplicity is not compared when a coefficient is irrational."
        )
    x = r.x
    s1 = _alg_solutions(r.lhs1 - r.rhs1, r.poles1, x, dom)
    s2 = _alg_solutions(r.lhs2 - r.rhs2, r.poles2, x, dom)
    lost_vals = [v for v in s1 if not any(_alg_equal(v, w) for w in s2)]
    intro_vals = [v for v in s2 if not any(_alg_equal(v, w) for w in s1)]
    return _finish(r, _dummy_eq(), _dummy_eq(), lost_vals, intro_vals)


def _finish(
    r: _Read, e1: _Eq, e2: _Eq, lost_vals: list[sp.Expr], intro_vals: list[sp.Expr]
) -> _Decision:
    """The decision from the exact lists of solutions of one equation that the other lacks (with confirmations)."""
    x = r.x
    if not lost_vals and not intro_vals:
        return _Decision("equivalent")
    verdict: Verdict = (
        "neither" if lost_vals and intro_vals else "backward_only" if lost_vals else "forward_only"
    )
    reason, offending, operation = _reason(
        r, e1, e2, bool(lost_vals), bool(intro_vals), False, None, None
    )
    dec = _Decision(verdict, reason=reason, offending=offending, operation=operation)
    first, second = (r.lhs1, r.rhs1), (r.lhs2, r.rhs2)
    for vals, a, b, pa, pb, lost in (
        (lost_vals, first, second, r.poles1, r.poles2, True),
        (intro_vals, second, first, r.poles2, r.poles1, False),
    ):
        if not vals:
            continue
        ok = _confirm(vals[0], a, b, x, pa, pb)
        if ok is False:
            return _Decision(
                "not_verified",
                message="Not decided: the exact comparison and a substitution of the solution into the two "
                "equations disagree. This is a defect of the check, not a statement about the step.",
                status=Status.NOT_VERIFIED,
                contradiction=True,
            )
        if lost:
            dec.lost, dec.lost_confirmed = vals[0], ok is True
        else:
            dec.introduced, dec.introduced_confirmed = vals[0], ok is True
    return dec


def _gauss_sets(
    F: sp.Expr, poles: list[sp.Expr], x: sp.Symbol
) -> tuple[dict[sp.Expr, sp.Poly], set[sp.Expr]]:
    """The monic irreducible factors over the Gaussian rationals of the numerator and of everything excluded."""
    F = _rationalize_floats(F)
    _plain_rational(F, x, "a complex constant")
    n, _d = sp.fraction(sp.together(F))

    def factors(expr: sp.Expr) -> dict[sp.Expr, sp.Poly]:
        try:
            p = sp.Poly(expr, x, domain=sp.QQ_I)
        except (sp.PolynomialError, sp.CoercionFailed) as exc:
            raise _Unsupported(
                "Not decided: only Gaussian rational constants (a + b i with a, b rational) are compared "
                "over the complex numbers."
            ) from exc
        if p.is_zero:
            raise _Unsupported(
                "Not decided: the equation holds wherever it is defined, which is not compared."
            )
        if p.degree() > MAX_DEGREE:
            raise _Cut
        _tick()
        _, fl = p.factor_list()
        if len(fl) > MAX_FACTORS:
            raise _Cut
        return {sp.expand(f.monic().as_expr()): f.monic() for f, _m in fl if f.degree() >= 1}

    numer = factors(n) if n.has(x) else {}
    excluded: set[sp.Expr] = set()
    for e in _pole_exprs(F, poles, x):
        excluded |= set(factors(e))
    return {k: v for k, v in numer.items() if k not in excluded}, excluded


def _gauss_value(f: sp.Poly, x: sp.Symbol) -> sp.Expr | None:
    cs = list(f.all_coeffs())
    if f.degree() == 1:
        return sp.simplify(-cs[1] / cs[0])
    if f.degree() <= 4:
        try:
            found = [v for v in sp.roots(f.as_expr(), x) if v.is_number]
        except (sp.PolynomialError, NotImplementedError):
            return None
        if found:
            return min(found, key=lambda v: (abs(complex(sp.N(v, 30))), str(v)))
    return None


def _decide_gaussian(r: _Read, multiplicity: bool) -> _Decision:
    """Over the complex numbers with constants `a + b i` (a, b rational): factors over `Q(i)` are compared.

    Two distinct monic irreducible factors over a field have no common root, so a root of the numerator is a
    solution exactly when its factor is not one that a denominator also has.
    """
    if multiplicity:
        raise _Unsupported(
            "Not decided: root multiplicity is not compared when a constant is complex."
        )
    x = r.x
    s1, _ = _gauss_sets(r.lhs1 - r.rhs1, r.poles1, x)
    s2, _ = _gauss_sets(r.lhs2 - r.rhs2, r.poles2, x)
    lost = [f for k, f in s1.items() if k not in s2]
    intro = [f for k, f in s2.items() if k not in s1]
    if not lost and not intro:
        return _Decision("equivalent")
    verdict: Verdict = "neither" if lost and intro else "backward_only" if lost else "forward_only"
    reason, offending, operation = _reason(
        r, _dummy_eq(), _dummy_eq(), bool(lost), bool(intro), False, None, None
    )
    dec = _Decision(verdict, reason=reason, offending=offending, operation=operation)
    first, second = (r.lhs1, r.rhs1), (r.lhs2, r.rhs2)
    if lost:
        v = _gauss_value(lost[0], x)
        if v is not None:
            ok = _confirm(v, first, second, x, r.poles1, r.poles2)
            if ok is False:
                return _contradiction()
            dec.lost, dec.lost_confirmed = v, ok is True
    if intro:
        v = _gauss_value(intro[0], x)
        if v is not None:
            ok = _confirm(v, second, first, x, r.poles2, r.poles1)
            if ok is False:
                return _contradiction()
            dec.introduced, dec.introduced_confirmed = v, ok is True
    return dec


def _contradiction() -> _Decision:
    return _Decision(
        "not_verified",
        message="Not decided: the exact comparison and a substitution of the solution into the two "
        "equations disagree. This is a defect of the check, not a statement about the step.",
        status=Status.NOT_VERIFIED,
        contradiction=True,
    )


# ---------------------------------------------------------------------------------------------------------
# One parameter: cells


def _special_values(r: _Read, param: sp.Symbol, dom: _Dom) -> list[sp.Expr]:
    x = r.x
    polys: list[sp.Poly] = []
    for lhs, rhs in ((r.lhs1, r.rhs1), (r.lhs2, r.rhs2)):
        F = _rationalize_floats(lhs - rhs)
        _check_atoms(F, x)
        if (
            F.atoms(sp.log)
            or any(p.has(x) and p.exp.is_Rational and not p.exp.is_Integer for p in F.atoms(sp.Pow))
            or not F.is_rational_function(x)
        ):
            raise _Unsupported(
                "Not decided: a parameter is handled only in polynomial and rational equations (no root or "
                "logarithm)."
            )
        n, d = sp.fraction(sp.together(F))
        for part in [n, d, *[p for q in _pole_polys(F, x) for p in (q.as_expr(),)]]:
            polys.append(sp.Poly(part, x))
    for pw in [p for lhs, rhs in ((r.lhs1, r.rhs1), (r.lhs2, r.rhs2)) for p in (lhs - rhs,)]:
        for bpow in pw.atoms(sp.Pow):
            if bpow.exp.is_Integer and bpow.exp < 0 and bpow.base.has(x):
                bn, bd = sp.fraction(sp.together(bpow.base))
                polys += [sp.Poly(bn, x), sp.Poly(bd, x)]
    param_exprs: list[sp.Expr] = []
    for pole in (*r.poles1, *r.poles2):
        if param in pole.free_symbols and not pole.has(x):
            param_exprs += list(sp.fraction(sp.together(pole)))
        if pole.has(x) and pole.is_rational_function(x):
            pn, pd = sp.fraction(sp.together(pole))
            polys += [sp.Poly(pn, x), sp.Poly(pd, x)]
        elif pole.has(x):
            raise _Unsupported(_CANCELLED_REFUSAL)
    exprs: list[sp.Expr] = list(param_exprs)
    for p in polys:
        exprs += [c for c in p.all_coeffs()]
        if p.degree() >= 2:
            exprs.append(sp.discriminant(p, x))
        for end in (dom.lo, dom.hi):
            if end is not None:
                exprs.append(p.as_expr().subs(x, sp.Rational(end.numerator, end.denominator)))
    for pa, pb in itertools.combinations(polys, 2):
        _tick()
        if pa.degree() >= 1 and pb.degree() >= 1:
            exprs.append(sp.resultant(pa, pb, x))
    values: list[sp.Expr] = []
    seen: set[sp.Poly] = set()
    for e in exprs:
        _tick()
        e = sp.expand(e)
        if not e.has(param):
            continue
        for factor, _m in sp.Poly(e, param).factor_list()[1]:
            if factor.degree() < 1 or factor in seen:
                continue
            seen.add(factor)
            values += list(sp.real_roots(factor))
    values = sorted(set(values), key=lambda v: float(sp.N(v, 40)))
    if len(values) > MAX_SPECIALS:
        raise _Cut
    return values


def _parameter_interval(
    flags: list[str],
) -> tuple[sp.Expr | None, bool, sp.Expr | None, bool, bool]:
    lo: sp.Expr | None = None
    hi: sp.Expr | None = None
    lo_closed = hi_closed = False
    if "positive" in flags:
        lo = sp.Integer(0)
    elif "nonnegative" in flags:
        lo, lo_closed = sp.Integer(0), True
    if "negative" in flags:
        hi = sp.Integer(0)
    elif "nonpositive" in flags:
        hi, hi_closed = sp.Integer(0), True
    return lo, lo_closed, hi, hi_closed, "nonzero" in flags


def _interval_text(
    lo: sp.Expr | None, hi: sp.Expr | None, lo_closed: bool, hi_closed: bool, name: str
) -> str:
    left = "-\\infty" if lo is None else str(to_latex(lo))
    right = "\\infty" if hi is None else str(to_latex(hi))
    return f"{name} \\in {'[' if lo_closed else '('}{left}, {right}{']' if hi_closed else ')'}"


def _parameter_cells(
    r: _Read, param: sp.Symbol, flags: list[str], dom: _Dom, multiplicity: bool
) -> tuple[list[tuple[str, _Decision, tuple[Any, ...]]], bool]:
    """One decision per cell and per rational special value; the flag says an irrational special value was skipped."""
    specials = _special_values(r, param, dom)
    lo, lo_closed, hi, hi_closed, nonzero = _parameter_interval(flags)

    def inside(v: sp.Expr) -> bool:
        if lo is not None and not (bool(v > lo) or (lo_closed and bool(sp.Eq(v, lo)))):
            return False
        return hi is None or bool(v < hi) or (hi_closed and bool(sp.Eq(v, hi)))

    points: list[sp.Expr] = list(specials)
    if nonzero and not any(bool(sp.Eq(v, 0)) for v in points):
        points.append(sp.Integer(0))
    for end, closed in ((lo, lo_closed), (hi, hi_closed)):
        if end is not None and closed and not any(bool(sp.Eq(v, end)) for v in points):
            points.append(end)
    points = sorted(set(points), key=lambda v: float(sp.N(v, 40)))
    points = [p for p in points if inside(p)]
    # cell boundaries: the parameter interval ends and the special values strictly inside
    bounds: list[sp.Expr | None] = [lo]
    for p in points:
        if (lo is None or bool(p > lo)) and (hi is None or bool(p < hi)):
            bounds.append(p)
    bounds.append(hi)
    out: list[tuple[str, _Decision, tuple[Any, ...]]] = []
    skipped = False

    def run(value: sp.Rational) -> _Decision:
        _tick()
        poles1 = [p.subs(param, value) for p in r.poles1]
        poles2 = [p.subs(param, value) for p in r.poles2]

        def undefined(poles: list[sp.Expr]) -> bool:
            return any(p.is_zero is True or p.has(sp.zoo, sp.nan) for p in poles)

        u1, u2 = undefined(poles1), undefined(poles2)
        sub = _Read(
            sp.Integer(1) if u1 else r.lhs1.subs(param, value),
            sp.Integer(0) if u1 else r.rhs1.subs(param, value),
            sp.Integer(1) if u2 else r.lhs2.subs(param, value),
            sp.Integer(0) if u2 else r.rhs2.subs(param, value),
            r.x,
            [],
            [] if u1 else [p for p in poles1 if p.free_symbols],
            [] if u2 else [p for p in poles2 if p.free_symbols],
            u1,
            u2,
        )
        return _decide(sub, dom, multiplicity)

    name = param.name
    order: list[tuple[str, Any, Any]] = []
    for left, right in itertools.pairwise(bounds):
        q = _between(left, right)
        if q is None:
            raise _Cut
        if not (nonzero and q == 0):
            order.append(("cell", (left, right), q))
        if right is not None and not (right is hi and not hi_closed) and right in points:
            order.append(("point", right, right))
    if lo is not None and lo_closed and lo in points:
        order.insert(0, ("point", lo, lo))
    seen_points: set[Any] = set()
    for kind, where, value in order:
        if kind == "point":
            if where in seen_points:
                continue
            seen_points.add(where)
            if nonzero and bool(sp.Eq(value, 0)):
                continue
            if not value.is_Rational:
                skipped = True
                continue
            out.append((f"{name} = {to_latex(value)}", run(value), ("point", value)))
        else:
            left, right = where
            cond = _interval_text(left, right, False, False, name)
            if nonzero and (
                (left is None or bool(left < 0)) and (right is None or bool(right > 0))
            ):
                cond += ", " + name + " \\neq 0"
            out.append((cond, run(value), ("cell", left, right)))
    return out, skipped


# ---------------------------------------------------------------------------------------------------------
# The public check


def _failure(status: Status, message: str, **extra: Any) -> EquationStepResult:
    return EquationStepResult(status=status, message=message, **extra)


def _domain_from(
    domain: str | None, interval: DomainInterval | None, variable: str, limits: Limits
) -> tuple[_Dom, StepDomain] | EquationStepResult:
    if interval is None and domain is None:
        return _failure(
            Status.NOT_VERIFIED,
            "The domain is not stated. Ask the user whether the unknown ranges over the real numbers, the "
            "complex numbers or an interval: it is never assumed (x^3 = 1 and x = 1 are equivalent over the "
            "reals and not over the complex numbers).",
            verdict="domain_missing",
        )
    if interval is not None:
        if (interval.lower is None and interval.lower_closed) or (
            interval.upper is None and interval.upper_closed
        ):
            return _failure(
                Status.PARSE_ERROR,
                "An unbounded end of an interval cannot be closed: infinity is not a point of the interval.",
            )
        if _clean(interval.variable) != variable:
            return _failure(
                Status.PARSE_ERROR, "The interval must be the interval of the unknown of the step."
            )
        try:
            from .inequality_check import _read_bound

            lo = None if interval.lower is None else _read_bound(interval.lower, limits)
            hi = None if interval.upper is None else _read_bound(interval.upper, limits)
        except MinervaMathError as exc:
            return _failure(Status.PARSE_ERROR, str(exc))
        if (lo is not None and not lo.is_Rational) or (hi is not None and not hi.is_Rational):
            return _failure(
                Status.UNSUPPORTED,
                "Not decided: an interval end must be a rational number (an irrational end is not compared "
                "exactly here).",
                verdict="unsupported",
            )
        flo = None if lo is None else _frac(lo)
        fhi = None if hi is None else _frac(hi)
        if (
            flo is not None
            and fhi is not None
            and (
                flo > fhi or (flo == fhi and not (interval.lower_closed and interval.upper_closed))
            )
        ):
            return _failure(Status.PARSE_ERROR, "The interval is empty.")
        dom = _Dom(
            "interval",
            flo,
            fhi,
            interval.lower_closed and flo is not None,
            interval.upper_closed and fhi is not None,
        )
        return dom, StepDomain(variable=variable, kind="interval", interval_latex=dom.latex())
    kind = (domain or "").strip().lower()
    if kind not in ("real", "complex"):
        return _failure(
            Status.PARSE_ERROR, "The domain is `real`, `complex` or an interval of the unknown."
        )
    return _Dom(kind), StepDomain(variable=variable, kind=kind)  # type: ignore[arg-type]


def check_equation_step(
    before: str,
    after: str,
    variable: str,
    domain: str | None,
    interval: DomainInterval | None,
    parameters: dict[str, list[str]],
    multiplicity: bool,
    show_witness: bool,
    limits: Limits,
) -> EquationStepResult:
    """Is `after` a valid step from `before` on the stated domain? See the module docstring."""
    started = time.monotonic()
    token = _deadline.set(started + WORK_SECONDS)
    try:
        result = _check(before, after, variable, domain, interval, parameters, multiplicity, limits)
    except _Cut:
        result = _failure(
            Status.NOT_VERIFIED, INCOMPLETE_MESSAGE, verdict="not_verified", incomplete=True
        )
    finally:
        _deadline.reset(token)
    result.multiplicity = multiplicity
    if not show_witness:
        result.witness = None
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result


def _check(
    before: str,
    after: str,
    variable: str,
    domain: str | None,
    interval: DomainInterval | None,
    parameters: dict[str, list[str]],
    multiplicity: bool,
    limits: Limits,
) -> EquationStepResult:
    for text in (before, after):
        if len(text) > limits.max_input_chars:
            return _failure(Status.RESOURCE_LIMIT, "An equation is too long.")
    var = _clean(variable)
    if not var:
        return _failure(Status.PARSE_ERROR, "Name the one unknown of the step.")
    split_b, split_a = _split_equation(before), _split_equation(after)
    for sp_ in (split_b, split_a):
        if isinstance(sp_, str):
            return _failure(Status.PARSE_ERROR, sp_)
    if isinstance(split_b, str) or isinstance(split_a, str):
        return _failure(Status.PARSE_ERROR, "Send one equation for each step.")
    dom_read = _domain_from(domain, interval, var, limits)
    if isinstance(dom_read, EquationStepResult):
        return dom_read
    dom, step_domain = dom_read
    clean, noncommutative = clean_assumptions(parameters)
    if noncommutative:
        return _failure(
            Status.UNSUPPORTED,
            "Not decided: a matrix or operator is not compared as an unknown here.",
            verdict="unsupported",
        )
    flags = {_clean(k): list(v) for k, v in clean.items() if _clean(k) != var}
    for name, items in flags.items():
        bad = [i for i in items if i not in SUPPORTED_PARAMETER_FLAGS]
        if bad:
            return _failure(
                Status.UNSUPPORTED,
                f"Not decided: the parameter `{name}` is declared {', '.join(bad)}; only real, positive, "
                "negative, nonnegative, nonpositive and nonzero are handled.",
                verdict="unsupported",
            )
    if len(flags) > 1:
        return _failure(
            Status.UNSUPPORTED,
            "Not decided: at most one parameter is handled (exact cells need one dimension).",
            verdict="unsupported",
        )
    assumptions: dict[str, list[str]] = {
        name: sorted({"real", *items}) for name, items in flags.items()
    }
    if dom.kind != "complex":
        assumptions[var] = ["real"]
    texts = (*split_b, *split_a)
    try:
        read_sides = [_read_side(t, assumptions, limits) for t in texts]
    except MinervaMathError as exc:
        return _failure(Status.PARSE_ERROR, str(exc), diagnostic=diagnostic_of(exc, "before"))
    # `e` is Euler's number unless the user declared it (or it is the unknown), as in the claim checker.
    euler = {
        s
        for expr, sink in read_sides
        for s in expr.free_symbols.union(*(p.free_symbols for p in sink))
        if s.name == "e" and "e" not in flags and var != "e"
    }
    swap: dict[sp.Basic, sp.Basic] = {s: sp.E for s in euler}
    sides = [expr.xreplace(swap) for expr, _sink in read_sides]
    sinks = [[_rationalize_floats(p.xreplace(swap)) for p in sink] for _expr, sink in read_sides]
    lhs1, rhs1, lhs2, rhs2 = (_rationalize_floats(s) for s in sides)
    poles1 = [*sinks[0], *sinks[1]]
    poles2 = [*sinks[2], *sinks[3]]
    base_failure: dict[str, Any] = {}
    if any(_radical_lost(t, e, k) for t, e, k in zip(texts, sides, (*sinks,), strict=True)):
        base_failure["radical"] = True
    symbols = (
        lhs1.free_symbols
        | rhs1.free_symbols
        | lhs2.free_symbols
        | rhs2.free_symbols
        | set().union(*(p.free_symbols for p in (*poles1, *poles2)))
    )
    x = next((s for s in symbols if s.name == var), None)
    before_latex = f"{to_latex(lhs1)} = {to_latex(rhs1)}"
    after_latex = f"{to_latex(lhs2)} = {to_latex(rhs2)}"
    base: dict[str, Any] = {
        "before_latex": before_latex,
        "after_latex": after_latex,
        "domain": step_domain,
    }
    if x is None:
        if not symbols:
            return _constant_equations(lhs1, rhs1, lhs2, rhs2, base)
        return _failure(
            Status.PARSE_ERROR, f"The unknown `{var}` does not occur in either equation.", **base
        )
    in_before = (
        lhs1.free_symbols | rhs1.free_symbols | set().union(*(p.free_symbols for p in poles1))
    )
    others = sorted((s for s in symbols if s != x), key=lambda s: s.name)
    new_unknown = [s for s in others if s.name not in flags and s not in in_before]
    if new_unknown:
        names = ", ".join(f"`{s.name}`" for s in new_unknown)
        return _failure(
            Status.UNSUPPORTED,
            f"Not decided: the second equation uses {names}, which the first does not. A change of unknown "
            "is a valid step only if the substitution is invertible on your domain, which this check does not "
            "decide.",
            verdict="unsupported",
            reason="noninvertible_substitution",
            **base,
        )
    undeclared = [s for s in others if s.name not in flags]
    if undeclared:
        names = ", ".join(f"`{s.name}`" for s in undeclared)
        return _failure(
            Status.NOT_VERIFIED,
            f"Not decided: {names} is neither the unknown nor a declared parameter. Ask the user what it "
            "is (for example a real parameter), then declare it in `parameters`; it is never assumed.",
            verdict="not_verified",
            **base,
        )
    params = [s for s in others]
    base["parameters"] = [p.name for p in params]
    if base_failure:
        return _failure(
            Status.NOT_VERIFIED,
            "Not decided: a square root you wrote is cancelled by the parser before it can be read (for "
            "example `sqrt(x)*sqrt(x)`), and its condition (the radicand must not be negative) is not "
            "recoverable. Write the step without cancelling a root.",
            verdict="not_verified",
            **base,
        )
    read = _Read(lhs1, rhs1, lhs2, rhs2, x, params, poles1, poles2)
    if params:
        return _check_parameter(read, params[0], flags[params[0].name], dom, multiplicity, base)
    dec = _decide(read, dom, multiplicity)
    return _result_of(dec, read, base)


def _constant_equations(
    lhs1: sp.Expr, rhs1: sp.Expr, lhs2: sp.Expr, rhs2: sp.Expr, base: dict[str, Any]
) -> EquationStepResult:
    """The unknown occurs in neither equation as written: each is true for every value or for none."""
    truth: list[bool] = []
    for lhs, rhs in ((lhs1, rhs1), (lhs2, rhs2)):
        diff = lhs - rhs
        if diff.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return _failure(
                Status.NOT_VERIFIED,
                "Not decided: an equation contains an undefined value.",
                verdict="not_verified",
                **base,
            )
        zero = sp.simplify(diff).is_zero
        if zero is None:
            return _failure(
                Status.NOT_VERIFIED,
                "Not decided: whether a constant equation is true is not decided exactly.",
                verdict="not_verified",
                **base,
            )
        truth.append(bool(zero))
    # a true constant equation is solved by every value of the unknown, a false one by none
    verdict: Verdict = (
        "equivalent" if truth[0] == truth[1] else "backward_only" if truth[0] else "forward_only"
    )
    message = (
        VERDICT_TEXT[verdict]
        if verdict == "equivalent"
        else (VERDICT_TEXT[verdict] + " " + REASON_TEXT["other"])
    )
    return EquationStepResult(
        status=Status.OK,
        verdict=verdict,
        reason=None if verdict == "equivalent" else "other",
        route="rational_roots",
        solution_lost=True if verdict == "backward_only" else None,
        solution_introduced=True if verdict == "forward_only" else None,
        message=message
        + " The unknown occurs in neither equation as written."
        + EQUATION_NOT_EXPRESSION,
        **base,
    )


def _result_of(dec: _Decision, read: _Read, base: dict[str, Any]) -> EquationStepResult:
    verdict = dec.verdict
    if verdict in ("not_verified", "unsupported"):
        return EquationStepResult(
            status=dec.status,
            verdict=verdict,
            reason=dec.reason,
            message=dec.message,
            **base,
        )
    offending = None if dec.offending is None else str(to_latex(dec.offending))
    reason_text = REASON_TEXT[dec.reason] if dec.reason else ""
    multiplicity_only = dec.reason == "multiplicity_changed"
    if verdict == "equivalent":
        message = VERDICT_TEXT["equivalent"]
    elif multiplicity_only:
        message = MULTIPLICITY_TEXT[verdict]
    else:
        if dec.reason == "domain_changed":
            reason_text = (
                DOMAIN_LOG_TEXT if dec.operation == "a logarithm's domain" else DOMAIN_POLE_TEXT
            )
        message = VERDICT_TEXT[verdict] + " " + reason_text
        if offending:
            message += (
                f" The factor ${offending}$ of your equation is where this happens on your domain."
            )
    witness = StepWitness(
        lost=None if dec.lost is None or not dec.lost_confirmed else str(to_latex(dec.lost)),
        introduced=None
        if dec.introduced is None or not dec.introduced_confirmed
        else str(to_latex(dec.introduced)),
    )
    return EquationStepResult(
        status=Status.OK,
        verdict=verdict,
        reason=dec.reason,
        offending_latex=offending,
        operation_text=dec.operation or None,
        route=dec.route,
        solution_lost=False
        if multiplicity_only
        else (dec.lost_confirmed if verdict in ("backward_only", "neither") else None),
        solution_introduced=False
        if multiplicity_only
        else (dec.introduced_confirmed if verdict in ("forward_only", "neither") else None),
        witness=witness if (witness.lost or witness.introduced) else None,
        notes=list(dict.fromkeys(dec.notes)),
        message=message + EQUATION_NOT_EXPRESSION,
        **base,
    )


def _check_parameter(
    read: _Read,
    param: sp.Symbol,
    flags: list[str],
    dom: _Dom,
    multiplicity: bool,
    base: dict[str, Any],
) -> EquationStepResult:
    try:
        cells, skipped = _parameter_cells(read, param, flags, dom, multiplicity)
    except _Unsupported as exc:
        return EquationStepResult(
            status=exc.status, verdict="not_verified", message=exc.message, **base
        )
    bad = [d for _c, d, _w in cells if d.verdict in ("not_verified", "unsupported")]
    if bad or not cells:
        first = bad[0] if bad else None
        return EquationStepResult(
            status=Status.NOT_VERIFIED,
            verdict="not_verified",
            message=first.message
            if first
            else "Not decided: no value of the parameter could be tested.",
            **base,
        )
    verdicts = {d.verdict for _c, d, _w in cells}
    if len(verdicts) == 1 and not skipped:
        only = cells[0][1]
        res = _result_of(only, read, base)
        res.witness = None
        res.route = "parameter_cells"
        res.message += " This holds for every admissible value of the parameter."
        return res
    if len(verdicts) == 1 and skipped:
        return EquationStepResult(
            status=Status.NOT_VERIFIED,
            verdict="not_verified",
            message="Not decided: the parameter has an irrational critical value that is not tested exactly.",
            **base,
        )
    # merge runs of equal verdicts into conditions
    cases: list[ParameterCase] = []
    for verdict, group in itertools.groupby(cells, key=lambda c: c[1].verdict):
        conds = [c for c, _d, _w in group]
        cases.append(ParameterCase(condition_latex="; ".join(conds), verdict=verdict))
    return EquationStepResult(
        status=Status.OK,
        verdict="conditional",
        reason="parameter_degenerate",
        route="parameter_cells",
        parameter_cases=cases,
        message="The step is valid only for some values of the parameter "
        f"${param.name}$: the verdict differs between the cases listed."
        + " "
        + REASON_TEXT["parameter_degenerate"]
        + EQUATION_NOT_EXPRESSION,
        **base,
    )


def op_check_equation_step(payload: dict[str, Any]) -> dict[str, Any]:
    interval = payload.get("interval")
    result = check_equation_step(
        str(payload["before"]),
        str(payload["after"]),
        str(payload["variable"]),
        payload.get("domain"),
        DomainInterval(**interval) if interval else None,
        payload.get("parameters", {}),
        bool(payload.get("multiplicity", False)),
        bool(payload.get("show_witness", False)),
        Limits(**payload["limits"]),
    )
    return result.model_dump(mode="json")
