"""Is this inequality true on this domain? A verdict the user asked for, with the witness when it is not.

`check_identity` takes only equations. An inequality or a sign condition ("is `r^2 - 1 >= 0` for `r > 1`", "is this
positive for `0 < p < 1`", a tail bound) needs a domain, and the domain is the user's: every symbol of the
inequality must be covered by a stated interval (`domain`) or by a stated sign assumption (`real`, `positive`,
`negative`, `nonnegative`, `nonpositive`); a symbol that is neither is a question (`InputCode.INEQUALITY_DOMAIN_MISSING`),
never defaulted. All symbols are real. Bounds are numbers (no free symbols): a parameter has its own interval.

Outcomes (`verdict` of an `ok` result; the other statuses are the ordinary ones):

* `proved`: a symbolic proof, and the method is named. In order: (1) the open domain is mapped onto positive
  symbols (`x = a + u`, `x = b - u`, `x = a + (b - a) u / (1 + u)`) and the difference is a ratio of polynomials with
  coefficients of one sign, or SymPy's assumptions system proves its sign; (2) for one variable and a rational
  difference, exact real-root isolation of numerator and denominator, with an exact sign check at a rational point of
  every interval between roots; (3) for one variable, a difference built from rational functions, `log` and `atan` of
  rational functions whose derivative is rational: the real roots of the derivative cut the interval into pieces on
  which the difference is strictly monotone, so its sign follows from its exact values at those roots and its limits
  at the ends (SymPy limits, each also compared with a numerical evaluation near the end); (4) a polynomial of degree
  at most 2 on all of R^n whose Gram matrix (exact rationals) is positive semidefinite (non-strict) or positive
  definite (strict): a sum of squares. A closed end of the domain is checked separately by exact substitution (a
  strict inequality fails on a boundary where the difference is 0); an undefined value there stops the proof.
* `counterexample`: an exact rational point inside the domain (never on the open boundary) where the inequality fails,
  confirmed at 60 and 120 digits (`counterexample.NOISE_FLOOR`, `CONFIRM_DPS`) or, for equality against a strict
  inequality, by an exact zero. A point where the difference is undefined or not real (a pole, a log of a negative
  number) is skipped, never reported.
* `numerically_supported`: no violation on a dense sample (a grid, points approaching each end from inside, large
  magnitudes, the points beside the critical points of the difference found numerically). "No violation found;
  evidence, not proof."
* `unsupported`, `parse_error`, `not_verified` (undecided, a proof and a witness that disagree, the probes cut short
  by the clock, or nothing could be evaluated).

The sampler also runs after a proof, as an independent cross-check: a proof and a counterexample at once is
`not_verified`, never a verdict. The claim checker on the model's own prose is unchanged: inequalities there stay
unchecked. The counterexample holds the user's expressions: it is returned to the caller and never logged.
"""

from __future__ import annotations

import contextvars
import itertools
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .certified import CertifiedEnclosure, witness_enclosure
from .claims import applied_function_notation, clean_assumptions
from .counterexample import _POLE, CONFIRM_DPS, NOISE_FLOOR, STABILITY, _value
from .errors import MinervaMathError, ParseError, diagnostic_of
from .finite_enumeration import (
    FiniteEnumeration,
    Refusal,
    deadline,
    out_of_time,
    prepare,
    sign_of,
)
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status
from .notation.models import InputAware, InputCode, InputDiagnostic, InputReading

Verdict = Literal[
    "proved",
    "counterexample",
    "numerically_supported",
    "holds_on_all",  # finite_domains: true at every listed assignment (finite_enumeration.py)
    "fails_on_assignment",  # finite_domains: the first listed assignment where it is false
]

MAX_VARIABLES = 4
SAMPLE_POINTS = 2400  # deterministic cap on the points tried
PROBE_SECONDS = 6.0  # a safety stop checked between points: reaching it makes the check incomplete, never a verdict
SCREEN_DPS = 30
MAGNITUDES = (
    1,
    2,
    3,
    5,
    10,
    30,
    100,
    10**3,
    10**4,
    10**6,
    10**9,
    10**12,
    10**18,
    10**24,
    10**36,
    10**60,
)
NEAR_END_STEPS = 12  # lo + W * 10^-j, j = 1..12
GRID = 40
SIGN_ASSUMPTIONS = {"real", "positive", "negative", "nonnegative", "nonpositive"}
NOT_AN_INTERVAL = {"integer", "rational", "nonzero", "even", "odd", "prime"}
SEED = 20261206

INCOMPLETE_MESSAGE = (
    "Not decided: the check is incomplete. The probes were cut short by the time limit (a busy server), which is "
    "not a violation, so the inequality is neither supported nor refuted. Asking again may complete it."
)
SUPPORTED_MESSAGE = (
    "No violation found; evidence, not proof. The difference was evaluated at a dense sample of the domain, "
    "at points approaching each end from inside, at large magnitudes and beside its critical points."
)
COUNTEREXAMPLE_MESSAGE = (
    "Counterexample: the inequality fails at the point shown (exact values, checked at 60 and 120 digits). "
    "It may still hold elsewhere in the domain."
)

UNKNOWN_FUNCTION_MESSAGE = (
    "Not decided: the inequality applies a name to an argument (`E_{ij}(\\alpha, \\beta)`, `f(x)`) that is not a "
    "function Minerva knows. An inequality about an unknown function is a statement about every function with "
    "whatever properties it has, and nothing here can decide it: it is never read as a product of letters. State "
    "the function as an explicit formula in the variables, or state the property you want to use (for example a "
    "convexity or monotonicity inequality) as the premise of a separate question."
)
EQUIVALENCE_TOKENS = ("\\iff", "\\Leftrightarrow", "\\Longleftrightarrow", "\\leftrightarrow")

_RELATIONS: dict[str, tuple[str, bool, bool]] = {
    # token -> (symbol, strict, swap): `a < b` is `b - a > 0`
    "<": ("<", True, True),
    "\\lt": ("<", True, True),
    "\\le": ("\\le", False, True),
    "\\leq": ("\\le", False, True),
    "\\leqslant": ("\\le", False, True),
    "<=": ("\\le", False, True),
    ">": (">", True, False),
    "\\gt": (">", True, False),
    "\\ge": ("\\ge", False, False),
    "\\geq": ("\\ge", False, False),
    "\\geqslant": ("\\ge", False, False),
    ">=": ("\\ge", False, False),
    "\\ne": ("\\neq", True, False),
    "\\neq": ("\\neq", True, False),
}


class DomainInterval(BaseModel):
    """The interval a variable ranges over, as the user stated it. A bound is a number in LaTeX (`0`, `\\frac12`,
    `\\pi`); `None` means unbounded on that side (a closed infinite end is refused)."""

    variable: str = Field(min_length=1, max_length=32)
    lower: str | None = Field(default=None, max_length=200)
    upper: str | None = Field(default=None, max_length=200)
    lower_closed: bool = False
    upper_closed: bool = False


class DomainEntry(BaseModel):
    """The domain as used, for the card: the interval of each variable and where it came from."""

    variable: str
    interval_latex: str
    source: Literal["stated", "assumption", "stated_and_assumption"]


class InequalityCounterexample(BaseModel):
    substitution: dict[str, str]  # symbol -> exact rational (LaTeX)
    lhs_value: str
    rhs_value: str
    difference: str  # lhs - rhs, to 10 digits
    kind: Literal[
        "fails", "equal"
    ]  # `equal`: both sides are equal there, and the inequality is strict
    probe: str  # exact_roots | grid | near_end | scale | critical | end
    # Additive evidence (`certified.py`): lhs - rhs enclosed by an Arb ball that excludes 0 at this exact point
    # ("certified at these points"; sign included). Never for kind `equal` (a ball cannot certify equality).
    certified: CertifiedEnclosure | None = None


class InequalityResult(InputAware):
    status: Status
    verdict: Verdict | None = None
    method: str | None = (
        None  # closed: positive_coefficients | sympy_assumptions | real_roots | monotone_pieces | sum_of_squares | difference_zero
    )
    method_text: str | None = None
    input_latex: str | None = None
    lhs_latex: str | None = None
    rhs_latex: str | None = None
    relation: str | None = None  # < | \le | > | \ge | \neq
    domain: list[DomainEntry] = Field(default_factory=list)
    counterexample: InequalityCounterexample | None = None
    enumeration: FiniteEnumeration | None = None
    points_probed: int = 0
    points_skipped: int = 0  # undefined or not real there: never a counterexample
    probes: list[str] = Field(default_factory=list)
    incomplete: bool = False
    message: str = ""
    duration_ms: int = 0


# ---------------------------------------------------------------------------------------------------------
# Reading the relation


def _split_relation(text: str) -> tuple[str, str, str] | str:
    """`(left, relation token, right)` at the top level, or an error message."""
    text = text.strip().rstrip(" ,;.")
    found: list[tuple[int, int, str]] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            j = i + 1
            while j < len(text) and text[j].isalpha():
                j += 1
            name = text[i:j]
            if depth == 0 and name in _RELATIONS:
                found.append((i, j, name))
            i = max(j, i + 2)
            continue
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif depth == 0 and ch in "<>":
            if text[i + 1 : i + 2] == "=":
                found.append((i, i + 2, ch + "="))
                i += 2
                continue
            found.append((i, i + 1, ch))
        elif depth == 0 and ch == "=":
            return "Send one inequality (`<`, `\\le`, `>`, `\\ge` or `\\neq`), not an equation: use `check_identity` for `=`."
        elif depth == 0 and text[i : i + 2] == "!=":
            found.append((i, i + 2, "\\neq"))
            i += 2
            continue
        i += 1
    if not found:
        return "No inequality sign found. Write one relation such as `x^2 + 1 > 0` or `\\log x \\le x - 1`."
    if len(found) > 1:
        return "Send ONE inequality with a single relation sign; a chain such as `a < b < c` is two inequalities."
    start, end, token = found[0]
    left, right = text[:start].strip(), text[end:].strip()
    if not left or not right:
        return "Both sides of the inequality are needed."
    return left, token, right


# ---------------------------------------------------------------------------------------------------------
# The domain


@dataclass
class _Iv:
    """An interval of a real variable with exact bounds (`None`: unbounded)."""

    symbol: sp.Symbol
    lo: sp.Expr | None = None
    hi: sp.Expr | None = None
    lo_closed: bool = False
    hi_closed: bool = False
    source: str = "stated"

    @property
    def is_point(self) -> bool:
        return self.lo is not None and self.hi is not None and bool(sp.Eq(self.lo, self.hi))

    def contains(self, value: sp.Expr) -> bool:
        try:
            if self.lo is not None and not bool(
                value > self.lo if not self.lo_closed else value >= self.lo
            ):
                return False
            if self.hi is not None and not bool(
                value < self.hi if not self.hi_closed else value <= self.hi
            ):
                return False
        except TypeError:
            return False
        return True

    def latex(self) -> str:
        lo = "-\\infty" if self.lo is None else str(to_latex(self.lo))
        hi = "\\infty" if self.hi is None else str(to_latex(self.hi))
        left = "[" if self.lo_closed else "("
        right = "]" if self.hi_closed else ")"
        return f"{left}{lo}, {hi}{right}"


def _clean_name(name: str) -> str:
    return re.sub(r"[{}\s\\]", "", name)


def _interval_from_assumptions(symbol: sp.Symbol, flags: list[str]) -> _Iv:
    iv = _Iv(symbol, source="assumption")
    if "positive" in flags:
        iv.lo = sp.Integer(0)
    elif "nonnegative" in flags:
        iv.lo, iv.lo_closed = sp.Integer(0), True
    if "negative" in flags:
        iv.hi = sp.Integer(0)
    elif "nonpositive" in flags:
        iv.hi, iv.hi_closed = sp.Integer(0), True
    return iv


def _meet(a: _Iv, b: _Iv) -> _Iv:
    """The intersection of the intervals of one variable (the stated interval and its sign assumption)."""
    out = _Iv(a.symbol, source="stated_and_assumption")
    for side in ("lo", "hi"):
        x, y = getattr(a, side), getattr(b, side)
        cx, cy = getattr(a, f"{side}_closed"), getattr(b, f"{side}_closed")
        if x is None or y is None:
            keep, closed = (y, cy) if x is None else (x, cx)
        elif bool(sp.Eq(x, y)):
            keep, closed = x, cx and cy
        else:
            pick_first = bool(x > y) if side == "lo" else bool(x < y)
            keep, closed = (x, cx) if pick_first else (y, cy)
        setattr(out, side, keep)
        setattr(out, f"{side}_closed", closed)
    return out


def _is_empty(iv: _Iv) -> bool:
    if iv.lo is None or iv.hi is None:
        return False
    if bool(iv.lo > iv.hi):
        return True
    return bool(sp.Eq(iv.lo, iv.hi)) and not (iv.lo_closed and iv.hi_closed)


def _read_bound(text: str, limits: Limits) -> sp.Expr:
    value = parse_latex(text, {}, limits)
    if value.free_symbols:
        raise ParseError(
            "A bound of the domain must be a number, not an expression in symbols; "
            "give each parameter its own interval."
        )
    number = sp.nsimplify(value) if value.is_Float else value
    if number.is_real is not True or number.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
        raise ParseError("A bound of the domain must be a finite real number.")
    return number


# ---------------------------------------------------------------------------------------------------------
# Exact helpers


def _exact_sign(value: sp.Expr) -> int | None:
    """The sign of a number with no free symbols, only when SymPy decides it; None otherwise (including undefined)."""
    if value.free_symbols:
        return None
    if value.has(sp.zoo, sp.nan):
        return None
    if value == sp.oo:
        return 1
    if value == -sp.oo:
        return -1
    for v in (value, sp.simplify(value)):
        if v.has(sp.zoo, sp.nan):
            return None
        if v.is_zero is True:
            return 0
        if v.is_positive is True:
            return 1
        if v.is_negative is True:
            return -1
    return None


def _undefined(value: sp.Expr) -> bool:
    return bool(value.has(sp.zoo, sp.nan, sp.oo, -sp.oo)) or value.is_real is False


def _between(a: sp.Expr | None, b: sp.Expr | None) -> sp.Rational | None:
    """A rational strictly between `a` and `b` (`None`: unbounded on that side), or None if it cannot be decided."""
    try:
        if a is None and b is None:
            return sp.Rational(0)
        if a is None and b is not None:
            q = sp.Rational(sp.floor(sp.N(b, 30)) - 1)
            return q if bool(q < b) else None
        if a is not None and b is None:
            q = sp.Rational(sp.ceiling(sp.N(a, 30)) + 1)
            return q if bool(q > a) else None
        if a is None or b is None:
            return None
        for digits in (12, 30, 60):
            mid = sp.nsimplify(sp.N((a + b) / 2, digits), rational=True)
            q = sp.Rational(mid)
            if bool(a < q) and bool(q < b):
                return q
    except (TypeError, ValueError, ArithmeticError):
        return None
    return None


@dataclass
class _Outcome:
    """What one proof attempt established: a proof, a rational point where the claim fails, or nothing."""

    kind: Literal["proved", "fails", "undefined", "irrational"]
    method: str = ""
    text: str = ""
    point: dict[sp.Symbol, sp.Expr] = field(default_factory=dict)


def _real_roots(poly: sp.Poly) -> list[sp.Expr] | None:
    if poly.is_zero or poly.degree() <= 0:
        return []
    if not (poly.domain.is_ZZ or poly.domain.is_QQ):
        return None
    try:
        return list(sp.real_roots(sp.Poly(poly.sqf_part(), poly.gens[0])))
    except (sp.PolynomialError, NotImplementedError, ValueError):
        return None


def _inside(root: sp.Expr, iv: _Iv) -> bool | None:
    """Whether a root is strictly inside the open interval; None if the comparison is undecided."""
    try:
        if iv.lo is not None and not bool(root > iv.lo):
            return False
        if iv.hi is not None and not bool(root < iv.hi):
            return False
    except TypeError:
        return None
    return True


def _rational_function_parts(h: sp.Expr, x: sp.Symbol) -> tuple[sp.Poly, sp.Poly] | None:
    if not h.is_rational_function(x):
        return None
    h = sp.cancel(sp.together(h))
    num, den = sp.fraction(h)
    try:
        pn, pd = sp.Poly(num, x), sp.Poly(den, x)
    except sp.PolynomialError:
        return None
    if not (pn.domain.is_ZZ or pn.domain.is_QQ) or not (pd.domain.is_ZZ or pd.domain.is_QQ):
        return None
    return pn, pd


# --- method: real-root isolation (one variable, rational difference) ------------------------------------
def _prove_real_roots(h: sp.Expr, iv: _Iv, strict: bool) -> _Outcome | None:
    x = iv.symbol
    parts = _rational_function_parts(h, x)
    if parts is None:
        return None
    pn, pd = parts
    if pn.is_zero:
        if not strict:
            return _Outcome("proved", "real_roots", "the difference is identically 0")
        q = _between(iv.lo, iv.hi)
        return _Outcome("fails", point={x: q}) if q is not None else None
    num_roots, den_roots = _real_roots(pn), _real_roots(pd)
    if num_roots is None or den_roots is None:
        return None
    zeros: list[sp.Expr] = []
    for root in den_roots:
        inside = _inside(root, iv)
        if inside is None:
            return None
        if inside:
            return _Outcome(
                "undefined"
            )  # a pole inside the domain: the difference is not defined there
    for root in num_roots:
        inside = _inside(root, iv)
        if inside is None:
            return None
        if inside:
            zeros.append(root)
    if strict and zeros:
        rational = [r for r in zeros if r.is_Rational]
        if rational:
            return _Outcome("fails", point={x: sp.Rational(rational[0])})
        # an irrational root: the strict inequality fails there, but no rational point shows it
        return _Outcome("irrational", text=f"{x.name} \\approx {sp.N(zeros[0], 12)}")
    cuts = sorted(zeros, key=lambda r: float(sp.N(r, 30)))
    edges: list[sp.Expr | None] = [iv.lo, *cuts, iv.hi]
    checked = 0
    for left, right in itertools.pairwise(edges):
        q = _between(left, right)
        if q is None:
            return None
        value = h.xreplace({x: q})
        sign = _exact_sign(sp.nsimplify(value) if value.is_Float else value)
        if sign is None:
            return None
        if sign < 0 or (sign == 0 and strict):
            return _Outcome("fails", point={x: q})
        checked += 1
    return _Outcome(
        "proved",
        "real_roots",
        "exact real-root isolation of the numerator and denominator of the difference on the domain, with an "
        f"exact sign check at a rational point of each of the {checked} interval(s) between the roots",
    )


# --- method: positive substitution ---------------------------------------------------------------------
def _poly_sign(expr: sp.Expr, gens: list[sp.Symbol]) -> int | None:
    """The sign of a polynomial in positive symbols when all its coefficients share one: +1, -1, 0; else None."""
    try:
        poly = sp.Poly(expr, *gens)
    except sp.PolynomialError:
        return None
    if poly.is_zero:
        return 0
    signs = []
    for coefficient in poly.coeffs():
        s = _exact_sign(coefficient)
        if s is None:
            return None
        signs.append(s)
    if all(s >= 0 for s in signs):
        return 1
    if all(s <= 0 for s in signs):
        return -1
    return None


def _positive_map(ivs: list[_Iv]) -> tuple[dict[sp.Symbol, sp.Expr], list[sp.Symbol]] | None:
    subs: dict[sp.Symbol, sp.Expr] = {}
    gens: list[sp.Symbol] = []
    for index, iv in enumerate(ivs):
        u = sp.Symbol(f"u{index}", positive=True)
        if iv.lo is not None and iv.hi is not None:
            subs[iv.symbol] = iv.lo + (iv.hi - iv.lo) * u / (1 + u)
        elif iv.lo is not None:
            subs[iv.symbol] = iv.lo + u
        elif iv.hi is not None:
            subs[iv.symbol] = iv.hi - u
        else:
            return None  # the whole line: a positive-coefficient form cannot decide it
        gens.append(u)
    return subs, gens


def _prove_positive_substitution(h: sp.Expr, ivs: list[_Iv], strict: bool) -> _Outcome | None:
    mapped = _positive_map(ivs)
    if mapped is None:
        return None
    subs, gens = mapped
    sub = h.xreplace(subs)
    if sub.is_rational_function(*gens):
        expr = sp.cancel(sp.together(sub))
        num, den = sp.fraction(expr)
        sn, sd = _poly_sign(num, gens), _poly_sign(den, gens)
        if sn is not None and sd is not None and sd != 0:
            sign = sn * sd
            if sign > 0 or (sign == 0 and not strict):
                return _Outcome(
                    "proved",
                    "positive_coefficients",
                    "the domain mapped onto positive symbols (x = a + u, x = b - u or x = a + (b - a) u / (1 + u)) "
                    "turns the difference into a ratio of polynomials whose coefficients all have one sign",
                )
            sn = None  # the certificate below decides the numerator instead
        if sn is None and sd is not None and sd != 0:
            deadline = _cert_deadline()
            target = sp.expand(num * sd)
            cert = _orthant_certificate(target, gens, strict, deadline)
            if cert is None and not strict:
                cert = _cone_certificate(target, gens, deadline)
            if cert is not None:
                return _Outcome(
                    "proved",
                    cert[0],
                    "the domain mapped onto positive symbols turns the difference into a ratio of polynomials "
                    f"whose denominator has coefficients of one sign; for the numerator: {cert[1]}",
                )
    try:
        verdict = sub.is_positive if strict else sub.is_nonnegative
    except (TypeError, ValueError, RecursionError):
        verdict = None
    if verdict is True:
        return _Outcome(
            "proved",
            "sympy_assumptions",
            "SymPy's assumptions system proves the sign of the difference with the variables mapped onto positive symbols",
        )
    return None


# --- method: certificates on the nonnegative orthant (Polya, AM-GM circuits, ordered cones) -------------
# Every certificate below is an exact identity checked by expansion: a polynomial P in positive symbols is a sum
# of monomials with nonnegative rational coefficients plus terms `sum_i m_i - k m` (equal-weight AM-GM: the mean of
# the exponents of m_1..m_k is the exponent of m), and each such term is >= 0 where the symbols are > 0. The float LP
# that finds the weights only proposes: the weights are then solved exactly over the rationals and re-checked.
POLYA_MAX_N = 12
POLYA_MAX_TERMS = 4000
CERT_SECONDS = 4.0
# The certificate search may use this share of the call's own time limit when that is more than CERT_SECONDS
# (the deployed 10 s limit gives the same 4 s). A search the clock ends only loses a proof: the verdict falls back to
# evidence, never the other way (V-017). Tests run with a larger limit, so a busy runner does not turn a proof
# that takes 2 s on a workstation into "numerically supported".
CERT_SHARE = 0.4
_cert_budget: contextvars.ContextVar[float] = contextvars.ContextVar(
    "inequality_cert_budget", default=CERT_SECONDS
)


def _cert_deadline() -> float:
    return time.monotonic() + _cert_budget.get()


MAX_CERT_TERMS = 400

_Mono = tuple[int, ...]


def _exponent_dict(expr: sp.Expr, gens: list[sp.Symbol]) -> dict[_Mono, sp.Rational] | None:
    try:
        poly = sp.Poly(expr, *gens)
    except sp.PolynomialError:
        return None
    if not (poly.domain.is_ZZ or poly.domain.is_QQ):
        return None
    return {m: sp.Rational(c) for m, c in poly.terms() if c != 0}


def _polya(terms: dict[_Mono, sp.Rational], n: int, deadline: float) -> tuple[int, bool] | None:
    """Multiply by (x_1 + ... + x_n)^N until every coefficient is >= 0; the polynomial is homogenised with an extra
    variable first (x_0 = 1 is a point of the open orthant, so the form being > 0 there is the claim).
    Returns (N, homogenised) or None. Integer arithmetic on the coefficients scaled by a positive common factor."""
    scale = sp.ilcm(*[sp.Rational(c).q for c in terms.values()])
    ints = {m: int(c * scale) for m, c in terms.items()}
    degrees = {sum(m) for m in terms}
    homogenised = len(degrees) > 1
    top = max(degrees)
    current = {(top - sum(m), *m): c for m, c in ints.items()} if homogenised else dict(ints)
    width = n + 1 if homogenised else n
    for step in range(POLYA_MAX_N + 1):
        if min(current.values()) >= 0:
            return step, homogenised
        if step == POLYA_MAX_N or time.monotonic() > deadline:
            return None
        nxt: dict[_Mono, int] = {}
        for m, c in current.items():
            for i in range(width):
                k = (*m[:i], m[i] + 1, *m[i + 1 :])
                nxt[k] = nxt.get(k, 0) + c
        current = {m: c for m, c in nxt.items() if c != 0}
        if len(current) > POLYA_MAX_TERMS:
            return None
    return None


def _circuits(terms: dict[_Mono, sp.Rational]) -> list[tuple[_Mono, tuple[_Mono, ...]]]:
    """Equal-weight AM-GM circuits (target a monomial with a negative coefficient, 2 or 3 members with a positive one)."""
    positive = [m for m, c in terms.items() if c > 0]
    positive_set = set(positive)
    negative = {m for m, c in terms.items() if c < 0}
    found: list[tuple[_Mono, tuple[_Mono, ...]]] = []
    for a, b in itertools.combinations(positive, 2):
        s = tuple(x + y for x, y in zip(a, b, strict=True))
        if all(v % 2 == 0 for v in s):
            target = tuple(v // 2 for v in s)
            if target in negative:
                found.append((target, (a, b)))
        for c in positive:
            if c <= b:
                continue
            s3 = tuple(x + y + z for x, y, z in zip(a, b, c, strict=True))
            if all(v % 3 == 0 for v in s3):
                target = tuple(v // 3 for v in s3)
                if target in negative:
                    found.append((target, (a, b, c)))
    del positive_set
    return found


def _amgm_certificate(terms: dict[_Mono, sp.Rational], deadline: float) -> bool | None:
    """True for a certificate whose leftover monomials are not all zero (strict on the open orthant), False for one
    with none (non-strict only), None for no certificate."""
    import numpy as np
    from scipy.optimize import linprog

    if len(terms) > MAX_CERT_TERMS:
        return None
    circuits = _circuits(terms)
    if not circuits or time.monotonic() > deadline:
        return None
    monos = sorted(terms)
    row = {m: i for i, m in enumerate(monos)}
    cols: list[dict[int, int]] = []
    for i in range(len(monos)):  # leftover monomial: coefficient 1 at its own exponent
        cols.append({i: 1})
    for target, members in circuits:
        col = {row[m]: 1 for m in members}
        col[row[target]] = -len(members)
        cols.append(col)
    a = np.zeros((len(monos), len(cols)))
    for j, col in enumerate(cols):
        for i, v in col.items():
            a[i, j] = v
    b = np.array([float(terms[m]) for m in monos])
    result = linprog(np.zeros(len(cols)), A_eq=a, b_eq=b, bounds=(0, None))
    if result.status != 0 or result.x is None:
        return None
    support = [j for j, v in enumerate(result.x) if v > 1e-9]
    exact = sp.zeros(len(monos), len(support))
    for k, j in enumerate(support):
        for i, v in cols[j].items():
            exact[i, k] = v
    try:
        solution, params = exact.gauss_jordan_solve(sp.Matrix([terms[m] for m in monos]))
    except ValueError:
        return None
    solution = solution.subs({p: 0 for p in params})
    if any(v < 0 for v in solution):
        return None
    # the identity, recomputed from the weights alone
    total: dict[_Mono, sp.Rational] = {}
    for k, j in enumerate(support):
        for i, v in cols[j].items():
            total[monos[i]] = total.get(monos[i], sp.Integer(0)) + v * solution[k]
    if any(total.get(m, sp.Integer(0)) != terms[m] for m in monos):
        return None
    leftover = sum(solution[k] for k, j in enumerate(support) if j < len(monos))
    return bool(leftover > 0)


def _orthant_certificate(
    expr: sp.Expr, gens: list[sp.Symbol], strict: bool, deadline: float
) -> tuple[str, str] | None:
    """A certificate that `expr >= 0` (`> 0` if strict) where every symbol of `gens` is > 0, or None."""
    terms = _exponent_dict(expr, gens)
    if not terms:
        return None
    if all(c > 0 for c in terms.values()) or (not strict and all(c >= 0 for c in terms.values())):
        return ("positive_coefficients", "every coefficient is nonnegative")
    found = _polya(terms, len(gens), deadline)
    if found is not None:
        steps, homogenised = found
        return (
            "polya",
            f"after {'homogenising with an extra variable and ' if homogenised else ''}multiplying by "
            f"(u_1 + ... + u_n)^{steps} every coefficient is nonnegative, so each monomial is >= 0 on the orthant",
        )
    strictly = _amgm_certificate(terms, deadline)
    if strictly is not None and (strictly or not strict):
        return (
            "amgm_circuits",
            "the polynomial is a sum of monomials with nonnegative coefficients and equal-weight AM-GM terms "
            "m_1 + ... + m_k - k m (the mean of the exponents of m_i is the exponent of m), with exact rational weights",
        )
    return None


def _cone_certificate(
    expr: sp.Expr, gens: list[sp.Symbol], deadline: float
) -> tuple[str, str] | None:
    """Non-strict only: split the orthant by the order of the symbols (u_(1) <= ... <= u_(n), each ordered cone is
    the image of the orthant under u_(k) = v_1 + ... + v_k) and certify the polynomial in v on every cone."""
    if len(gens) < 2 or len(gens) > 4:
        return None
    methods: set[str] = set()
    for perm in itertools.permutations(gens):
        if time.monotonic() > deadline:
            return None
        v = [sp.Symbol(f"v{i}", positive=True) for i in range(len(gens))]
        total: sp.Expr = sp.Integer(0)
        subs: dict[sp.Symbol, sp.Expr] = {}
        for symbol, step in zip(perm, v, strict=True):
            total = total + step
            subs[symbol] = total
        sub = sp.expand(expr.xreplace(subs))
        cert = _orthant_certificate(sub, v, False, deadline)
        if cert is None:
            return None
        methods.add(cert[0])
    return (
        "ordered_cones",
        "the orthant is covered by the "
        f"{len(list(itertools.permutations(gens)))} cones u_(1) <= ... <= u_(n); on each, u_(k) = v_1 + ... + v_k "
        f"with v > 0 and the polynomial in v is certified ({', '.join(sorted(methods))})",
    )


# --- method: monotone pieces (one variable) ------------------------------------------------------------
_ALLOWED_FUNCTIONS = (sp.log, sp.atan)


def _monotone_ok(h: sp.Expr, iv: _Iv) -> bool:
    """h is built from rational functions, `log` and `atan` of rational functions, integer powers; every `log`
    argument has one strict sign (positive) and no denominator vanishes inside the interval."""
    x = iv.symbol
    for node in sp.preorder_traversal(h):
        if isinstance(node, sp.Function) and not isinstance(node, _ALLOWED_FUNCTIONS):
            return False
        if isinstance(node, sp.Pow) and not node.exp.is_Integer:
            return False
    for node in h.atoms(sp.log):
        arg = node.args[0]
        if not arg.is_rational_function(x):
            return False
        outcome = _prove_real_roots(arg, iv, True)
        if outcome is None or outcome.kind != "proved":
            return False
    for node in h.atoms(sp.atan):
        arg = node.args[0]
        if not arg.is_rational_function(x):
            return False
        parts = _rational_function_parts(arg, x)
        if parts is None:
            return False
        roots = _real_roots(parts[1])
        if roots is None or any(_inside(r, iv) is not False for r in roots):
            return False
    for node in h.atoms(sp.Pow):
        if node.exp.is_negative:
            base = node.base
            if x not in base.free_symbols:
                continue
            if not base.is_rational_function(x):
                return False
            parts = _rational_function_parts(base, x)
            if parts is None:
                return False
            roots = _real_roots(parts[0])
            if roots is None or any(_inside(r, iv) is not False for r in roots):
                return False
    return True


def _end_value(h: sp.Expr, x: sp.Symbol, point: sp.Expr | None, side: str) -> sp.Expr | None:
    """The limit of `h` at an end from inside (`side` "+" is the lower end of the interval, so an unbounded one is
    -oo; "-" the upper end, +oo); None if SymPy does not give a clean one."""
    try:
        if point is None:
            value = sp.limit(h, x, -sp.oo if side == "+" else sp.oo)
        else:
            value = sp.limit(h, x, point, side)
    except (NotImplementedError, ValueError, TypeError, RecursionError, ArithmeticError):
        return None
    if value.has(sp.Limit, sp.zoo, sp.nan, sp.AccumBounds):
        return None
    return value


def _limit_plausible(
    h: sp.Expr, x: sp.Symbol, point: sp.Expr | None, side: str, value: sp.Expr
) -> bool:
    """Compare a limit with the function a long way in (an independent numerical evaluation)."""
    try:
        if point is None:
            near = sp.Integer(10) ** 100 * (-1 if side == "+" else 1)
        else:
            eps = sp.Rational(1, 10**100)
            near = sp.nsimplify(point) + (eps if side == "+" else -eps)
        got = sp.N(h.xreplace({x: near}), 60)
        if got.has(sp.zoo, sp.nan) or got.is_real is not True:
            return False
        if value == sp.oo:
            return bool(got > 50)
        if value == -sp.oo:
            return bool(got < -50)
        target = sp.N(value, 40)
        return bool(abs(got - target) <= sp.Rational(1, 10**4) * max(1, abs(target)))
    except (TypeError, ValueError, ArithmeticError, RecursionError):
        return False


def _prove_monotone(h: sp.Expr, iv: _Iv, strict: bool) -> _Outcome | None:
    x = iv.symbol
    if not h.has(sp.log, sp.atan) or not _monotone_ok(h, iv):
        return None
    derivative = sp.cancel(sp.together(sp.diff(h, x)))
    parts = _rational_function_parts(derivative, x)
    if parts is None:
        return None
    pn, pd = parts
    if pn.is_zero:
        return None
    roots_n, roots_d = _real_roots(pn), _real_roots(pd)
    if roots_n is None or roots_d is None:
        return None
    if any(_inside(r, iv) is not False for r in roots_d):
        return None
    critical = []
    for root in roots_n:
        inside = _inside(root, iv)
        if inside is None:
            return None
        if inside:
            critical.append(root)
    critical.sort(key=lambda r: float(sp.N(r, 30)))
    low = _end_value(h, x, iv.lo, "+")
    high = _end_value(h, x, iv.hi, "-")
    if low is None or high is None:
        return None
    if not (_limit_plausible(h, x, iv.lo, "+", low) and _limit_plausible(h, x, iv.hi, "-", high)):
        return None
    values: list[tuple[sp.Expr, bool]] = [(low, False)]
    for c in critical:
        values.append((h.xreplace({x: c}), True))
    values.append((high, False))
    for value, at_point in values:
        sign = _exact_sign(value)
        if sign is None:
            return None
        if sign < 0:
            return None  # a negative value or limit: not proved (the sampler looks for a witness)
        if at_point and sign == 0 and strict:
            rational = [
                c for c in critical if c.is_Rational and _exact_sign(h.xreplace({x: c})) == 0
            ]
            return _Outcome("fails", point={x: sp.Rational(rational[0])}) if rational else None
    return _Outcome(
        "proved",
        "monotone_pieces",
        "the real roots of the derivative cut the domain into pieces on which the difference is strictly monotone, "
        "so its sign follows from its exact values at those roots and its limits at the ends (SymPy limits, "
        "compared with a numerical evaluation near each end)",
    )


# --- method: sum of squares (a quadratic on all of R^n) -------------------------------------------------
def _prove_quadratic_form(h: sp.Expr, ivs: list[_Iv], strict: bool) -> _Outcome | None:
    if any(iv.lo is not None or iv.hi is not None for iv in ivs):
        return None
    symbols = [iv.symbol for iv in ivs]
    try:
        poly = sp.Poly(h, *symbols)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 2 or not (poly.domain.is_ZZ or poly.domain.is_QQ):
        return None
    n = len(symbols)
    gram = sp.zeros(n + 1, n + 1)
    gram[0, 0] = poly.coeff_monomial(1)
    for i, s in enumerate(symbols):
        gram[0, i + 1] = gram[i + 1, 0] = poly.coeff_monomial(s) / 2
        for j, t in enumerate(symbols):
            gram[i + 1, j + 1] = (
                poly.coeff_monomial(s * s) if i == j else poly.coeff_monomial(s * t) / 2
            )
    try:
        ok = gram.is_positive_semidefinite
        if ok is True and strict:
            # z^T G z = 0 only where G z = 0: strict positivity needs every null vector to have a zero first entry
            ok = all(v[0] == 0 for v in gram.nullspace())
    except (TypeError, ValueError, NotImplementedError):
        return None
    if ok is not True:
        return None
    # the certificate is exact: the polynomial is z^T G z with z = (1, x_1, ..., x_n); check the identity
    z = sp.Matrix([1, *symbols])
    if sp.expand((z.T * gram * z)[0, 0] - h) != 0:
        return None
    return _Outcome(
        "proved",
        "sum_of_squares",
        "the polynomial is z^T G z with z = (1, x_1, ..., x_n) and an exact rational Gram matrix G that is "
        + (
            "positive semidefinite"
            + (" with no null vector that has a nonzero first entry" if strict else "")
        )
        + ": a sum of squares",
    )


# --- method: sum of squares with a verified Gram matrix (polynomials of any degree up to the cap) ---------
def _prove_sos(h: sp.Expr, ivs: list[_Iv], strict: bool) -> _Outcome | None:
    """A polynomial on a box or a half-line orthant. A symbol with one rational bound is written `x = a + s^2` (or
    `b - s^2`), a symbol with no bound is itself, and a symbol with two bounds keeps a multiplier `(x - a)(b - x)`:
    `h = sigma_0 + sum sigma_i g_i` with every sigma a sum of squares. The Gram matrices are proposed by floats and
    accepted only after exact `L D L^T` and an exact expansion of the identity (`sos_certificate`)."""
    from .sos_certificate import certify_sos

    subs: dict[sp.Symbol, sp.Expr] = {}
    gens: list[sp.Symbol] = []
    multipliers: list[sp.Expr] = []
    for index, iv in enumerate(ivs):
        bounds = [b for b in (iv.lo, iv.hi) if b is not None]
        if any(not b.is_Rational for b in bounds):
            return None
        s = sp.Symbol(f"s{index}", real=True)
        gens.append(s)
        if iv.lo is not None and iv.hi is not None:
            subs[iv.symbol] = s
            multipliers.append(sp.expand((s - iv.lo) * (iv.hi - s)))
        elif iv.lo is not None:
            subs[iv.symbol] = iv.lo + s**2
        elif iv.hi is not None:
            subs[iv.symbol] = iv.hi - s**2
        else:
            subs[iv.symbol] = s
    try:
        poly = sp.Poly(sp.expand(h.xreplace(subs)), *gens)
    except sp.PolynomialError:
        return None
    if h.has(sp.log, sp.exp, sp.atan) or not (poly.domain.is_ZZ or poly.domain.is_QQ):
        return None
    cert = certify_sos(poly.as_expr(), gens, multipliers, _cert_deadline(), strict)
    if cert is None or (strict and not cert.strict):
        return None
    return _Outcome(
        "proved",
        "sum_of_squares",
        "(a variable bounded on one side only is written as its bound plus or minus a square) the polynomial is "
        + (
            "z^T Q z"
            if not multipliers
            else "z_0^T Q_0 z_0 + sum_i (z_i^T Q_i z_i) (x_i - a_i)(b_i - x_i)"
        )
        + f" with {cert.blocks} Gram matrices over the rationals, each factored exactly as L D L^T with D >= 0 "
        f"({cert.rank} squares) and the identity checked by exact expansion: a sum of squares certificate",
    )


# ---------------------------------------------------------------------------------------------------------
# Proof driver


def _prove_open(h: sp.Expr, ivs: list[_Iv], strict: bool) -> _Outcome | None:
    """`h > 0` (or `>= 0`) on the open box of the intervals of the symbols h contains."""
    if len(ivs) == 1:
        iv = ivs[0]
        for method in (_prove_real_roots, _prove_monotone):
            outcome = method(h, iv, strict)
            if outcome is not None:
                return outcome
    outcome = _prove_positive_substitution(h, ivs, strict)
    if outcome is not None:
        return outcome
    outcome = _prove_quadratic_form(h, ivs, strict)
    if outcome is not None:
        return outcome
    return _prove_sos(h, ivs, strict)


def _prove(h: sp.Expr, ivs: list[_Iv], strict: bool, depth: int = 0) -> _Outcome | None:
    """Prove `h > 0` / `h >= 0` on the closed-or-open box, handling closed ends by exact substitution."""
    present = [iv for iv in ivs if iv.symbol in h.free_symbols]
    if not present:
        if _undefined(h):
            return _Outcome("undefined")
        sign = _exact_sign(h)
        if sign is None:
            return None
        if sign > 0 or (sign == 0 and not strict):
            return _Outcome(
                "proved", "difference_zero" if sign == 0 else "real_roots", "exact value"
            )
        return _Outcome("fails")
    for iv in present:  # a one-point interval is a substitution
        if iv.is_point and iv.lo is not None:
            value = h.xreplace({iv.symbol: iv.lo})
            if _undefined(value):
                return _Outcome("undefined")
            sub = _prove(value, [i for i in ivs if i is not iv], strict, depth + 1)
            if sub is not None and sub.kind == "fails" and iv.lo.is_Rational:
                sub.point[iv.symbol] = iv.lo
            return sub
    interior = _prove_open(h, present, strict)
    if interior is None or interior.kind != "proved":
        return interior
    for iv in present:
        for value, closed in ((iv.lo, iv.lo_closed), (iv.hi, iv.hi_closed)):
            if value is None or not closed:
                continue
            end = h.xreplace({iv.symbol: value})
            if _undefined(end):
                return _Outcome("undefined")
            sub = _prove(end, [i for i in ivs if i is not iv], strict, depth + 1)
            if sub is None:
                return None
            if sub.kind != "proved":
                if sub.kind == "fails" and value.is_Rational:
                    sub.point[iv.symbol] = value
                return sub
    return interior


# ---------------------------------------------------------------------------------------------------------
# Sampling


def _rational(value: sp.Expr, digits: int = 15) -> sp.Rational:
    if value.is_Rational:
        return sp.Rational(value)
    return sp.Rational(sp.N(value, digits))


def _sample_values(
    iv: _Iv, h: sp.Expr, others: dict[sp.Symbol, sp.Expr]
) -> list[tuple[str, sp.Rational]]:
    """Exact rationals inside the interval, tagged with the probe family they belong to."""
    out: list[tuple[str, sp.Rational]] = []
    lo, hi = iv.lo, iv.hi

    def add(tag: str, value: sp.Expr) -> None:
        q = _rational(value)
        if iv.contains(q):
            out.append((tag, q))

    if lo is not None and iv.lo_closed and lo.is_Rational:
        add("end", lo)
    if hi is not None and iv.hi_closed and hi.is_Rational:
        add("end", hi)
    if lo is not None and hi is not None:
        width = hi - lo
        for k in range(1, GRID + 1):
            add("grid", lo + width * sp.Rational(k, GRID + 1))
        for j in range(1, NEAR_END_STEPS + 1):
            step = width * sp.Rational(1, 10**j)
            add("near_end", lo + step)
            add("near_end", hi - step)
    else:
        for m in MAGNITUDES:
            tag = "grid" if m <= 100 else "scale"
            if lo is not None:
                add(tag, lo + sp.Rational(m))
                add("near_end", lo + sp.Rational(1, m))
            elif hi is not None:
                add(tag, hi - sp.Rational(m))
                add("near_end", hi - sp.Rational(1, m))
            else:
                add(tag, sp.Rational(m))
                add(tag, sp.Rational(-m))
                add("near_end", sp.Rational(1, m))
                add("near_end", -sp.Rational(1, m))
        if lo is None and hi is None:
            out.append(("grid", sp.Rational(0)))
        if lo is not None:
            for k in (1, 2, 3, 5, 8):
                add("grid", lo + sp.Rational(k, 4))
        if hi is not None:
            for k in (1, 2, 3, 5, 8):
                add("grid", hi - sp.Rational(k, 4))
    out.extend(_critical_values(iv, h, others))
    seen: set[sp.Rational] = set()
    unique = []
    for tag, q in out:
        if q not in seen:
            seen.add(q)
            unique.append((tag, q))
    return unique


def _critical_values(
    iv: _Iv, h: sp.Expr, others: dict[sp.Symbol, sp.Expr]
) -> list[tuple[str, sp.Rational]]:
    """Rationals beside the sign changes of dh/dx found numerically on a log-spaced scan (the other symbols fixed)."""
    x = iv.symbol
    try:
        d = sp.diff(h.xreplace(others), x)
        f = sp.lambdify(x, d, "mpmath")
    except (TypeError, ValueError, NotImplementedError, AttributeError):
        return []
    lo = -1e6 if iv.lo is None else float(sp.N(iv.lo))
    hi = 1e6 if iv.hi is None else float(sp.N(iv.hi))
    if iv.lo is None and iv.hi is not None:
        lo = hi - 1e6
    if iv.hi is None and iv.lo is not None:
        hi = lo + 1e6
    grid = sorted({lo + (hi - lo) * k / 400 for k in range(1, 400)})
    if (iv.lo is not None and iv.hi is None) or (iv.hi is not None and iv.lo is None):
        base = lo if iv.lo is not None else hi
        sign = 1 if iv.lo is not None else -1
        grid = sorted({base + sign * 10 ** (k / 4) for k in range(-24, 25)})
    values: list[tuple[float, float | None]] = []
    for g in grid:
        try:
            y = f(mpmath.mpf(g))
            real = float(mpmath.re(y)) if abs(mpmath.im(y)) < 1e-9 else None
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, NameError, AttributeError):
            real = None
        values.append(
            (g, real if real is not None and real == real and abs(real) != float("inf") else None)
        )
    roots: list[float] = []
    for (a, fa), (b, fb) in itertools.pairwise(values):
        if fa is None or fb is None or fa == 0 or fa * fb > 0:
            continue
        lo_b, hi_b, f_lo = a, b, fa
        for _ in range(60):
            mid = (lo_b + hi_b) / 2
            try:
                fm = float(mpmath.re(f(mpmath.mpf(mid))))
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                break
            if fm == 0:
                lo_b = hi_b = mid
                break
            if (fm < 0) == (f_lo < 0):
                lo_b, f_lo = mid, fm
            else:
                hi_b = mid
        roots.append((lo_b + hi_b) / 2)
    out: list[tuple[str, sp.Rational]] = []
    for r in roots[:12]:
        for digits in (6, 12):
            q = sp.Rational(f"{r:.{digits}g}")
            for delta in (0, sp.Rational(1, 10**6), -sp.Rational(1, 10**6)):
                point = q + delta
                if iv.contains(point):
                    out.append(("critical", point))
    return out


@dataclass
class _Violation:
    point: dict[sp.Symbol, sp.Expr]
    kind: Literal["fails", "equal"]
    probe: str


def _stably_complex(h: sp.Expr, point: dict[sp.Symbol, sp.Expr], screen: mpmath.mpc) -> bool:
    """An imaginary part that is the same at 30 and 60 digits is real information (a log of a negative number);
    one that changes with the precision is rounding noise of a huge real value."""
    other = _value(h, point, 60)
    if not isinstance(other, mpmath.mpc):
        return True
    with mpmath.workdps(60):
        return bool(abs(other.imag - screen.imag) <= mpmath.mpf(10) ** -6 * abs(other.imag))


def _check_point(
    h: sp.Expr, point: dict[sp.Symbol, sp.Expr], strict: bool, zero_only: bool = False
) -> Literal["fails", "equal", "ok", "skipped"]:
    screen = _value(h, point, SCREEN_DPS)
    if screen is _POLE or not isinstance(screen, mpmath.mpc):
        return "skipped"
    with mpmath.workdps(SCREEN_DPS):
        scale = max(mpmath.mpf(1), abs(screen))
        imag_noise = abs(screen.imag) > mpmath.mpf(10) ** -20
        v = screen.real
    if imag_noise and _stably_complex(h, point, screen):
        return "skipped"  # not real there: outside the domain of definition
    with mpmath.workdps(SCREEN_DPS):
        suspicious = (v <= NOISE_FLOOR * scale) if strict else (v < -NOISE_FLOOR * scale)
    if zero_only:
        suspicious = abs(v) <= NOISE_FLOOR * scale
    if not suspicious:
        return "ok"
    exact = h.xreplace(point)
    if (strict or zero_only) and exact.is_number and exact.is_zero is True:
        return "equal"
    if zero_only:
        return "ok"
    gaps: list[mpmath.mpf] = []
    scales: list[mpmath.mpf] = []
    for dps in CONFIRM_DPS:
        value = _value(h, point, dps)
        if not isinstance(value, mpmath.mpc):
            return "skipped"
        with mpmath.workdps(dps):
            gaps.append(value.real)
            scales.append(max(mpmath.mpf(1), abs(value)))
    low, high = gaps
    with mpmath.workdps(CONFIRM_DPS[-1]):
        if high >= -NOISE_FLOOR * scales[-1]:
            return "ok"
        if abs(low - high) > STABILITY * abs(high):
            return "ok"
    return "fails"


STRUCTURED_CAP = 800
_STRUCTURED_VALUES = tuple(sp.Integer(v) for v in (-2, -1, 0, 1, 2))
_DIAGONAL_VALUES = tuple(
    sp.Rational(v)
    for v in ("1", "-1", "2", "-2", "1/2", "-1/2", "3", "-3", "1/3", "5", "10", "1/10", "100")
)


def _structured_points(ivs: list[_Iv]) -> list[tuple[str, dict[sp.Symbol, sp.Expr]]]:
    """Exact points that random choices miss: the all-equal diagonal, every point with coordinates in
    {-2, ..., 2} and the closed ends of the box (and one unit inside them), each kept only if inside the domain.
    A violation found here is an exact rational counterexample like any other (the same exact confirmation)."""
    symbols = [iv.symbol for iv in ivs]
    out: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = []
    for t in _DIAGONAL_VALUES:
        out.append(("diagonal", dict.fromkeys(symbols, t)))
    options: list[list[sp.Expr]] = []
    for iv in ivs:
        values: list[sp.Expr] = list(_STRUCTURED_VALUES)
        for end, closed, step in ((iv.lo, iv.lo_closed, 1), (iv.hi, iv.hi_closed, -1)):
            if end is not None and end.is_Rational:
                if closed:
                    values.append(end)
                values.append(end + step)
        options.append([v for v in dict.fromkeys(values) if iv.contains(v)])
    for combo in itertools.islice(itertools.product(*options), STRUCTURED_CAP):
        out.append(("structured", dict(zip(symbols, combo, strict=True))))
    return out


def _sample(
    h: sp.Expr, ivs: list[_Iv], strict: bool, zero_only: bool = False
) -> tuple[_Violation | None, int, int, list[str], bool]:
    """Search the box for a violation. Returns (violation, points tried, points skipped, probe families, cut short)."""
    deadline = time.monotonic() + PROBE_SECONDS
    symbols = [iv.symbol for iv in ivs]
    mids: dict[sp.Symbol, sp.Expr] = {}
    for iv in ivs:
        mids[iv.symbol] = _between(iv.lo, iv.hi) or sp.Rational(0)
    per_symbol = [
        _sample_values(iv, h, {s: v for s, v in mids.items() if s != iv.symbol}) for iv in ivs
    ]
    streams: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = []
    if not symbols:
        # A constant has exactly one assignment, the empty substitution.
        streams = [("constant", {})]
    elif len(symbols) == 1:
        streams = [(tag, {symbols[0]: q}) for tag, q in per_symbol[0]]
    elif len(symbols) == 2:
        lead = [list(per_symbol[i]) for i in range(2)]
        for tag, q in lead[
            0
        ]:  # each value of the first against the second's midpoint and its sampled values
            for tag2, q2 in lead[1]:
                streams.append((tag if tag != "grid" else tag2, {symbols[0]: q, symbols[1]: q2}))
    else:
        rng = random.Random(SEED)  # noqa: S311 - deterministic probing, not cryptographic
        for _ in range(SAMPLE_POINTS):
            picks = [rng.choice(options) for options in per_symbol]
            streams.append((picks[0][0], {s: p[1] for s, p in zip(symbols, picks, strict=True)}))
        for combo in itertools.product(
            *[[o for o in opts if o[0] in ("end", "near_end")][:6] for opts in per_symbol]
        ):
            streams.append((combo[0][0], {s: c[1] for s, c in zip(symbols, combo, strict=True)}))
    # a single sweep of every value of one variable with the others at their midpoint, for the many-variable case
    if len(symbols) >= 2:
        for i, s in enumerate(symbols):
            for tag, q in per_symbol[i]:
                streams.append((tag, {**mids, s: q}))
    if len(symbols) >= 2:
        streams = _structured_points(ivs) + streams
    tried = skipped = 0
    probes: list[str] = []
    for tag, point in streams:
        if tried >= SAMPLE_POINTS:
            break
        if time.monotonic() > deadline:
            return None, tried, skipped, probes, True
        if not all(iv.contains(point[iv.symbol]) for iv in ivs):
            continue
        tried += 1
        if tag not in probes:
            probes.append(tag)
        verdict = _check_point(h, point, strict, zero_only)
        if verdict == "skipped":
            skipped += 1
        elif verdict in ("fails", "equal"):
            return _Violation(point, verdict, tag), tried, skipped, probes, False
    return None, tried, skipped, probes, False


# ---------------------------------------------------------------------------------------------------------
# Entry point


def _value_latex(expr: sp.Expr, point: dict[sp.Symbol, sp.Expr]) -> str:
    try:
        return str(to_latex(sp.N(expr.xreplace(point), 10)))
    except (ArithmeticError, TypeError, ValueError, AttributeError):
        return "?"


def _witness(lhs: sp.Expr, rhs: sp.Expr, violation: _Violation) -> InequalityCounterexample:
    point = violation.point
    return InequalityCounterexample(
        substitution={s.name: str(to_latex(v)) for s, v in point.items()},
        lhs_value=_value_latex(lhs, point),
        rhs_value=_value_latex(rhs, point),
        difference=_value_latex(lhs - rhs, point),
        kind=violation.kind,
        probe=violation.probe,
        certified=(
            witness_enclosure(lhs, rhs, point, mpmath_says_differ=True)
            if violation.kind == "fails"
            else None
        ),
    )


def _failure(
    status: Status,
    message: str,
    code: InputCode | None = None,
    symbols: list[str] | None = None,
    *,
    suggestions: list[str] | None = None,
    recoverable: bool = False,
    **base: Any,
) -> InequalityResult:
    diagnostic = (
        InputDiagnostic(
            code=code,
            field="domain",
            symbols=symbols or [],
            suggestions=suggestions or [],
            recoverable=recoverable,
        )
        if code is not None
        else None
    )
    return InequalityResult(status=status, message=message, diagnostic=diagnostic, **base)


@dataclass
class _Read:
    token: str
    symbol: str
    strict: bool
    h: sp.Expr  # the claim is `h > 0` (strict) or `h >= 0`; for a `\\neq` the claim is `h != 0`
    lhs: sp.Expr
    rhs: sp.Expr
    ivs: list[_Iv]
    base: dict[str, Any]


def _read_inequality(
    latex: str,
    domain: list[DomainInterval],
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None = None,
) -> InequalityResult | _Read:
    """One inequality read by the strict parser with its domain, or the refusal (typed) that says why not."""
    if len(latex) > limits.max_input_chars:
        return InequalityResult(status=Status.RESOURCE_LIMIT, message="The inequality is too long.")
    if applied_function_notation(latex):
        return InequalityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message=UNKNOWN_FUNCTION_MESSAGE,
            diagnostic=InputDiagnostic(
                code=InputCode.INEQUALITY_UNKNOWN_FUNCTION, field="latex", recoverable=False
            ),
        )
    split = _split_relation(latex)
    if isinstance(split, str):
        return InequalityResult(status=Status.PARSE_ERROR, input_latex=latex, message=split)
    left_text, token, right_text = split
    symbol, strict, swap = _RELATIONS[token]
    clean, noncommutative = clean_assumptions(assumptions)
    if noncommutative or matrices:
        return InequalityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message="Not decided: a matrix or operator has no order here, so the inequality is not checked.",
        )
    # the domain: stated intervals first, then sign assumptions; every symbol must be covered
    stated: dict[str, DomainInterval] = {}
    for entry in domain:
        stated[_clean_name(entry.variable)] = entry
    flags: dict[str, list[str]] = {_clean_name(k): list(v) for k, v in clean.items()}
    for name, items in flags.items():
        if any(i in NOT_AN_INTERVAL for i in items):
            return InequalityResult(
                status=Status.UNSUPPORTED,
                input_latex=latex,
                message=(
                    f"Not decided: `{name}` is declared {', '.join(i for i in items if i in NOT_AN_INTERVAL)}, "
                    "which is not an interval; state an interval for it instead."
                ),
            )
    parse_assumptions: dict[str, list[str]] = {}
    for name in {*stated, *flags}:
        sign_flags = [f for f in flags.get(name, []) if f in SIGN_ASSUMPTIONS]
        parse_assumptions[name] = sorted({"real", *sign_flags})
    changes: list[Any] = []
    try:
        lhs = parse_latex(left_text, parse_assumptions, limits, normalizations=changes)
        rhs = parse_latex(right_text, parse_assumptions, limits, normalizations=changes)
    except MinervaMathError as exc:
        return InequalityResult(
            status=Status.PARSE_ERROR,
            input_latex=latex,
            message=str(exc),
            diagnostic=diagnostic_of(exc, "latex"),
        )
    lhs_latex, rhs_latex = str(to_latex(lhs)), str(to_latex(rhs))
    base: dict[str, Any] = {
        "input_latex": latex,
        "lhs_latex": lhs_latex,
        "rhs_latex": rhs_latex,
        "relation": symbol,
    }
    free = sorted(lhs.free_symbols | rhs.free_symbols, key=lambda s: s.name)
    missing = [
        s.name
        for s in free
        if s.name not in stated and not any(f in SIGN_ASSUMPTIONS for f in flags.get(s.name, []))
    ]
    if missing:
        names = ", ".join(f"`{m}`" for m in missing)
        missing_e_base = "e" in missing and any(
            isinstance(power.base, sp.Symbol) and power.base.name == "e"
            for power in lhs.atoms(sp.Pow) | rhs.atoms(sp.Pow)
        )
        message = f"The domain is not stated for {names}. "
        suggestions: list[str] = []
        if missing_e_base:
            message += (
                r"A bare `e` used as a power base is a symbol. If the user means Euler's number, "
                r"write `\mathrm{e}` or use `\exp(...)`. Give domains for any unspecified variables."
            )
            suggestions = [r"\mathrm{e}", r"\exp(...)"]
        else:
            message += (
                "Ask the user for the interval each ranges over (for example `0 < p < 1`) "
                "or its sign (positive, real): it is never assumed."
            )
        return _failure(
            Status.NOT_VERIFIED,
            message,
            InputCode.INEQUALITY_DOMAIN_MISSING,
            missing,
            suggestions=suggestions,
            recoverable=missing_e_base and missing == ["e"],
            **base,
        )
    if len(free) > MAX_VARIABLES:
        return InequalityResult(
            status=Status.UNSUPPORTED,
            message=f"Not decided: more than {MAX_VARIABLES} variables.",
            **base,
        )
    ivs: list[_Iv] = []
    try:
        for s in free:
            from_flags = _interval_from_assumptions(
                s, [f for f in flags.get(s.name, []) if f in SIGN_ASSUMPTIONS]
            )
            iv = from_flags
            if s.name in stated:
                entry = stated[s.name]
                explicit = _Iv(
                    s,
                    None if entry.lower is None else _read_bound(entry.lower, limits),
                    None if entry.upper is None else _read_bound(entry.upper, limits),
                    entry.lower_closed and entry.lower is not None,
                    entry.upper_closed and entry.upper is not None,
                    "stated",
                )
                has_flags = any(
                    f in SIGN_ASSUMPTIONS and f != "real" for f in flags.get(s.name, [])
                )
                iv = _meet(explicit, from_flags) if has_flags else explicit
            if _is_empty(iv):
                return _failure(
                    Status.PARSE_ERROR,
                    f"The domain of `{s.name}` is empty.",
                    InputCode.INEQUALITY_DOMAIN_UNREADABLE,
                    [s.name],
                    **base,
                )
            ivs.append(iv)
    except MinervaMathError as exc:
        return _failure(
            Status.PARSE_ERROR, str(exc), InputCode.INEQUALITY_DOMAIN_UNREADABLE, [], **base
        )
    base["domain"] = [
        DomainEntry(variable=iv.symbol.name, interval_latex=iv.latex(), source=iv.source)
        for iv in ivs
    ]
    h = rhs - lhs if swap else lhs - rhs
    h = sp.expand(h) if not h.has(sp.log, sp.exp, sp.atan) and h.is_polynomial() else h
    return _Read(token, symbol, strict, h, lhs, rhs, ivs, base)


def _split_equivalence(text: str) -> tuple[str, str] | str | None:
    """`(left inequality, right inequality)` at a top-level `\\iff`, an error message for two of them or an empty
    side, None when there is none."""
    found: list[tuple[int, int]] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            j = i + 1
            while j < len(text) and text[j].isalpha():
                j += 1
            if depth == 0 and text[i:j] in EQUIVALENCE_TOKENS:
                found.append((i, j))
            i = max(j, i + 2)
            continue
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        i += 1
    if not found:
        return None
    if len(found) > 1:
        return "Send ONE equivalence `A \\iff B` of two inequalities; a chain of equivalences is several questions."
    start, end = found[0]
    left, right = text[:start].strip(), text[end:].strip()
    if not left or not right:
        return "Both sides of the equivalence are needed: two inequalities joined by `\\iff`."
    return left, right


def _fraction_parts(h: sp.Expr) -> tuple[sp.Expr, sp.Expr] | None:
    symbols = sorted(h.free_symbols, key=lambda v: v.name)
    if not h.is_rational_function(*symbols):
        return None
    num, den = sp.fraction(sp.together(h))
    return num, den


def _definite(value: sp.Expr, ivs: list[_Iv]) -> int | None:
    """+1 when `value > 0` is proved on the whole domain, -1 when `value < 0` is, else None."""
    if value.free_symbols - {iv.symbol for iv in ivs}:
        return None
    for sign, candidate in ((1, value), (-1, -value)):
        outcome = _prove(sp.expand(candidate), ivs, True)
        if outcome is not None and outcome.kind == "proved":
            return sign
    return None


def _holds(read: _Read, point: dict[sp.Symbol, sp.Expr]) -> bool | None:
    value = read.h.xreplace(point)
    if _undefined(value):
        return None
    sign = _exact_sign(value)
    if sign is None:
        return None
    if read.token in ("\\ne", "\\neq", "!="):
        return sign != 0
    return sign > 0 if read.strict else sign >= 0


def _check_equivalence(
    latex: str,
    halves: tuple[str, str],
    domain: list[DomainInterval],
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None,
    started: float,
) -> InequalityResult:
    """`A \\iff B` for two inequalities on one domain. Both are brought to the form `h_A (rel) 0`, `h_B (rel) 0` and
    `h_A / h_B` is reduced exactly to `N / D`: when the denominators of `h_A`, `h_B` and the numerator and denominator
    of `N / D` each have one strict sign on the whole domain (each proved by `_prove`), `h_A = (N / D) h_B` with a
    factor of fixed sign, so the two statements hold at exactly the same points: equivalent (same relation, same
    strictness, a positive factor for an order relation; any sign for `\\neq`). An exact rational point where exactly
    one holds refutes it. Otherwise undecided: sampling alone never decides an equivalence."""
    reads: list[_Read] = []
    for text in halves:
        read = _read_inequality(text, domain, assumptions, limits, matrices)
        if isinstance(read, InequalityResult):
            return read.model_copy(update={"input_latex": latex})
        reads.append(read)
    first, second = reads
    ivs: list[_Iv] = []
    for read in reads:
        for iv in read.ivs:
            if all(iv.symbol != other.symbol for other in ivs):
                ivs.append(iv)
    base: dict[str, Any] = {
        "input_latex": latex,
        "domain": [
            DomainEntry(variable=iv.symbol.name, interval_latex=iv.latex(), source=iv.source)
            for iv in ivs
        ],
    }

    def done(**kwargs: Any) -> InequalityResult:
        return InequalityResult(
            duration_ms=int((time.monotonic() - started) * 1000), **{**base, **kwargs}
        )

    neq = [r.token in ("\\ne", "\\neq", "!=") for r in reads]
    if neq[0] != neq[1]:
        return done(
            status=Status.NOT_VERIFIED,
            message="Not decided: one side is a `\\neq` statement and the other an order relation.",
        )
    # a refutation first: an exact point where exactly one of the two holds
    witness: dict[sp.Symbol, sp.Expr] | None = None
    grids = [[q for _, q in _sample_values(iv, first.h + second.h, {})[:7]] for iv in ivs]
    for count, combo in enumerate(itertools.product(*grids)):
        if count >= 600 or time.monotonic() - started > PROBE_SECONDS:
            break
        point = {iv.symbol: v for iv, v in zip(ivs, combo, strict=True)}
        a, b = _holds(first, point), _holds(second, point)
        if a is not None and b is not None and a != b:
            witness = point
            break
    if witness is not None:
        a, b = _holds(first, witness), _holds(second, witness)
        return done(
            status=Status.OK,
            verdict="counterexample",
            counterexample=InequalityCounterexample(
                substitution={s.name: str(to_latex(v)) for s, v in witness.items()},
                lhs_value="true" if a else "false",
                rhs_value="true" if b else "false",
                difference="the two statements differ here",
                kind="fails",
                probe="equivalence",
            ),
            message=(
                "Not equivalent: at the exact point shown the first statement is "
                f"{'true' if a else 'false'} and the second is {'true' if b else 'false'}."
            ),
        )
    undecided = done(
        status=Status.NOT_VERIFIED,
        message=(
            "Not decided: the two inequalities were not reduced to one another by a factor of one sign, and no "
            "exact point separates them. Sampling alone never decides an equivalence."
        ),
    )
    if first.h == 0 or second.h == 0:
        return undecided
    part_a, part_b = _fraction_parts(first.h), _fraction_parts(second.h)
    if part_a is None or part_b is None:
        return undecided
    for _, den in (part_a, part_b):
        if (
            _definite(den, ivs) is None
        ):  # a pole inside the domain: the statements are not both defined
            return undecided
    ratio = sp.cancel(sp.together(first.h / second.h))
    n_part, d_part = sp.fraction(ratio)
    sign_n, sign_d = _definite(n_part, ivs), _definite(d_part, ivs)
    if sign_n is None or sign_d is None:
        return undecided
    factor_positive = sign_n * sign_d > 0
    if neq[0]:
        pass  # a nonzero factor of either sign maps `!= 0` onto `!= 0`
    elif not factor_positive or first.strict != second.strict:
        return undecided
    return done(
        status=Status.OK,
        verdict="proved",
        method="equivalence_scaling",
        method_text=(
            "the difference of one inequality equals the difference of the other times an exact rational factor "
            "that has one strict sign on the whole domain (numerator and denominator each proved), and both "
            "differences are defined on the whole domain, so the two statements hold at exactly the same points"
        ),
        message=(
            "Proved (equivalence): the two inequalities hold at exactly the same points of the domain "
            "(the first difference is a factor of fixed sign times the second)."
        ),
    )


def check_inequality(
    latex: str,
    domain: list[DomainInterval],
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None = None,
    finite_domains: dict[str, list[Any]] | None = None,
) -> InequalityResult:
    """One inequality read by the strict parser and judged on the stated domain (see the module docstring)."""
    started = time.monotonic()
    _cert_budget.set(max(CERT_SECONDS, CERT_SHARE * limits.timeout_seconds))
    if len(latex) <= limits.max_input_chars:
        halves = _split_equivalence(latex)
        if isinstance(halves, str):
            return InequalityResult(status=Status.PARSE_ERROR, input_latex=latex, message=halves)
        if halves is not None and finite_domains:
            return InequalityResult(
                status=Status.UNSUPPORTED,
                input_latex=latex,
                message="Not decided: an equivalence (`\\iff`) is not checked with `finite_domains`; "
                "check each side as its own inequality.",
            )
        if finite_domains:
            split = _split_relation(latex)
            if isinstance(split, str):
                return InequalityResult(status=Status.PARSE_ERROR, input_latex=latex, message=split)
            return _check_finite(
                latex, split, domain, assumptions, limits, matrices, finite_domains
            )
        if halves is not None:
            return _check_equivalence(latex, halves, domain, assumptions, limits, matrices, started)
    read = _read_inequality(latex, domain, assumptions, limits, matrices)
    if isinstance(read, InequalityResult):
        return read
    token, strict, h, lhs, rhs, ivs, base = (
        read.token,
        read.strict,
        read.h,
        read.lhs,
        read.rhs,
        read.ivs,
        read.base,
    )

    def done(**kwargs: Any) -> InequalityResult:
        return InequalityResult(
            duration_ms=int((time.monotonic() - started) * 1000), **{**base, **kwargs}
        )

    if token in ("\\ne", "\\neq", "!="):
        return _check_not_equal(h, lhs, rhs, ivs, done)

    outcome = _prove(h, ivs, strict)
    violation, tried, skipped, probes, cut = _sample(h, ivs, strict)
    common = {"points_probed": tried, "points_skipped": skipped, "probes": probes}
    if outcome is not None and outcome.kind == "proved":
        if violation is not None:
            return done(
                status=Status.NOT_VERIFIED,
                message=(
                    "Not decided: a symbolic proof and a counterexample disagree, so neither is shown. "
                    "This is a defect of the check, not a statement about the inequality."
                ),
                **common,
            )
        return done(
            status=Status.OK,
            verdict="proved",
            method=outcome.method,
            method_text=outcome.text,
            message=(
                f"Proved ({outcome.method.replace('_', ' ')}): {outcome.text}. "
                "It holds at every point of the domain where the expression is defined."
            ),
            **common,
        )
    exact_point = None
    if outcome is not None and outcome.kind == "fails" and outcome.point:
        point = dict(outcome.point)
        for iv in ivs:
            point.setdefault(iv.symbol, _between(iv.lo, iv.hi) or sp.Rational(0))
        if all(iv.contains(point[iv.symbol]) for iv in ivs):
            verdict = _check_point(h, point, strict)
            if verdict in ("fails", "equal"):
                exact_point = _Violation(point, verdict, "exact_roots")
    if exact_point is not None:
        return done(
            status=Status.OK,
            verdict="counterexample",
            counterexample=_witness(lhs, rhs, exact_point),
            message=COUNTEREXAMPLE_MESSAGE,
            **common,
        )
    if violation is not None:
        return done(
            status=Status.OK,
            verdict="counterexample",
            counterexample=_witness(lhs, rhs, violation),
            message=COUNTEREXAMPLE_MESSAGE,
            **common,
        )
    if cut:
        return done(
            status=Status.NOT_VERIFIED, incomplete=True, message=INCOMPLETE_MESSAGE, **common
        )
    if outcome is not None and outcome.kind == "irrational":
        return done(
            status=Status.NOT_VERIFIED,
            message=(
                "Not decided as a counterexample: the strict inequality fails where the difference is exactly "
                f"zero, at the irrational point {outcome.text} of the domain, so no exact rational point can be "
                "shown. Say that it fails there, and that the non-strict form may hold."
            ),
            **common,
        )
    if tried == 0 or tried == skipped:
        return done(
            status=Status.NOT_VERIFIED,
            message=(
                "Not decided: the expression could not be evaluated at any sampled point of the domain "
                "(undefined or not real there), so there is nothing to support or refute."
            ),
            **common,
        )
    undefined = (
        f" {skipped} sampled point(s) were skipped because the expression is undefined or not real there; "
        "a pole is not a counterexample."
        if skipped
        else ""
    )
    extra = (
        " A pole or a point where the expression is undefined lies inside the domain; the inequality is not "
        "claimed there."
        if outcome is not None and outcome.kind == "undefined"
        else ""
    )
    return done(
        status=Status.OK,
        verdict="numerically_supported",
        message=SUPPORTED_MESSAGE + undefined + extra,
        **common,
    )


def _check_not_equal(
    h: sp.Expr, lhs: sp.Expr, rhs: sp.Expr, ivs: list[_Iv], done: Callable[..., InequalityResult]
) -> InequalityResult:
    """`lhs != rhs` on the whole domain: the difference has one strict sign, or is exactly zero at a rational point."""
    positive = _prove(h, ivs, True)
    negative = _prove(-h, ivs, True)
    for outcome in (positive, negative):
        if outcome is not None and outcome.kind == "proved":
            return done(
                status=Status.OK,
                verdict="proved",
                method=outcome.method,
                method_text="the difference has one strict sign on the domain; " + outcome.text,
                message=f"Proved ({outcome.method.replace('_', ' ')}): the two sides never coincide on the domain.",
            )
    violation, tried, skipped, probes, cut = _sample(
        h, ivs, True, zero_only=True
    )  # exact zeros of h only
    common = {"points_probed": tried, "points_skipped": skipped, "probes": probes}
    if violation is not None and violation.kind == "equal":
        return done(
            status=Status.OK,
            verdict="counterexample",
            counterexample=_witness(lhs, rhs, violation),
            message="Counterexample: the two sides are equal at the point shown (exact), so they are not always different.",
            **common,
        )
    if cut:
        return done(
            status=Status.NOT_VERIFIED, incomplete=True, message=INCOMPLETE_MESSAGE, **common
        )
    return done(
        status=Status.NOT_VERIFIED,
        message=(
            "Not decided: the difference was not shown to keep one sign and no rational point where it is "
            "exactly zero was found. It may vanish at an irrational point."
        ),
        **common,
    )


def _check_finite(
    latex: str,
    split: tuple[str, str, str],
    domain: list[DomainInterval],
    assumptions: dict[str, list[str]],
    limits: Limits,
    matrices: list[str] | None,
    finite_domains: dict[str, list[Any]],
) -> InequalityResult:
    """The inequality judged at every assignment of the listed values, by the exact sign of `lhs - rhs`."""
    left_text, token, right_text = split
    symbol, strict, swap = _RELATIONS[token]
    clean, noncommutative = clean_assumptions(assumptions)
    if noncommutative or matrices or domain:
        return InequalityResult(
            status=Status.UNSUPPORTED,
            input_latex=latex,
            message=(
                "Not decided: with `finite_domains` every variable is listed by value; a real interval "
                "(`domain`) or a matrix cannot be mixed in."
            ),
        )
    prepared = prepare([left_text, right_text], finite_domains, clean, limits)
    if isinstance(prepared, Refusal):
        return InequalityResult(
            status=prepared.status,
            input_latex=latex,
            message=prepared.message,
            diagnostic=prepared.diagnostic(),
        )
    prep = prepared
    stop = deadline()
    base: dict[str, Any] = {
        "input_latex": latex,
        "lhs_latex": prep.latex(prep.sides[0]),
        "rhs_latex": prep.latex(prep.sides[1]),
        "relation": symbol,
    }
    if prep.changes:
        base["reading"] = InputReading(format="latex", normalizations=prep.changes)
    checked = 0
    undecided: tuple[str, list[str]] | None = None
    for assignment in prep.assignments():
        if time.monotonic() > stop:
            out = out_of_time()
            return InequalityResult(
                status=out.status, message=out.message, diagnostic=out.diagnostic(), **base
            )
        checked += 1
        if prep.undefined_at(assignment):
            undecided = undecided or ("undefined", [])
            continue
        lhs = prep.instantiate(prep.sides[0], assignment)
        rhs = prep.instantiate(prep.sides[1], assignment)
        kind, sign = sign_of(lhs - rhs)
        if kind != "decided" or sign is None:
            if undecided is None:
                undecided = (kind, prep.symbols_left([lhs, rhs]))
            continue
        holds = (
            sign != 0
            if symbol == "\\neq"
            else (sign < 0 if swap else sign > 0)
            if strict
            else (sign <= 0 if swap else sign >= 0)
        )
        if holds:
            continue
        diff = lhs - rhs
        return InequalityResult(
            status=Status.OK,
            verdict="fails_on_assignment",
            counterexample=InequalityCounterexample(
                substitution=prep.point(assignment),
                lhs_value=prep.latex(lhs),
                rhs_value=prep.latex(rhs),
                difference=prep.latex(sp.expand(diff)),
                kind="equal" if sign == 0 else "fails",
                probe="enumeration",
            ),
            enumeration=prep.enumeration(checked, [], "fails for"),
            message=(
                "The inequality is false at the assignment shown (exact values, no sampling). This says "
                "nothing about other values of the listed variables."
            ),
            **base,
        )
    if undecided is not None:
        kind, names = undecided
        left = f" Symbols left: {', '.join(names)}." if names else ""
        why = (
            "an undefined value (a zero denominator)"
            if kind == "undefined"
            else "a sign that is not decided"
        )
        return InequalityResult(
            status=Status.NOT_VERIFIED,
            enumeration=prep.enumeration(checked, names, "not decided on"),
            diagnostic=InputDiagnostic(
                code=InputCode.FINITE_SYMBOLS_LEFT,
                field="finite_domains",
                symbols=names,
                recoverable=bool(names),
            ),
            message=(
                f"Not decided: at some assignment the difference has {why}.{left} A variable needs a "
                "list of values in `finite_domains`; a table entry such as `E_{uv}(0, 1)` has no value "
                "here, so an inequality between table entries is a condition on them, not decided. "
                "This is not called true."
            ),
            **base,
        )
    enumeration = prep.enumeration(checked, [], "holds for")
    return InequalityResult(
        status=Status.OK,
        verdict="holds_on_all",
        enumeration=enumeration,
        message=enumeration.statement
        + f" ({checked} of {prep.total} assignments, each an exact sign). Nothing is claimed for any "
        "other value of those variables.",
        **base,
    )


def op_check_inequality(payload: dict[str, Any]) -> dict[str, Any]:
    result = check_inequality(
        str(payload["latex"]),
        [DomainInterval(**d) for d in payload.get("domain", [])],
        payload.get("assumptions", {}),
        Limits(**payload["limits"]),
        [str(m) for m in payload.get("matrices", [])],
        payload.get("finite_domains") or None,
    )
    return result.model_dump(mode="json")
