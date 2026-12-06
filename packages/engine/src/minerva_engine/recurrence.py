"""Linear recurrences with constant coefficients in one integer index (operation and tool `solve_recurrence`).

The user writes the recurrence in LaTeX with subscripted terms (`P_{m} = p P_{m+1} + q P_{m-1}`) and names the
sequence and the index; conditions (`P_{0} = 0`, `P_{N} = 1`) and relations between parameters (`r = 1 - p - q`)
are the user's too, never invented. A dedicated reader (`parse_latex(indexed_bases=...)`, the existing Builder)
reads every subscript of the sequence as an index expression; user text is never sympified.

What is established, in order (any failure is a refusal, never a partial result):

1. the recurrence is linear in the terms of the sequence, every index is the index plus an integer, and the
   coefficients are free of the index (`nonlinear`, `index_not_a_shift`, `variable_coefficients`, otherwise);
2. `sympy.rsolve` PROPOSES the general solution (order constants); the user's conditions fix as many constants as
   they determine (no conditions: the general solution, a *family* in C_1, C_2, ...);
3. the candidate is shown only if the numerical leg passes, which shares no code with rsolve: at sampled values of
   the parameters (exact rationals respecting the declared assumptions and the user's relations), the recurrence is
   iterated from the conditions (an initial-value problem) or its linear system is solved over the window (a
   boundary-value problem), for the indices 0..30 after the first condition, at 80 digits, and compared with the
   closed form; for a family the constants are sampled too and the constants must be independent (a nonzero
   Casoratian). The symbolic leg (the candidate substituted back into the recurrence and the conditions,
   simplified to zero) is reported apart and never decides; "proved" needs it.

A closed form that divides by an expression of the parameters is valid only where that expression is nonzero: the
zeros are reported as restrictions, never silently. Where the characteristic roots coincide (gambler's ruin with
p = q) the form changes: that relation is a restriction, and the case is solved separately by the same route and
verified the same way (`special_cases`).
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .claims import split_equation
from .errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from .latexparse import _GREEK, _GREEK_NAME, parse_latex
from .latexprint import to_latex
from .models import Limits, Status, Verification
from .notation.models import InputAware, InputCode, InputDiagnostic

MAX_ORDER = 4
MAX_GIVEN = 4
WINDOW = 30  # indices compared: the first condition (or 0) and the next 30
SAMPLES = 3  # parameter samples; every one must agree
MIN_SAMPLES = 2
SAMPLE_ATTEMPTS = 300
MAX_SYSTEM = 64  # unknowns of a sampled boundary-value system
DPS = 80
REL_TOL = mpmath.mpf(10) ** -40  # a constant off by 1e-6 is far above it
SYMBOLIC_MAX_OPS = 800
MAX_SPECIAL_CASES = 3
MAX_VARIABLE_ORDER = 2  # orders accepted when a coefficient depends on the index
MAX_DEGREE = 8  # degree in the index of a cleared coefficient
LATE_MAX = 5  # a closed form may start this many indices after the first one

Reason = Literal[
    "nonlinear",
    "variable_coefficients",
    "singular_index",
    "index_not_a_shift",
    "several_indices",
    "not_a_recurrence",
    "order_too_high",
    "sums_not_supported",
    "no_closed_form",
    "too_many_conditions",
    "conditions_not_determining",
    "sampling_failed",
    "not_verified",
]
Kind = Literal["particular", "family"]

CONVENTION = (
    "The recurrence holds for every integer index at which all its terms are defined. Conditions and relations "
    "between parameters are the user's; nothing is assumed about them. A family's constants are arbitrary "
    "complex numbers."
)

VARIABLE_CONVENTION = (
    " When a coefficient depends on the index, the recurrence is used only at indices where every term is at or "
    "after the first index given (the first condition, else 0), the closed form is stated from the index named in "
    "its restrictions on, and the recurrence is never iterated through an index where the coefficient of its "
    "highest term is zero."
)


class RecurrenceInput(BaseModel):
    equation: str = Field(min_length=1, max_length=2_000)
    sequence: str = Field(min_length=1, max_length=16)
    index: str = Field(min_length=1, max_length=16)
    conditions: list[str] = Field(default_factory=list, max_length=MAX_ORDER)
    given: list[str] = Field(default_factory=list, max_length=MAX_GIVEN)
    assumptions: dict[str, list[str]] = Field(default_factory=dict)


class RecurrenceChecks(BaseModel):
    """The deciding numerical leg and the separate symbolic legs. Counts and booleans only."""

    iteration: Verification | None = (
        None  # closed form against the iterated recurrence / solved system
    )
    samples: int = 0  # parameter samples that were used
    method: Literal["iteration", "boundary_system", "family_iteration"] | None = None
    first_index: int | None = None  # of the window at the last sample (indices first..first+30)
    independent_constants: bool | None = None  # a family: the Casoratian is nonzero at every sample
    symbolic_recurrence: bool | None = None  # True: the residual simplified to 0; None: not shown
    symbolic_conditions: bool | None = None
    note: str = ""


class SpecialCase(BaseModel):
    """The recurrence on a parameter relation where the main form does not apply, solved and checked alike."""

    relation_latex: str
    status: Status
    reason: Reason | None = None
    kind: Kind | None = None
    result_latex: str | None = None
    constants: list[str] = Field(default_factory=list)
    restrictions_latex: list[str] = Field(default_factory=list)
    checks: RecurrenceChecks = Field(default_factory=RecurrenceChecks)
    verification: Verification | None = None
    message: str = ""


class RecurrenceReport(InputAware):
    status: Status
    reason: Reason | None = None
    sequence: str = ""
    index: str = ""
    equation_latex: str | None = None  # the recurrence as read
    given_latex: list[str] = Field(default_factory=list)  # the user's relations, substituted
    recurrence_latex: str | None = None  # after the relations, as sum c_k P_{m+k} = h(m)
    order: int = 0
    homogeneous: bool | None = None
    characteristic_latex: str | None = None
    roots_latex: list[str] = Field(
        default_factory=list
    )  # with multiplicity, e.g. `1`, `\frac{q}{p}`
    conditions_latex: list[str] = Field(default_factory=list)
    kind: Kind | None = None
    constants: list[str] = Field(default_factory=list)  # arbitrary constants of a family
    result_latex: str | None = None  # `P_{m} = ...`, only when verified
    restrictions_latex: list[str] = Field(default_factory=list)
    restrictions_complete: bool = True
    special_cases: list[SpecialCase] = Field(default_factory=list)
    checks: RecurrenceChecks = Field(default_factory=RecurrenceChecks)
    verification: Verification | None = None
    convention: str = CONVENTION
    message: str = ""
    valid_from: int | None = (
        None  # coefficients that depend on the index: the closed form holds from here on
    )
    duration_ms: int = 0


class RecurrenceError(Exception):
    def __init__(
        self,
        status: Status,
        reason: Reason | None,
        message: str,
        diagnostic: InputDiagnostic | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message
        self.diagnostic = diagnostic


def _unsupported(reason: Reason, message: str) -> RecurrenceError:
    return RecurrenceError(Status.UNSUPPORTED, reason, message)


def _unreadable(
    message: str, code: InputCode, field_name: str, symbols: list[str]
) -> RecurrenceError:
    return RecurrenceError(
        Status.PARSE_ERROR,
        None,
        message,
        InputDiagnostic(code=code, field=field_name, symbols=symbols, recoverable=True),
    )


# --- reading ------------------------------------------------------------------------------------------------
_GREEK_NAMES = frozenset(_GREEK_NAME.get(g, g) for g in _GREEK)


def _name(text: str, what: str) -> str:
    """A sequence or index name: one letter or a Greek letter (`P`, `m`, `\\phi`)."""
    name = text.strip().removeprefix("\\")
    name = _GREEK_NAME.get(name, name)
    if re.fullmatch(r"[A-Za-z]", name) or name in _GREEK_NAMES:
        return name
    raise _unreadable(
        f"The {what} must be one letter or a Greek letter as written in the recurrence (`P`, `m`).",
        InputCode.SEQUENCE_TERM_UNREADABLE,
        what,
        [],
    )


@dataclass
class _Reader:
    sequence: str
    index: str
    assumptions: dict[str, list[str]]
    limits: Limits

    def read(self, text: str, field_name: str) -> sp.Expr:
        if re.search(rf"(?<![A-Za-z\\]){re.escape(self.sequence)}\s*_\s*\{{[^{{}}]*,", text):
            raise _unsupported(
                "several_indices",
                "A term with more than one index (`P_{m,n}`) is a recurrence in several indices; only one "
                "integer index is supported.",
            )
        try:
            expr = parse_latex(
                text,
                self.assumptions,
                self.limits,
                allow_sums=True,
                indexed_bases=[self.sequence],
            )
        except ParseError as exc:
            if "must be an integer expression" in str(exc):
                raise _unreadable(
                    f"{exc} (a symbol in the index of a condition, such as N in P_{{N}}, must be declared "
                    "integer by the user).",
                    InputCode.SEQUENCE_TERM_UNREADABLE,
                    field_name,
                    [self.sequence],
                ) from exc
            if "used both as a variable and as indexed data" in str(
                exc
            ) or "is indexed data" in str(exc):
                raise _unreadable(
                    f"Write every term of {self.sequence} with its index ({self.sequence}_{{{self.index}}}); "
                    f"{self.sequence} on its own is not a term of the sequence.",
                    InputCode.SEQUENCE_TERM_UNREADABLE,
                    field_name,
                    [self.sequence],
                ) from exc
            raise
        if expr.has(sp.Sum, sp.Product):
            raise _unsupported(
                "sums_not_supported", "Sums and products inside a recurrence are not supported."
            )
        bases = {b.name for b in expr.atoms(sp.IndexedBase)}
        if bases - {self.sequence}:
            raise _unsupported(
                "several_indices",
                "Only one sequence in one index is supported (no other indexed data).",
            )
        for term in expr.atoms(sp.Indexed):
            if len(term.indices) != 1:
                raise _unsupported("several_indices", "Only one integer index is supported.")
        return expr


def _index_assumptions(inp: RecurrenceInput, index: str) -> dict[str, list[str]]:
    out = {k: list(v) for k, v in inp.assumptions.items()}
    flags = out.get(index, [])
    if "integer" not in flags:
        flags = [*flags, "integer"]
    out[index] = flags
    return out


def _equation(text: str, field_name: str, code: InputCode) -> tuple[str, str]:
    sides = split_equation(text)
    if sides is None or len(sides) != 2:
        raise _unreadable(
            "Write it as one equation `left = right` (one equals sign).", code, field_name, []
        )
    return sides[0], sides[1]


# --- the problem ----------------------------------------------------------------------------------------------
@dataclass
class _Problem:
    """`sum_k c_k y(m + k) = h(m)`, with the user's conditions `y(k_i) = v_i`."""

    base: sp.IndexedBase
    m: sp.Symbol
    coeffs: dict[int, sp.Expr]
    rhs: sp.Expr
    conditions: list[tuple[sp.Expr, sp.Expr]]
    # relations substituted (symbol, value): their symbols' assumptions constrain the samples
    given: list[tuple[sp.Symbol, sp.Expr]] = field(default_factory=list)
    # the polynomial in the index that denominators were multiplied by (1 for a constant-coefficient recurrence)
    cleared: sp.Expr = field(default_factory=lambda: sp.Integer(1))

    @property
    def variable(self) -> bool:
        """A coefficient depends on the index (a polynomial in it, after clearing denominators)."""
        return any(self.m in c.free_symbols for c in self.coeffs.values())

    @property
    def low(self) -> int:
        return min(self.coeffs)

    @property
    def high(self) -> int:
        return max(self.coeffs)

    @property
    def order(self) -> int:
        return self.high - self.low

    def substituted(self, symbol: sp.Symbol, value: sp.Expr) -> _Problem:
        rep = {symbol: value}
        coeffs = {k: sp.cancel(c.xreplace(rep)) for k, c in self.coeffs.items()}
        coeffs = {k: c for k, c in coeffs.items() if c != 0}
        return _Problem(
            self.base,
            self.m,
            coeffs,
            self.rhs.xreplace(rep),
            [(i.xreplace(rep), v.xreplace(rep)) for i, v in self.conditions],
            [*((s, v.xreplace(rep)) for s, v in self.given), (symbol, value)],
            self.cleared,
        )

    def term(self, k: int) -> sp.Expr:
        return self.base[self.m + k]


def _relations(reader: _Reader, texts: list[str], m: sp.Symbol) -> list[tuple[sp.Symbol, sp.Expr]]:
    out: list[tuple[sp.Symbol, sp.Expr]] = []
    for text in texts:
        left_text, right_text = _equation(text, "given", InputCode.CONDITION_UNREADABLE)
        left = reader.read(left_text, "given")
        right = reader.read(right_text, "given")
        if not isinstance(left, sp.Symbol) or left == m:
            raise _unreadable(
                "A relation in `given` must be `symbol = expression` with one parameter on the left "
                "(r = 1 - p - q).",
                InputCode.CONDITION_UNREADABLE,
                "given",
                [],
            )
        if right.atoms(sp.Indexed) or m in right.free_symbols:
            raise _unreadable(
                "A relation in `given` is between parameters: no term of the sequence and not the index.",
                InputCode.CONDITION_UNREADABLE,
                "given",
                [left.name],
            )
        if any(s == left for s, _ in out):
            raise _unreadable(
                f"{left.name} is given twice.", InputCode.CONDITION_UNREADABLE, "given", [left.name]
            )
        out.append((left, right))
    lefts = {s for s, _ in out}
    for _, value in out:
        if value.free_symbols & lefts:
            raise _unreadable(
                "The relations rewrite each other: state each in terms of symbols that no relation defines.",
                InputCode.CONDITION_UNREADABLE,
                "given",
                sorted(s.name for s in value.free_symbols & lefts),
            )
    return out


def _build(
    expr: sp.Expr, base_name: str, m: sp.Symbol
) -> tuple[dict[int, sp.Expr], sp.Expr, sp.Expr]:
    """Coefficients by offset and the right side h(m) of `sum c_k y(m+k) = h(m)`, for `expr = 0`."""
    terms = expr.atoms(sp.Indexed)
    if not terms:
        raise _unreadable(
            f"No term of {base_name} was found: write them as {base_name}_{{{m.name}+1}}.",
            InputCode.SEQUENCE_TERM_UNREADABLE,
            "equation",
            [base_name],
        )
    offsets: dict[sp.Indexed, int] = {}
    for term in terms:
        offset = sp.expand(term.indices[0] - m)
        if not offset.is_Integer:
            raise _unsupported(
                "index_not_a_shift",
                f"Every term must be {base_name} at the index plus an integer ({base_name}_{{{m.name}+1}}); "
                f"{to_latex(term)} is not, so this is not a constant-shift recurrence in {m.name}.",
            )
        offsets[term] = int(offset)
    expanded = sp.expand(expr)
    coeffs: dict[int, sp.Expr] = {}
    for term, k in offsets.items():
        c = sp.diff(expanded, term)
        if c.atoms(sp.Indexed):
            raise _unsupported(
                "nonlinear",
                "The recurrence is not linear in the terms of the sequence (a product, power or function of "
                "them); only linear recurrences are supported.",
            )
        coeffs[k] = coeffs.get(k, sp.Integer(0)) + c
    rest = sp.expand(expanded - sum(c * t for t, c in ((t, sp.diff(expanded, t)) for t in terms)))
    if rest.atoms(sp.Indexed):
        raise _unsupported(
            "nonlinear", "The recurrence is not linear in the terms of the sequence."
        )
    for k in list(coeffs):
        c = sp.cancel(sp.together(coeffs[k]))
        if c == 0:
            del coeffs[k]
        else:
            coeffs[k] = c
    if not coeffs:
        raise _unsupported(
            "not_a_recurrence", "Every term of the sequence cancels: there is no recurrence."
        )
    order = max(coeffs) - min(coeffs)
    if order == 0:
        raise _unsupported(
            "not_a_recurrence",
            "Only one term of the sequence remains: this is an equation for one term, not a recurrence.",
        )
    if order > MAX_ORDER:
        raise _unsupported("order_too_high", f"Orders above {MAX_ORDER} are not supported.")
    rhs = -rest
    cleared = sp.Integer(1)
    if any(m in c.free_symbols for c in coeffs.values()):
        coeffs, rhs, cleared = _polynomial_in_index(coeffs, rhs, m, order)
    return coeffs, rhs, cleared


def _polynomial_in_index(
    coeffs: dict[int, sp.Expr], rhs: sp.Expr, m: sp.Symbol, order: int
) -> tuple[dict[int, sp.Expr], sp.Expr, sp.Expr]:
    """Accept coefficients that are polynomials in the index after clearing denominators that contain it.

    Accepted: rational functions of the index (`1/n`, `(n+1)/(n+2)`) whose cleared form is a polynomial of degree at
    most MAX_DEGREE in the index with coefficients free of it (parameters allowed). The denominators multiplied
    through are returned (`cleared`) because the cleared equation is the original one only at indices where they
    are nonzero; `_plan` refuses a range where they vanish. Refused as `variable_coefficients`: anything else
    (`2^n`, `n!`, `\\sin n`, `\\sqrt{n}`: not rational in the index)."""
    if order > MAX_VARIABLE_ORDER:
        raise _unsupported(
            "order_too_high",
            f"With coefficients that depend on the index, only orders up to {MAX_VARIABLE_ORDER} are supported.",
        )
    for c in coeffs.values():
        if m in c.free_symbols and not c.is_rational_function(m):
            raise _unsupported(
                "variable_coefficients",
                f"A coefficient is not a polynomial in the index {m.name} (after clearing denominators that "
                f"contain {m.name}): `2^{{{m.name}}}`, a factorial, a function of {m.name} are not supported. "
                "Constant and polynomial coefficients are.",
            )
    denominators: dict[sp.Expr, int] = {}
    for c in (*coeffs.values(), rhs):
        if m not in c.free_symbols or not c.is_rational_function(m):
            continue
        for factor, power in sp.factor_list(sp.fraction(sp.cancel(sp.together(c)))[1])[1]:
            if m in factor.free_symbols:
                denominators[factor] = max(denominators.get(factor, 0), int(power))
    cleared = sp.Integer(1)
    for factor, power in denominators.items():
        cleared *= factor**power
    out: dict[int, sp.Expr] = {}
    for k, c in coeffs.items():
        cleared_c = sp.cancel(sp.together(c * cleared))
        num, den = sp.fraction(cleared_c)
        if m in den.free_symbols or not num.is_polynomial(m):
            raise _unsupported(
                "variable_coefficients",
                f"A coefficient is not a polynomial in the index {m.name} after clearing denominators.",
            )
        if sp.degree(num, m) > MAX_DEGREE:
            raise _unsupported(
                "variable_coefficients",
                f"Coefficients of degree above {MAX_DEGREE} in the index are not supported.",
            )
        out[k] = cleared_c
    new_rhs = (
        sp.cancel(sp.together(rhs * cleared)) if rhs.is_rational_function(m) else rhs * cleared
    )
    return out, new_rhs, cleared


def _read_conditions(
    reader: _Reader, texts: list[str], base: str, m: sp.Symbol, given: dict[sp.Symbol, sp.Expr]
) -> list[tuple[sp.Expr, sp.Expr]]:
    out: list[tuple[sp.Expr, sp.Expr]] = []
    for text in texts:
        left_text, right_text = _equation(text, "conditions", InputCode.CONDITION_UNREADABLE)
        left = reader.read(left_text, "conditions")
        right = reader.read(right_text, "conditions").xreplace(given)
        if not isinstance(left, sp.Indexed) or m in left.free_symbols:
            raise _unreadable(
                f"A condition must read {base}_{{k}} = value, with an index k that is a number or a symbol "
                f"other than {m.name} (P_{{0}} = 0, P_{{N}} = 1).",
                InputCode.CONDITION_UNREADABLE,
                "conditions",
                [base],
            )
        if right.atoms(sp.Indexed) or m in right.free_symbols:
            raise _unreadable(
                "The value of a condition must not contain the sequence or the index.",
                InputCode.CONDITION_UNREADABLE,
                "conditions",
                [base],
            )
        index = left.indices[0].xreplace(given)
        if any(sp.expand(index - other) == 0 for other, _ in out):
            raise _unreadable(
                "Two conditions are at the same index.",
                InputCode.CONDITION_UNREADABLE,
                "conditions",
                [base],
            )
        out.append((index, right))
    return out


# --- characteristic roots, restrictions -----------------------------------------------------------------------
def _characteristic(problem: _Problem) -> tuple[sp.Expr, sp.Symbol, dict[sp.Expr, int] | None]:
    x = sp.Symbol("x")
    if x in _parameters(problem):
        x = sp.Symbol("lambda")
    chi = sp.expand(sum(c * x ** (k - problem.low) for k, c in problem.coeffs.items()))
    roots: dict[sp.Expr, int] = {}
    try:
        _, factors = sp.factor_list(chi, x)
        for factor, power in factors:
            if x not in factor.free_symbols:
                continue
            found = sp.roots(sp.Poly(factor, x))
            if sum(found.values()) != sp.degree(factor, x):
                return chi, x, None
            for root, mult in found.items():
                key = sp.cancel(root)
                roots[key] = roots.get(key, 0) + mult * power
    except (sp.PolynomialError, NotImplementedError, ValueError):
        return chi, x, None
    return chi, x, roots


def _parameters(problem: _Problem) -> set[sp.Symbol]:
    out: set[sp.Symbol] = set()
    for c in problem.coeffs.values():
        out |= c.free_symbols
    out |= problem.rhs.free_symbols
    for i, v in problem.conditions:
        out |= i.free_symbols | v.free_symbols
    out.discard(problem.m)
    return {s for s in out if isinstance(s, sp.Symbol)}


def _factors(expr: sp.Expr) -> list[sp.Expr]:
    try:
        factored = sp.factor(expr)
    except (sp.PolynomialError, NotImplementedError, ValueError):
        factored = expr
    found: list[sp.Expr] = []
    for factor in sp.Mul.make_args(factored):
        base = factor.base if factor.is_Pow and factor.exp.is_number else factor
        if base.free_symbols and base not in found:
            found.append(base)
    return found


def _nonzero_text(factor: sp.Expr) -> list[str]:
    symbols = sorted(factor.free_symbols, key=lambda s: s.name)
    if len(symbols) == 1 and factor.is_polynomial(symbols[0]):
        symbol = symbols[0]
        degree = sp.degree(factor, symbol)
        roots = sp.roots(sp.Poly(factor, symbol))
        if degree >= 1 and sum(roots.values()) == degree:
            return [
                rf"{to_latex(symbol)} \neq {to_latex(r)}"
                for r in sorted(roots, key=sp.default_sort_key)
            ]
    return [rf"{to_latex(factor)} \neq 0"]


def _relations_from(
    expr: sp.Expr, problem: _Problem, excluded: set[sp.Symbol]
) -> list[tuple[sp.Symbol, sp.Expr]]:
    """`symbol = value` that makes a polynomial in the parameters vanish, solved for one parameter, when the
    declared assumptions allow it. Used for coinciding characteristic roots and polynomial denominators."""
    numerator = sp.fraction(sp.together(expr))[0]
    symbols = sorted(numerator.free_symbols - excluded - {problem.m}, key=lambda s: s.name)
    if not symbols or not numerator.is_polynomial(*symbols):
        return []
    for symbol in symbols:
        if sp.degree(numerator, symbol) > 2:
            continue
        try:
            values = sp.solve(numerator, symbol)
        except (NotImplementedError, ValueError):
            continue
        out: list[tuple[sp.Symbol, sp.Expr]] = []
        for value in values[:2]:
            if _contradicts(symbol, value):
                continue
            out.append((symbol, sp.cancel(value)))
        return out
    return []


def _contradicts(symbol: sp.Symbol, value: sp.Expr) -> bool:
    """The declared assumptions of `symbol` provably exclude `value`."""
    for flag in (
        "positive",
        "negative",
        "nonnegative",
        "nonpositive",
        "real",
        "integer",
        "nonzero",
    ):
        if getattr(symbol, f"is_{flag}") and getattr(value, f"is_{flag}") is False:
            return True
    return False


# --- the index range (coefficients that depend on the index) ------------------------------------------------------
@dataclass
class _Plan:
    """Where a recurrence with index-dependent coefficients can be used: from `start` on (the first condition, else
    the smallest index after the last vanishing coefficient), with the parameter-dependent factors that must not
    vanish."""

    start: int
    factors: list[sp.Expr]


def _plan(problem: _Problem) -> _Plan:
    """Integer indices where the coefficient of the highest term (or a denominator that was cleared) is zero
    cannot be iterated through. Such an index at or after the first usable one is refused (`singular_index`);
    one before it is harmless and only the closed form's range starts after it. Never divides by zero."""
    m = problem.m
    for i, _ in problem.conditions:
        if not i.is_Integer:
            raise _unsupported(
                "variable_coefficients",
                "With coefficients that depend on the index, the conditions must be at numeric indices "
                "(`P_{0} = 1`, `P_{3} = 2`).",
            )
    roots: list[int] = []
    factors: list[sp.Expr] = []
    for expr in (problem.coeffs[problem.high], problem.cleared):
        for factor, _power in sp.factor_list(expr)[1]:
            if m not in factor.free_symbols:
                continue
            if factor.free_symbols - {m}:
                if factor not in factors:
                    factors.append(factor)
                continue
            try:
                found = sp.Poly(factor, m).ground_roots()
            except (sp.PolynomialError, NotImplementedError, ValueError):
                found = {}
            roots += [int(r) for r in found if r.is_integer]
    low = problem.low
    if problem.conditions:
        start = min(int(i) for i, _ in problem.conditions)
        bad = sorted(r for r in roots if r >= start - low)
        if bad:
            r = bad[0]
            raise _unsupported(
                "singular_index",
                f"At {m.name} = {r} the coefficient of {to_latex(problem.term(problem.high))} is zero, so the "
                f"recurrence cannot be iterated past it from the conditions (the term at index {r + problem.high} "
                "is not determined by the earlier ones). Give conditions after that index, or ask the user.",
            )
    else:
        start = max([0, *(r + low + 1 for r in roots)])
    return _Plan(start, factors)


# --- proposal (rsolve) --------------------------------------------------------------------------------------
_FORBIDDEN = (sp.RootOf, sp.Sum, sp.Product, sp.Piecewise)
_FORBIDDEN_CONSTANT = (*_FORBIDDEN, sp.RisingFactorial, sp.FallingFactorial)

NO_CLOSED_FORM_VARIABLE = (
    "No closed form was found by this method (SymPy's rsolve looks for polynomial, rational and hypergeometric "
    "solutions, and none of them is the general solution here). This does not mean none exists: the sequence may "
    "have a closed form of another kind (a harmonic number, a sum)."
)


def _propose(problem: _Problem) -> tuple[sp.Expr, list[sp.Symbol]]:
    """General solution proposed by `sympy.rsolve`, and its arbitrary constants. Never shown unchecked.

    With coefficients that depend on the index and conditions for every order, a solution that carries fewer
    constants than the order (only the hypergeometric solutions SymPy found) is still proposed: the deciding check
    iterates the recurrence from the conditions, so a candidate that does not fit them is dropped."""
    y = sp.Function("y")
    m = problem.m
    variable = problem.variable
    equation = sum(c * y(m + k) for k, c in problem.coeffs.items()) - problem.rhs
    try:
        solution = sp.rsolve(equation, y(m))
    except (ValueError, NotImplementedError, TypeError, AttributeError, sp.PolynomialError):
        solution = None
    forbidden = _FORBIDDEN if variable else _FORBIDDEN_CONSTANT
    unsolved = _unsupported(
        "no_closed_form",
        NO_CLOSED_FORM_VARIABLE
        if variable
        else "No closed form was found (SymPy's rsolve proposes none of the supported shapes). This does not "
        "mean none exists.",
    )
    if solution is None or solution.has(*forbidden) or solution.has(y):
        raise unsolved
    taken = equation.free_symbols
    constants = sorted(
        (s for s in solution.free_symbols - taken if re.fullmatch(r"C\d+", s.name)),
        key=lambda s: int(s.name[1:]),
    )
    partial = (
        variable and 0 < len(constants) < problem.order and len(problem.conditions) == problem.order
    )
    if len(constants) != problem.order and not partial:
        raise (
            unsolved
            if variable
            else _unsupported(
                "no_closed_form",
                "The proposed solution does not have one constant per order, so it is not the general solution.",
            )
        )
    return sp.expand(solution), constants


def _undefined(expr: sp.Expr) -> bool:
    return bool(expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo))


def _fit(
    problem: _Problem, solution: sp.Expr, constants: list[sp.Symbol]
) -> tuple[sp.Expr, list[sp.Symbol], int | None]:
    """Fix the constants the user's conditions determine; the rest stay arbitrary. The third value is the index
    from which a closed form that is undefined at (or does not fit) the first conditions holds, found by
    iterating the recurrence from them (`None`: it holds from the first condition on)."""
    if not problem.conditions:
        return solution, constants, None
    m = problem.m
    equations = [solution.xreplace({m: index}) - value for index, value in problem.conditions]
    solved: sp.Basic = sp.EmptySet
    if not any(_undefined(e) for e in equations):
        try:
            solved = sp.linsolve(equations, constants)
        except (ValueError, NotImplementedError, TypeError):
            solved = sp.EmptySet
    if isinstance(solved, sp.FiniteSet) and len(solved) == 1:
        (values,) = solved.args
        fitted = solution.xreplace(dict(zip(constants, values, strict=True)))
        return fitted, [c for c in constants if c in fitted.free_symbols], None
    if problem.variable and len(problem.conditions) == problem.order:
        late = _fit_late(problem, solution, constants)
        if late is not None:
            return late
    if problem.variable:
        raise _unsupported(
            "no_closed_form",
            "The closed forms SymPy found do not fit the conditions (or are undefined at them). "
            + NO_CLOSED_FORM_VARIABLE,
        )
    raise _unsupported(
        "conditions_not_determining",
        "The conditions cannot all hold for the general solution (for generic values of the parameters): "
        "check them with the user.",
    )


def _fit_late(
    problem: _Problem, solution: sp.Expr, constants: list[sp.Symbol]
) -> tuple[sp.Expr, list[sp.Symbol], int] | None:
    """Fit the constants to values the recurrence itself produces from the conditions at the first indices where
    the closed form is defined; the form then holds from that index on, and the earlier values are the conditions."""
    m = problem.m
    indices = sorted(int(i) for i, _ in problem.conditions)
    if indices != list(range(indices[0], indices[0] + problem.order)):
        return None
    first = indices[0]
    values = {int(i): v for i, v in problem.conditions}
    high = problem.high
    for j in range(first + problem.order, first + LATE_MAX + problem.order):
        base = j - high
        lead = problem.coeffs[high].xreplace({m: base})
        if lead == 0:
            return None
        acc = problem.rhs.xreplace({m: base}) - sum(
            c.xreplace({m: base}) * values[base + k] for k, c in problem.coeffs.items() if k != high
        )
        values[j] = sp.cancel(acc / lead)
    for n1 in range(first + 1, first + LATE_MAX + 1):
        equations = [solution.xreplace({m: j}) - values[j] for j in range(n1, n1 + problem.order)]
        if any(_undefined(e) for e in equations):
            continue
        try:
            solved = sp.linsolve(equations, constants)
        except (ValueError, NotImplementedError, TypeError):
            continue
        if isinstance(solved, sp.FiniteSet) and len(solved) == 1:
            (found,) = solved.args
            fitted = solution.xreplace(dict(zip(constants, found, strict=True)))
            return fitted, [c for c in constants if c in fitted.free_symbols], n1
    return None


def _tidy(expr: sp.Expr) -> sp.Expr:
    candidates = [expr, sp.together(expr)]
    try:
        if sp.count_ops(expr) < 200:
            candidates.append(sp.factor(sp.together(expr)))
            candidates.append(sp.simplify(expr))
    except (sp.PolynomialError, NotImplementedError, ValueError):
        pass
    return min(candidates, key=lambda e: (sp.count_ops(e), len(str(e))))


def _rename(
    expr: sp.Expr, constants: list[sp.Symbol], taken: set[str]
) -> tuple[sp.Expr, list[sp.Symbol]]:
    prefix = next(
        p
        for p in ("C", "K", "A", "B", "D")
        if not any(n.startswith(f"{p}_") for n in taken) and p not in taken
    )
    fresh = [sp.Symbol(f"{prefix}_{i}") for i in range(1, len(constants) + 1)]
    return expr.xreplace(dict(zip(constants, fresh, strict=True))), fresh


# --- verification -----------------------------------------------------------------------------------------------
def _mp(value: sp.Expr) -> mpmath.mpc | None:
    number = sp.N(value, DPS)
    if not number.is_number or number.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    re_part, im_part = number.as_real_imag()
    try:
        with mpmath.workdps(DPS):
            return mpmath.mpc(
                mpmath.mpf(sp.Float(re_part, DPS)._mpf_), mpmath.mpf(sp.Float(im_part, DPS)._mpf_)
            )
    except (TypeError, ValueError, AttributeError):
        return None


def _respects(symbol: sp.Symbol, value: sp.Expr) -> bool:
    if not value.is_number or value.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return False
    for flag in (
        "positive",
        "negative",
        "nonnegative",
        "nonpositive",
        "real",
        "integer",
        "nonzero",
    ):
        if getattr(symbol, f"is_{flag}") and getattr(value, f"is_{flag}") is not True:
            return False
    return True


def _draw(symbol: sp.Symbol, rng: random.Random, index_symbol: bool) -> sp.Expr:
    sign = -1 if symbol.is_negative or symbol.is_nonpositive else 1
    if symbol.is_integer or index_symbol:
        return sp.Integer(sign * rng.randint(3, 12))
    magnitude = sp.Rational(rng.randint(1, 60), rng.randint(7, 37))
    if symbol.is_positive or symbol.is_nonnegative or symbol.is_negative or symbol.is_nonpositive:
        return sign * magnitude
    if symbol.is_real:
        return rng.choice((-1, 1)) * magnitude
    return magnitude * rng.choice((-1, 1)) + sp.I * sp.Rational(
        rng.randint(-40, 40), rng.randint(7, 37)
    )


def _samples(
    problem: _Problem, candidate: sp.Expr, nonzero: list[sp.Expr], seed: int
) -> list[dict[sp.Symbol, sp.Expr]]:
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    symbols = sorted(
        (_parameters(problem) | candidate.free_symbols) - {problem.m}, key=lambda s: s.name
    )
    index_symbols = {s for i, _ in problem.conditions for s in i.free_symbols}
    out: list[dict[sp.Symbol, sp.Expr]] = []
    if not symbols:
        # nothing to vary: one sample decides a fully determined problem; a family varies its constants
        return [{} for _ in range(SAMPLES if candidate.free_symbols - {problem.m} else 1)]
    for _ in range(SAMPLE_ATTEMPTS):
        if len(out) >= SAMPLES:
            break
        values = {s: _draw(s, rng, s in index_symbols) for s in symbols}
        if any(not _respects(s, v.xreplace(values)) for s, v in problem.given):
            continue
        if any(not _respects(s, values[s]) for s in symbols):
            continue
        indices = [i.xreplace(values) for i, _ in problem.conditions]
        if any(not i.is_Integer for i in indices) or len(set(indices)) != len(indices):
            continue
        if indices and max(indices) - min(indices) + 1 > MAX_SYSTEM:
            continue
        bad = False
        for expr in nonzero:
            value = expr.xreplace(values)
            if not value.is_number or value == 0 or value.has(sp.zoo, sp.nan):
                bad = True
                break
            number = _mp(value)
            if number is None or abs(number) < mpmath.mpf(10) ** -20:
                bad = True
                break
        if bad or values in out:
            continue
        out.append(values)
    return out


def _agree(a: mpmath.mpc, b: mpmath.mpc) -> bool:
    scale = max(mpmath.mpf(1), abs(a), abs(b))
    return bool(abs(a - b) <= REL_TOL * scale)


def _symbolic_zero(expr: sp.Expr) -> bool | None:
    """True if the expression simplifies to 0; None when not shown (never a refutation)."""
    try:
        if sp.count_ops(expr) > SYMBOLIC_MAX_OPS:
            return None
        simplified = sp.simplify(expr)
        if simplified == 0:
            return True
        simplified = sp.simplify(sp.expand(sp.powsimp(sp.expand_power_base(simplified))))
        if simplified == 0:
            return True
        if expr.has(sp.factorial, sp.gamma, sp.RisingFactorial, sp.FallingFactorial, sp.binomial):
            return True if sp.simplify(sp.gammasimp(sp.expand_func(expr))) == 0 else None
        return None
    except (sp.PolynomialError, NotImplementedError, ValueError, TypeError, RecursionError):
        return None


def _without_index(expr: sp.Expr, m: sp.Symbol) -> sp.Expr:
    """The factors of a polynomial coefficient that do not contain the index (a parameter factor)."""
    out = sp.Integer(1)
    for factor, power in sp.factor_list(expr)[1]:
        if m not in factor.free_symbols:
            out *= factor**power
    return out


def verify_candidate(
    problem: _Problem,
    candidate: sp.Expr,
    constants: list[sp.Symbol],
    nonzero: list[sp.Expr],
    *,
    seed: int = 20261206,
    valid_from: int | None = None,
    start: int | None = None,
) -> RecurrenceChecks:
    """Check `y(m) = candidate` against the recurrence and the user's conditions, without the route that
    proposed it. Numerical leg (deciding): iterate the recurrence (or solve its linear system on the window) at
    sampled parameters, indices first..first+30, in exact rationals when every value is one (coefficients that
    depend on the index) and otherwise at 80 digits. Symbolic leg: residuals simplified (reported).

    `valid_from` (a closed form that holds from that index on, the earlier values being the conditions) and
    `start` (the first index of a family with no conditions) are set only by the solver, never by a caller that
    wants the form checked from the first condition."""
    with mpmath.workdps(DPS):
        return _verify(problem, candidate, constants, nonzero, seed, valid_from, start)


class _Inexact(Exception):
    """A value of this sample is not a rational number: redo the sample at 80 digits."""


def _exact(value: sp.Expr) -> Fraction:
    if not value.is_Rational:
        raise _Inexact
    return Fraction(int(value.p), int(value.q))


@dataclass
class _Sample:
    skipped: bool = False
    checked: int = 0
    agreed: int = 0
    independent: bool = True
    method: Literal["iteration", "boundary_system", "family_iteration"] | None = None
    first: int | None = None


def _one_sample(
    problem: _Problem,
    candidate: sp.Expr,
    constants: list[sp.Symbol],
    values: dict[sp.Symbol, sp.Expr],
    point: dict[sp.Symbol, sp.Expr],
    full: bool,
    exact: bool,
    valid_from: int | None,
    start: int | None,
) -> _Sample:
    m = problem.m
    out = _Sample()
    low, high = problem.low, problem.high

    def num(value: sp.Expr) -> Any:
        value = sp.sympify(value)
        return _exact(value) if exact else _mp(value)

    def equal(a: Any, b: Any) -> bool:
        return bool(a == b) if exact else _agree(a, b)

    constant = (
        {k: num(c.xreplace(values)) for k, c in problem.coeffs.items()}
        if not problem.variable
        else {}
    )

    def cf(k: int, j: int) -> Any:
        if not problem.variable:
            return constant[k]
        return num(problem.coeffs[k].xreplace({**values, m: j}))

    def h(j: int) -> Any:
        return num(problem.rhs.xreplace({**values, m: j}))

    def f(j: int) -> Any:
        return num(candidate.xreplace({**point, m: j}))

    if not problem.variable and any(v is None for v in constant.values()):
        out.skipped = True
        return out
    conds = [(int(i.xreplace(values)), num(v.xreplace(values))) for i, v in problem.conditions]
    if any(v is None for _, v in conds):
        out.skipped = True
        return out
    known: dict[int, Any] = {}
    first = min((k for k, _ in conds), default=start or 0)
    compare_from = first
    consecutive = _consecutive([k for k, _ in conds])
    if full:
        out.method = "iteration" if consecutive else "boundary_system"
        if exact and not consecutive:
            raise _Inexact  # a linear system is solved at 80 digits
        if consecutive:
            known = dict(conds)
        else:
            last = max(max(k for k, _ in conds), first + problem.order - 1)
            size = last - first + 1
            rows: list[list[Any]] = []
            rhs: list[Any] = []
            for j in range(first - low, last - high + 1):
                hj = h(j)
                if hj is None:
                    out.skipped = True
                    return out
                row = [mpmath.mpc(0)] * size
                for k in problem.coeffs:
                    ckj = cf(k, j)
                    if ckj is None:
                        out.skipped = True
                        return out
                    row[j + k - first] += ckj
                rows.append(row)
                rhs.append(hj)
            for k, v in conds:
                row = [mpmath.mpc(0)] * size
                row[k - first] = mpmath.mpc(1)
                rows.append(row)
                rhs.append(v)
            if len(rows) != size:
                out.skipped = True
                return out
            try:
                solved = mpmath.lu_solve(mpmath.matrix(rows), mpmath.matrix(rhs))
            except ZeroDivisionError:
                out.skipped = True
                return out
            known = {first + i: solved[i] for i in range(size)}
    else:
        out.method = "family_iteration"
        for j in range(first, first + problem.order):
            value = f(j)
            if value is None:
                break
            known[j] = value
        if len(known) != problem.order:
            out.skipped = True
            return out
        compare_from = first + problem.order
        if constants:
            # the constants are independent: the order x k matrix of dF/dC_j at the first values has rank k
            # (its Gram determinant is nonzero); for k = order this is the Casoratian
            casoratian = mpmath.matrix(
                [
                    [
                        _mp(candidate.diff(c).xreplace({**point, m: first + i})) or 0
                        for c in constants
                    ]
                    for i in range(problem.order)
                ]
            )
            gram = casoratian.H * casoratian
            if abs(mpmath.det(gram)) < mpmath.mpf(10) ** -30:
                out.independent = False
        # the conditions the user gave, at this sample
        for k, v in conds:
            fk = f(k)
            out.checked += 1
            if fk is not None and equal(fk, v):
                out.agreed += 1
    # forward iteration to the end of the window
    for j in range(max(known) + 1, first + WINDOW + 1):
        base = j - high
        hj = h(base)
        lead = cf(high, base)
        if hj is None or lead is None or lead == 0:  # never divide by zero: this sample is not used
            out.skipped = True
            return out
        terms = [cf(k, base) for k in problem.coeffs if k != high]
        if any(t is None for t in terms):
            out.skipped = True
            return out
        acc = hj - sum(
            t * known[base + k]
            for t, k in zip(terms, (k for k in problem.coeffs if k != high), strict=True)
        )
        known[j] = acc / lead
    for j in range(max(compare_from, valid_from or compare_from), first + WINDOW + 1):
        fj = f(j)
        out.checked += 1
        if fj is not None and equal(fj, known[j]):
            out.agreed += 1
    out.first = first
    return out


def _verify(
    problem: _Problem,
    candidate: sp.Expr,
    constants: list[sp.Symbol],
    nonzero: list[sp.Expr],
    seed: int,
    valid_from: int | None,
    start: int | None,
) -> RecurrenceChecks:
    m = problem.m
    checks = RecurrenceChecks()
    verification = Verification()
    checks.iteration = verification
    full = not constants and len(problem.conditions) == problem.order
    leading = problem.coeffs[problem.high]
    trailing = problem.coeffs[problem.low]
    if problem.variable:  # the factors in the index are checked per index, not sampled
        leading, trailing = _without_index(leading, m), _without_index(trailing, m)
    samples = _samples(problem, candidate, [leading, trailing, *nonzero], seed)
    rng = random.Random(seed + 1)  # noqa: S311 - deterministic sampling, not cryptographic
    used = 0
    independent = True
    for values in samples:
        cvals = {
            c: sp.Rational(rng.randint(-30, 30), rng.randint(1, 13)) + sp.Rational(1, 7)
            for c in constants
        }
        point = {**values, **cvals}
        result: _Sample | None = None
        for exact in (True, False) if problem.variable else (False,):
            try:
                result = _one_sample(
                    problem, candidate, constants, values, point, full, exact, valid_from, start
                )
            except _Inexact:
                continue
            break
        if result is None or result.skipped:
            verification.numeric_points_skipped += 1
            continue
        verification.numeric_points_checked += result.checked
        verification.numeric_points_agreed += result.agreed
        independent = independent and result.independent
        checks.method = result.method
        used += 1
        checks.first_index = result.first
    checks.samples = used
    if constants:
        checks.independent_constants = independent and used > 0
    needed = MIN_SAMPLES if len(samples) != 1 else 1
    verification.passed = (
        used >= needed
        and verification.numeric_points_checked > 0
        and verification.numeric_points_agreed == verification.numeric_points_checked
        and (not constants or independent)
    )
    # symbolic legs, reported apart
    residual = (
        sum(c * candidate.xreplace({m: m + k}) for k, c in problem.coeffs.items()) - problem.rhs
    )
    checks.symbolic_recurrence = _symbolic_zero(residual)
    if problem.conditions and not valid_from:
        results = [_symbolic_zero(candidate.xreplace({m: i}) - v) for i, v in problem.conditions]
        checks.symbolic_conditions = True if all(r is True for r in results) else None
    verification.symbolic_zero = bool(
        checks.symbolic_recurrence
        and (not problem.conditions or (checks.symbolic_conditions and not valid_from))
    )
    if used < needed:
        checks.note = "too few parameter samples respected the assumptions and restrictions"
    return checks


def _consecutive(indices: list[int]) -> bool:
    ordered = sorted(indices)
    return all(b - a == 1 for a, b in itertools.pairwise(ordered))


# --- the operation ----------------------------------------------------------------------------------------------
@dataclass
class _Solved:
    kind: Kind
    result: sp.Expr
    constants: list[sp.Symbol]
    restrictions: list[str]
    complete: bool
    checks: RecurrenceChecks
    relations: list[tuple[sp.Symbol, sp.Expr]]  # where the form does not apply (special cases)
    valid_from: int | None = (
        None  # coefficients that depend on the index: the closed form holds from here on
    )
    late: bool = False  # it starts after the first condition, whose earlier values are the user's


def _solve(problem: _Problem, taken: set[str], roots: dict[sp.Expr, int] | None) -> _Solved:
    variable = problem.variable
    plan = _plan(problem) if variable else None
    general, constants = _propose(problem)
    fitted, remaining, late = _fit(problem, general, constants)
    result = _tidy(fitted)
    result, fresh = _rename(result, remaining, taken)
    kind: Kind = "family" if fresh else "particular"

    restrictions: list[str] = []
    complete = roots is not None or variable
    nonzero: list[sp.Expr] = []
    relations: list[tuple[sp.Symbol, sp.Expr]] = []
    index_symbols = {s for i, _ in problem.conditions for s in i.free_symbols}

    def add(text: str) -> None:
        if text not in restrictions:
            restrictions.append(text)

    for c in (problem.coeffs[problem.high], problem.coeffs[problem.low]):
        if c.is_zero is not False:
            for factor in _factors(c):
                if factor.is_zero is False or problem.m in factor.free_symbols:
                    continue
                nonzero.append(factor)
                for text in _nonzero_text(factor):
                    add(text)
    if roots is not None:
        distinct = list(roots)
        for a_index, a in enumerate(distinct):
            for b in distinct[a_index + 1 :]:
                difference = sp.cancel(sp.together(a - b))
                if not difference.free_symbols:
                    continue
                nonzero.append(difference)
                found = _relations_from(difference, problem, index_symbols)
                if found:
                    for symbol, value in found:
                        add(rf"{to_latex(symbol)} \neq {to_latex(value)}")
                        relations.append((symbol, value))
                else:
                    add(rf"{to_latex(difference)} \neq 0")
                    complete = False
    try:
        denominator = sp.fraction(sp.together(result))[1]
    except (sp.PolynomialError, ValueError):
        denominator, complete = sp.Integer(1), False
    for factor in _factors(denominator):
        if problem.m in factor.free_symbols or factor.is_zero is False:
            continue
        nonzero.append(factor)
        found = (
            _relations_from(factor, problem, index_symbols)
            if factor.is_polynomial(*factor.free_symbols)
            else []
        )
        if found:
            for symbol, value in found:
                add(rf"{to_latex(symbol)} \neq {to_latex(value)}")
                if (symbol, value) not in relations:
                    relations.append((symbol, value))
        else:
            for text in _nonzero_text(factor):
                add(text)
    valid_from: int | None = None
    if plan is not None:
        # a factor of a coefficient that contains the index and a parameter: sampled indices where it vanishes
        # are skipped, and the restriction is stated
        for factor in plan.factors:
            add(rf"{to_latex(factor)} \neq 0")
        if problem.conditions:
            valid_from = late if late is not None else min(int(i) for i, _ in problem.conditions)
            checks = verify_candidate(problem, result, fresh, nonzero, valid_from=late)
        else:
            for valid_from in range(plan.start, plan.start + LATE_MAX + 1):
                checks = verify_candidate(problem, result, fresh, nonzero, start=valid_from)
                if checks.iteration is not None and checks.iteration.passed:
                    break
        add(rf"{to_latex(problem.m)} \geq {valid_from}")
    else:
        checks = verify_candidate(problem, result, fresh, nonzero)
    late_start = bool(problem.conditions) and late is not None
    return _Solved(
        kind, result, fresh, restrictions, complete, checks, relations, valid_from, late_start
    )


def _statement(problem: _Problem, result: sp.Expr) -> str:
    return f"{to_latex(problem.base[problem.m])} = {to_latex(result)}"


def _equation_latex(problem: _Problem) -> str:
    left = sum(c * problem.term(k) for k, c in sorted(problem.coeffs.items(), reverse=True))
    return f"{to_latex(left)} = {to_latex(problem.rhs)}"


def _message(solved: _Solved) -> str:
    checks = solved.checks
    v = checks.iteration or Verification()
    how = {
        "iteration": "iterating the recurrence from the conditions",
        "boundary_system": "solving the recurrence with the conditions as a linear system, then iterating on,",
        "family_iteration": "iterating the recurrence from the formula's first values with sampled constants",
        None: "iteration",
    }[checks.method]
    proof = (
        "and proved symbolically (the residual and the conditions simplify to 0)"
        if v.symbolic_zero
        else "(numerical evidence: the symbolic residual was not shown to be 0)"
    )
    where = (
        f" Valid from index {solved.valid_from} on"
        + ("; earlier values are the given conditions." if solved.late else ".")
        if solved.valid_from is not None
        else ""
    )
    return (
        f"Checked by {how} at {checks.samples} parameter sample(s): {v.numeric_points_agreed} of "
        f"{v.numeric_points_checked} values agreeing to 40 digits (exactly, for rational values), "
        f"{proof}.{where}"
    )


def _read(inp: RecurrenceInput, limits: Limits) -> tuple[_Problem, RecurrenceReport, set[str]]:
    """The recurrence, the user's relations and conditions, read; the report filled with what was read."""
    sequence = _name(inp.sequence, "sequence")
    index = _name(inp.index, "index")
    if sequence == index:
        raise _unreadable(
            "The sequence and the index need different names.",
            InputCode.SEQUENCE_TERM_UNREADABLE,
            "index",
            [index],
        )
    reader = _Reader(sequence, index, _index_assumptions(inp, index), limits)
    report = RecurrenceReport(status=Status.OK, sequence=sequence, index=index)
    left_text, right_text = _equation(inp.equation, "equation", InputCode.SEQUENCE_TERM_UNREADABLE)
    left, right = reader.read(left_text, "equation"), reader.read(right_text, "equation")
    bare = (left - right).xreplace({t: 0 for t in (left - right).atoms(sp.Indexed)})
    if sequence in {s.name for s in bare.free_symbols}:
        raise _unreadable(
            f"Write every term of {sequence} with its index ({sequence}_{{{index}}}).",
            InputCode.SEQUENCE_TERM_UNREADABLE,
            "equation",
            [sequence],
        )
    m = next(
        (s for s in (left - right).free_symbols if s.name == index),
        sp.Symbol(index, **{a: True for a in _index_assumptions(inp, index)[index]}),
    )
    report.equation_latex = f"{to_latex(left)} = {to_latex(right)}"
    given = _relations(reader, inp.given, m)
    report.given_latex = [f"{to_latex(s)} = {to_latex(v)}" for s, v in given]
    replace = dict(given)
    if any(m == s for s in replace):
        raise _unreadable(
            "The index cannot be given a value.",
            InputCode.CONDITION_UNREADABLE,
            "given",
            [index],
        )
    expr = (left - right).xreplace(replace)
    coeffs, rhs, cleared = _build(expr, sequence, m)
    base = next(iter(expr.atoms(sp.IndexedBase)))
    conditions = _read_conditions(reader, inp.conditions, sequence, m, replace)
    problem = _Problem(base, m, coeffs, rhs, conditions, given, cleared)
    report.order = problem.order
    report.homogeneous = rhs == 0
    report.recurrence_latex = _equation_latex(problem)
    report.conditions_latex = [f"{to_latex(base[i])} = {to_latex(v)}" for i, v in conditions]
    taken = {s.name for s in expr.free_symbols} | {
        s.name for _, v in conditions for s in v.free_symbols
    }
    return problem, report, taken


def problem_of(inp: RecurrenceInput, limits: Limits | None = None) -> _Problem:
    """The problem as read (for checking a candidate with `verify_candidate`); raises `RecurrenceError`."""
    return _read(inp, limits or Limits())[0]


def solve_recurrence(inp: RecurrenceInput, limits: Limits | None = None) -> RecurrenceReport:
    limits = limits or Limits()
    try:
        problem, report, taken = _read(inp, limits)
        conditions = problem.conditions
        if len(conditions) > problem.order:
            raise _unsupported(
                "too_many_conditions",
                f"An order-{problem.order} recurrence takes at most {problem.order} conditions; "
                f"{len(conditions)} were given. Ask the user which ones hold.",
            )
        roots: dict[sp.Expr, int] | None = None
        if problem.variable:
            report.convention = CONVENTION + VARIABLE_CONVENTION
        else:
            chi, _x, roots = _characteristic(problem)
            report.characteristic_latex = f"{to_latex(chi)} = 0"
        if roots is not None:
            report.roots_latex = [
                to_latex(r)
                for r, k in sorted(roots.items(), key=lambda t: sp.default_sort_key(t[0]))
                for _ in range(k)
            ]
        solved = _solve(problem, taken, roots)
        report.restrictions_latex = solved.restrictions
        report.restrictions_complete = solved.complete
        report.checks = solved.checks
        report.verification = solved.checks.iteration
        report.valid_from = solved.valid_from
        if report.verification is None or not report.verification.passed:
            report.status = Status.NOT_VERIFIED
            report.reason = (
                "sampling_failed" if solved.checks.samples < MIN_SAMPLES else "not_verified"
            )
            report.message = (
                "The proposed closed form did not pass the independent check (iterating the recurrence at "
                "sampled parameters); nothing is shown. " + (solved.checks.note or "")
            ).strip()
            return report
        report.kind = solved.kind
        report.constants = [to_latex(c) for c in solved.constants]
        report.result_latex = _statement(problem, solved.result)
        report.message = _message(solved)
        for symbol, value in solved.relations[:MAX_SPECIAL_CASES]:
            report.special_cases.append(_special(problem, symbol, value, taken))
        return report
    except RecurrenceError as error:
        return RecurrenceReport(
            status=error.status,
            reason=error.reason,
            message=error.message,
            diagnostic=error.diagnostic,
            sequence=inp.sequence,
            index=inp.index,
        )
    except UnsupportedInput as exc:
        return RecurrenceReport(status=Status.UNSUPPORTED, message=str(exc))
    except LimitError as exc:
        return RecurrenceReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except ParseError as exc:
        return RecurrenceReport(
            status=Status.PARSE_ERROR, message=str(exc), diagnostic=exc.diagnostic("equation")
        )
    except MinervaMathError as exc:
        return RecurrenceReport(status=Status.PARSE_ERROR, message=str(exc))


def _special(problem: _Problem, symbol: sp.Symbol, value: sp.Expr, taken: set[str]) -> SpecialCase:
    relation = f"{to_latex(symbol)} = {to_latex(value)}"
    case = SpecialCase(relation_latex=relation, status=Status.OK)
    try:
        sub = problem.substituted(symbol, value)
        if not sub.coeffs or sub.order == 0:
            raise _unsupported("not_a_recurrence", "At this relation the recurrence degenerates.")
        if sub.order != problem.order:
            raise _unsupported(
                "not_a_recurrence",
                "At this relation the order of the recurrence drops; it is not solved here.",
            )
        roots = None if sub.variable else _characteristic(sub)[2]
        solved = _solve(sub, taken, roots)
        case.checks = solved.checks
        case.verification = solved.checks.iteration
        if case.verification is None or not case.verification.passed:
            case.status = Status.NOT_VERIFIED
            case.reason = "not_verified"
            case.message = (
                "The proposed closed form for this case did not pass the check; nothing is shown."
            )
            return case
        case.kind = solved.kind
        case.constants = [to_latex(c) for c in solved.constants]
        case.result_latex = _statement(sub, solved.result)
        case.restrictions_latex = solved.restrictions
        case.message = _message(solved)
    except RecurrenceError as error:
        case.status, case.reason, case.message = error.status, error.reason, error.message
    return case


def op_solve_recurrence(payload: dict[str, Any]) -> dict[str, Any]:
    report = solve_recurrence(RecurrenceInput(**payload["input"]), Limits(**payload["limits"]))
    return report.model_dump(mode="json")
