"""Simultaneous conditions: several equations for several unknowns (operation `solve_conditions`).

Polynomial (rational) systems in up to five unknowns, parameters allowed. SymPy only proposes. Every solution shown
is substituted back into the user's equations (60-digit evaluation at generic parameter values; an exact zero is
reported apart). Completeness is a separate statement, never assumed:

- linear systems: a Gauss-Jordan elimination of this module (not the proposer) gives the rank and the free unknowns;
  an inconsistent system comes with a certificate, a combination of the equations equal to a nonzero constant;
- nonlinear systems with finitely many solutions: the number of distinct complex solutions is the dimension of the
  quotient by the radical of the ideal (Groebner basis, minimal polynomial of each unknown, Seidenberg's lemma);
  "all solutions" is said only if the verified solutions reach that number;
- otherwise (infinitely many) each equation is split into its irreducible factors and every choice of one factor per
  equation is solved, so a family such as x = 0 is not lost; points on a listed family are not listed again. The
  solutions are verified but others may exist, and the card says so.

Side conditions (inequalities, `real`, `positive`) filter verified solutions; the rejected ones are shown.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from typing import Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from .claims import split_equation
from .errors import MinervaMathError, diagnostic_of
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status
from .notation.models import InputDiagnostic
from .notation.names import read_command_name
from .textparse import parse_text

MAX_UNKNOWNS = 5
MAX_EQUATIONS = 8
MAX_PARAMETERS = 6
MAX_BEZOUT = 64
MAX_CANDIDATES = 20_000
MAX_SOLUTIONS = 24
MAX_BRANCHES = 64
MAX_LATEX = 300
DIGITS = 60
TOLERANCE = sp.Float("1e-40", DIGITS)


class SolveConditionsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    equations: list[str] = Field(
        min_length=1,
        max_length=MAX_EQUATIONS,
        description="The user's conditions, one equation each with a single `=`, in LaTeX. "
        "Write integrals and limits already evaluated (check them with the calculus tools first).",
    )
    unknowns: list[str] = Field(
        min_length=1,
        max_length=MAX_UNKNOWNS,
        description="The names to solve for, e.g. ['a', 'b', 'c']. Every other symbol is a parameter.",
    )
    side_conditions: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Inequalities the user stated on the solutions, e.g. 'a > 0', 'x \\neq y'.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Properties the user stated: real, positive, negative, nonnegative, nonzero, integer.",
    )
    # hidden from the model: plain text sent as LaTeX is re-run with the text parser (agent/recovery.py)
    format: SkipJsonSchema[Literal["latex", "text"]] = "latex"


class _Refusal(Exception):
    def __init__(
        self, status: Status, message: str, diagnostic: InputDiagnostic | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.diagnostic = diagnostic


Solution = dict[sp.Symbol, sp.Expr]

_RELATION = re.compile(r"(<=|>=|!=|<|>|≤|≥|≠|\\leq|\\geq|\\le|\\ge|\\neq|\\ne)(?![a-zA-Z])")
_OPERATORS = {
    "<=": "\\leq", "≤": "\\leq", "\\le": "\\leq", "\\leq": "\\leq",
    ">=": "\\geq", "≥": "\\geq", "\\ge": "\\geq", "\\geq": "\\geq",
    "!=": "\\neq", "≠": "\\neq", "\\ne": "\\neq", "\\neq": "\\neq",
    "<": "<", ">": ">",
}  # fmt: skip
_FILTERS = {"real", "positive", "negative", "nonnegative", "nonzero", "integer"}


class _Condition:
    """One side condition `lhs op 0` on the solutions."""

    def __init__(self, difference: sp.Expr, operator: str, text: str) -> None:
        self.difference = difference
        self.operator = operator
        self.latex = text


class _System:
    def __init__(self, args: SolveConditionsInput) -> None:
        names = [read_command_name(n) or n.strip() for n in args.unknowns]
        if len(set(names)) != len(names):
            raise _Refusal(Status.PARSE_ERROR, "an unknown is named twice")
        bad = {k: v for k, v in args.assumptions.items() if not set(v) <= _FILTERS}
        if bad:
            raise _Refusal(
                Status.UNSUPPORTED, f"assumptions are limited to {', '.join(sorted(_FILTERS))}"
            )
        parser = parse_latex if args.format == "latex" else parse_text
        parameters_only = {k: v for k, v in args.assumptions.items() if k not in names}
        limits = Limits()

        def read(text: str, divisors: list[sp.Expr]) -> sp.Expr:
            try:
                return parser(text, parameters_only, limits, divisors)
            except MinervaMathError as exc:
                raise _Refusal(
                    Status.PARSE_ERROR, f"{text[:60]!r}: {exc}", diagnostic_of(exc, "equations")
                ) from exc

        self.expressions: list[sp.Expr] = []
        self.equations_latex: list[str] = []
        self.divisors: list[sp.Expr] = []
        for text in args.equations:
            sides = split_equation(text)
            if sides is None or len(sides) != 2:
                raise _Refusal(
                    Status.PARSE_ERROR,
                    f"each condition is one equation `left = right`: {text[:60]!r}",
                )
            lhs, rhs = (read(s, self.divisors) for s in sides)
            self.expressions.append(lhs - rhs)
            self.equations_latex.append(f"{to_latex(lhs)} = {to_latex(rhs)}")
        sides_read: list[_Condition] = []
        for text in args.side_conditions:
            parts = _RELATION.split(text.strip())
            if len(parts) != 3:
                raise _Refusal(
                    Status.PARSE_ERROR, f"a side condition is one inequality: {text[:60]!r}"
                )
            lhs, rhs = (read(s, self.divisors) for s in (parts[0], parts[2]))
            op = _OPERATORS[parts[1]]
            sides_read.append(_Condition(lhs - rhs, op, f"{to_latex(lhs)} {op} {to_latex(rhs)}"))
        self.conditions = sides_read
        symbols = set().union(*[e.free_symbols for e in [*self.expressions, *self.divisors]])
        by_name = {s.name: s for s in symbols}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise _Refusal(
                Status.PARSE_ERROR,
                f"these unknowns occur in no equation: {', '.join(missing)[:60]}",
            )
        self.unknowns: list[sp.Symbol] = [by_name[n] for n in names]
        extra = set().union(set(), *[c.difference.free_symbols for c in sides_read])
        self.parameters = sorted((symbols | extra) - set(self.unknowns), key=lambda s: s.name)
        if len(self.parameters) > MAX_PARAMETERS:
            raise _Refusal(Status.RESOURCE_LIMIT, f"at most {MAX_PARAMETERS} parameters")
        for symbol in self.unknowns:
            for prop in args.assumptions.get(symbol.name, []):
                if prop == "integer":
                    self.conditions.append(
                        _Condition(symbol, "integer", f"{to_latex(symbol)} \\in \\mathbb{{Z}}")
                    )
                    continue
                op = {
                    "real": "real",
                    "positive": ">",
                    "negative": "<",
                    "nonnegative": "\\geq",
                    "nonzero": "\\neq",
                }[prop]
                text = (
                    f"{to_latex(symbol)} \\in \\mathbb{{R}}"
                    if op == "real"
                    else f"{to_latex(symbol)} {op} 0"
                )
                self.conditions.append(_Condition(symbol, op, text))

        self.numerators: list[sp.Expr] = []
        for expr in self.expressions:
            numerator, denominator = sp.fraction(sp.together(expr))
            numerator = sp.expand(numerator)
            if not numerator.is_polynomial(*self.unknowns) or not denominator.is_polynomial(
                *self.unknowns
            ):
                raise _Refusal(
                    Status.UNSUPPORTED,
                    "The conditions are not polynomial (or rational) in the unknowns (a sine, exponential, logarithm "
                    "or root of an unknown occurs). State a substitution as a new unknown with its own polynomial "
                    "relation (for example s and c with s^2 + c^2 = 1, or u = e^x as u) and ask again.",
                )
            self.numerators.append(numerator)
            if denominator.free_symbols:
                self.divisors.append(denominator)
        self.sample = self._sample(args.assumptions)

    def _sample(self, assumptions: dict[str, list[str]]) -> dict[sp.Symbol, sp.Rational]:
        """Generic values of the parameters, respecting their stated signs."""
        values = [
            sp.Rational(n, d)
            for n, d in ((17, 7), (29, 11), (41, 13), (53, 17), (67, 19), (79, 23))
        ]
        out: dict[sp.Symbol, sp.Rational] = {}
        for i, symbol in enumerate(self.parameters):
            value = values[i]
            props = assumptions.get(symbol.name, [])
            if "integer" in props:
                value = sp.Integer(5 + 2 * i)
            if "negative" in props:
                value = -value
            out[symbol] = value
        return out


def _is_zero(expr: sp.Expr) -> bool:
    """Exact zero only: True is a symbolic zero, False means "not shown"."""
    if expr == 0:
        return True
    if expr.count_ops() > 2000:
        return False
    return bool(sp.simplify(sp.radsimp(sp.together(expr))) == 0)


def _value(expr: sp.Expr) -> mpmath.mpc | None:
    number = sp.N(expr, DIGITS, maxn=400)
    if not number.is_number or number.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return None
    re_part, im_part = number.as_real_imag()
    return mpmath.mpc(str(re_part), str(im_part))


def _numeric_zero(expr: sp.Expr, point: dict[sp.Symbol, sp.Expr]) -> bool:
    """|expr| is zero against the size of its terms, at 60 digits."""
    with mpmath.workdps(DIGITS):
        value = _value(expr.xreplace(point))
        if value is None:
            return False
        scale = mpmath.mpf(1)
        for term in sp.Add.make_args(expr):
            size = _value(term.xreplace(point))
            scale = max(scale, abs(size) if size is not None else scale)
        return bool(abs(value) <= mpmath.mpf("1e-40") * scale)


def _point(system: _System, solution: Solution, free: list[sp.Symbol]) -> dict[sp.Symbol, sp.Expr]:
    """A numeric point: sampled parameters and free unknowns, the solution evaluated there."""
    base: dict[sp.Symbol, sp.Expr] = dict(system.sample)
    for i, symbol in enumerate(free):
        base[symbol] = sp.Rational(101 + 6 * i, 31)
    point = dict(base)
    for symbol, value in solution.items():
        point[symbol] = sp.N(value.xreplace(base), DIGITS + 20, maxn=500)
    return point


def _verify(system: _System, solution: Solution, free: list[sp.Symbol]) -> tuple[bool, bool, bool]:
    """(numerically satisfied, exact zero too, excluded because a denominator vanishes)."""
    point = _point(system, solution, free)
    for divisor in system.divisors:
        if _numeric_zero(divisor, point):
            return True, False, True
    if not all(_numeric_zero(e, point) for e in system.numerators):
        return False, False, False
    exact = all(_is_zero(e.xreplace(solution)) for e in system.numerators)
    return True, exact, False


# ------------------------------------------------------------------------------------------- linear systems


def _eliminate(
    rows: list[list[sp.Expr]], n: int
) -> tuple[list[list[sp.Expr]], list[int], list[sp.Expr]]:
    """Gauss-Jordan on the augmented matrix; returns (matrix, pivot columns, pivots that depend on parameters)."""
    m = [list(r) for r in rows]
    pivots: list[int] = []
    conditional: list[sp.Expr] = []
    at = 0
    for column in range(n):
        candidates = [i for i in range(at, len(m)) if not _is_zero(m[i][column])]
        if not candidates:
            continue
        best = min(
            candidates, key=lambda i: (bool(m[i][column].free_symbols), m[i][column].count_ops())
        )
        m[at], m[best] = m[best], m[at]
        pivot = m[at][column]
        if pivot.free_symbols:
            conditional.append(sp.factor(sp.fraction(sp.together(pivot))[0]))
        m[at] = [sp.cancel(sp.together(v / pivot)) for v in m[at]]
        for i in range(len(m)):
            if i != at and not _is_zero(m[i][column]):
                factor = m[i][column]
                m[i] = [
                    sp.cancel(sp.together(a - factor * b)) for a, b in zip(m[i], m[at], strict=True)
                ]
        pivots.append(column)
        at += 1
        if at == len(m):
            break
    return m, pivots, conditional


class _Found:
    def __init__(self) -> None:
        self.solutions: list[Solution] = []
        self.free: list[sp.Symbol] = []
        self.complete: str | None = None  # the sentence that establishes completeness, or None
        self.unsolved = False  # a factor branch has no explicit solution, so it is not listed
        self.total: int | None = None
        self.none_exist: str | None = None
        self.certificate: list[FieldToolRow] = []
        self.restrictions: list[sp.Expr] = []
        self.numerical = False
        self.checks: list[FieldToolCheck] = []


def _linear(system: _System) -> _Found:
    found = _Found()
    unknowns = system.unknowns
    n = len(unknowns)
    a = [[sp.cancel(e.diff(x)) for x in unknowns] for e in system.numerators]
    b = [sp.cancel(-e.xreplace(dict.fromkeys(unknowns, sp.S.Zero))) for e in system.numerators]
    reduced, pivots, conditional = _eliminate(
        [[*row, rhs] for row, rhs in zip(a, b, strict=True)], n
    )
    inconsistent = any(not _is_zero(row[n]) for row in reduced[len(pivots) :])
    found.restrictions = [p for p in conditional if p.free_symbols]
    if inconsistent:
        for y in sp.Matrix(a).T.nullspace(simplify=True):
            combination = sp.cancel(sum(y[i] * b[i] for i in range(len(b))))
            if not _is_zero(combination):
                left = sp.expand(sum(y[i] * system.numerators[i] for i in range(len(b))))
                ok = not left.free_symbols & set(unknowns) and _is_zero(
                    sp.together(left + combination)
                )
                found.checks.append(
                    FieldToolCheck(
                        name="the certificate combination has no unknown and is a nonzero constant",
                        passed=ok,
                    )
                )
                found.certificate = [
                    FieldToolRow(
                        label="Certificate of inconsistency",
                        latex=" + ".join(
                            f"\\left({to_latex(sp.cancel(y[i]))}\\right) E_{{{i + 1}}}"
                            for i in range(len(b))
                            if not _is_zero(y[i])
                        )
                        + f" = {to_latex(sp.cancel(-combination))} \\neq 0",
                        condition="E_i is left side minus right side of equation i (denominators cleared)",
                    )
                ]
                found.none_exist = "The equations are inconsistent: the combination below of them is a nonzero constant."
                return found
        raise _Refusal(
            Status.NOT_VERIFIED,
            "the elimination finds the system inconsistent but no certificate was confirmed",
        )
    proposal = sp.linsolve((sp.Matrix(a), sp.Matrix(b)), unknowns)
    tuples = list(proposal) if isinstance(proposal, sp.FiniteSet) else []
    if len(tuples) != 1:
        raise _Refusal(Status.NOT_VERIFIED, "the proposed solution and the elimination disagree")
    values = dict(zip(unknowns, tuples[0], strict=True))
    found.free = [x for x in unknowns if values[x] == x]
    found.solutions = [
        {x: sp.factor_terms(sp.cancel(v)) for x, v in values.items() if x not in found.free}
    ]
    agree = len(found.free) == n - len(pivots) and not any(
        v.free_symbols & (set(unknowns) - set(found.free)) for v in values.values()
    )
    found.checks.append(
        FieldToolCheck(
            name="rank from a separate elimination matches the number of free unknowns",
            passed=agree,
        )
    )
    found.total = 1 if not found.free else None
    found.complete = f"Linear system of rank {len(pivots)}: " + (
        "the solution is unique."
        if not found.free
        else f"this is the whole solution set ({n - len(pivots)} free)."
    )
    return found


# ------------------------------------------------------------------------------------------- nonlinear systems


def _standard_monomials(basis: sp.GroebnerBasis, count: int, limit: int) -> int:
    """The number of monomials divisible by no leading monomial (finite for a zero-dimensional basis)."""
    leading = [p.monoms(order="grevlex")[0] for p in basis.polys]
    seen = {(0,) * count}
    queue = [(0,) * count]
    total = 0
    while queue:
        monomial = queue.pop()
        if any(all(m >= k for m, k in zip(monomial, top, strict=True)) for top in leading):
            continue
        total += 1
        if total > limit:
            raise _Refusal(Status.RESOURCE_LIMIT, "the system has too many solutions")
        for i in range(count):
            nxt = (*monomial[:i], monomial[i] + 1, *monomial[i + 1 :])
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return total


def _minimal_polynomial(
    basis: sp.GroebnerBasis, x: sp.Symbol, field: sp.polys.domains.Domain
) -> sp.Expr:
    """The polynomial of least degree in `x` that lies in the ideal, by linear algebra on normal forms."""
    forms: list[dict[tuple[int, ...], object]] = []
    for degree in range(MAX_BEZOUT + 1):
        remainder = basis.reduce(x**degree)[1]
        forms.append(dict(sp.Poly(remainder, *basis.gens, domain=field).rep.to_dict()))
        monomials = sorted(set().union(*forms))
        rows = [[form.get(m, field.zero) for form in forms] for m in monomials] or [
            [field.zero] * len(forms)
        ]
        kernel = sp.polys.matrices.DomainMatrix(rows, (len(rows), len(forms)), field).nullspace()
        if kernel.shape[0]:
            coefficients = [field.to_sympy(c) for c in kernel.to_list()[0]]
            return sum(c * x**k for k, c in enumerate(coefficients))
    raise _Refusal(Status.RESOURCE_LIMIT, "the elimination polynomial has too high a degree")


def _numeric_solutions(system: _System, eliminants: list[sp.Expr]) -> list[Solution] | None:
    """Parameter-free: roots of each unknown's own polynomial, combined and filtered by the equations."""
    with mpmath.workdps(DIGITS + 40):
        roots = []
        for x, poly in zip(system.unknowns, eliminants, strict=True):
            coefficients = [sp.N(c, DIGITS + 40) for c in sp.Poly(poly, x).all_coeffs()]
            try:
                found = mpmath.polyroots(
                    [mpmath.mpc(*map(str, c.as_real_imag())) for c in coefficients],
                    maxsteps=300,
                    extraprec=300,
                )
            except (mpmath.libmp.libhyper.NoConvergence, ZeroDivisionError):
                return None
            roots.append(found)
    if math.prod(len(r) for r in roots) > MAX_CANDIDATES:
        return None
    functions = [sp.lambdify(system.unknowns, e, modules="mpmath") for e in system.numerators]
    out: list[Solution] = []
    with mpmath.workdps(DIGITS + 40):
        for candidate in itertools.product(*roots):
            scale = 1 + max(abs(v) for v in candidate) ** 8
            if all(abs(f(*candidate)) < mpmath.mpf("1e-45") * scale for f in functions):
                out.append({x: _clean(v) for x, v in zip(system.unknowns, candidate, strict=True)})
    return out


def _clean(value: mpmath.mpc) -> sp.Expr:
    """A root as a SymPy number, with a negligible imaginary (or real) part removed."""
    re_part, im_part = mpmath.re(value), mpmath.im(value)
    tiny = mpmath.mpf("1e-50")
    out: sp.Expr = (
        sp.S.Zero
        if abs(re_part) < tiny
        else sp.Float(mpmath.nstr(re_part, DIGITS + 10), DIGITS + 10)
    )
    if abs(im_part) >= tiny:
        out = out + sp.I * sp.Float(mpmath.nstr(im_part, DIGITS + 10), DIGITS + 10)
    return out


def _exact_proposal(system: _System) -> list[Solution]:
    try:
        raw = sp.solve_poly_system(system.numerators, *system.unknowns)
    except (NotImplementedError, sp.PolynomialError, ValueError):
        return []
    out = []
    for values in raw or []:
        solution = dict(zip(system.unknowns, values, strict=True))
        if not any(v.has(sp.CRootOf) or v.count_ops() > 400 for v in solution.values()):
            out.append(solution)
    return out


def _distinct(system: _System, solutions: list[Solution], free: list[sp.Symbol]) -> list[Solution]:
    kept: list[Solution] = []
    points: list[list[mpmath.mpc]] = []
    with mpmath.workdps(DIGITS):
        for solution in solutions:
            point = _point(system, solution, free)
            values = [_value(point[x] if x in point else x.xreplace(point)) for x in solution]
            known = [v for v in values if v is not None]
            if len(known) != len(values):
                continue
            if any(
                len(other) == len(known)
                and all(
                    abs(a - b) <= mpmath.mpf("1e-50") * (1 + abs(a))
                    for a, b in zip(known, other, strict=True)
                )
                for other in points
            ):
                continue
            points.append(known)
            kept.append(solution)
    return kept


def _on_family(solution: Solution, family: Solution) -> bool:
    """Every point of `solution` satisfies the defining relations of `family` (exactly)."""
    return all(
        sp.cancel(sp.together((x - value).xreplace(solution))) == 0 for x, value in family.items()
    )


def _families(system: _System, polys: list[sp.Expr], found: _Found) -> list[Solution]:
    """Infinitely many solutions: a product vanishes where one of its factors does, so solve every choice of one
    irreducible factor per equation, and drop what lies on another solution."""
    unknowns = set(system.unknowns)
    choices: list[list[sp.Expr]] = []
    for poly in polys:
        if poly == 0:
            continue
        factors = [factor for factor, _ in sp.factor_list(poly)[1]]
        found.restrictions += [
            f for f in factors if not f.free_symbols & unknowns and f.free_symbols
        ]
        choices.append([f for f in factors if f.free_symbols & unknowns])
    if math.prod(len(c) for c in choices) > MAX_BRANCHES:
        raise _Refusal(Status.RESOURCE_LIMIT, f"the factors give more than {MAX_BRANCHES} cases")
    solutions: list[Solution] = []
    seen: set[frozenset[sp.Expr]] = set()
    for branch in itertools.product(*choices):
        if frozenset(branch) in seen:
            continue
        seen.add(frozenset(branch))
        try:
            raw = sp.solve(list(dict.fromkeys(branch)), system.unknowns, dict=True)
        except NotImplementedError:
            found.unsolved = True
            continue
        for solution in raw:
            if any(v.has(sp.CRootOf) for v in solution.values()):
                found.unsolved = True
            else:
                solutions.append(solution)
    kept: list[Solution] = []
    for solution in sorted(solutions, key=len):  # the larger families (fewer relations) first
        if not any(_on_family(solution, other) for other in kept):
            kept.append(solution)
    if len(kept) > MAX_SOLUTIONS:
        raise _Refusal(Status.RESOURCE_LIMIT, f"at most {MAX_SOLUTIONS} families are listed")
    return kept


def _nonlinear(system: _System) -> _Found:
    found = _Found()
    unknowns = system.unknowns
    if (
        math.prod(
            max(1, sp.Poly(e, *unknowns).total_degree())
            for e in system.numerators[: MAX_UNKNOWNS + 1]
        )
        > MAX_BEZOUT
    ):
        raise _Refusal(
            Status.RESOURCE_LIMIT, f"the product of the equation degrees exceeds {MAX_BEZOUT}"
        )
    constants = set().union(*[e.atoms(sp.NumberSymbol) for e in system.numerators])
    stand_in = {c: sp.Symbol(f"__c{i}") for i, c in enumerate(sorted(constants, key=str))}
    polys = [e.xreplace(stand_in) for e in system.numerators]
    if any(
        a.is_Pow and not a.exp.is_Integer and a.base.is_number
        for e in polys
        for a in sp.preorder_traversal(e)
    ) or any(e.has(sp.I) or e.atoms(sp.Function) for e in polys):
        raise _Refusal(
            Status.UNSUPPORTED,
            "A nonlinear system is solved with rational coefficients (parameters, pi and e allowed): name an irrational "
            "constant such as sqrt(2) as a parameter.",
        )
    params = [s for s in system.parameters if any(s in e.free_symbols for e in polys)] + list(
        stand_in.values()
    )
    field = sp.QQ.frac_field(*params) if params else sp.QQ
    basis = sp.groebner(polys, *unknowns, order="grevlex", domain=field)
    if list(basis.exprs) == [1]:
        second = sp.groebner(polys, *unknowns, order="lex", domain=field, method="f5b")
        found.checks.append(
            FieldToolCheck(
                name="a second Groebner algorithm also reduces the equations to 1 = 0",
                passed=list(second.exprs) == [1],
            )
        )
        found.none_exist = "The equations have no common solution (their Groebner basis is 1)" + (
            " for generic parameter values." if system.parameters else "."
        )
        return found
    if not basis.is_zero_dimensional:
        back = {v: k for k, v in stand_in.items()}
        found.solutions = [
            {x: v.xreplace(back) for x, v in solution.items()}
            for solution in _families(system, polys, found)
        ]
        found.free = [x for x in unknowns if any(x not in s for s in found.solutions)]
        if not found.solutions:
            raise _Refusal(
                Status.UNSUPPORTED,
                "The system has infinitely many solutions and no explicit family was found; add conditions or name fewer unknowns.",
            )
        return found
    eliminants = []
    for x in unknowns:
        minimal = _minimal_polynomial(basis, x, field)
        eliminants.append(sp.Poly(minimal, x, domain=field).sqf_part().as_expr())
    radical = sp.groebner([*basis.exprs, *eliminants], *unknowns, order="grevlex", domain=field)
    found.total = _standard_monomials(radical, len(unknowns), MAX_BEZOUT)
    found.solutions = _distinct(
        system, [s for s in _exact_proposal(system) if _verify(system, s, [])[0]], []
    )
    if len(found.solutions) < found.total and not system.parameters:
        back = {v: k for k, v in stand_in.items()}
        numeric = _numeric_solutions(system, [e.xreplace(back) for e in eliminants])
        if numeric is not None and len(numeric) >= len(found.solutions):
            found.solutions = numeric
            found.numerical = True
    if found.total > MAX_SOLUTIONS:
        raise _Refusal(
            Status.RESOURCE_LIMIT,
            f"the system has {found.total} solutions; at most {MAX_SOLUTIONS} are listed",
        )
    if len(found.solutions) == found.total:
        found.complete = (
            f"All {found.total} distinct complex solutions are listed (dimension of the quotient by the radical ideal)"
            + (", for generic parameter values." if system.parameters else ".")
        )
    elif not found.solutions:
        raise _Refusal(
            Status.UNSUPPORTED,
            f"There are {found.total} distinct complex solutions but they have no explicit form here; the unknown "
            f"{unknowns[-1].name} satisfies ${to_latex(eliminants[-1])} = 0$ (not otherwise checked).",
        )
    return found


# ------------------------------------------------------------------------------------------- side conditions


def _judge(system: _System, condition: _Condition, solution: Solution) -> bool | None:
    """True holds, False fails, None cannot be decided for all parameter values."""
    expr = condition.difference.xreplace(solution)
    if expr.free_symbols:
        expr = sp.cancel(sp.together(expr))
        answer = {
            ">": expr.is_positive,
            "<": expr.is_negative,
            "\\geq": expr.is_nonnegative,
            "\\leq": expr.is_nonpositive,
            "\\neq": expr.is_nonzero if expr.is_real else (False if expr == 0 else None),
            "real": expr.is_real,
            "integer": expr.is_integer,
        }[condition.operator]
        return None if answer is None else bool(answer)
    with mpmath.workdps(DIGITS):
        value = _value(expr)
        if value is None:
            return None
        tiny = mpmath.mpf("1e-40")
        zero = abs(value) <= tiny
        if condition.operator == "\\neq":
            return not zero
        if abs(mpmath.im(value)) > tiny:
            return False
        x = mpmath.re(value)
        if condition.operator == "real":
            return True
        if condition.operator == "integer":
            return bool(abs(x - mpmath.nint(x)) <= tiny)
        if zero:
            return condition.operator in ("\\geq", "\\leq")
        return bool(x > 0) if condition.operator in (">", "\\geq") else bool(x < 0)


def _nested_radical(value: sp.Expr) -> bool:
    def root(node: sp.Basic) -> bool:
        return bool(node.is_Pow and not node.exp.is_Integer)

    return value.has(sp.CRootOf) or any(
        root(node) and any(root(inner) for inner in sp.preorder_traversal(node.base))
        for node in sp.preorder_traversal(value)
    )


def _decimal(value: sp.Expr, digits: int, chop: bool = False) -> str:
    re_part, im_part = sp.N(value, digits, maxn=500, chop=chop).as_real_imag()
    text = str(re_part)
    if im_part != 0:
        text = f"{re_part} {'-' if im_part < 0 else '+'} {abs(im_part)}\\,\\mathrm{{i}}"
    return text


def _show(value: sp.Expr, numerical: bool, digits: int = 20) -> str:
    if not numerical and not value.atoms(sp.Float):
        latex = to_latex(value)
        if len(latex) <= MAX_LATEX:
            if not value.free_symbols and _nested_radical(value):
                return f"= {latex} \\approx {_decimal(value, digits, chop=True)}"
            return "= " + latex
    return "\\approx " + _decimal(value, digits)


def _values(system: _System, solution: Solution, numerical: bool, digits: int) -> list[str]:
    return [
        f"{to_latex(x)} {_show(solution[x], numerical, digits)}"
        for x in system.unknowns
        if x in solution
    ]


def _tidy(system: _System, solution: Solution, free: list[sp.Symbol]) -> Solution:
    """Cancel common factors of a parametric solution; kept only if it still satisfies the equations."""
    tidy = {x: sp.factor_terms(sp.cancel(v)) if v.free_symbols else v for x, v in solution.items()}
    if tidy == solution:
        return solution
    numeric, _, excluded = _verify(system, tidy, free)
    return tidy if numeric and not excluded else solution


def _domain(system: _System, solution: Solution) -> list[str]:
    """Where a family with free unknowns leaves the domain of the equations (a denominator vanishes)."""
    out = []
    for divisor in system.divisors:
        if divisor.xreplace(solution).free_symbols & set(system.unknowns):
            out.append(f"{to_latex(sp.factor(divisor))} \\neq 0")
    return list(dict.fromkeys(out))


def solve_conditions(args: SolveConditionsInput) -> FieldToolReport:
    started = time.monotonic()
    try:
        report = _run(args)
    except _Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    report.duration_ms = int((time.monotonic() - started) * 1000)
    return report


def _run(args: SolveConditionsInput) -> FieldToolReport:
    system = _System(args)
    unknowns = system.unknowns
    linear = all(sp.Poly(e, *unknowns).total_degree() <= 1 for e in system.numerators)
    found = _linear(system) if linear else _nonlinear(system)
    kept: list[tuple[Solution, bool, list[str]]] = []
    rejected: list[tuple[Solution, str]] = []
    all_verified = True
    all_exact = True
    for proposed in found.solutions:
        free = [x for x in unknowns if x not in proposed]
        solution = _tidy(system, proposed, free)
        numeric, exact, excluded = _verify(system, solution, free)
        if not numeric:
            all_verified = False
            continue
        if excluded:
            rejected.append((solution, "a denominator of the equations vanishes there"))
            continue
        judged = [(c, _judge(system, c, solution)) for c in system.conditions]
        failed = [c.latex for c, answer in judged if answer is False]
        if failed:
            rejected.append((solution, "fails " + ", ".join(failed)))
            continue
        all_exact = all_exact and exact
        undecided = [c.latex for c, answer in judged if answer is None]
        kept.append((solution, exact, undecided + _domain(system, solution)))
    checks = list(found.checks)
    if found.solutions:
        checks.append(
            FieldToolCheck(
                name="every listed solution satisfies every equation when substituted back (60 digits)",
                passed=all_verified,
            )
        )
    if not all(c.passed for c in checks):
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="An independent check disagreed, so nothing is shown: "
            + "; ".join(c.name for c in checks if not c.passed),
            checks=list(checks),
        )
    rows = list(found.certificate)

    def numerical(solution: Solution) -> bool:
        return found.numerical or any(v.atoms(sp.Float) for v in solution.values())

    digits = 20
    while digits < DIGITS:  # two different roots must not print alike
        printed = [", ".join(_values(system, s, numerical(s), digits)) for s, _, _ in kept]
        if len(set(printed)) == len(printed):
            break
        digits += 20
    for i, (solution, exact, undecided) in enumerate(kept, 1):
        parts = _values(system, solution, numerical(solution), digits)
        free = [x for x in unknowns if x not in solution]
        if free:
            parts.append(", ".join(to_latex(x) for x in free) + " \\text{ free}")
        note = "exact substitution gives zero" if exact else "checked numerically by substitution"
        if undecided:
            note += "; holds only where " + ", ".join(undecided)
        rows.append(
            FieldToolRow(label=f"Solution {i}", latex=", \\quad ".join(parts), condition=note)
        )
    for solution, why in rejected:
        parts = _values(system, solution, found.numerical, digits)
        rows.append(
            FieldToolRow(label="Rejected solution", latex=", \\quad ".join(parts), condition=why)
        )
    conditions = ["Equations as read: " + "; ".join(f"${e}$" for e in system.equations_latex)]
    restrictions = found.restrictions + [
        d for d in system.divisors if d.free_symbols & set(system.parameters)
    ]
    if restrictions:
        conditions.append(
            "Valid where "
            + ", ".join(dict.fromkeys(f"${to_latex(r)} \\neq 0$" for r in restrictions))
            + "; other parameter values are not solved here."
        )
    elif system.parameters and not linear:
        conditions.append("Parameters are generic: special values may have other solutions.")
    if found.none_exist:
        message = found.none_exist
    elif found.complete:
        conditions.append(found.complete)
        message = (
            f"{len(kept)} solution{'s' if len(kept) != 1 else ''}"
            + (f" ({len(rejected)} rejected)" if rejected else "")
            + (
                ", unknowns left free: " + ", ".join(x.name for x in found.free)
                if found.free
                else ""
            )
        )
    else:
        message = "These solutions were verified; others may exist"
        if found.total:
            message += f" (the equations have {found.total} distinct complex solutions)"
        if found.free:
            message += "; unknowns left free: " + ", ".join(x.name for x in found.free)
        conditions.append(
            "Completeness is not established: these solutions were verified; others may exist."
        )
        if found.unsolved:
            conditions.append("At least one case has no explicit solution and is not listed.")
    if kept and not all_exact:
        conditions.append(
            "Say 'checked numerically', never 'proved', for solutions without an exact zero."
        )
    return FieldToolReport(
        status=Status.OK, message=message, rows=rows, checks=list(checks), conditions=conditions
    )
