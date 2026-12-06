"""Minimal polynomials of exact algebraic numbers, and expanded products `prod (x - a_k)`.

The input is a number written in LaTeX with no free symbol: integers and fractions, `i`, radicals (rational
powers), sums and products of those, and `cos`, `sin`, `tan`, `cot`, `sec`, `csc` of a rational multiple of
pi. Anything else (`e`, `\\pi` outside a trig argument, `\\cos 1`, `\\log 2`, decimals, a symbol) is
`unsupported` with the reason: Minerva never guesses that a number is algebraic.

SymPy only proposes (`sympy.minimal_polynomial`, exact algebra). A polynomial is shown only if three legs that
do not use that route agree (`check_candidate`):

1. it vanishes at the number, evaluated by mpmath at 60 and at 120 digits from the parsed tree (not from
   SymPy's algebra), to within a noise floor that must hold at both precisions;
2. it is irreducible over the rationals by an independent factorisation (`sympy.factor_list`), so it is the
   minimal polynomial and not a multiple of it, and it is primitive with a positive leading coefficient;
3. a second algorithm (`minimal_polynomial(..., compose=False)`) gives the same polynomial, or does not run
   (a leg that cannot run is reported as such, never as agreement).

Numerical vanishing at 120 digits is evidence, not a proof; the exact route's output is the proposal and the
report says which is which. A product `prod (x - a_k)` is expanded exactly; each coefficient is classified by
its own minimal polynomial (degree 1: rational, and integer if the denominator is 1) and that polynomial is
verified at the coefficient computed numerically from the roots alone (the elementary symmetric functions of
the 120-digit values), so a coefficient expanded wrongly cannot agree.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .errors import MinervaMathError
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status

MAX_ROOTS = 12
MAX_DEGREE = 48
MAX_OPS = 120
MAX_ATOMS = 8
MAX_RADICAL_BOUND = (
    32  # product of the root orders of the distinct radicals: a bound on the field degree
)
MAX_ANGLE_DENOMINATOR = 360
MAX_RADICAL_DENOMINATOR = 12
MAX_RADICAL_NUMERATOR = 24
DIGITS = (60, 120)
GUARD = 30
# relative to the size of the terms that cancel: far above rounding at that precision, far below any real error
NOISE = {60: mpmath.mpf(10) ** -40, 120: mpmath.mpf(10) ** -100}
SHOWN_DIGITS = 30
MAX_COEFFICIENT_LATEX = 300
MAX_PRODUCT_LATEX = 1500
_TRIG = (sp.cos, sp.sin, sp.tan, sp.cot, sp.sec, sp.csc)
_X = sp.Symbol("x")


class Check(BaseModel):
    """The legs a candidate polynomial passed; `None` means the leg could not run."""

    vanishes_at_60: bool = False
    vanishes_at_120: bool = False
    residual_60: str = ""
    residual_120: str = ""
    irreducible: bool | None = None
    primitive: bool = False
    second_algorithm: Literal["agrees", "not_run", "differs"] = "not_run"
    symbolic_zero: bool | None = (
        None  # an exact zero test is not run: numerical evidence is labelled so
    )
    passed: bool = False


class Coefficient(BaseModel):
    power: int
    latex: str | None = None  # the exact value when it is short; None for a long expression
    rational: bool
    integer: bool
    value: str  # decimal, 30 digits
    minimal_polynomial_latex: str
    degree: int
    check: Check


class AlgebraicReport(BaseModel):
    status: Status
    action: Literal["minimal_polynomial", "product"] = "minimal_polynomial"
    variable: str = "x"
    inputs_latex: list[str] = Field(default_factory=list)
    # minimal_polynomial
    polynomial_latex: str | None = (
        None  # primitive integer coefficients, positive leading coefficient
    )
    monic_latex: str | None = None
    degree: int | None = None
    coefficients: list[str] = Field(default_factory=list)  # leading first, as integers
    check: Check | None = None
    # product
    product_latex: str | None = None
    product_coefficients: list[Coefficient] = Field(
        default_factory=list
    )  # leading first, power n .. 0
    all_rational: bool | None = None
    all_integer: bool | None = None
    distinct: bool | None = None
    notes: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    message: str = ""
    duration_ms: int = 0


def _fail(status: Status, message: str, action: str = "minimal_polynomial") -> AlgebraicReport:
    return AlgebraicReport(
        status=status,
        action="product" if action == "product" else "minimal_polynomial",
        message=message,
    )


# ---------------------------------------------------------------------------------- what is accepted


def _refusal(expr: sp.Expr) -> str | None:
    """Why this tree is not an exact algebraic number of the supported kind; None if it is."""
    if expr.free_symbols:
        names = ", ".join(sorted(s.name for s in expr.free_symbols))
        return f"it contains the symbol(s) {names}; an algebraic number has no free symbol"
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return "it is undefined or infinite"
    if sp.count_ops(expr) > MAX_OPS:
        return "__resource__the expression is too large"
    atoms = {a for a in expr.atoms(sp.Pow) if not a.exp.is_Integer} | expr.atoms(*_TRIG)
    if len(atoms) > MAX_ATOMS:
        return "__resource__it has too many different radicals or trigonometric values"
    bound = 1
    for atom in expr.atoms(sp.Pow):
        if not atom.exp.is_Integer:
            bound *= int(atom.exp.q)
    if bound > MAX_RADICAL_BOUND:
        return (
            f"__resource__the radicals may span a field of degree {bound}, above the limit of "
            f"{MAX_RADICAL_BOUND}"
        )
    for node in sp.preorder_traversal(expr):
        if node.is_Integer or node.is_Rational or node is sp.I:
            continue
        if node.is_Float:
            return "a decimal is not an exact number; write a fraction"
        if node.is_Add or node.is_Mul:
            continue
        if node.is_Pow:
            exponent = node.exp
            if not exponent.is_Rational:
                return "an exponent that is not a rational number is not covered"
            if (
                exponent.q > MAX_RADICAL_DENOMINATOR
                or abs(exponent.p) > MAX_RADICAL_NUMERATOR
                or abs(exponent.q) < 1
            ):
                return "__resource__the exponent is too large"
            continue
        if isinstance(node, _TRIG):
            ratio = sp.simplify(node.args[0] / sp.pi)
            if not ratio.is_Rational:
                return (
                    f"{node.func.__name__} of an argument that is not a rational multiple of pi: "
                    "Minerva does not decide whether that is algebraic"
                )
            if ratio.q > MAX_ANGLE_DENOMINATOR:
                return "__resource__the angle has too large a denominator"
            continue
        if node is sp.pi:
            continue  # inside a trig argument (checked above); a bare pi never reaches here
        return f"{type(node).__name__} is not an operation Minerva reads as algebraic"
    # a bare pi (or one outside a trig argument) is not algebraic
    stripped = expr.replace(lambda n: isinstance(n, _TRIG), lambda n: sp.Integer(1))
    if stripped.has(sp.pi):
        return "pi appears outside a trigonometric argument; pi is not algebraic"
    return None


def _read(source: str, limits: Limits) -> tuple[sp.Expr | None, AlgebraicReport | None, str]:
    try:
        expr = parse_latex(source, {}, limits)
    except MinervaMathError as exc:
        return None, _fail(Status.PARSE_ERROR, str(exc)), ""
    if expr.is_number is not True:
        why = _refusal(expr) or "it is not a number"
        return None, _fail(Status.UNSUPPORTED, f"Not an exact algebraic number: {why}."), ""
    reason = _refusal(expr)
    if reason is not None:
        if reason.startswith("__resource__"):
            return (
                None,
                _fail(Status.RESOURCE_LIMIT, f"Too large to decide: {reason[12:]}."),
                "",
            )
        return None, _fail(Status.UNSUPPORTED, f"Not an exact algebraic number: {reason}."), ""
    return expr, None, to_latex(expr)


# ---------------------------------------------------------------------------------- numerical legs


def _evaluator(expr: sp.Expr) -> Callable[[int], mpmath.mpc]:
    """`dps -> mpc`, the number evaluated by mpmath from the tree (SymPy's algebra is not used)."""
    function = sp.lambdify([], expr, modules="mpmath")

    def value(dps: int) -> mpmath.mpc:
        with mpmath.workdps(dps + GUARD):
            return mpmath.mpc(mpmath.mpmathify(function()))

    return value


def _residual(coeffs: list[int], alpha: mpmath.mpc, dps: int) -> tuple[mpmath.mpf, mpmath.mpf]:
    """|p(alpha)| and the size of the terms that cancel in it, by Horner at `dps + GUARD` digits."""
    with mpmath.workdps(dps + GUARD):
        acc = mpmath.mpc(0)
        scale = mpmath.mpf(0)
        power = mpmath.mpf(1)
        magnitude = abs(alpha)
        for c in reversed(coeffs):  # constant term first for the scale; Horner below
            scale += abs(c) * power
            power *= magnitude
        for c in coeffs:
            acc = acc * alpha + c
        return abs(acc), max(scale, mpmath.mpf(1))


def _integer_coefficients(poly: sp.Poly) -> list[int]:
    return [int(c) for c in poly.all_coeffs()]


def _primitive(poly: sp.Poly) -> sp.Poly:
    """Integer coefficients, content 1, positive leading coefficient."""
    _, cleared = poly.clear_denoms()
    cleared = cleared.set_domain(sp.ZZ)
    _, prim = cleared.primitive()
    return -prim if prim.LC() < 0 else prim


def check_candidate(
    value: Callable[[int], mpmath.mpc],
    candidate: sp.Poly,
    reference: sp.Expr | None = None,
) -> Check:
    """Whether `candidate` is the minimal polynomial of the number `value(dps)` returns.

    `value` evaluates the number at a precision (mpmath only); `reference`, when given, is the expression the
    second algorithm is asked about. Everything here is independent of the route that proposed `candidate`.
    """
    check = Check()
    x = candidate.gens[0]
    try:
        integer = candidate.set_domain(sp.ZZ)
    except sp.CoercionFailed:
        return check
    coeffs = _integer_coefficients(integer)
    if not coeffs or integer.degree() < 1:
        return check
    check.primitive = bool(integer.primitive()[0] == 1 and integer.LC() > 0)
    for dps in DIGITS:
        residual, scale = _residual(coeffs, value(dps), dps)
        ok = bool(residual <= NOISE[dps] * scale)
        text = mpmath.nstr(residual / scale, 3)
        if dps == 60:
            check.vanishes_at_60, check.residual_60 = ok, text
        else:
            check.vanishes_at_120, check.residual_120 = ok, text
    _, factors = sp.factor_list(integer.as_expr(), x)
    check.irreducible = bool(len(factors) == 1 and factors[0][1] == 1)
    if reference is not None and check.irreducible:
        try:
            other = sp.Poly(sp.minimal_polynomial(reference, x, compose=False), x)
            check.second_algorithm = (
                "agrees" if _primitive(other).as_expr() == integer.as_expr() else "differs"
            )
        except (
            Exception
        ):  # SymPy's second algorithm refuses some numbers (NotAlgebraic): the leg does not run
            check.second_algorithm = "not_run"
    check.passed = bool(
        check.vanishes_at_60
        and check.vanishes_at_120
        and check.irreducible
        and check.primitive
        and check.second_algorithm != "differs"
    )
    return check


def _short(value: mpmath.mpc) -> str:
    with mpmath.workdps(SHOWN_DIGITS + 5):
        if abs(value.imag) <= mpmath.mpf(10) ** -(SHOWN_DIGITS):
            return str(mpmath.nstr(value.real, SHOWN_DIGITS))
        return (
            f"{mpmath.nstr(value.real, SHOWN_DIGITS)} + {mpmath.nstr(value.imag, SHOWN_DIGITS)} i"
        )


# ---------------------------------------------------------------------------------- minimal polynomial


def _propose(expr: sp.Expr, x: sp.Symbol) -> tuple[sp.Poly | None, AlgebraicReport | None]:
    try:
        raw = sp.minimal_polynomial(expr, x)
    except (sp.polys.polyerrors.NotAlgebraic, NotImplementedError):
        return None, _fail(
            Status.UNSUPPORTED, "SymPy could not decide that this number is algebraic."
        )
    except (ValueError, TypeError, sp.PolynomialError):
        return None, _fail(
            Status.UNSUPPORTED, "No minimal polynomial could be computed for this number."
        )
    poly = sp.Poly(raw, x)
    if poly.degree() > MAX_DEGREE:
        return None, _fail(
            Status.RESOURCE_LIMIT,
            f"The minimal polynomial has degree {poly.degree()}, above the limit of {MAX_DEGREE}.",
        )
    return _primitive(poly), None


def _check_variable(name: str) -> sp.Symbol | None:
    return (
        sp.Symbol(name)
        if name.isidentifier() and len(name) <= 16 and name not in {"I", "E"}
        else None
    )


def minimal_polynomial_of(source: str, variable: str, limits: Limits) -> AlgebraicReport:
    x = _check_variable(variable)
    if x is None:
        return _fail(Status.PARSE_ERROR, "The variable must be a plain name such as x.")
    expr, failure, input_latex = _read(source, limits)
    if failure is not None or expr is None:
        return failure or _fail(Status.UNSUPPORTED, "Not an algebraic number.")
    poly, failure = _propose(expr, x)
    if failure is not None or poly is None:
        return failure or _fail(Status.UNSUPPORTED, "No minimal polynomial.")
    check = check_candidate(_evaluator(expr), poly, expr)
    report = AlgebraicReport(
        status=Status.OK,
        variable=x.name,
        inputs_latex=[input_latex],
        features=["algebraic", f"algebraic:degree:{min(poly.degree(), 7)}"],
    )
    if not check.passed:
        report.status = Status.NOT_VERIFIED
        report.message = "A candidate minimal polynomial was found but failed Minerva's own checks, so it is not shown."
        report.check = check
        return report
    monic = sp.Poly(poly.as_expr() / poly.LC(), x)
    report.degree = poly.degree()
    report.polynomial_latex = f"{to_latex(poly.as_expr())} = 0"
    report.monic_latex = f"{to_latex(monic.as_expr())} = 0"
    report.coefficients = [str(c) for c in poly.all_coeffs()]
    report.check = check
    report.message = (
        f"The minimal polynomial over the rationals has degree {poly.degree()}. Checked: it vanishes at the "
        "number to 120 digits (mpmath, from the parsed expression), it is irreducible over the rationals "
        f"(independent factorisation){', and a second algorithm agrees' if check.second_algorithm == 'agrees' else ''}."
        " This is numerical evidence for the vanishing, not a proof."
    )
    if poly.degree() == 1:
        report.notes.append("The number is rational.")
    return report


# ---------------------------------------------------------------------------------- products


def _elementary(values: list[mpmath.mpc]) -> list[mpmath.mpc]:
    """Coefficients of prod (x - v), leading first, from the numbers alone."""
    coefficients: list[mpmath.mpc] = [mpmath.mpc(1)]
    for v in values:
        coefficients = [
            (coefficients[i] if i < len(coefficients) else mpmath.mpc(0))
            - (v * coefficients[i - 1] if i >= 1 else mpmath.mpc(0))
            for i in range(len(coefficients) + 1)
        ]
    return coefficients


def product_of(sources: list[str], variable: str, limits: Limits) -> AlgebraicReport:
    x = _check_variable(variable)
    if x is None:
        return _fail(Status.PARSE_ERROR, "The variable must be a plain name such as x.", "product")
    if not sources:
        return _fail(Status.PARSE_ERROR, "Give at least one number.", "product")
    if len(sources) > MAX_ROOTS:
        return _fail(Status.RESOURCE_LIMIT, f"At most {MAX_ROOTS} numbers at once.", "product")
    expressions: list[sp.Expr] = []
    latex_inputs: list[str] = []
    for source in sources:
        expr, failure, shown = _read(source, limits)
        if failure is not None or expr is None:
            failure = failure or _fail(Status.UNSUPPORTED, "Not an algebraic number.")
            failure.action = "product"
            failure.message = f"{shown or source}: {failure.message}"
            return failure
        expressions.append(expr)
        latex_inputs.append(shown)
    n = len(expressions)
    evaluators = [_evaluator(e) for e in expressions]
    y = sp.Symbol("y")

    # exact expansion, one factor at a time (each coefficient is an expression in the given numbers)
    exact: list[sp.Expr] = [sp.Integer(1)]
    for e in expressions:
        exact = [
            sp.expand(
                (exact[i] if i < len(exact) else sp.Integer(0))
                - (e * exact[i - 1] if i >= 1 else sp.Integer(0))
            )
            for i in range(len(exact) + 1)
        ]

    def numeric_coefficients(dps: int) -> list[mpmath.mpc]:
        with mpmath.workdps(dps + GUARD):
            return _elementary([ev(dps) for ev in evaluators])

    coefficients: list[Coefficient] = []
    exact_terms: list[sp.Expr] = []
    for i, c in enumerate(exact):
        power = n - i
        proposal, failure = _propose(c, y)
        if failure is not None or proposal is None:
            return AlgebraicReport(
                status=failure.status if failure else Status.UNSUPPORTED,
                action="product",
                inputs_latex=latex_inputs,
                message=f"The coefficient of {to_latex(x**power)} could not be classified: "
                + (failure.message if failure else ""),
            )

        def coefficient_value(dps: int, index: int = i) -> mpmath.mpc:
            return numeric_coefficients(dps)[index]

        check = check_candidate(coefficient_value, proposal, c)
        degree = proposal.degree()
        rational = degree == 1
        if not check.passed:
            return AlgebraicReport(
                status=Status.NOT_VERIFIED,
                action="product",
                inputs_latex=latex_inputs,
                message=(
                    f"The coefficient of {to_latex(x**power)} was expanded but failed Minerva's own checks "
                    "against the numbers themselves, so the polynomial is not shown."
                ),
            )
        integer = bool(rational and proposal.LC() == 1)
        q = sp.Rational(-proposal.all_coeffs()[1], proposal.LC()) if rational else None
        exact_terms.append(q if q is not None else c)
        text = to_latex(q) if q is not None else to_latex(c)
        coefficients.append(
            Coefficient(
                power=power,
                latex=text if len(text) <= MAX_COEFFICIENT_LATEX else None,
                rational=rational,
                integer=integer,
                value=_short(coefficient_value(DIGITS[1], i)),
                minimal_polynomial_latex=to_latex(proposal.as_expr()),
                degree=degree,
                check=check,
            )
        )
    all_rational = all(c.rational for c in coefficients)
    all_integer = all(c.integer for c in coefficients)

    # distinct roots: separation at 120 digits (the rule "no rational polynomial of degree n" needs it)
    values = [ev(DIGITS[1]) for ev in evaluators]
    with mpmath.workdps(DIGITS[1] + GUARD):
        gaps = [abs(values[a] - values[b]) for a in range(n) for b in range(a + 1, n)]
    distinct: bool | None
    if not gaps or min(gaps) > mpmath.mpf(10) ** -30:
        distinct = True
    elif max(min(gaps), mpmath.mpf(0)) < mpmath.mpf(10) ** -100:
        distinct = False
    else:
        distinct = None

    report = AlgebraicReport(
        status=Status.OK,
        action="product",
        variable=x.name,
        inputs_latex=latex_inputs,
        product_coefficients=coefficients,
        all_rational=all_rational,
        all_integer=all_integer,
        distinct=distinct,
        degree=n,
        features=["algebraic", "algebraic:product"],
    )
    if all(co.latex is not None for co in coefficients):
        product_latex = to_latex(
            sum(
                (t * x**co.power for t, co in zip(exact_terms, coefficients, strict=True)),
                sp.Integer(0),
            )
        )
        report.product_latex = product_latex if len(product_latex) <= MAX_PRODUCT_LATEX else None
    if all_rational:
        kind = "integer" if all_integer else "rational"
        report.message = (
            f"The product of (x - a) over the {n} numbers has {kind} coefficients, each checked against the "
            "numbers to 120 digits."
        )
    else:
        irrational = [co for co in coefficients if not co.rational]
        report.message = (
            f"The coefficients of the product are not all rational: "
            f"{', '.join('x^' + str(co.power) for co in irrational)} "
            f"{'is' if len(irrational) == 1 else 'are'} irrational (each is described by its verified minimal "
            "polynomial and its value to 30 digits)."
        )
        if distinct:
            report.notes.append(
                f"The {n} numbers are distinct, so no polynomial of degree {n} with rational coefficients "
                "has all of them as roots: the monic one with these roots is this product, and it has an "
                "irrational coefficient."
            )
    report.notes.append(
        "Coefficients are expanded exactly and checked numerically at 60 and 120 digits against the "
        "elementary symmetric functions of the numbers; numerical vanishing is evidence, not a proof."
    )
    return report
