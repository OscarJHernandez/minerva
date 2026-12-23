"""Antiderivatives, each checked by differentiating the answer numerically.

`sympy.integrate` proposes a candidate `F` for `integral of f dx`; it never vouches for itself. The
candidate is accepted only if an independent numerical derivative of `F` (the same 40-digit central
difference as `differentiate.check_derivative`, in the real and, for a variable that may be complex,
the imaginary direction) agrees with `f` at every sampled point. The symbolic test
`simplify(F' - f) == 0` is reported separately as extra evidence and never decides the outcome.

A `Piecewise` candidate (for example `x**n` with the case `n = -1`) is checked branch by branch: an
equality condition is substituted into both `f` and the branch, the generic branch is sampled as is. A
branch whose condition cannot be sampled (an inequality on a parameter or on the variable) makes the
whole result `not_verified`.

Definite integrals (`lower` and `upper` given) are checked differently, on purpose: the fundamental
theorem of calculus fails for an integrand with a singularity inside the interval (`1/x**2` on
[-1, 1]), so differentiating an antiderivative would "verify" a wrong value. Instead SymPy's value is
compared with independent adaptive quadrature (mpmath, 30 digits) at assumption-respecting parameter
values, and a quadrature whose own error estimate is large (a pole, divergence) never counts as
agreement. Convergence conditions that SymPy reports and the declared assumptions do not imply give
`conditions_not_satisfied`. A missing closed form is `unsupported`: it does not prove none exists.
"""

from __future__ import annotations

import random
import re
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .build import Builder
from .clock import REPEAT
from .differentiate import (
    RESULT_NODE_FACTOR,
    TIDY_MAX_OPS,
    DerivativeVerification,
    _nodes,
    check_derivative,
)
from .errors import LimitError, MinervaMathError, ParseError, UnsupportedInput, diagnostic_of
from .improper import ClaimVerdict, ImproperReport, IntegralKind, thermal
from .indexed.guard import contains_indexed
from .integration_strategy.models import StrategyReport
from .latexprint import to_latex
from .models import ExpressionInput, Limits, Status
from .notation.models import InputAware
from .parameter_bounds import Region, decided_sign, implied, read_regions, with_flags
from .verify import MIN_VALID_POINTS, SAMPLE_ATTEMPTS, _sample

SPECIAL_FUNCTIONS: tuple[type[sp.Basic], ...] = (
    sp.erf,
    sp.erfc,
    sp.erfi,
    sp.Ei,
    sp.expint,
    sp.li,
    sp.Si,
    sp.Ci,
    sp.Shi,
    sp.Chi,
    sp.fresnels,
    sp.fresnelc,
    sp.polylog,
    sp.gamma,
    sp.uppergamma,
    sp.lowergamma,
    sp.besselj,
    sp.bessely,
    sp.besseli,
    sp.besselk,
    sp.hyper,
    sp.meijerg,
)


class IntegrateVerification(DerivativeVerification):
    method: str = "central finite difference of the antiderivative, 40 digits"
    symbolic_zero: bool | None = None  # simplify(F' - f) == 0, extra evidence only
    branches_checked: int = 1


class QuadratureVerification(BaseModel):
    method: str = "adaptive quadrature (mpmath, 30 digits) at sampled parameter values"
    points_checked: int = 0
    points_agreed: int = 0
    passed: bool = False
    note: str = ""


class FiniteDifferenceVerification(BaseModel):
    method: str = (
        "fourth-order central difference in the parameter of adaptive quadrature (mpmath, 40 "
        "digits) of the original integral, at sampled parameter values"
    )
    points_checked: int = 0
    points_agreed: int = 0
    passed: bool = False
    note: str = ""


class LeibnizReport(BaseModel):
    """The parts of the Leibniz form, what was established, and the independent check."""

    parameter: str
    upper_term_latex: str  # f(b, t) b'(t)
    lower_term_latex: str  # f(a, t) a'(t), subtracted
    integral_latex: str  # the integral of df/dt, as notation
    integral_evaluated: bool = False
    integral_value_latex: str | None = None
    established: list[str] = Field(default_factory=list)
    verification: FiniteDifferenceVerification


class OrderPremise(BaseModel):
    """What the user stated and a result needed: the order of two bounds, or a bound on a parameter."""

    latex: str  # e.g. `r_{1} < r_{0}`, `a > 1`
    stated_by: Literal["user"] = "user"


class IntegrateResult(InputAware):
    status: Status
    input_latex: str | None = None
    variable: str | None = None
    definite: bool = False
    lower_latex: str | None = None
    upper_latex: str | None = None
    numeric: str | None = None  # the value to 15 digits, when it has no free parameters
    conditions_latex: list[str] = Field(default_factory=list)
    quadrature: QuadratureVerification | None = None
    notation_latex: str | None = None
    result_latex: str | None = None
    result_text: str | None = None
    verification: IntegrateVerification | None = None
    notes: list[str] = Field(default_factory=list)
    message: str = ""
    duration_ms: int = 0
    # How the result was reached (`direct` = SymPy's route), what else was suggested, and what was
    # tried. `closed_form` is a formula; `numeric` is an estimate with `numeric_error` and no formula.
    result_kind: Literal["closed_form", "numeric", "representation"] = "closed_form"
    numeric_error: str | None = None
    strategy: StrategyReport | None = None
    # Differentiation under the integral sign (`parameter`): the Leibniz form and its own check. A
    # remaining integral that could not be evaluated makes the result a representation: it is in
    # `representation_latex` (never `result_latex`) with `result_kind="representation"`.
    parameter: str | None = None
    leibniz: LeibnizReport | None = None
    representation_latex: str | None = None
    # Improper integrals (`improper.py`): the convergence verdict with its exact argument per singular point, and what
    # the number is (`improper`: a convergent improper integral; `principal_value`: a Cauchy principal value, never the
    # ordinary integral). A claimed value (`target`) is confirmed or differs without the true value being shown.
    integral_kind: IntegralKind | None = None
    improper: ImproperReport | None = None
    claimed_latex: str | None = None
    claim_verdict: ClaimVerdict | None = None
    # Why a claimed value could not be compared (`not_confirmed`): the reader's own refusal, which names the spelling
    # it reads (a bare `B(a+1, b+1)`: write `\operatorname{B}`), or the symbols the integral does not have. QA after
    # PR 310: an unreadable target came back `not_confirmed` with no reason, and the model called the claim true.
    claim_note: str | None = None
    # A bound order the USER stated (`bound_order`), used because the assumptions cannot decide it, or a bound the
    # USER stated on a parameter (`parameter_bounds`, `a > 1`): the result then holds only given that relation
    # (`evidence == "conditional"`), which Minerva never checks.
    evidence: Literal["conditional"] | None = None
    given: list[OrderPremise] = Field(default_factory=list)


def _fail(status: Status, message: str, **extra: object) -> IntegrateResult:
    return IntegrateResult(status=status, message=message, **extra)


def _branches(candidate: sp.Expr) -> list[tuple[sp.Expr, object]]:
    if isinstance(candidate, sp.Piecewise):
        return [(e, c) for e, c in candidate.args]
    return [(candidate, sp.true)]


def _fixing(a: sp.Expr, b: sp.Expr, var: sp.Symbol) -> dict[sp.Symbol, sp.Expr] | None:
    """The substitution that makes `a == b`, if one parameter determines it uniquely."""
    free = (a - b).free_symbols - {var}
    if len(free) != 1 or var in (a - b).free_symbols:
        return None
    (symbol,) = free
    try:
        solutions = sp.solve(sp.Eq(a, b), symbol)
    except Exception:
        return None
    if len(solutions) != 1 or not solutions[0].is_number:
        return None
    return {symbol: solutions[0]}


def check_antiderivative(f: sp.Expr, var: sp.Symbol, candidate: sp.Expr) -> IntegrateVerification:
    """Numerically differentiate `candidate` and compare with `f`, branch by branch."""
    if contains_indexed(f) or contains_indexed(candidate):
        return IntegrateVerification(
            passed=False,
            note="sums, indexed variables and expectations cannot be checked at sampled numbers",
        )
    checked = agreed = 0
    directions: set[str] = set()
    branches = _branches(candidate)
    notes: list[str] = []
    passed = True
    excluded: list[sp.Basic] = []  # earlier "a != b" conditions: later branches hold where a == b
    for expr, cond in branches:
        target, source = f, expr
        substitution: dict[sp.Symbol, sp.Expr] | None = None
        if isinstance(cond, sp.Equality):
            substitution = _fixing(cond.lhs, cond.rhs, var)
        elif isinstance(cond, sp.Unequality):
            excluded.append(cond)  # sampled generically: a random sample avoids a == b
        elif cond is sp.true or cond is True:
            if len(excluded) == 1:
                substitution = _fixing(excluded[0].lhs, excluded[0].rhs, var)
            elif excluded:
                substitution = None
                passed = False
        else:
            passed = False
        needs_substitution = isinstance(cond, sp.Equality) or (
            (cond is sp.true or cond is True) and len(excluded) == 1
        )
        if needs_substitution:
            if substitution is None:
                passed = False
            else:
                target, source = f.subs(substitution), expr.subs(substitution)
        if not passed:
            notes.append(f"the case '{to_latex(cond)}' cannot be sampled")
            break
        verdict = check_derivative(source, var, target)
        checked += verdict.points_checked
        agreed += verdict.points_agreed
        directions |= set(verdict.directions)
        if not verdict.passed:
            passed = False
            notes.append(verdict.note)
            break
    if passed:
        note = "the numerical derivative of the antiderivative agreed with the integrand everywhere"
    else:
        note = "; ".join(notes) or "verification failed"
    return IntegrateVerification(
        directions=[d for d in ("real", "imaginary") if d in directions] or ["real"],
        steps_checked=len(branches),
        branches_checked=len(branches),
        points_checked=checked,
        points_agreed=agreed,
        passed=passed,
        note=note,
    )


_INFINITY = {
    "oo": sp.oo,
    "+oo": sp.oo,
    "-oo": -sp.oo,
    r"\infty": sp.oo,
    r"+\infty": sp.oo,
    r"-\infty": -sp.oo,
    "infinity": sp.oo,
    "-infinity": -sp.oo,
}
QUAD_DPS = 30
OUTSIDE_BEFORE_WIDE = 8  # draws outside a stated bound order before the wide region is used
QUAD_REL_TOL = sp.Float("1e-8")
QUAD_ERROR_TOL = 1e-10
GRID_POINTS = 401
BLOW_UP = 1e12


def _bound(text: str, data: ExpressionInput, limits: Limits) -> sp.Expr:
    """A bound: a real number, +-infinity, or an expression in the declared parameters.

    Parsed with the call's assumptions, so a parameter of a bound is the same symbol as in the
    integrand. Whether a symbolic bound is real and on which side of the other bound it lies is
    decided later, from the assumptions (`bound_conditions`), never assumed.
    """
    from .ops import parse_expression

    key = text.strip().replace(" ", "")
    if key in _INFINITY:
        return _INFINITY[key]
    value = parse_expression(
        ExpressionInput(input=text, format=data.format, assumptions=data.assumptions), limits
    )
    if not value.free_symbols and value.is_real is not True:
        raise ParseError(
            "A bound must be a real number, infinity (write oo or \\infty) or an expression in "
            "declared parameters; in LaTeX use \\exponentialE and \\pi for the constants."
        )
    return value


BOUND_ORDERS = ("lower_lt_upper", "upper_lt_lower")


def order_relation(lower: sp.Expr, upper: sp.Expr, order: str) -> tuple[sp.Expr, sp.Expr]:
    """(smaller, larger) bound for a stated order."""
    return (lower, upper) if order == "lower_lt_upper" else (upper, lower)


def order_premise_latex(lower: sp.Expr, upper: sp.Expr, order: str) -> str:
    small, large = order_relation(lower, upper, order)
    return f"{to_latex(small)} < {to_latex(large)}"


def bound_conditions(
    lower: sp.Expr,
    upper: sp.Expr,
    var: sp.Symbol,
    *,
    always: bool = False,
    order: str | None = None,
) -> tuple[Status, str, list[str]] | None:
    """Why symbolic bounds cannot be used as given, or None when they can.

    A bound that depends on parameters must be provably real under the declared assumptions, and
    the order of the two bounds must be decided by them: the interval is what quadrature samples
    and what convergence and continuity are judged on. Numeric bounds are not checked here unless
    `always` (they were accepted as they are before symbolic bounds existed).

    `order` is a relation the USER stated (`bound_order`): it stands in for the order only where the
    assumptions leave it undecided, and an order the assumptions decide the other way is refused.
    It is a premise, never inferred, and the caller must carry it on the result.
    """
    if var in lower.free_symbols or var in upper.free_symbols:
        return (
            Status.PARSE_ERROR,
            "A bound cannot contain the variable of integration.",
            [],
        )
    if not always and not (lower.free_symbols or upper.free_symbols):
        return None
    unreal = [b for b in (lower, upper) if b.is_extended_real is not True]
    if unreal:
        return (
            Status.CONDITIONS_NOT_SATISFIED,
            "A bound that depends on parameters must be real, and the declared assumptions do not "
            "imply that. Declare its parameters real or positive (a bare i is a symbol: write "
            "\\imaginaryI for the imaginary unit) and try again.",
            [f"{to_latex(b)} \\in \\mathbb{{R}}" for b in unreal],
        )
    gap = upper - lower
    if not (gap.is_extended_nonnegative or gap.is_extended_nonpositive):
        gap = sp.simplify(gap)
    decided = gap.is_extended_nonnegative or gap.is_extended_nonpositive
    if order is not None:
        if order not in BOUND_ORDERS:
            return (Status.PARSE_ERROR, "Unknown bound order.", [])
        wants_up = order == "lower_lt_upper"
        if (wants_up and gap.is_extended_nonpositive) or (
            not wants_up and gap.is_extended_nonnegative
        ):
            return (
                Status.CONDITIONS_NOT_SATISFIED,
                "The bound order you stated contradicts the declared assumptions, which decide the "
                "opposite order (or equal bounds).",
                [order_premise_latex(lower, upper, order)],
            )
        return None
    if not decided:
        return (
            Status.CONDITIONS_NOT_SATISFIED,
            "The order of the bounds cannot be decided from the declared assumptions: it needs "
            f"{to_latex(lower)} \\le {to_latex(upper)} (or the reverse). Assumptions state signs only, so "
            "declare signs under which the order follows (for example that one bound is positive and "
            "the other is zero), or, if the order is a fact you know, state it with `bound_order` (it is "
            "then a premise of yours, never checked), or write the upper bound as the lower bound plus a "
            "new symbol declared positive, and try again.",
            [f"{to_latex(lower)} \\le {to_latex(upper)}"],
        )
    return None


def _mp(bound: sp.Expr) -> mpmath.mpf:
    if bound is sp.oo:
        return mpmath.inf
    if bound is -sp.oo:
        return -mpmath.inf
    return mpmath.mpf(str(sp.N(bound, QUAD_DPS + 5)))


QUAD_DISAGREES = "the quadrature disagrees with the symbolic value"


def check_definite(
    f: sp.Expr,
    var: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    value: sp.Expr,
    *,
    deadline: float,
    seed: int = 20260101,
    order: str | None = None,
    regions: dict[sp.Symbol, Region] | None = None,
) -> QuadratureVerification:
    """Compare `value` with adaptive quadrature of `f`, at sampled parameter values.

    `order` (a stated `bound_order`) restricts the sampled parameters to points where the bounds
    are in that order, and `regions` (stated `parameter_bounds`) to values inside those bounds;
    neither relaxes any other requirement."""
    if contains_indexed(f) or contains_indexed(value):
        return QuadratureVerification(
            passed=False,
            note="sums, indexed variables and expectations cannot be checked at sampled numbers",
        )
    if lower.free_symbols or upper.free_symbols:
        return _check_definite_symbolic_bounds(
            f, var, lower, upper, value, deadline=deadline, seed=seed, order=order, regions=regions
        )
    params = sorted((f.free_symbols | value.free_symbols) - {var}, key=lambda s: s.name)
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    a, b = _mp(lower), _mp(upper)
    finite = lower.is_finite and upper.is_finite
    checked = agreed = 0
    attempts = 1 if not params else SAMPLE_ATTEMPTS
    with mpmath.workdps(QUAD_DPS):
        for attempt in range(attempts):
            if time.monotonic() > deadline:
                break
            values = _draw_parameters(params, rng, regions, attempt)
            try:
                want = complex(value.xreplace(values).evalf(QUAD_DPS))
                fn = sp.lambdify(var, f.xreplace(values), "mpmath")
                if finite and not _grid_is_clean(fn, a, b):
                    continue
                got, err = mpmath.quad(fn, [a, b], error=True)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                continue
            if err > QUAD_ERROR_TOL * max(1.0, abs(got)) or got != got:
                continue  # the quadrature itself is not trustworthy here (pole, divergence)
            checked += 1
            tol = float(QUAD_REL_TOL) * max(1.0, abs(want), abs(complex(got)))
            agreed += abs(want - complex(got)) <= tol
            if checked >= 8:
                break
    passed = checked >= MIN_VALID_POINTS if params else checked >= 1
    passed = passed and agreed == checked
    if checked == 0 or (params and checked < MIN_VALID_POINTS):
        note = "too few parameter points where the quadrature was reliable"
    elif agreed != checked:
        note = QUAD_DISAGREES
    else:
        note = "the quadrature agreed with the symbolic value at every sampled point"
    return QuadratureVerification(
        points_checked=checked, points_agreed=agreed, passed=passed, note=note
    )


def _check_definite_symbolic_bounds(
    f: sp.Expr,
    var: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    value: sp.Expr,
    *,
    deadline: float,
    seed: int,
    order: str | None = None,
    regions: dict[sp.Symbol, Region] | None = None,
) -> QuadratureVerification:
    """`check_definite` when a bound depends on parameters: stricter than with numeric bounds.

    The parameters (of the integrand, the value and the bounds) are sampled from their declared
    assumptions and the bounds evaluated there. With a numeric interval a point where quadrature is
    unreliable is skipped; here the interval itself moves with the parameters, so such a point (a
    pole that entered the interval, a bound that is not a real number, a large error estimate) is
    NO agreement and the value is not verified: the claim covers every allowed parameter value.
    """
    params = sorted(
        (f.free_symbols | value.free_symbols | lower.free_symbols | upper.free_symbols) - {var},
        key=lambda s: s.name,
    )
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    checked = agreed = unreliable = outside = 0
    with mpmath.workdps(QUAD_DPS):
        for attempt in range(SAMPLE_ATTEMPTS):
            if time.monotonic() > deadline or checked + unreliable >= 8:
                break
            # The ordinary region ends at 3.5, so a stated order such as 2 sqrt(s) < s (s > 4)
            # holds nowhere in it: once enough draws missed it, look for its points further out.
            wide = outside >= OUTSIDE_BEFORE_WIDE
            values = _draw_parameters(params, rng, regions, attempt, wide=wide)
            try:
                lo, hi = lower.xreplace(values), upper.xreplace(values)
                if order is not None:
                    small, large = order_relation(lo, hi, order)
                    if not bool(large > small):
                        outside += 1
                        continue  # outside the user's stated order: not a point of the claim
                a, b = _mp(lo), _mp(hi)
                want = complex(value.xreplace(values).evalf(QUAD_DPS))
                fn = sp.lambdify(var, f.xreplace(values), "mpmath")
                finite = mpmath.isfinite(a) and mpmath.isfinite(b)
                if finite and not _grid_is_clean(fn, a, b):
                    unreliable += 1
                    continue
                got, err = mpmath.quad(fn, [a, b], error=True)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                unreliable += 1
                continue
            if err > QUAD_ERROR_TOL * max(1.0, abs(got)) or got != got or want != want:
                unreliable += 1
                continue
            checked += 1
            tol = float(QUAD_REL_TOL) * max(1.0, abs(want), abs(complex(got)))
            agreed += abs(want - complex(got)) <= tol
    passed = checked >= MIN_VALID_POINTS and agreed == checked and unreliable == 0
    if unreliable:
        note = (
            f"at {unreliable} sampled parameter value(s) the quadrature was not reliable (a "
            "singularity on the interval, divergence or a bound that is not a real number), which "
            "counts as no agreement"
        )
    elif checked < MIN_VALID_POINTS:
        note = "too few parameter points where the quadrature was reliable"
    elif agreed != checked:
        note = QUAD_DISAGREES
    else:
        note = "the quadrature agreed with the symbolic value at every sampled point"
    return QuadratureVerification(
        method="adaptive quadrature (mpmath, 30 digits) at sampled parameter values, with the "
        "bounds evaluated there",
        points_checked=checked + unreliable,
        points_agreed=agreed,
        passed=passed,
        note=note,
    )


def _draw_parameters(
    params: list[sp.Symbol],
    rng: random.Random,
    regions: dict[sp.Symbol, Region] | None,
    attempt: int,
    *,
    wide: bool = False,
) -> dict[sp.Symbol, sp.Expr]:
    """One value per parameter: from its stated region (every third point far from the edge) or its assumptions."""
    known = regions or {}
    return {
        p: known[p].draw(rng, bool(p.is_integer), attempt % 3 == 2)
        if p in known
        else _sample(p, rng, wide=wide)
        for p in params
    }


def _grid_is_clean(fn: object, a: mpmath.mpf, b: mpmath.mpf) -> bool:
    """No non-finite or huge integrand value on interior grid points of the (finite) interval.

    End points are skipped: quadrature never evaluates them, and an integrable singularity there
    (`1/sqrt(x)` at 0) is legitimate; a divergent one is caught by the quadrature error estimate.
    """
    lo, hi = (a, b) if a <= b else (b, a)
    for k in range(1, GRID_POINTS - 1):
        t = lo + (hi - lo) * k / (GRID_POINTS - 1)
        try:
            y = complex(fn(t))  # type: ignore[operator]
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return False
        if y != y or abs(y) > BLOW_UP:
            return False
    return True


def _full_period(
    f: sp.Expr, x: sp.Symbol, lower: sp.Expr, upper: sp.Expr, regions: dict[sp.Symbol, Region]
) -> sp.Expr | None:
    """`2 pi N / sqrt(A^2 - B^2 - C^2)` as a proposal for N/(A + B cos x + C sin x) over one period.

    SymPy leaves the Poisson kernel `1/(1 - 2 r cos x + r^2)` undone. The denominator has no zero exactly when
    A^2 > B^2 + C^2, and its sign is then that of A: both must follow from the region the user stated. A square
    is taken out of the root only when the sign of its base is decided. The caller checks it by quadrature.
    """
    if sp.simplify(upper - lower - 2 * sp.pi) != 0:
        return None
    numerator, denominator = sp.fraction(sp.together(f))
    c, s = sp.Dummy("c"), sp.Dummy("s")
    flat = sp.expand(denominator).xreplace({sp.cos(x): c, sp.sin(x): s})
    if x in numerator.free_symbols or x in flat.free_symbols:
        return None
    try:
        poly = sp.Poly(flat, c, s)
    except sp.PolynomialError:
        return None
    if poly.total_degree() != 1:
        return None
    a, b, d = poly.coeff_monomial(1), poly.coeff_monomial(c), poly.coeff_monomial(s)
    gap = sp.factor(a**2 - b**2 - d**2)
    if not implied(sp.Gt(gap, 0), regions):
        return None
    sign = 1 if implied(sp.Gt(a, 0), regions) else -1 if implied(sp.Lt(a, 0), regions) else 0
    if not sign:
        return None
    outside, inside = sp.Integer(1), sp.Integer(1)
    for factor in sp.Mul.make_args(gap):
        base, power = factor.as_base_exp()
        half = power / 2
        if half.is_Integer and base.is_extended_real:
            direction = decided_sign(base, regions)
            outside *= sp.expand(direction * base) ** half if direction else sp.Abs(base) ** half
        else:
            inside *= factor
    return sign * 2 * sp.pi * numerator / (sp.expand(outside) * sp.sqrt(sp.expand(inside)))


def definite_value(
    f: sp.Expr,
    symbol: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    *,
    notation: str,
    base: dict[str, object],
    deadline: float,
    order: str | None = None,
    regions: dict[sp.Symbol, Region] | None = None,
) -> tuple[sp.Expr | None, IntegrateResult]:
    """A verified definite integral as an expression, with the full result.

    The expression is None unless the status is OK: it exists only if SymPy's value came with
    no unmet condition and quadrature agreed (the same checks as `integrate`).
    """
    common = {
        **base,
        "definite": True,
        "lower_latex": to_latex(lower),
        "upper_latex": to_latex(upper),
        "notation_latex": notation,
    }
    try:
        proposed = _full_period(f, symbol, lower, upper, regions) if regions else None
        if proposed is None and lower == 0 and upper is sp.oo:
            occupation = thermal(f, symbol)
            proposed = None if occupation is None else occupation.value()
    except Exception:  # only a proposal: SymPy's own route follows
        proposed = None
    try:
        raw = (
            proposed
            if proposed is not None
            else sp.integrate(f, (symbol, lower, upper), conds="separate")
        )
    except Exception:  # SymPy raises many things for what it cannot do
        return None, _fail(
            Status.UNSUPPORTED, "Minerva could not integrate this expression.", **common
        )
    value, cond = raw if isinstance(raw, tuple) else (raw, sp.true)
    if regions and implied(cond, regions):
        cond = sp.true
    if cond is not sp.true and cond is not True:
        parts = list(cond.args) if isinstance(cond, sp.And) else [cond]
        return None, _fail(
            Status.CONDITIONS_NOT_SATISFIED,
            "The value exists only under conditions that your assumptions do not imply. Declare "
            "them (for example that a parameter is positive) and try again.",
            conditions_latex=[to_latex(c) for c in parts],
            **common,
        )
    if value.has(sp.Integral):
        return None, _fail(
            Status.UNSUPPORTED,
            "No closed form was found. This does not prove that none exists.",
            **common,
        )
    if value.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
        return None, _fail(
            Status.UNSUPPORTED,
            "SymPy reports that the integral diverges or is undefined. Minerva does not verify "
            "divergence, so it shows no value.",
            **common,
        )
    check = check_definite(
        f, symbol, lower, upper, value, deadline=deadline, order=order, regions=regions
    )
    if not check.passed:
        return None, _fail(
            Status.NOT_VERIFIED,
            "A value was produced but could not be verified by quadrature, so it is not shown. "
            f"{check.note}.",
            quadrature=check,
            **common,
        )
    hints: list[str] = []
    if value.has(sp.hyper) and time.monotonic() < deadline:
        # A Beta integral with integer exponents comes back as a 2F1 at 1, which nothing downstream reduces.
        # The closed form replaces it only after the same quadrature check of the original integrand.
        try:
            closed = sp.gammasimp(sp.hyperexpand(value))
        except Exception:  # SymPy raises many things for what it cannot do: keep the checked form
            closed = value
        if not closed.has(sp.hyper, sp.Integral, sp.Piecewise, sp.oo, sp.zoo, sp.nan):
            again = check_definite(
                f, symbol, lower, upper, closed, deadline=deadline, order=order, regions=regions
            )
            if again.passed:
                value, check = closed, again
            else:
                hints.append(
                    "The value is left as a hypergeometric function: its shorter form did not agree with "
                    "quadrature for every parameter the assumptions allow. If one integer is never larger "
                    "than another, write the larger one as a sum (n = k + m with m a nonnegative integer) "
                    "and integrate again."
                )
    numeric = None
    if not value.free_symbols:
        try:
            numeric = str(sp.N(value, 15))
        except (TypeError, ValueError):
            numeric = None
    premise: dict[str, object] = {}
    notes = ["Checked against numerical quadrature, not against an antiderivative.", *hints]
    message = "Integrated with SymPy; the value was verified by independent quadrature."
    if order is not None:
        text = order_premise_latex(lower, upper, order)
        premise = {"evidence": "conditional", "given": [OrderPremise(latex=text)]}
        notes.append(
            f"Holds given ${text}$, the order of the bounds that you stated: the declared assumptions "
            "cannot decide it and Minerva did not check it. Quadrature sampled only parameters with "
            "that order."
        )
        message = f"Holds given {text} (your premise); the value was verified by independent quadrature there."
    if regions:
        stated = [regions[s].latex(s.name) for s in sorted(regions, key=lambda s: s.name)]
        premise = {"evidence": "conditional", "given": [OrderPremise(latex=t) for t in stated]}
        listed = ", ".join(f"${t}$" for t in stated)
        notes.append(
            f"Holds given {listed}, which you stated. Quadrature sampled only such parameters."
        )
        message = f"Holds given {', '.join(stated)} (your premise); the value was verified by independent quadrature there."
    return value, IntegrateResult(
        status=Status.OK,
        result_latex=to_latex(value),
        result_text=str(value),
        numeric=numeric,
        quadrature=check,
        notes=notes,
        message=message,
        **premise,
        **common,
    )


def _definite(
    f: sp.Expr,
    symbol: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    *,
    notation: str,
    base: dict[str, object],
    deadline: float,
    order: str | None = None,
) -> IntegrateResult:
    return definite_value(
        f, symbol, lower, upper, notation=notation, base=base, deadline=deadline, order=order
    )[1]


def _integrate_direct(
    data: ExpressionInput,
    variable: str,
    limits: Limits,
    lower: str | None = None,
    upper: str | None = None,
    bound_order: str | None = None,
) -> IntegrateResult:
    """SymPy's own route, verified. The original `integrate`; `bound_order` is the user's premise."""
    from .ops import parse_expression  # local import: ops imports this module

    started = time.monotonic()
    deadline = started + 0.8 * limits.timeout_seconds
    if (lower is None) != (upper is None):
        return _fail(Status.PARSE_ERROR, "Give both bounds, or neither.", variable=variable)
    try:
        f = parse_expression(data, limits)
        symbol = Builder(data.assumptions, limits).symbol(variable)
        low = _bound(lower, data, limits) if lower is not None else None
        high = _bound(upper, data, limits) if upper is not None else None
    except LimitError as exc:
        return _fail(Status.RESOURCE_LIMIT, str(exc), variable=variable)
    except UnsupportedInput as exc:
        return _fail(Status.UNSUPPORTED, str(exc), variable=variable)
    except MinervaMathError as exc:
        return _fail(Status.PARSE_ERROR, str(exc), variable=variable, diagnostic=diagnostic_of(exc))

    base: dict[str, object] = {"input_latex": to_latex(f), "variable": variable}
    if symbol.is_integer or symbol.is_rational:
        return _fail(
            Status.UNSUPPORTED,
            f"{variable} is declared integer or rational, so it is not a continuous variable. "
            "Remove that assumption or declare it real.",
            **base,
        )
    if low is not None and high is not None:
        problem = bound_conditions(low, high, symbol, order=bound_order)
        if problem is not None:
            status, message, conditions = problem
            return _fail(status, message, conditions_latex=conditions, **base)
        # the premise is used only where the assumptions leave the order open
        needs = bound_order is not None and bound_conditions(low, high, symbol) is not None
        return _definite(
            f,
            symbol,
            low,
            high,
            notation=str(to_latex(sp.Integral(f, (symbol, low, high)))),
            base=base,
            deadline=deadline,
            order=bound_order if needs else None,
        )
    notation = str(to_latex(sp.Integral(f, symbol)))

    try:
        candidate = sp.integrate(f, symbol)
    except Exception:  # SymPy raises many things for what it cannot do
        return _fail(Status.UNSUPPORTED, "Minerva could not integrate this expression.", **base)
    if candidate.has(sp.Integral):
        return _fail(
            Status.UNSUPPORTED,
            "No closed form was found. This does not prove that none exists.",
            notation_latex=notation,
            **base,
        )
    if _nodes(candidate) > limits.max_tree_nodes * RESULT_NODE_FACTOR:
        return _fail(Status.RESOURCE_LIMIT, "The antiderivative became too large to check.", **base)

    verification = check_antiderivative(f, symbol, candidate)
    if not verification.passed:
        return _fail(
            Status.NOT_VERIFIED,
            "An antiderivative was produced but could not be verified, so it is not shown. "
            f"{verification.note}.",
            verification=verification,
            notation_latex=notation,
            **base,
        )

    final = candidate
    if (
        not isinstance(candidate, sp.Piecewise)
        and _nodes(candidate) > 1
        and sp.count_ops(candidate) <= TIDY_MAX_OPS
        and time.monotonic() < deadline
    ):
        tidy = sp.simplify(candidate)
        if tidy != candidate and check_antiderivative(f, symbol, tidy).passed:
            final = tidy

    if sp.count_ops(final) <= TIDY_MAX_OPS and time.monotonic() < deadline:
        try:
            verification.symbolic_zero = bool(sp.simplify(sp.diff(final, symbol) - f) == 0)
        except Exception:
            verification.symbolic_zero = False

    notes = [
        "This is one antiderivative: add an arbitrary constant, which may differ on each "
        "connected piece of the domain."
    ]
    if final.has(*SPECIAL_FUNCTIONS):
        notes.append("The result uses special functions that are not elementary.")
    if symbol not in f.free_symbols:
        notes.append(f"The integrand does not depend on {variable}.")
    return IntegrateResult(
        status=Status.OK,
        notation_latex=notation,
        result_latex=to_latex(final),
        result_text=str(final),
        verification=verification,
        notes=notes,
        message="Integrated with SymPy; the antiderivative was verified by a numerical derivative.",
        **base,
    )


STRATEGY_NAMES = frozenset(
    {
        "auto",
        "substitution",
        "parts",
        "trigonometric",
        "partial_fractions",
        "parity",
        "reflection",
        "frullani",
        "schwinger",
        "parameter_differentiation",
        "numerical",
    }
)


class _DirectTimeout(BaseException):  # not an Exception: SymPy's broad handlers must not swallow it
    """The direct route used its share of the time budget."""


@contextmanager
def _share_of_budget(seconds: float) -> Iterator[None]:
    """Interrupt the block after `seconds` (main thread of a POSIX process); otherwise do nothing.

    The sandbox child runs operations in its main thread, so a SymPy integral that would use the
    whole budget (`sin(x)**n / (sin(x)**n + cos(x)**n)` does) is cut short and the strategies still
    get their turn.
    """
    usable = (
        seconds > 0
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    if not usable:
        yield
        return

    def interrupt(signum: int, frame: object) -> None:
        raise _DirectTimeout

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, seconds, REPEAT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


DIRECT_SHARE = 0.6  # of the time budget, when strategies are available to take over


def integrate(
    data: ExpressionInput,
    variable: str,
    limits: Limits,
    lower: str | None = None,
    upper: str | None = None,
    strategy: str | None = None,
    parameter: str | None = None,
    kind: IntegralKind | None = None,
    target: str | None = None,
    verdict_only: bool = False,
    bound_order: str | None = None,
    parameter_bounds: dict[str, list[str]] | None = None,
) -> IntegrateResult:
    """Improper integrals first (`improper.gate`: singular points, infinite ends, principal value), then the ordinary
    routes (`_integrate_routes`), whose result carries the convergence report when there is one."""
    if kind is not None and (lower is None or upper is None):
        return _fail(Status.PARSE_ERROR, "A kind of integral needs both bounds.")
    if (target is not None or verdict_only) and (lower is None or upper is None or parameter):
        return _fail(
            Status.PARSE_ERROR,
            "A claimed value or a convergence question needs a definite integral: send the integrand alone "
            "(no \\int and no dx) and give both bounds in `lower` and `upper`.",
        )
    if parameter_bounds:
        if bound_order or parameter or strategy or kind or verdict_only:
            return _fail(
                Status.PARSE_ERROR,
                "A bound on a parameter cannot be combined with bound_order, parameter, strategy, kind or "
                "convergence_only: ask for the plain value or give a claimed value.",
            )
        return _integrate_bounded(data, variable, limits, lower, upper, target, parameter_bounds)
    if bound_order is not None:
        return _integrate_ordered(
            data,
            variable,
            limits,
            lower,
            upper,
            bound_order,
            strategy,
            parameter,
            kind,
            target,
            verdict_only,
        )
    report: ImproperReport | None = None
    if lower is not None and upper is not None and parameter is None:
        from .improper import gate
        from .ops import parse_expression

        started = time.monotonic()
        deadline = started + 0.8 * limits.timeout_seconds
        try:
            f = parse_expression(data, limits)
            symbol = Builder(data.assumptions, limits).symbol(variable)
            low, high = _bound(lower, data, limits), _bound(upper, data, limits)
            ok = not (symbol.is_integer or symbol.is_rational) and (
                bound_conditions(low, high, symbol) is None
            )
        except MinervaMathError:
            ok = False
        if ok:
            done, report = gate(
                f,
                symbol,
                low,
                high,
                kind=kind,
                target=target,
                verdict_only=verdict_only,
                data=data,
                limits=limits,
                base={"input_latex": to_latex(f), "variable": variable},
                notation=str(to_latex(sp.Integral(f, (symbol, low, high)))),
                deadline=deadline,
            )
            if isinstance(done, IntegrateResult):
                blocking = done.status is not Status.OK
                if strategy is None:
                    done.strategy = StrategyReport(
                        technique="direct", verification="numerically_checked"
                    )
                    if done.status is Status.OK:
                        _attach_estimate_to_improper(done, f, symbol, low, high)
                    return done
                # an explicit strategy: the ordinary routes run, but a verdict that no value exists is final
                routed = _integrate_routes(
                    data, variable, limits, lower, upper, strategy, parameter
                )
                if blocking and routed.status is Status.OK:
                    return done
                if routed.improper is None:
                    routed.improper = done.improper
                return routed
    result = _integrate_routes(data, variable, limits, lower, upper, strategy, parameter)
    if report is not None and result.improper is None:
        result.improper = report
    if target is not None and lower is not None and upper is not None:
        result = _ordinary_claim(result, data, variable, lower, upper, target, limits)
    if (
        report is not None
        and report.verdict == "not_verified"
        and "declared real" in (report.reason or "")
        and result.status is Status.NOT_VERIFIED
        and "quadrature" in result.message
    ):
        result.message = (
            "The sign or real-ness of a parameter in the exponent is not declared, so convergence cannot be "
            f"decided. {_declare_hint(report.reason)} and ask again."
        )
    return result


def _ordinary_claim(
    result: IntegrateResult,
    data: ExpressionInput,
    variable: str,
    lower: str,
    upper: str,
    target: str,
    limits: Limits,
) -> IntegrateResult:
    """The user's claimed value (`target`) of an ordinary definite integral, judged against quadrature of the ORIGINAL
    integrand, never against the route's closed form (QA after PR 308: the target was silently dropped here, and the
    model called an identity confirmed that no tool had compared).

    As on the improper path, the verified value is then not shown: only whether the user's value agrees. A target
    without parameters is compared to the digits it states (`improper._claim`); one with parameters is checked by
    `check_definite` at sampled parameter values. `differs` needs enough reliable points and a disagreement at one of
    them; anything less is `not_confirmed`, never `differs`."""
    from .improper import _claim
    from .ops import parse_expression

    if result.status not in (Status.OK, Status.UNSUPPORTED, Status.NOT_VERIFIED):
        return result
    if result.improper is not None and result.improper.verdict not in (
        "converges_absolutely",
        "converges_conditionally",
    ):
        return result  # no value exists or convergence is undecided: the claim cannot be compared
    deadline = time.monotonic() + 0.3 * limits.timeout_seconds
    verdict: ClaimVerdict = "not_confirmed"
    claimed: sp.Expr | None = None
    try:
        f = parse_expression(data, limits)
        symbol = Builder(data.assumptions, limits).symbol(variable)
        low, high = _bound(lower, data, limits), _bound(upper, data, limits)
    except MinervaMathError:
        f = None
    note: str | None = None
    if f is not None:
        try:
            claimed = parse_expression(
                ExpressionInput(input=target, format=data.format, assumptions=data.assumptions),
                limits,
            )
        except MinervaMathError:
            note = target_note(target, data, limits, set())
    if f is not None and claimed is not None and claimed.is_real is not False:
        known = (f.free_symbols | low.free_symbols | high.free_symbols) - {symbol}
        extra = claimed.free_symbols - known
        if extra or symbol in claimed.free_symbols:
            verdict = "not_confirmed"  # a symbol the integral does not have cannot be compared
            note = target_note(target, data, limits, known)
        elif not (known or claimed.free_symbols):
            pair = _quad_value(f, symbol, low, high, deadline)
            verdict = _claim(claimed, target, pair[0] if pair else None, pair[1] if pair else None)
        else:
            q = check_definite(f, symbol, low, high, claimed, deadline=deadline)
            if q.passed:
                verdict = "confirmed"
            elif q.points_checked >= MIN_VALID_POINTS and q.note == QUAD_DISAGREES:
                verdict = "differs"
    result.claimed_latex = None if claimed is None else str(to_latex(claimed))
    result.claim_verdict = verdict
    result.claim_note = note if verdict == "not_confirmed" else None
    if verdict != "not_confirmed" or result.status is Status.OK:
        # the value is withheld whatever the verdict, so a claim check never reveals it
        result.result_latex = None
        result.result_text = None
        result.numeric = None
        result.numeric_error = None
        result.representation_latex = None
        if result.result_kind == "numeric":
            result.result_kind = "closed_form"
    if verdict != "not_confirmed":
        result.status = Status.OK
        result.message = "The user's value was compared with quadrature of the integrand; the verified value is not shown."
    return result


def target_note(
    text: str, data: ExpressionInput, limits: Limits, known: set[sp.Symbol]
) -> str | None:
    """Why the claimed value `text` cannot be compared, in words safe to show: the parser's own refusal (it names
    the spelling that is read), or the symbols it has that the integral (`known`) does not. None when it reads and
    every symbol is known: then the comparison itself was inconclusive."""
    from .ops import parse_expression

    try:
        claimed = parse_expression(
            ExpressionInput(input=text, format=data.format, assumptions=data.assumptions), limits
        )
    except MinervaMathError as exc:
        return f"the claimed value could not be read: {exc}"
    extra = sorted(str(s) for s in claimed.free_symbols - known)
    if extra:
        return (
            "the claimed value has symbol(s) the integral does not have ("
            + ", ".join(extra)
            + "), so it cannot be compared"
        )
    return None


def _quad_value(
    f: sp.Expr, symbol: sp.Symbol, low: sp.Expr, high: sp.Expr, deadline: float
) -> tuple[mpmath.mpf, float] | None:
    """Adaptive quadrature of the original integrand at a parameter-free point, with its error estimate."""
    if time.monotonic() > deadline or contains_indexed(f):
        return None
    try:
        with mpmath.workdps(QUAD_DPS):
            fn = sp.lambdify(symbol, f, "mpmath")
            a, b = _mp(low), _mp(high)
            if low.is_finite and high.is_finite and not _grid_is_clean(fn, a, b):
                return None
            got, err = mpmath.quad(fn, [a, b], error=True)
            if got != got or (isinstance(got, mpmath.mpc) and abs(got.imag) > QUAD_ERROR_TOL):
                return None
            value = mpmath.mpf(got.real) if isinstance(got, mpmath.mpc) else mpmath.mpf(got)
            if err > QUAD_ERROR_TOL * max(1.0, float(abs(value))):
                return None
            return value, float(err)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None


def _integrate_ordered(
    data: ExpressionInput,
    variable: str,
    limits: Limits,
    lower: str | None,
    upper: str | None,
    bound_order: str,
    strategy: str | None,
    parameter: str | None,
    kind: IntegralKind | None,
    target: str | None,
    verdict_only: bool,
) -> IntegrateResult:
    """A definite integral whose bound order is the USER's premise (`bound_order`).

    Only where the declared assumptions leave the order undecided: if they decide it (and agree) the
    ordinary routes run unchanged and the result carries no premise. Only SymPy's direct route runs
    with a premise: the strategies and the convergence analysis sample or reason about the interval
    without knowing the order, so they are not used, and a request that needs them is refused.
    """
    if bound_order not in BOUND_ORDERS:
        return _fail(Status.PARSE_ERROR, "`bound_order` is lower_lt_upper or upper_lt_lower.")
    if lower is None or upper is None:
        return _fail(Status.PARSE_ERROR, "`bound_order` needs both bounds.")
    if (
        parameter is not None
        or strategy is not None
        or kind is not None
        or target is not None
        or verdict_only
    ):
        return _fail(
            Status.PARSE_ERROR,
            "`bound_order` cannot be combined with parameter, strategy, kind, target or "
            "convergence_only: ask for the plain value first.",
        )
    from .ops import parse_expression

    try:
        parse_expression(data, limits)
        symbol = Builder(data.assumptions, limits).symbol(variable)
        low, high = _bound(lower, data, limits), _bound(upper, data, limits)
    except MinervaMathError:
        return _integrate_direct(data, variable, limits, lower, upper)  # reports the parse problem
    undecided = bound_conditions(low, high, symbol) is not None
    contradicted = bound_conditions(low, high, symbol, order=bound_order) is not None
    if not undecided and not contradicted:
        return integrate(
            data, variable, limits, lower, upper
        )  # decided by the assumptions: no premise
    # The improper gate is not run (it samples without the order): a singularity inside the interval
    # shows as unreliable quadrature, which counts as no agreement. A contradiction is reported by the
    # direct route's bound check.
    return _integrate_direct(data, variable, limits, lower, upper, bound_order)


def _integrate_bounded(
    data: ExpressionInput,
    variable: str,
    limits: Limits,
    lower: str | None,
    upper: str | None,
    target: str | None,
    bounds: dict[str, list[str]],
) -> IntegrateResult:
    """A definite integral whose parameters lie in a region the USER stated (`a > 1`, `s >= 4`).

    Only SymPy's direct route runs (the strategies and `improper.gate` do not know the region). Every condition
    it reports, the convergence condition of the exact analysis and the order of the bounds must be shown to
    hold throughout the region (`parameter_bounds.implied`); quadrature then samples only there. The result is
    conditional on the stated bounds. With a `target` only the verdict is returned, as in `_ordinary_claim`.
    """
    from .ops import parse_expression

    if lower is None or upper is None:
        return _fail(Status.PARSE_ERROR, "A bound on a parameter needs a definite integral.")
    deadline = time.monotonic() + 0.8 * limits.timeout_seconds
    try:
        named = read_regions(bounds, data.assumptions)
        data = data.model_copy(update={"assumptions": with_flags(data.assumptions, named)})
        f = parse_expression(data, limits)
        builder = Builder(data.assumptions, limits)
        symbol = builder.symbol(variable)
        regions = {builder.symbol(name): region for name, region in named.items()}
        low, high = _bound(lower, data, limits), _bound(upper, data, limits)
    except LimitError as exc:
        return _fail(Status.RESOURCE_LIMIT, str(exc), variable=variable)
    except UnsupportedInput as exc:
        return _fail(Status.UNSUPPORTED, str(exc), variable=variable)
    except MinervaMathError as exc:
        return _fail(Status.PARSE_ERROR, str(exc), variable=variable, diagnostic=diagnostic_of(exc))
    base: dict[str, object] = {"input_latex": to_latex(f), "variable": variable}
    parameters = (f.free_symbols | low.free_symbols | high.free_symbols) - {symbol}
    strangers = sorted(s.name for s in regions if s not in parameters)
    if strangers:
        return _fail(
            Status.PARSE_ERROR,
            f"A bound was given for {', '.join(strangers)}, which is not a parameter of this integral "
            "(the range of the variable of integration goes in `lower` and `upper`).",
            **base,
        )
    if symbol in low.free_symbols or symbol in high.free_symbols:
        return _fail(
            Status.PARSE_ERROR, "A bound cannot contain the variable of integration.", **base
        )
    if symbol.is_integer or symbol.is_rational:
        return _fail(Status.UNSUPPORTED, f"{variable} is not a continuous variable.", **base)
    problem = bound_conditions(low, high, symbol)
    if problem is not None and not (
        low.is_extended_real and high.is_extended_real and decided_sign(high - low, regions)
    ):
        status, message, conditions = problem
        return _fail(status, message, conditions_latex=conditions, **base)
    unmet = _unmet_convergence(f, symbol, low, high, regions, deadline)
    if unmet is not None:
        return _fail(
            Status.CONDITIONS_NOT_SATISFIED,
            "The integral does not converge for every value your bounds allow.",
            conditions_latex=unmet,
            **base,
        )
    result = definite_value(
        f,
        symbol,
        low,
        high,
        notation=str(to_latex(sp.Integral(f, (symbol, low, high)))),
        base=base,
        deadline=deadline,
        regions=regions,
    )[1]
    if target is None or result.status is not Status.OK:
        return result
    return _bounded_claim(result, data, f, symbol, low, high, target, limits, regions, deadline)


def _unmet_convergence(
    f: sp.Expr,
    symbol: sp.Symbol,
    low: sp.Expr,
    high: sp.Expr,
    regions: dict[sp.Symbol, Region],
    deadline: float,
) -> list[str] | None:
    """What the exact convergence analysis found that the region does not guarantee (a divergence is `[]`).

    None when it converges, needs nothing, or could not be analysed: SymPy's own conditions and quadrature
    still decide then."""
    from .improper import classify, run_with_clock, scan

    if low.free_symbols or high.free_symbols:
        return None
    try:
        sc = run_with_clock(deadline, lambda: scan(f, symbol, low, high))
        if sc.trivial:
            return None
        found = run_with_clock(deadline, lambda: classify(sc, symbol))
    except Exception:  # not analysed is not a verdict
        return None
    if found.verdict == "diverges":
        return []
    if found.verdict == "conditional" and not implied(found.condition, regions):
        return [str(to_latex(found.condition))]
    return None


def _bounded_claim(
    result: IntegrateResult,
    data: ExpressionInput,
    f: sp.Expr,
    symbol: sp.Symbol,
    low: sp.Expr,
    high: sp.Expr,
    target: str,
    limits: Limits,
    regions: dict[sp.Symbol, Region],
    deadline: float,
) -> IntegrateResult:
    """The user's claimed value inside the stated region, against quadrature of the integrand; value withheld."""
    from .ops import parse_expression

    known = (f.free_symbols | low.free_symbols | high.free_symbols) - {symbol}
    verdict: ClaimVerdict = "not_confirmed"
    note = target_note(target, data, limits, known)
    claimed: sp.Expr | None = None
    if note is None:
        claimed = parse_expression(
            ExpressionInput(input=target, format=data.format, assumptions=data.assumptions), limits
        )
        check = check_definite(f, symbol, low, high, claimed, deadline=deadline, regions=regions)
        if check.passed:
            verdict = "confirmed"
        elif check.note == QUAD_DISAGREES:
            verdict = "differs"
        result.quadrature = check
    result.claimed_latex = None if claimed is None else str(to_latex(claimed))
    result.claim_verdict = verdict
    result.claim_note = note
    result.result_latex = result.result_text = result.numeric = None
    listed = ", ".join(f"${g.latex}$" for g in result.given)
    result.message = (
        f"The user's value was compared with quadrature of the integrand for {listed} only (the user's premise); "
        "the verified value is not shown."
    )
    return result


def _declare_hint(reason: str) -> str:
    """The parameters the improper analysis named, as an instruction ("Declare n real ..."), from its reason."""
    found = re.search(
        r"\(([A-Za-z0-9_, ]+)\) must be declared real|declare ([A-Za-z0-9_, ]+) real", reason
    )
    names = (found.group(1) or found.group(2)).strip() if found else ""
    if not names:
        return "Declare the parameter real (or give its sign)"
    return f"Declare {names} real (or give its sign, for example positive)"


def _integrate_routes(
    data: ExpressionInput,
    variable: str,
    limits: Limits,
    lower: str | None = None,
    upper: str | None = None,
    strategy: str | None = None,
    parameter: str | None = None,
) -> IntegrateResult:
    """Integrate, trying SymPy's route first and the deterministic strategies where it fails.

    With `parameter`, the answer is instead the derivative of the definite integral with respect
    to that parameter, by the Leibniz rule (`leibniz.differentiate_under_integral`).

    The direct route is unchanged and runs first (within a share of the time budget, so that the
    strategies can still run). If it is `unsupported` or `not_verified`, `integration_strategy.explore`
    tries the promising techniques, each candidate verified by the same independent checkers
    against the original integrand. With `strategy` (`auto` or a technique name) the strategies run
    first and their result, with its explanation, is the answer; SymPy's route is the fallback.
    The answer carries a `StrategyReport`: the technique, why it applies, its steps, what else was
    suggested and what was tried.
    """
    from .integration_strategy.explore import explore, suggest
    from .integration_strategy.models import Attempt, StrategyReport
    from .ops import parse_expression

    if strategy is not None and strategy not in STRATEGY_NAMES:
        return _fail(Status.PARSE_ERROR, "Unknown integration strategy.")
    if parameter is not None:
        if strategy is not None:
            return _fail(
                Status.PARSE_ERROR,
                "A strategy cannot be combined with `parameter` (differentiation under the "
                "integral sign).",
            )
        from .leibniz import differentiate_under_integral

        return differentiate_under_integral(data, variable, parameter, limits, lower, upper)
    started = time.monotonic()
    deadline = started + 0.8 * limits.timeout_seconds
    if (lower is None) != (upper is None):
        return _integrate_direct(data, variable, limits, lower, upper)
    try:
        f = parse_expression(data, limits)
        symbol = Builder(data.assumptions, limits).symbol(variable)
        low = _bound(lower, data, limits) if lower is not None else None
        high = _bound(upper, data, limits) if upper is not None else None
    except MinervaMathError:
        return _integrate_direct(data, variable, limits, lower, upper)
    if symbol.is_integer or symbol.is_rational:
        return _integrate_direct(data, variable, limits, lower, upper)
    if low is not None and high is not None and bound_conditions(low, high, symbol) is not None:
        return _integrate_direct(data, variable, limits, lower, upper)  # it reports the condition

    suggestions = suggest(f, symbol, low, high)
    only = None if strategy in (None, "auto") else strategy

    def run_explore() -> object:
        return explore(
            f,
            symbol,
            low,
            high,
            limits=limits,
            deadline=deadline,
            assumptions=data.assumptions,
            only=only,  # type: ignore[arg-type]
        )

    def run_direct(share: float) -> IntegrateResult:
        try:
            with _share_of_budget(share):
                return _integrate_direct(data, variable, limits, lower, upper)
        except _DirectTimeout:
            return _fail(
                Status.UNSUPPORTED,
                "SymPy's route did not finish within its share of the time budget.",
                input_latex=to_latex(f),
                variable=variable,
            )

    from .integration_strategy.explore import Explored

    if strategy is not None:
        explored = run_explore()
        assert isinstance(explored, Explored)  # noqa: S101
        if explored.expr is not None or explored.estimate is not None:
            return _from_strategy(IntegrateResult(status=Status.OK), explored, f, symbol, low, high)
        direct = run_direct(0.0)
        report = explored.report
        if direct.status is Status.OK:
            direct.strategy = StrategyReport(
                technique="direct",
                suggestions=suggestions,
                verification=_direct_level(direct),
                attempts=[*report.attempts, Attempt(technique="direct", outcome="verified")],
                candidates_rejected=report.candidates_rejected,
            )
        else:
            direct.strategy = report
        return direct

    direct = run_direct(DIRECT_SHARE * (deadline - started) if suggestions else 0.0)
    if direct.status is Status.OK:
        direct.strategy = StrategyReport(
            technique="direct", suggestions=suggestions, verification=_direct_level(direct)
        )
        return direct
    if direct.status not in (Status.UNSUPPORTED, Status.NOT_VERIFIED):
        direct.strategy = StrategyReport(suggestions=suggestions)
        return direct

    explored = run_explore()
    assert isinstance(explored, Explored)  # noqa: S101
    report = explored.report
    if explored.expr is None and explored.estimate is None:
        direct.strategy = report
        if report.attempts or report.suggestions:
            direct.notes.append(
                "Other techniques were tried or are suggested: see the strategy report."
            )
        return direct
    if explored.estimate is not None:
        # Found without being asked: the status stays what the direct route reported (no closed
        # form), and the estimate rides along, labelled. Only an explicit request makes it `ok`.
        direct.numeric = explored.estimate.value
        direct.numeric_error = explored.estimate.error
        direct.result_kind = "numeric"
        direct.strategy = report
        direct.notes.append(
            "A numerical estimate is shown; it is not a closed form. Ask for the numerical "
            "strategy to get it as a result."
        )
        return direct
    return _from_strategy(direct, explored, f, symbol, low, high)


def _attach_estimate_to_improper(
    result: IntegrateResult,
    f: sp.Expr,
    symbol: sp.Symbol,
    low: sp.Expr | None,
    high: sp.Expr | None,
) -> None:
    """A convergent improper integral whose value has no verified closed form still has a number: the labelled
    numerical estimate (two independent rules agreeing, `integration_strategy.numeric`), shown beside the exact
    convergence verdict and never as a formula. Nothing is added if the verdict is not convergence, a value is
    already shown, or the two rules do not agree."""
    improper = result.improper
    if (
        improper is None
        or low is None
        or high is None
        or result.result_latex is not None
        or result.numeric is not None
        or result.integral_kind != "improper"
        or improper.verdict not in ("converges_absolutely", "converges_conditionally")
        or f.free_symbols - {symbol}
        or low.free_symbols
        or high.free_symbols
        or not (low.is_finite and high.is_finite)
    ):
        return
    from .integration_strategy import numeric

    estimate = numeric.estimate(f, symbol, low, high)
    if isinstance(estimate, str):
        return
    result.numeric = estimate.value
    result.numeric_error = estimate.error
    result.result_kind = "numeric"
    result.message = result.message.replace(
        " No closed-form value could be verified against quadrature, so no value is shown.",
        " No closed-form value could be verified against quadrature; a numerical estimate is shown instead.",
    )
    result.notes.append(
        "No closed form was verified, so the value is a numerical estimate (two independent quadrature rules "
        "agreed to the stated error), not a formula. The convergence verdict is exact."
    )


def _direct_level(result: IntegrateResult) -> str:
    if result.verification is not None and result.verification.symbolic_zero:
        return "proved"
    return "numerically_checked"


def _from_strategy(
    base: IntegrateResult,
    explored: object,
    f: sp.Expr,
    symbol: sp.Symbol,
    low: sp.Expr | None,
    high: sp.Expr | None,
) -> IntegrateResult:
    """The IntegrateResult for a verified strategy result."""
    from .integration_strategy.explore import Explored

    assert isinstance(explored, Explored)  # noqa: S101 - the caller passes what explore returned
    report = explored.report
    definite = low is not None and high is not None
    notation = (
        to_latex(sp.Integral(f, (symbol, low, high)))
        if definite
        else to_latex(sp.Integral(f, symbol))
    )
    common = {
        "input_latex": to_latex(f),
        "variable": symbol.name,
        "definite": definite,
        "lower_latex": to_latex(low) if low is not None else None,
        "upper_latex": to_latex(high) if high is not None else None,
        "notation_latex": notation,
        "strategy": report,
    }
    technique = (report.technique or "").replace("_", " ")
    if explored.estimate is not None:
        est = explored.estimate
        return IntegrateResult(
            status=Status.OK,
            numeric=est.value,
            numeric_error=est.error,
            result_kind="numeric",
            notes=[report.note],
            message=(
                "No closed form was found. This is a numerical estimate only: two independent "
                "quadrature rules agreed to the stated error."
            ),
            **common,
        )
    value = explored.expr
    assert value is not None  # noqa: S101 - checked by the caller
    numeric = None
    if not value.free_symbols:
        try:
            numeric = str(sp.N(value, 15))
        except (TypeError, ValueError):
            numeric = None
    notes = (
        ["Checked against numerical quadrature, not against an antiderivative."]
        if definite
        else [
            "This is one antiderivative: add an arbitrary constant, which may differ on each "
            "connected piece of the domain."
        ]
    )
    return IntegrateResult(
        status=Status.OK,
        result_latex=to_latex(value),
        result_text=str(value),
        numeric=numeric,
        quadrature=explored.quadrature,
        verification=explored.antiderivative,
        notes=notes,
        message=f"Integrated by {technique}; the result was verified independently of the technique.",
        **common,
    )
