"""The ``sums`` operation: linearity, constants, factoring, log of a product and derivatives of finite sums.

A rewrite is shown only if the original and the result agree on every explicit instance (several sizes,
independent data per element); the derivative also passes the independent numerical derivative on every
instance. Agreement is reported as "checked for n = ...", never as a proof for every n.
"""

from __future__ import annotations

import time

import mpmath
import sympy as sp

from ..build import MAX_CONSTANT_RANGE, MAX_NUMERIC_RANGE
from ..distributions.models import Condition
from ..errors import (
    LimitError,
    MinervaMathError,
    RangeNotProvable,
    UnsupportedInput,
    diagnostic_of,
)
from ..latexprint import to_latex, to_text
from ..models import ExpressionInput, Limits, Status
from ..notation.models import InputDiagnostic
from ..ops import parse_expression
from ..verify import constant_decimal
from . import rewrite
from .instantiate import InstanceError, check_derivative_indexed, explicit, verify_equal_indexed
from .means import resolve_sample_means, undeclared_means
from .models import InstanceVerification, SumReason, SumsInput, SumsResult, SumStep

MAX_SHOWN_DIGITS = 120  # of an exact total shown as a fraction; a longer one is given as a decimal

TITLES = {
    "expand": "Finite sum or product expansion",
    "evaluate_constant": "Closed form of a sum without data",
    "factor": "Product of sums",
    "log_of_product": "Logarithm of a product",
    "differentiate": "Derivative of a finite sum",
    "check": "Check an answer",
    "combine_exponentials": "Finite product of exponentials",
}


def _fail(
    data: SumsInput,
    status: Status,
    reason: SumReason | None,
    message: str,
    started: float,
    diagnostic: InputDiagnostic | None = None,
) -> SumsResult:
    return SumsResult(
        status=status,
        action=data.action,
        reason=reason,
        message=message,
        diagnostic=diagnostic,
        duration_ms=(time.monotonic() - started) * 1000,
    )


def _read(text: str, data: SumsInput, limits: Limits) -> sp.Expr:
    return parse_expression(
        ExpressionInput(
            input=text, format=data.expression.format, assumptions=data.expression.assumptions
        ),
        limits,
        allow_sums=True,
        # a sum of plain numbers is added up exactly; everything else keeps the bound of the instance checks
        max_numeric_range=MAX_CONSTANT_RANGE
        if data.action == "evaluate_constant"
        else MAX_NUMERIC_RANGE,
    )


def _long_sums(expr: sp.Expr) -> bool:
    """Whether a numeric range is longer than the instance checks allow. Such an expression is accepted only as a sum
    of rational numbers: no symbol, no data, no product, every term rational (tried on the first terms here, and
    the exact total has to be a rational number too)."""
    long = [
        node
        for node in expr.atoms(sp.Sum, sp.Product)
        for _, lower, upper in node.limits
        if lower.is_Integer and upper.is_Integer and upper - lower + 1 > MAX_NUMERIC_RANGE
    ]
    if not long:
        return False
    refusal = (
        f"a numeric range is limited to {MAX_NUMERIC_RANGE} terms; up to {MAX_CONSTANT_RANGE} are added up only for a "
        "sum of rational numbers with no symbol in it"
    )
    if expr.free_symbols or expr.atoms(sp.Product, sp.Indexed):
        raise LimitError(refusal)
    for node in long:
        first = node.function.subs({index: lower for index, lower, _ in node.limits})
        second = node.function.subs({index: lower + 1 for index, lower, _ in node.limits})
        if len(node.limits) > 1 or node.function.atoms(sp.Sum):
            raise LimitError(refusal)
        if first.has(sp.zoo, sp.nan) or second.has(sp.zoo, sp.nan):
            raise MinervaMathError("a term of the sum is undefined (a division by zero)")
        if not (first.is_Rational and second.is_Rational):
            raise LimitError(refusal)
    return True


def _digits(total: sp.Expr) -> int:
    """About how many digits the fraction p/q has (without writing it: Python refuses to print a huge integer)."""
    p, q = sp.fraction(total)
    return int((int(p).bit_length() + int(q).bit_length()) * 0.30103) + 1


def _added_up(expr: sp.Expr, total: sp.Expr) -> bool:
    """A second value of a long constant sum: its terms in floating point at 60 digits, smallest index last. True if
    it agrees with the exact `total` to 40 digits."""

    def value(node: sp.Basic) -> mpmath.mpf:
        if isinstance(node, sp.Sum):
            ((index, lower, upper),) = node.limits
            term = sp.lambdify(index, node.function, "mpmath")
            return mpmath.fsum(
                mpmath.mpf(term(mpmath.mpf(k))) for k in range(int(upper), int(lower) - 1, -1)
            )
        if not node.has(sp.Sum):
            return mpmath.mpf(str(sp.N(node, 70)))
        return sp.lambdify(slots := [sp.Dummy() for _ in node.args], node.func(*slots), "mpmath")(
            *[value(a) for a in node.args]
        )

    with mpmath.workdps(60):
        if not total.is_Rational:
            return False
        exact = mpmath.mpf(int(total.p)) / int(total.q)
        return bool(abs(value(expr) - exact) <= mpmath.mpf(10) ** -40 * max(1, abs(exact)))


def sums(data: SumsInput, limits: Limits) -> SumsResult:
    started = time.monotonic()
    if data.action == "combine_exponentials":
        from .selected_rewrite import combine_exponentials

        result = combine_exponentials(data, limits)
        result.duration_ms = (time.monotonic() - started) * 1000
        return result
    try:
        expr = _read(data.expression.input, data, limits)
        candidate: sp.Expr | None = None
        if data.action == "check":
            text = (data.candidate or {}).get("result")
            if text is None:
                return _fail(
                    data, Status.PARSE_ERROR, "missing_candidate", "no answer to check", started
                )
            candidate = _read(text, data, limits)
            expr, candidate = resolve_sample_means([expr, candidate], data.sample_means)
        else:
            (expr,) = resolve_sample_means([expr], data.sample_means)
    except RangeNotProvable as exc:
        return _fail(data, Status.CONDITIONS_NOT_SATISFIED, "range_not_provable", str(exc), started)
    except LimitError as exc:
        return _fail(data, Status.RESOURCE_LIMIT, "resource_limit", str(exc), started)
    except UnsupportedInput as exc:
        return _fail(data, Status.UNSUPPORTED, "unsupported_form", str(exc), started)
    except MinervaMathError as exc:
        return _fail(data, Status.PARSE_ERROR, "parse_error", str(exc), started, diagnostic_of(exc))

    conditions: list[Condition] = []
    try:
        long = data.action == "evaluate_constant" and _long_sums(expr)
        result = explicit(expr) if long else _apply(data, expr, candidate, conditions)
    except (InstanceError, LimitError) as exc:
        return _fail(data, Status.RESOURCE_LIMIT, "resource_limit", str(exc), started)
    except MinervaMathError as exc:
        return _fail(data, Status.PARSE_ERROR, "parse_error", str(exc), started)
    if isinstance(result, SumsResult):  # a refusal from the rewrite itself
        result.duration_ms = (time.monotonic() - started) * 1000
        return result
    if data.action != "check" and not long and sp.srepr(result) == sp.srepr(expr):
        decimal = constant_decimal(expr)
        return SumsResult(
            status=Status.UNCHANGED,
            action=data.action,
            input_latex=to_latex(expr),
            decimal=decimal,
            message=(
                f"there is no sum left to evaluate: this is the number {decimal} (15 significant digits)"
                if decimal is not None
                else "nothing to rewrite in this form"
            ),
            duration_ms=(time.monotonic() - started) * 1000,
        )

    try:
        if data.action == "differentiate":
            variable = _variable(data, expr)
            derivative, sizes = check_derivative_indexed(expr, variable, result)
            verification = InstanceVerification(
                sizes=sizes,
                instances_checked=len(sizes),
                instances_agreed=len(sizes) if derivative.passed else 0,
                passed=derivative.passed,
                note=derivative.note,
            )
            passed = derivative.passed
        elif long:
            derivative = None
            passed = _added_up(expr, result)
            verification = InstanceVerification(
                method="exact addition of the terms, against the same terms added at 60 digits",
                sizes=[{}],
                instances_checked=1,
                instances_agreed=int(passed),
                passed=passed,
            )
        else:
            derivative = None
            verification = verify_equal_indexed(expr, result)
            passed = verification.passed
    except InstanceError as exc:
        return _fail(data, Status.RESOURCE_LIMIT, "resource_limit", str(exc), started)

    elapsed = (time.monotonic() - started) * 1000
    if passed and long and _digits(result) > MAX_SHOWN_DIGITS:
        decimal = constant_decimal(result)
        return SumsResult(
            status=Status.UNCHANGED,
            action=data.action,
            input_latex=to_latex(expr),
            decimal=decimal,
            verification=verification,
            message=f"the sum is {decimal} (15 significant digits): its exact fraction, too long to show, was computed "
            "exactly and agrees with the terms added at 60 digits",
            duration_ms=elapsed,
        )
    if not passed:
        return SumsResult(
            status=Status.NOT_VERIFIED,
            action=data.action,
            reason="verification_failed",
            input_latex=to_latex(expr),
            verification=verification,
            derivative_verification=derivative,
            message="the result did not agree with the original on explicit instances; not shown"
            + _plain_mean_note([expr, *([candidate] if candidate is not None else [])], data),
            duration_ms=elapsed,
        )
    return SumsResult(
        status=Status.OK,
        action=data.action,
        input_latex=to_latex(expr),
        result_latex=to_latex(result),
        result_text=to_text(result),
        steps=[
            SumStep(
                title=TITLES[data.action],
                before_latex=to_latex(expr),
                after_latex=to_latex(result),
                after_text=to_text(result),
            )
        ],
        verification=verification,
        derivative_verification=derivative,
        conditions=conditions,
        message=verification.describe() + _constant_terms_note(expr),
        duration_ms=elapsed,
    )


def _constant_terms_note(expr: sp.Expr) -> str:
    """Says so when the terms of a sum do not contain its index, so the sum is copies of one value: usual for
    `n c`, but also what a finished sum wrapped in another sum looks like (it is then too big by that factor)."""
    for node in sorted(expr.atoms(sp.Sum), key=sp.default_sort_key):
        for index, low, high in node.limits:
            if node.function.has(index) or node.function == 1 or node.function.is_Symbol:
                continue
            copies = to_latex(sp.simplify(high - low + 1))
            return (
                f". The terms do not contain the index {index}, so this sum is {copies} times one value; if the "
                "expression was already the whole sum, send it without the outer sum"
            )
    return ""


def _plain_mean_note(exprs: list[sp.Expr], data: SumsInput) -> str:
    plain = undeclared_means(exprs, data.sample_means)
    if not plain:
        return ""
    names = ", ".join(f"\\bar{{{n}}}" for n in plain)
    return (
        f". {names} was read as an independent symbol, not as a mean; if it is the sample mean, "
        "declare it in sample_means"
    )


def _variable(data: SumsInput, expr: sp.Expr) -> sp.Symbol:
    found = [s for s in expr.free_symbols if isinstance(s, sp.Symbol) and s.name == data.variable]
    if not found:
        raise MinervaMathError(f"the variable {data.variable!r} does not occur in the expression")
    return found[0]


def _apply(
    data: SumsInput, expr: sp.Expr, candidate: sp.Expr | None, conditions: list[Condition]
) -> sp.Expr | SumsResult:
    match data.action:
        case "check":
            assert candidate is not None  # noqa: S101 - read above
            return candidate
        case "expand":
            return rewrite.expand_sums(expr)
        case "evaluate_constant":
            return rewrite.evaluate_constant_sums(expr)
        case "factor":
            return rewrite.factor_sums(expr)
        case "log_of_product":
            result, unproved = rewrite.log_of_product(expr)
            if unproved:
                return SumsResult(
                    status=Status.CONDITIONS_NOT_SATISFIED,
                    action=data.action,
                    reason="conditions_unmet",
                    input_latex=to_latex(expr),
                    conditions=[
                        Condition(
                            latex=to_latex(f) + r" > 0",
                            established=False,
                            how="not implied by the declared assumptions",
                        )
                        for f in unproved
                    ],
                    message="log(a b) = log a + log b needs every factor positive",
                )
            for node in expr.atoms(sp.log):
                if isinstance(node.args[0], sp.Product):
                    conditions.append(
                        Condition(
                            latex=to_latex(node.args[0].function) + r" > 0",
                            established=True,
                            how="from the declared assumptions",
                        )
                    )
            return result
        case "differentiate":
            variable = _variable(data, expr)
            bounds = (
                set().union(
                    *[
                        n.limits[k][1].free_symbols | n.limits[k][2].free_symbols
                        for n in expr.atoms(sp.Sum, sp.Product)
                        for k in range(len(n.limits))
                    ]
                )
                if expr.has(sp.Sum, sp.Product)
                else set()
            )
            if variable in bounds:
                raise MinervaMathError("the bounds of a sum depend on the variable")
            return rewrite.differentiate_sums(expr, variable)
    raise MinervaMathError("unknown action")
