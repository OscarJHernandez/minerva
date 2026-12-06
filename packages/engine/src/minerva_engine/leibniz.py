"""Differentiation under the integral sign (the Leibniz rule), checked against the original integral.

For I(t) = integral of f(x, t) dx from a(t) to b(t):

    I'(t) = f(b(t), t) b'(t) - f(a(t), t) a'(t) + integral of df/dt dx from a(t) to b(t).

The rule needs conditions, and they are decided from the declared assumptions, never assumed: the
parameter is real; the bounds are real and their order is decided (`integrate.bound_conditions`);
f and df/dt are continuous for every x between the bounds and every allowed t, and the bounds are
continuously differentiable (`continuity_condition`, a structural test: every denominator provably
nonzero, every non-integer power and logarithm of a provably positive base, only functions that are
continuous everywhere; anything else is undecided). An infinite bound is supported only when the
original integral and the differentiated one both have a value the verified definite-integral route
established (SymPy's convergence conditions implied by the assumptions, quadrature agreeing);
otherwise the result is refused with the reason.

The remaining integral is evaluated by the verified definite-integral route
(`integrate.definite_value`) when it can be; otherwise the result is the Leibniz form with that
integral unevaluated, labelled a representation (`result_kind="representation"`, no `result_latex`),
never a closed form.

Verification is independent of all of that: at sampled parameter values, a fourth-order central
difference in t of adaptive quadrature of the ORIGINAL integral (its bounds moved with t) must agree
with the result, evaluated by quadrature where its integral is unevaluated. A quadrature with a large
error estimate at any sampled point counts as no agreement.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

import mpmath
import sympy as sp

from .build import Builder
from .errors import LimitError, MinervaMathError, UnsupportedInput, diagnostic_of
from .indexed.guard import contains_indexed
from .integrate import (
    FiniteDifferenceVerification,
    IntegrateResult,
    LeibnizReport,
    _bound,
    _fail,
    _grid_is_clean,
    bound_conditions,
    definite_value,
)
from .latexprint import to_latex
from .models import ExpressionInput, Limits, Status
from .verify import MIN_VALID_POINTS, SAMPLE_ATTEMPTS, _sample

FD_DPS = 40
FD_STEP = mpmath.mpf("1e-5")  # relative to max(1, |t|); the stencil's error is O(step^4)
FD_REL_TOL = 1e-9  # a result off by 1e-6 is rejected (test)
FD_QUAD_ERROR_TOL = (
    1e-22  # a quadrature error is divided by the step: it must stay far below FD_REL_TOL
)
FD_POINTS = 6

# Functions continuous at every real (or complex) argument: nothing to decide.
_ENTIRE: tuple[type[sp.Basic], ...] = (
    sp.exp,
    sp.sin,
    sp.cos,
    sp.sinh,
    sp.cosh,
    sp.Abs,
    sp.erf,
)


def continuity_condition(
    expr: sp.Expr, var: sp.Symbol, lower: sp.Expr, upper: sp.Expr
) -> str | None:
    """None if `expr` is provably continuous for x between the bounds; else the condition (LaTeX).

    x is replaced by a real dummy whose sign follows from the bounds (x >= a >= 0 makes it
    nonnegative, and so on); the other symbols keep their declared assumptions. The test is
    structural and errs towards "undecided".
    """
    low, high = (lower, upper) if (upper - lower).is_extended_nonnegative else (upper, lower)
    assumptions: dict[str, bool] = {"real": True}
    if low.is_extended_positive:
        assumptions["positive"] = True
    elif low.is_extended_nonnegative:
        assumptions["nonnegative"] = True
    elif high.is_extended_negative:
        assumptions["negative"] = True
    elif high.is_extended_nonpositive:
        assumptions["nonpositive"] = True
    xi = sp.Dummy("x", **assumptions)
    body = expr.xreplace({var: xi})

    def shown(e: sp.Expr) -> str:
        return str(to_latex(e.xreplace({xi: var})))

    for node in sp.preorder_traversal(body):
        if node.is_Atom or isinstance(node, (sp.Add, sp.Mul)):
            continue
        if isinstance(node, sp.Pow):
            base, power = node.args
            if power.is_integer and power.is_nonnegative:
                continue
            if power.is_integer:
                if base.is_zero is False:
                    continue
                return f"{shown(base)} \\neq 0"
            if base.is_positive:
                continue
            return f"{shown(base)} > 0"
        if isinstance(node, _ENTIRE):
            continue
        if isinstance(node, sp.log):
            if node.args[0].is_positive:
                continue
            return f"{shown(node.args[0])} > 0"
        if isinstance(node, sp.atan) and node.args[0].is_extended_real:
            continue
        return f"{shown(node)} \\text{{ is continuous}}"
    return None


def _domain_text(var: sp.Symbol, lower: sp.Expr, upper: sp.Expr, t: sp.Symbol) -> str:
    return (
        f"for every {to_latex(var)} between {to_latex(lower)} and {to_latex(upper)} and every "
        f"allowed {to_latex(t)}"
    )


def _mp_value(expr: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> mpmath.mpc:
    out = expr.xreplace(values).evalf(FD_DPS)
    if out.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or out.free_symbols:
        raise ValueError("not a finite number")
    return mpmath.mpmathify(complex(out)) if not out.is_real else mpmath.mpf(str(out))


def _bound_value(bound: sp.Expr, values: dict[sp.Symbol, sp.Expr]) -> mpmath.mpf:
    if bound is sp.oo:
        return mpmath.inf
    if bound is -sp.oo:
        return -mpmath.inf
    out = bound.xreplace(values).evalf(FD_DPS)
    if out.is_real is not True:
        raise ValueError("a bound is not a real number here")
    return mpmath.mpf(str(out))


def _quad(fn: object, a: mpmath.mpf, b: mpmath.mpf) -> mpmath.mpc:
    """Quadrature of `fn` on [a, b]; ValueError when its error estimate is large."""
    value, err = mpmath.quad(fn, [a, b], error=True)
    if value != value or err > FD_QUAD_ERROR_TOL * max(1, abs(value)):
        raise ValueError("the quadrature is not reliable here")
    return value


def _end(bound: sp.Expr, t: sp.Symbol) -> Callable[[mpmath.mpf], object]:
    """A bound as a function of the parameter (infinite bounds are constant)."""
    if not bound.is_finite:
        fixed = _bound_value(bound, {})
        return lambda s: fixed
    return sp.lambdify(t, bound, "mpmath")  # type: ignore[no-any-return]


def _original(
    integrand: Callable[[object, object], object],
    ends: tuple[Callable[[mpmath.mpf], object], Callable[[mpmath.mpf], object]],
    s: mpmath.mpf,
) -> mpmath.mpc:
    """Quadrature of the original integral at parameter value `s`, its bounds moved with it."""
    a, b = ends[0](s), ends[1](s)
    if mpmath.im(a) != 0 or mpmath.im(b) != 0:
        raise ValueError("a bound is not real here")
    return _quad(lambda x: integrand(x, s), mpmath.re(a), mpmath.re(b))


def check_leibniz(
    f: sp.Expr,
    var: sp.Symbol,
    t: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    candidate: sp.Expr,
    remaining: sp.Expr | None,
    *,
    deadline: float,
    seed: int = 20261206,
) -> FiniteDifferenceVerification:
    """Compare the candidate with a central difference of quadrature of the original integral.

    `candidate` is the closed part of the result (everything when the integral was evaluated);
    `remaining`, when given, is the integrand of the unevaluated integral, added by quadrature.
    """
    pieces = [f, candidate] + ([remaining] if remaining is not None else [])
    if any(contains_indexed(p) for p in pieces):
        return FiniteDifferenceVerification(
            note="sums, indexed variables and expectations cannot be checked at sampled numbers"
        )
    symbols: set[sp.Symbol] = {t}
    for piece in [*pieces, lower, upper]:
        symbols |= piece.free_symbols
    params = sorted(symbols - {var}, key=lambda s: s.name)
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    checked = agreed = unreliable = 0
    with mpmath.workdps(FD_DPS):
        for _ in range(SAMPLE_ATTEMPTS):
            if time.monotonic() > deadline or checked + unreliable >= FD_POINTS:
                break
            values = {p: _sample(p, rng) for p in params}
            t0 = mpmath.mpf(str(sp.re(values[t])))
            h = FD_STEP * max(1, abs(t0))
            # Stay inside the parameter's declared domain: the stencil reaches t0 +- 2h.
            if (t.is_nonnegative and t0 - 2 * h <= 0) or (t.is_nonpositive and t0 + 2 * h >= 0):
                continue
            try:
                rest = {p: v for p, v in values.items() if p != t}
                integrand = sp.lambdify((var, t), f.xreplace(rest), "mpmath")
                ends = (
                    _end(lower.xreplace(rest), t),
                    _end(upper.xreplace(rest), t),
                )
                a0, b0 = _bound_value(lower, values), _bound_value(upper, values)
                if (
                    mpmath.isfinite(a0)
                    and mpmath.isfinite(b0)
                    and not _grid_is_clean(lambda x: integrand(x, t0), a0, b0)  # noqa: B023
                ):
                    unreliable += 1
                    continue
                derivative = (
                    -_original(integrand, ends, t0 + 2 * h)
                    + 8 * _original(integrand, ends, t0 + h)
                    - 8 * _original(integrand, ends, t0 - h)
                    + _original(integrand, ends, t0 - 2 * h)
                ) / (12 * h)
                want = _mp_value(candidate, values)
                if remaining is not None:
                    inner = sp.lambdify(var, remaining.xreplace(values), "mpmath")
                    want += _quad(inner, a0, b0)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                unreliable += 1
                continue
            checked += 1
            scale = max(1, abs(want), abs(derivative))
            agreed += abs(want - derivative) <= FD_REL_TOL * scale
    passed = checked >= MIN_VALID_POINTS and agreed == checked and unreliable == 0
    if unreliable:
        note = (
            f"at {unreliable} sampled parameter value(s) the quadrature was not reliable, which "
            "counts as no agreement"
        )
    elif checked < MIN_VALID_POINTS:
        note = "too few parameter values could be checked"
    elif agreed != checked:
        note = "the derivative of the original integral, by finite differences, disagrees"
    else:
        note = (
            "the finite-difference derivative of the original integral agreed with the result at "
            "every sampled parameter value"
        )
    return FiniteDifferenceVerification(
        points_checked=checked + unreliable, points_agreed=agreed, passed=passed, note=note
    )


def differentiate_under_integral(
    data: ExpressionInput,
    variable: str,
    parameter: str,
    limits: Limits,
    lower: str | None,
    upper: str | None,
) -> IntegrateResult:
    """d/dt of the definite integral of the input from `lower` to `upper`, by the Leibniz rule."""
    from .ops import parse_expression  # local import: ops imports integrate

    started = time.monotonic()
    deadline = started + 0.8 * limits.timeout_seconds
    if lower is None or upper is None:
        return _fail(
            Status.PARSE_ERROR,
            "Differentiating under the integral sign needs both bounds of the definite integral.",
            variable=variable,
            parameter=parameter,
        )
    try:
        f = parse_expression(data, limits)
        builder = Builder(data.assumptions, limits)
        x = builder.symbol(variable)
        t = builder.symbol(parameter)
        low = _bound(lower, data, limits)
        high = _bound(upper, data, limits)
    except LimitError as exc:
        return _fail(Status.RESOURCE_LIMIT, str(exc), variable=variable, parameter=parameter)
    except UnsupportedInput as exc:
        return _fail(Status.UNSUPPORTED, str(exc), variable=variable, parameter=parameter)
    except MinervaMathError as exc:
        return _fail(
            Status.PARSE_ERROR,
            str(exc),
            variable=variable,
            parameter=parameter,
            diagnostic=diagnostic_of(exc),
        )
    integral = sp.Integral(f, (x, low, high))
    notation = f"\\frac{{d}}{{d {to_latex(t)}}} {to_latex(integral)}"
    base: dict[str, object] = {
        "input_latex": to_latex(f),
        "variable": variable,
        "parameter": parameter,
        "definite": True,
        "lower_latex": to_latex(low),
        "upper_latex": to_latex(high),
        "notation_latex": notation,
    }
    if t == x:
        return _fail(
            Status.PARSE_ERROR,
            "The parameter must differ from the variable of integration.",
            **base,
        )
    if x.is_integer or x.is_rational:
        return _fail(
            Status.UNSUPPORTED,
            f"{variable} is declared integer or rational, so it is not a continuous variable.",
            **base,
        )
    if t.is_real is not True:
        return _fail(
            Status.CONDITIONS_NOT_SATISFIED,
            "Differentiating with respect to a parameter needs the parameter to be real. Declare "
            f"{parameter} real (or positive) if it is, and try again.",
            conditions_latex=[f"{to_latex(t)} \\in \\mathbb{{R}}"],
            **base,
        )
    problem = bound_conditions(low, high, x, always=True)
    if problem is not None:
        status, message, conditions = problem
        return _fail(status, message, conditions_latex=conditions, **base)

    g = sp.diff(f, t)
    domain = _domain_text(x, low, high, t)
    for name, expr in (("the integrand", f), ("its derivative with respect to the parameter", g)):
        condition = continuity_condition(expr, x, low, high)
        if condition is not None:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                f"Differentiating under the integral sign needs {name} to be continuous {domain}, "
                "and the declared assumptions do not establish it. Declare the parameters' signs "
                "(or ranges) if the condition holds, and try again.",
                conditions_latex=[condition],
                **base,
            )
    derivatives: dict[str, sp.Expr] = {}
    for label, bound in (("lower", low), ("upper", high)):
        if not bound.is_finite:
            derivatives[label] = sp.Integer(0)
            continue
        d = sp.diff(bound, t)
        for expr in (bound, d):
            condition = continuity_condition(expr, x, low, high)
            if condition is not None:
                return _fail(
                    Status.CONDITIONS_NOT_SATISFIED,
                    f"The {label} bound must be continuously differentiable in {parameter}, and the "
                    "declared assumptions do not establish it.",
                    conditions_latex=[condition],
                    **base,
                )
        derivatives[label] = d
    established = [
        f"the integrand and its derivative with respect to {parameter} are continuous {domain}",
    ]

    upper_term = (
        f.xreplace({x: high}) * derivatives["upper"] if derivatives["upper"] != 0 else sp.Integer(0)
    )
    lower_term = (
        f.xreplace({x: low}) * derivatives["lower"] if derivatives["lower"] != 0 else sp.Integer(0)
    )
    if any(term.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for term in (upper_term, lower_term)):
        return _fail(
            Status.UNSUPPORTED,
            "A boundary term of the Leibniz rule is undefined.",
            **base,
        )
    inner_integral = sp.Integral(g, (x, low, high))
    inner_value: sp.Expr | None
    inner: IntegrateResult | None = None
    if g == 0:
        inner_value = sp.Integer(0)
    else:
        inner_value, inner = definite_value(
            g,
            x,
            low,
            high,
            notation=str(to_latex(inner_integral)),
            base={},
            deadline=started + 0.5 * (deadline - started),
        )
    infinite = not (low.is_finite and high.is_finite)
    if infinite:
        # Convergence of both integrals must be established, not assumed: each needs a value from
        # the verified route (SymPy's conditions implied by the assumptions, quadrature agreeing).
        if inner_value is None:
            assert inner is not None  # noqa: S101 - set together with inner_value
            return _fail(
                inner.status
                if inner.status is Status.CONDITIONS_NOT_SATISFIED
                else Status.UNSUPPORTED,
                "With an infinite bound, Minerva differentiates under the integral sign only when "
                "the convergence of the differentiated integral is established; it was not "
                f"({inner.message}).",
                conditions_latex=inner.conditions_latex,
                **base,
            )
        original_value, original = definite_value(
            f,
            x,
            low,
            high,
            notation=str(to_latex(integral)),
            base={},
            deadline=started + 0.65 * (deadline - started),
        )
        if original_value is None:
            return _fail(
                original.status
                if original.status is Status.CONDITIONS_NOT_SATISFIED
                else Status.UNSUPPORTED,
                "With an infinite bound, Minerva differentiates under the integral sign only when "
                f"the convergence of the integral itself is established; it was not "
                f"({original.message}).",
                conditions_latex=original.conditions_latex,
                **base,
            )
        established.append(
            "both the integral and the differentiated integral converge for the allowed "
            "parameter values (SymPy's convergence conditions follow from the assumptions, and "
            "quadrature agreed with each value)"
        )

    boundary = upper_term - lower_term
    report_parts = {
        "parameter": parameter,
        "upper_term_latex": to_latex(upper_term),
        "lower_term_latex": to_latex(lower_term),
        "integral_latex": to_latex(inner_integral),
        "established": established,
    }
    if inner_value is not None:
        total = boundary + inner_value
        tidy = sp.simplify(total) if sp.count_ops(total) <= 200 else total
        check = check_leibniz(f, x, t, low, high, tidy, None, deadline=deadline)
        if not check.passed and tidy != total:
            check = check_leibniz(f, x, t, low, high, total, None, deadline=deadline)
            tidy = total
        report = LeibnizReport(
            **report_parts,
            integral_evaluated=True,
            integral_value_latex=to_latex(inner_value),
            verification=check,
        )
        if not check.passed:
            return _fail(
                Status.NOT_VERIFIED,
                "A derivative was produced but the finite-difference check of the original integral "
                f"did not confirm it, so it is not shown. {check.note}.",
                leibniz=report.model_copy(update={"integral_value_latex": None}),
                **base,
            )
        return IntegrateResult(
            status=Status.OK,
            result_latex=to_latex(tidy),
            result_text=str(tidy),
            leibniz=report,
            notes=[
                "Differentiated under the integral sign (Leibniz rule); checked numerically against "
                "a finite difference of quadrature of the original integral, not proved."
            ],
            message="The derivative of the integral was verified by an independent finite difference.",
            **base,
        )

    check = check_leibniz(f, x, t, low, high, boundary, g, deadline=deadline)
    report = LeibnizReport(**report_parts, verification=check)
    if not check.passed:
        return _fail(
            Status.NOT_VERIFIED,
            "The Leibniz form could not be confirmed by the finite-difference check of the "
            f"original integral, so it is not shown. {check.note}.",
            leibniz=report,
            **base,
        )
    representation = (
        sp.Add(boundary, inner_integral, evaluate=False) if boundary != 0 else (inner_integral)
    )
    return IntegrateResult(
        status=Status.OK,
        result_kind="representation",
        representation_latex=to_latex(representation),
        leibniz=report,
        notes=[
            "REPRESENTATION, not a closed form: the remaining integral could not be evaluated "
            f"({(inner.message if inner else '').rstrip('.')}), so it is left as an integral.",
            "Checked numerically against a finite difference of quadrature of the original "
            "integral, with the remaining integral evaluated by quadrature; not proved.",
        ],
        message="Differentiated under the integral sign; the result is a representation.",
        **base,
    )
