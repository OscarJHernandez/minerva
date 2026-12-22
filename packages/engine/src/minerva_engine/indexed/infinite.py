"""Infinite series over one index: a closed form SymPy proposes, shown only for a series that converges and agrees.

Three things are separate here and none stands in for another. Convergence is decided on the terms: the limit of
|a(n+1)/a(n)| below 1, or terms that are rational in n and fall at least like 1/n^2, or an alternating sign times a
rational term that falls to zero. The region of convergence is a condition of the result, established only from the
declared assumptions. The value is compared with partial sums of the original terms at sampled parameters inside
that region, which never look at the closed form. Agreement is numerical evidence, not a proof.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import mpmath
import sympy as sp

from ..distributions.models import Condition
from ..latexprint import to_latex, to_text
from ..models import Status
from ..verify import constant_decimal
from .models import InstanceVerification, SumReason, SumsInput, SumsResult, SumStep
from .randoms import RANDOM_TYPES

METHOD = "partial sums of the original terms at sampled parameters inside the region of convergence"
DIGITS = 50
AGREE = mpmath.mpf(10) ** -25  # relative; the partial sums are taken to about 10^-35
POINTS = 6
RATIO_CAP = mpmath.mpf(
    "0.9"
)  # sampled points: the ratio stays below this, so a partial sum ends soon
MAX_TERMS = 4000


@dataclass
class _Convergence:
    kind: str  # "ratio" | "power" | "alternating" | "diverges" | "undecided"
    ratio: sp.Expr | None = None  # the limit of |a(n+1)/a(n)| when kind is "ratio"


def is_infinite(expr: sp.Expr) -> bool:
    return any(limit[2] is sp.oo for node in expr.atoms(sp.Sum) for limit in node.limits)


def _refuse(
    data: SumsInput, status: Status, reason: SumReason, message: str, started: float, expr: sp.Expr
) -> SumsResult:
    return SumsResult(
        status=status,
        action=data.action,
        reason=reason,
        input_latex=to_latex(expr),
        message=message,
        duration_ms=(time.monotonic() - started) * 1000,
    )


def _rational_in(term: sp.Expr, n: sp.Symbol) -> tuple[sp.Poly, sp.Poly] | None:
    top, bottom = sp.fraction(sp.together(term))
    if not (top.is_polynomial(n) and bottom.is_polynomial(n)):
        return None
    return sp.Poly(top, n), sp.Poly(bottom, n)


def convergence(term: sp.Expr, n: sp.Symbol) -> _Convergence:
    ratio = sp.simplify(sp.powsimp(sp.combsimp(term.subs(n, n + 1) / term)))
    limit = sp.limit(ratio, n, sp.oo)
    if limit.has(sp.Limit, sp.AccumBounds, sp.nan, n):
        return _Convergence("undecided")
    if limit in (sp.oo, -sp.oo, sp.zoo):
        return _Convergence("diverges")
    size = sp.Abs(limit)
    if size.is_number and sp.simplify(size - 1) == 0:
        sign = limit
        if sp.simplify(sign - 1) == 0:
            parts = _rational_in(term, n)
            if parts is None:
                return _Convergence("undecided")
            gap = parts[1].degree() - parts[0].degree()
            return _Convergence("power" if gap >= 2 else "diverges")
        if sp.simplify(sign + 1) == 0:
            parts = _rational_in(sp.simplify(term / (-1) ** n), n)
            if parts is None:
                return _Convergence("undecided")
            gap = parts[1].degree() - parts[0].degree()
            return _Convergence("alternating" if gap >= 1 else "diverges")
        return _Convergence("undecided")
    if size.is_number and sp.N(size) > 1:
        return _Convergence("diverges")
    return _Convergence("ratio", size)


def _below_one(ratio: sp.Expr) -> bool:
    """Whether the declared assumptions give |u| < 1 for ratio = |u|. A decaying exponential e^{-p}, p > 0, is a number
    between 0 and 1, written 1/(1 + s) with s > 0 so that a rational expression in it has a sign SymPy can read."""
    if ratio.is_number:
        return bool(sp.N(ratio, 30) < 1)
    inner = sp.expand_power_exp(ratio).replace(sp.Abs, lambda u: u)
    if inner.is_real is not True and not all(s.is_real for s in inner.free_symbols):
        return False
    swaps = {}
    for node in inner.atoms(sp.exp):
        if node.args[0].is_negative:
            swaps[node] = 1 / (1 + sp.Dummy(positive=True))
        elif node.args[0].is_positive:
            swaps[node] = 1 + sp.Dummy(positive=True)
    # e^p and e^{-p} of one p are one number: rewrite the growing one through the decaying one
    for node in list(swaps):
        other = sp.exp(-node.args[0])
        if other in swaps and node.args[0].is_positive:
            swaps[node] = 1 / swaps[other]
    inner = sp.expand(inner).xreplace(swaps)
    return all(sp.factor(sp.together(side)).is_positive is True for side in (1 - inner, 1 + inner))


def _sample(symbols: list[sp.Symbol], rng: random.Random) -> dict[sp.Symbol, sp.Expr]:
    def number(low: int, high: int) -> sp.Rational:
        return sp.Rational(rng.randint(low, high), rng.choice([31, 47, 64, 101]))

    point: dict[sp.Symbol, sp.Expr] = {}
    for symbol in symbols:
        if symbol.is_integer:
            value: sp.Expr = sp.Integer(rng.randint(1 if symbol.is_positive else -3, 4))
            if symbol.is_nonnegative and value < 0:
                value = -value
        elif symbol.is_positive or symbol.is_nonnegative:
            value = number(3, 90)
        elif symbol.is_negative or symbol.is_nonpositive:
            value = -number(3, 90)
        elif symbol.is_real:
            value = number(-80, 80)
        else:
            value = number(-60, 60) + sp.I * number(-60, 60)
        point[symbol] = value
    return point


def _series_value(
    term: sp.Expr, n: sp.Symbol, start: int, kind: str
) -> mpmath.mpf | mpmath.mpc | None:
    """The sum of the terms themselves at one point. A geometric tail is run until it is below 10^-35 of the sum; the
    other two kinds are extrapolated from partial sums."""
    a = sp.lambdify(n, term, "mpmath")
    if kind == "power":
        return mpmath.nsum(lambda k: a(mpmath.mpf(k)), [start, mpmath.inf], method="r+s+e")
    if kind == "alternating":
        return mpmath.nsum(lambda k: a(mpmath.mpf(k)), [start, mpmath.inf], method="a")
    total = mpmath.mpf(0)
    small = 0
    for k in range(start, start + MAX_TERMS):
        value = a(mpmath.mpf(k))
        total += value
        small = small + 1 if abs(value) <= mpmath.mpf(10) ** -37 * max(abs(total), 1) else 0
        if small >= 5:
            return total
    return None


def _agreement(
    expr: sp.Expr, node: sp.Sum, value: sp.Expr, decided: _Convergence, seed: int = 20261222
) -> tuple[int, int]:
    """(points checked, points agreed) of `expr`, with its series summed term by term, against `value`."""
    ((n, start, _),) = node.limits
    symbols = sorted((expr.free_symbols | value.free_symbols) - {n}, key=lambda s: s.name)
    rng = random.Random(seed)  # noqa: S311 - sample points, not a secret
    slot = sp.Dummy()
    outer = expr.xreplace({node: slot})
    checked = agreed = 0
    with mpmath.workdps(DIGITS):
        for _ in range(400):
            if checked >= (POINTS if symbols else 1):
                break
            point = _sample(symbols, rng)
            if decided.ratio is not None:
                ratio = sp.N(decided.ratio.subs(point), 20)
                if not ratio.is_real or not mpmath.mpf(ratio) < RATIO_CAP:
                    continue
            try:
                series = _series_value(node.function.subs(point), n, int(start), decided.kind)
                if series is None:
                    continue
                left = sp.lambdify(slot, outer.subs(point), "mpmath")(series)
                right = sp.lambdify((), value.subs(point), "mpmath")()
            except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                continue
            if not (mpmath.isfinite(left) and mpmath.isfinite(right)):
                continue
            checked += 1
            agreed += abs(left - right) <= AGREE * max(1, abs(left))
    return checked, agreed


def _propose(node: sp.Sum) -> sp.Expr | None:
    # SymPy sums powers q^n, not the exponentials e^{a n + b} a Boltzmann factor is written with.
    ((n, start, upper),) = node.limits
    back: dict[sp.Basic, sp.Basic] = {}

    def as_power(argument: sp.Expr) -> sp.Expr:
        slope, rest = sp.expand(argument).coeff(n, 1), sp.expand(argument).coeff(n, 0)
        if slope == 0 or sp.expand(argument - slope * n - rest) != 0:
            return sp.exp(argument)
        base = next((q for q, value in back.items() if value == sp.exp(slope)), None)
        if base is None:
            base = sp.Dummy("q", positive=slope.is_real or None)
            back[base] = sp.exp(slope)
        return sp.exp(rest) * base**n

    found = sp.Sum(node.function.replace(sp.exp, as_power), (n, start, upper)).doit()
    if isinstance(found, sp.Piecewise):
        found = found.args[0][0]
    if isinstance(found, sp.Mul):  # a factor outside the pieces
        found = sp.Mul(*[f.args[0][0] if isinstance(f, sp.Piecewise) else f for f in found.args])
    if found.has(sp.Sum, sp.Piecewise, sp.nan, sp.zoo, sp.oo, sp.Integral):
        return None
    return sp.simplify(found.xreplace(back))


def infinite_sum(
    data: SumsInput, expr: sp.Expr, candidate: sp.Expr | None, started: float
) -> SumsResult:
    series = [s for s in expr.atoms(sp.Sum) if s.limits[-1][2] is sp.oo]
    if (
        len(series) != 1
        or len(expr.atoms(sp.Sum)) != 1
        or len(series[0].limits) != 1
        or expr.has(sp.Product, sp.Indexed, *RANDOM_TYPES)
        or (candidate is not None and candidate.has(sp.Sum, sp.Product, sp.Indexed))
    ):
        return _refuse(
            data,
            Status.UNSUPPORTED,
            "unsupported_form",
            "an infinite sum is read alone: one index, no data x_i, no other sum or product in the expression",
            started,
            expr,
        )
    node = series[0]
    ((n, _start, _),) = node.limits
    decided = convergence(node.function, n)
    if decided.kind == "diverges":
        return _refuse(
            data,
            Status.UNSUPPORTED,
            "unsupported_form",
            "this series does not converge (ratio of successive terms, or terms that fall no faster than 1/n), so it "
            "has no value",
            started,
            expr,
        )
    if decided.kind == "undecided":
        return _refuse(
            data,
            Status.UNSUPPORTED,
            "unsupported_form",
            "the convergence of this series was not decided (neither the ratio of successive terms nor a comparison "
            "with 1/n^2 settles it), so no value is given",
            started,
            expr,
        )
    if candidate is None:
        closed = _propose(node)
        if closed is None:
            return _refuse(
                data,
                Status.UNSUPPORTED,
                "unsupported_form",
                "the series converges, but no closed form was found by this method; that does not mean none exists",
                started,
                expr,
            )
        value = sp.simplify(expr.xreplace({node: closed}))
    else:
        value = candidate
    checked, agreed = _agreement(expr, node, value, decided)
    needed = POINTS if (expr.free_symbols | value.free_symbols) - {n} else 1
    verification = InstanceVerification(
        method=METHOD,
        instances_checked=checked,
        instances_agreed=agreed,
        passed=checked >= needed and agreed == checked,
    )
    conditions = []
    if decided.ratio is not None and not decided.ratio.is_number:
        established = _below_one(decided.ratio)
        conditions.append(
            Condition(
                latex=f"{to_latex(decided.ratio)} < 1",
                established=established,
                how="the declared assumptions"
                if established
                else "the series converges only there; the declared assumptions do not show it",
            )
        )
    elapsed = (time.monotonic() - started) * 1000
    if not verification.passed:
        return SumsResult(
            status=Status.NOT_VERIFIED,
            action=data.action,
            reason="verification_failed",
            input_latex=to_latex(expr),
            verification=verification,
            conditions=conditions,
            message=f"the value did not agree with partial sums of the series ({agreed} of {checked} points); not shown"
            if checked
            else "no sample point inside the region of convergence was found; not shown",
            duration_ms=elapsed,
        )
    how = {
        "ratio": "the ratio of successive terms",
        "power": "comparison with 1/n^2",
        "alternating": "alternating terms that fall to zero (conditional or absolute)",
    }[decided.kind]
    where = f"{agreed} sampled points" if (expr.free_symbols - {n}) else "50 digits"
    return SumsResult(
        status=Status.OK,
        action=data.action,
        input_latex=to_latex(expr),
        result_latex=to_latex(value),
        result_text=to_text(value),
        decimal=constant_decimal(value) if value.is_number and not value.is_Rational else None,
        steps=[
            SumStep(
                title="Value of an infinite series",
                before_latex=to_latex(expr),
                after_latex=to_latex(value),
                after_text=to_text(value),
            )
        ],
        verification=verification,
        conditions=conditions,
        message=f"the series converges ({how}) and its value agrees with partial sums of its terms at {where}; "
        "numerical evidence, not a proof",
        duration_ms=elapsed,
    )
