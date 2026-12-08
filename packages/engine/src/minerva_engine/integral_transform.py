"""Integral transforms of one variable: Abel equations, Riemann-Liouville and Caputo fractional calculus, Laplace
transforms and convolution.

The operation is a laboratory instrument, not a solver: with a `candidate` (the user's own result) it only checks the
candidate against the DEFINING relation and answers `agrees`, `disagrees` or `undecided`; it never computes, shows or
hints at the correct formula. Without a candidate SymPy only **proposes** a closed form, and the proposal is shown
only if the independent check below agrees.

The check never uses the route that proposed a candidate. Both sides of the defining relation are evaluated
numerically with mpmath at 30 digits at fixed sample points (and parameter values sampled from the declared
assumptions):

- a kernel integral `int_a^x f(t) (x-t)^(beta-1) dt` (Abel, Riemann-Liouville, Caputo, convolution) by tanh-sinh
  quadrature, split at the midpoint so that each half has one integrable endpoint singularity, with the
  endpoint offsets passed exactly (no `x - t` rounding to zero);
- a Riemann-Liouville derivative of integer order n by high-precision finite differences (`mpmath.diff`) of that
  quadrature; a Caputo derivative by quadrature of its definition with the n-th derivative of f;
- a Laplace transform by quadrature over [0, T] in unit pieces with a truncation-stability test (T against 1.5 T) at
  real s on a fixed ladder (a point where the integral does not settle is dropped, never counted as agreement).

Agreement is numerical evidence ("checked numerically"), never a proof: `symbolic_zero` stays None. A candidate
that is off by 1e-6 is rejected (the quadrature legs reach ~1e-20). The lower terminal, the order and the
fractional kind (Riemann-Liouville or Caputo, which differ) are the user's: none has a default.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from .clock import TimeUp, stop_at
from .errors import (
    LimitError,
    MinervaMathError,
    ParseError,
    RangeNotProvable,
    UnsupportedInput,
    diagnostic_of,
)
from .latexprint import to_latex
from .limit import _call
from .models import ExpressionInput, Limits, Status
from .notation.models import InputAware, InputDiagnostic
from .verify import _exact, _sample

Action = Literal[
    "abel_forward",
    "abel_invert",
    "fractional_integral",
    "fractional_derivative",
    "laplace",
    "inverse_laplace",
    "convolution",
]
Verdict = Literal["agrees", "disagrees", "undecided"]
Reason = Literal[
    "order_missing",
    "order_not_numeric",
    "order_out_of_range",
    "lower_missing",
    "lower_unreadable",
    "lower_not_real",
    "fractional_kind_missing",
    "second_missing",
    "variable_clash",
    "candidate_unreadable",
    "no_candidate",  # SymPy found no closed form (says nothing about whether one exists)
    "numeric_disagrees",  # the proposal failed the independent check: nothing is shown
    "convergence_not_established",  # the integral did not settle numerically at the samples
    "singular_not_integrable",
    "too_few_points",
    "unsupported_form",
    "resource_limit",
]

# --- constants of the check (measurements and thresholds, not user choices) ---------------------
DPS = 30
TOL = mpmath.mpf(10) ** -12  # relative agreement of two quadratures
TOL_DIFF = mpmath.mpf(10) ** -10  # a quadrature against finite differences of a quadrature
QUAD_ERR = mpmath.mpf(10) ** -14  # largest accepted relative error estimate of a quadrature
OFFSETS = (mpmath.mpf("0.37"), mpmath.mpf("1.1"), mpmath.mpf("2.3"), mpmath.mpf("4.1"))
S_MULTIPLIERS = (mpmath.mpf(1), mpmath.mpf("1.7"), mpmath.mpf("2.9"), mpmath.mpf(5))
S_BASES = (mpmath.mpf("1.3"), mpmath.mpf(6), mpmath.mpf(25), mpmath.mpf(100))
LAPLACE_DECADES = 46  # e^-46 ~ 1e-20: the truncation of the Laplace integral
PARAMETER_SETS = 3
MIN_POINTS = 4
TIME_SHARE = 0.85
PROPOSAL_SHARE = 0.4
MAX_ORDER_N = 4  # highest integer n = ceil(order) for a derivative

DEFAULT_VARIABLES: dict[str, tuple[str, str]] = {
    # action: (variable of the input function, variable of the result)
    "abel_forward": ("u", "y"),
    "abel_invert": ("y", "u"),
    "fractional_integral": ("t", "x"),
    "fractional_derivative": ("t", "x"),
    "laplace": ("t", "s"),
    "inverse_laplace": ("s", "t"),
    "convolution": ("t", "t"),
}


# --- models --------------------------------------------------------------------------------------
class IntegralTransformInput(BaseModel):
    action: Action
    expression: str = Field(min_length=1, max_length=4_000)
    format: Literal["latex", "text"] = "latex"
    variable: str | None = Field(default=None, max_length=32)
    result_variable: str | None = Field(default=None, max_length=32)
    # alpha: the USER's number (rational or decimal text); required where the action needs one
    order: str | None = Field(default=None, max_length=64)
    # the lower terminal a of Abel / Riemann-Liouville / Caputo: a number or a declared real symbol
    lower: str | None = Field(default=None, max_length=64)
    second: str | None = Field(
        default=None, max_length=4_000
    )  # the second function of a convolution
    kind: Literal["riemann_liouville", "caputo"] | None = None
    assumptions: dict[str, list[str]] = Field(default_factory=dict)
    candidate: str | None = Field(default=None, max_length=4_000)  # the user's proposed result


class TransformVerification(BaseModel):
    method: Literal["quadrature", "quadrature_and_finite_differences"] = "quadrature"
    numeric_points: int = 0
    points_agreed: int = 0
    parameter_sets: int = 0
    max_rel_error: str | None = None
    tolerance: str = ""
    symbolic_zero: bool | None = None
    passed: bool = False
    note: str = ""


class Disagreement(BaseModel):
    point: str  # e.g. "y = 1.47, c = 2.1"
    relative_difference: str


class IntegralTransformResult(InputAware):
    status: Status
    action: Action | None = None
    variable: str | None = None
    result_variable: str | None = None
    input_latex: str | None = None
    # the verified result; None when a candidate was given (the user's work is checked, never completed)
    result_latex: str | None = None
    conditions_latex: list[str] = Field(default_factory=list)
    verdict: Verdict | None = None
    disagreements: list[Disagreement] = Field(default_factory=list)
    verification: TransformVerification | None = None
    reason: Reason | None = None
    notes: list[str] = Field(default_factory=list)
    message: str = ""
    duration_ms: int = 0


def _fail(
    status: Status,
    message: str,
    reason: Reason | None = None,
    diagnostic: InputDiagnostic | None = None,
    **extra: Any,
) -> IntegralTransformResult:
    return IntegralTransformResult(
        status=status, message=message, reason=reason, diagnostic=diagnostic, **extra
    )


class _OutOfTime(Exception):
    """The wall-clock share ended: an answer becomes a refusal, never the other way."""


class _Undefined(Exception):
    """The function is undefined or not a number at a point of the quadrature."""


class _Unconverged(Exception):
    """A quadrature did not settle."""


@dataclass
class _Budget:
    deadline: float

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise _OutOfTime


# --- numeric machinery -----------------------------------------------------------------------------
class _Fn:
    """A SymPy expression of one variable and named parameters as an mpmath function."""

    def __init__(self, expr: sp.Expr, var_name: str) -> None:
        syms = {s.name: s for s in expr.free_symbols if isinstance(s, sp.Symbol)}
        var = syms.pop(var_name, None) or sp.Symbol(var_name)
        self.expr = expr
        self.names = sorted(syms)
        self._f = sp.lambdify([var, *[syms[n] for n in self.names]], expr, modules="mpmath")

    def __call__(self, x: Any, vals: dict[str, Any]) -> Any | None:
        return _call(self._f, x, *[vals[n] for n in self.names])

    def need(self, x: Any, vals: dict[str, Any]) -> Any:
        v = self(x, vals)
        if v is None:
            raise _Undefined
        return v


def _checked(value: Any, err: Any) -> Any:
    scale = max(abs(value), mpmath.mpf(10) ** -14)
    if not mpmath.isfinite(value) or err > QUAD_ERR * scale:
        raise _Unconverged
    return value


def _quad(g: Callable[[Any], Any], lo: Any, hi: Any, method: str = "tanh-sinh") -> Any:
    try:
        value, err = mpmath.quad(g, [lo, hi], error=True, method=method, maxdegree=8)
    except ZeroDivisionError as exc:  # an endpoint node rounded onto a singularity
        raise _Undefined from exc
    return _checked(value, err)


def _split_quad(h: Callable[[Any, Any], Any], length: Any) -> Any:
    """int_0^length h(s, w) ds with w = length - s, from two halves that each have one singular end.

    `h(s, w)` gets both offsets exactly: in the left half s is the integration variable and w = length - s, in the
    right half w is the variable and s = length - w, so neither can round to zero near its singular end.
    """
    half = length / 2
    left = _quad(lambda s: h(s, length - s), 0, half)
    right = _quad(lambda w: h(length - w, w), 0, half)
    return left + right


def _kernel(
    f: Callable[[Any], Any], lower: Any, x: Any, beta: Any, norm_gamma: bool = False
) -> Any:
    """int_a^x f(t) (x-t)^(beta-1) dt  (divided by Gamma(beta) when asked)."""
    length = x - lower
    if length <= 0:
        raise _Undefined
    value = _split_quad(lambda s, w: f(lower + s) * w ** (beta - 1), length)
    return value / mpmath.gamma(beta) if norm_gamma else value


def _laplace(f: Callable[[Any], Any], s: Any, pieces: int) -> Any:
    """int_0^pieces e^{-st} f(t) dt in unit pieces (the truncation of the Laplace integral)."""

    def g(t: Any) -> Any:
        return f(t) * mpmath.exp(-s * t)

    total = _quad(g, 0, 1)
    for k in range(1, pieces):
        total += _quad(g, k, k + 1, "gauss-legendre")
    return total


def _rel(a: Any, b: Any) -> Any:
    scale = max(abs(a), abs(b))
    if scale < mpmath.mpf(10) ** -30:
        return mpmath.mpf(0)
    return abs(a - b) / scale


def _fmt(x: Any, digits: int = 4) -> str:
    return str(mpmath.nstr(x, digits))


# --- reading -----------------------------------------------------------------------------------------
def _read(text: str, fmt: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr:
    from .ops import parse_expression

    return parse_expression(
        ExpressionInput(
            input=text, format="latex" if fmt == "latex" else "text", assumptions=assumptions
        ),
        limits,
    )


def _read_order(text: str | None, fmt: str, limits: Limits) -> sp.Rational | None:
    if text is None or not text.strip():
        return None
    try:
        value = _read(text, fmt, {}, limits)
    except MinervaMathError:
        return None
    if value.is_Rational:
        return sp.Rational(value)
    if value.is_Number:
        return sp.nsimplify(value, rational=True)
    return None


@dataclass
class _Setup:
    data: IntegralTransformInput
    var: str
    out: str
    fin: _Fn
    fsecond: _Fn | None
    alpha: sp.Rational | None
    lower: sp.Expr | None
    lower_fn: _Fn | None
    n: int  # ceil(alpha) for a derivative
    integer_order: bool
    limits: Limits
    assumptions: dict[str, list[str]]
    expr: sp.Expr
    second_expr: sp.Expr | None
    derivative: Callable[[int], _Fn]


def _sample_params(
    symbols: dict[str, sp.Symbol], budget: _Budget, count: int = PARAMETER_SETS
) -> list[dict[str, Any]]:
    if not symbols:
        return [{}]
    rng = random.Random(20261208)  # noqa: S311  (a fixed seed: the same samples every run)
    sets = []
    for _ in range(count):
        budget.check()
        vals: dict[str, Any] = {}
        for name, sym in sorted(symbols.items()):
            re_part, im_part = _exact(_sample(sym, rng, wide=False, spread=len(symbols)))
            vals[name] = mpmath.mpc(re_part, im_part) if im_part != 0 else re_part
        sets.append(vals)
    return sets


# --- the defining relation, evaluated numerically ------------------------------------------------------
def _sample_points(action: Action, a: Any) -> list[Any]:
    if action in {"laplace", "inverse_laplace"}:
        return []  # chosen by the ladder
    return [a + s for s in OFFSETS]


def _target_and_tested(
    st: _Setup,
    vals: dict[str, Any],
    x: Any,
    cand: _Fn,
    candidate_is_input_side: bool,
) -> tuple[Any, Any, Any]:
    """(target, tested, tolerance) at x: `target` is the value the defining relation fixes, `tested` is what the
    candidate gives. One of them is a quadrature of a definition; the other a closed-form evaluation."""
    action = st.data.action
    a = st.lower_fn.need(0, vals) if st.lower_fn is not None else mpmath.mpf(0)
    alpha = mpmath.mpf(st.alpha.p) / st.alpha.q if st.alpha is not None else None

    def fin(t: Any) -> Any:
        return st.fin.need(t, vals)

    def cd(t: Any) -> Any:
        return cand.need(t, vals)

    if action == "abel_forward":
        if alpha is None:
            raise AssertionError("alpha")
        return _kernel(fin, a, x, 1 - alpha), cd(x), TOL
    if action == "abel_invert":
        if alpha is None:
            raise AssertionError("alpha")
        return fin(x), _kernel(cd, a, x, 1 - alpha), TOL
    if action == "fractional_integral":
        if alpha is None:
            raise AssertionError("alpha")
        return _kernel(fin, a, x, alpha, True), cd(x), TOL
    if action == "fractional_derivative":
        if alpha is None:
            raise AssertionError("alpha")
        n = st.n
        if st.integer_order:
            return st.derivative(n).need(x, vals), cd(x), TOL
        if st.data.kind == "caputo":
            dfn = st.derivative(n)

            def fn(t: Any) -> Any:
                return dfn.need(t, vals)

            return _kernel(fn, a, x, n - alpha, True), cd(x), TOL

        def g(xx: Any) -> Any:
            return _kernel(fin, a, xx, n - alpha, True)

        return mpmath.diff(g, x, n), cd(x), TOL_DIFF
    if action == "convolution":
        if st.fsecond is None:
            raise AssertionError("st.fsecond")
        second = st.fsecond

        def f1(t: Any) -> Any:
            return st.fin.need(t, vals)

        def f2(t: Any) -> Any:
            return second.need(t, vals)

        return _split_quad(lambda s, w: f1(s) * f2(w), x), cd(x), TOL
    raise AssertionError(action)  # laplace actions are handled by the ladder


def _evaluate_points(
    st: _Setup, cand: _Fn, budget: _Budget, param_sets: list[dict[str, Any]]
) -> tuple[list[tuple[str, Any]], int]:
    """(point text, relative difference) for every usable point, and the number of points tried."""
    out: list[tuple[str, Any]] = []
    tried = 0
    action = st.data.action
    for vals in param_sets:
        a = st.lower_fn.need(0, vals) if st.lower_fn is not None else mpmath.mpf(0)
        if action in {"laplace", "inverse_laplace"}:
            out_vals, t_here = _laplace_points(st, cand, budget, vals)
            out.extend(out_vals)
            tried += t_here
            continue
        for x in _sample_points(action, a):
            budget.check()
            tried += 1
            try:
                target, tested, _tol = _target_and_tested(st, vals, x, cand, False)
            except (_Undefined, _Unconverged, ValueError, ZeroDivisionError, OverflowError):
                continue
            out.append(
                (
                    _point_text(st.out if action != "abel_invert" else st.var, x, vals),
                    _rel(target, tested),
                )
            )
    return out, tried


def _laplace_points(
    st: _Setup, cand: _Fn, budget: _Budget, vals: dict[str, Any]
) -> tuple[list[tuple[str, Any]], int]:
    """Real s on a ladder, the first base at which the quadrature settles (T against 1.5 T)."""
    action = st.data.action
    quad_fn = st.fin if action == "laplace" else cand
    closed = cand if action == "laplace" else st.fin

    def f(t: Any) -> Any:
        return quad_fn.need(t, vals)

    for base in S_BASES:
        budget.check()
        pieces = int(LAPLACE_DECADES / base) + 2
        first = base * S_MULTIPLIERS[0]
        try:
            v1 = _laplace(f, first, pieces)
            v2 = _laplace(f, first, int(pieces * 1.5) + 1)
            _checked(v2, abs(v1 - v2))
        except (_Undefined, _Unconverged, ValueError, ZeroDivisionError, OverflowError):
            continue
        out: list[tuple[str, Any]] = []
        tried = 0
        ok = True
        for mult in S_MULTIPLIERS:
            budget.check()
            s = base * mult
            tried += 1
            try:
                quad_value = v1 if mult == S_MULTIPLIERS[0] else _laplace(f, s, pieces)
                closed_value = closed.need(s, vals)
            except (_Undefined, _Unconverged, ValueError, ZeroDivisionError, OverflowError):
                ok = False
                break
            out.append(
                (
                    _point_text(st.out if action == "laplace" else st.var, s, vals),
                    _rel(quad_value, closed_value),
                )
            )
        if ok:
            return out, tried
    return [], 0


def _point_text(name: str, x: Any, vals: dict[str, Any]) -> str:
    parts = [f"{name} = {_fmt(x)}"]
    parts += [f"{k} = {_fmt(v)}" for k, v in sorted(vals.items())]
    return ", ".join(parts)


# --- SymPy proposals (they only propose) -------------------------------------------------------------
def _shifted(expr: sp.Expr, var: str, lower: sp.Expr, s: sp.Symbol) -> sp.Expr:
    sym = next((x for x in expr.free_symbols if x.name == var), None)
    return expr if sym is None else expr.xreplace({sym: lower + s})


def _kernel_symbolic(
    expr: sp.Expr, var: str, lower: sp.Expr, beta: sp.Expr, v: sp.Symbol
) -> sp.Expr | None:
    """int_a^{a+v} expr(t) (a+v-t)^(beta-1) dt as a function of v > 0, or None."""
    s = sp.Dummy("s", positive=True)
    integrand = _shifted(expr, var, lower, s) * (v - s) ** (beta - 1)
    result = sp.integrate(integrand, (s, 0, v), conds="none")
    if isinstance(result, sp.Piecewise):
        result = result.args[0][0]
    if result.has(sp.Integral) or result.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    return result


def _propose(st: _Setup, deadline: float) -> sp.Expr | None:
    """A closed form for the result in the result variable (a plain symbol), or None."""
    action = st.data.action
    out = sp.Symbol(st.out)
    v = sp.Dummy("v", positive=True)
    a = st.lower if st.lower is not None else sp.Integer(0)
    alpha = st.alpha
    with stop_at(deadline):
        if action in {
            "abel_forward",
            "fractional_integral",
            "fractional_derivative",
            "abel_invert",
        }:
            if alpha is None:
                raise AssertionError("alpha")
            if action == "abel_forward":
                g = _kernel_symbolic(st.expr, st.var, a, 1 - alpha, v)
                res = g
            elif action == "fractional_integral":
                g = _kernel_symbolic(st.expr, st.var, a, alpha, v)
                res = None if g is None else g / sp.gamma(alpha)
            elif action == "abel_invert":
                g = _kernel_symbolic(st.expr, st.var, a, alpha, v)
                res = None if g is None else sp.sin(sp.pi * alpha) / sp.pi * sp.diff(g, v)
            else:
                n = st.n
                if st.integer_order:
                    sym = next(
                        (x for x in st.expr.free_symbols if x.name == st.var), sp.Symbol(st.var)
                    )
                    d = sp.diff(st.expr, sym, n)
                    return d.xreplace({sym: out}) if d.free_symbols else d
                if st.data.kind == "caputo":
                    sym = next(
                        (x for x in st.expr.free_symbols if x.name == st.var), sp.Symbol(st.var)
                    )
                    g = _kernel_symbolic(sp.diff(st.expr, sym, n), st.var, a, n - alpha, v)
                    res = None if g is None else g / sp.gamma(n - alpha)
                else:
                    g = _kernel_symbolic(st.expr, st.var, a, n - alpha, v)
                    res = None if g is None else sp.diff(g / sp.gamma(n - alpha), v, n)
            if res is None:
                return None
            return sp.simplify(res.xreplace({v: out - a}))
        if action == "laplace":
            t = sp.Dummy("t", positive=True)
            sym = next((x for x in st.expr.free_symbols if x.name == st.var), None)
            f = st.expr if sym is None else st.expr.xreplace({sym: t})
            res = sp.laplace_transform(f, t, out, noconds=True)
            if res.has(sp.LaplaceTransform):
                return None
            return res
        if action == "inverse_laplace":
            t = sp.Dummy("t", positive=True)
            sym = next((x for x in st.expr.free_symbols if x.name == st.var), None)
            f = st.expr if sym is None else st.expr.xreplace({sym: sp.Symbol("s_")})
            res = sp.inverse_laplace_transform(f, sp.Symbol("s_"), t)
            res = res.replace(
                sp.Heaviside, lambda *args: sp.Integer(1) if args[0] == t else sp.Heaviside(*args)
            )
            if res.has(sp.InverseLaplaceTransform):
                return None
            return res.xreplace({t: out})
        if action == "convolution":
            if st.second_expr is None:
                raise AssertionError("st.second_expr")
            tau = sp.Dummy("tau", positive=True)
            f1 = _shifted(st.expr, st.var, sp.Integer(0), tau)
            sym2 = next((x for x in st.second_expr.free_symbols if x.name == st.var), None)
            f2 = st.second_expr if sym2 is None else st.second_expr.xreplace({sym2: v - tau})
            res = sp.integrate(f1 * f2, (tau, 0, v), conds="none")
            if isinstance(res, sp.Piecewise):
                res = res.args[0][0]
            if res.has(sp.Integral):
                return None
            return sp.simplify(res.xreplace({v: out}))
    return None


def _laplace_conditions(st: _Setup, deadline: float) -> list[str]:
    """`Re(s) > sigma` from SymPy's abscissa of convergence (a statement of the proposal, not of the check)."""
    t = sp.Dummy("t", positive=True)
    sym = next((x for x in st.expr.free_symbols if x.name == st.var), None)
    f = st.expr if sym is None else st.expr.xreplace({sym: t})
    try:
        with stop_at(deadline):
            res = sp.laplace_transform(f, t, sp.Symbol("s_"), noconds=False)
    except (TimeUp, Exception):  # a proposal only: failure just means no condition is stated
        return []
    if not isinstance(res, tuple) or len(res) < 2:
        return []
    sigma = res[1]
    if sigma == sp.S.NegativeInfinity:
        return [f"\\operatorname{{Re}}({st.out}) > -\\infty"]
    if sigma.has(sp.oo, sp.zoo, sp.nan):
        return []
    return [f"\\operatorname{{Re}}({st.out}) > {to_latex(sigma)}"]


# --- entry points ------------------------------------------------------------------------------------------
def integral_transform(data: IntegralTransformInput, limits: Limits) -> IntegralTransformResult:
    started = time.monotonic()
    budget = _Budget(started + TIME_SHARE * limits.timeout_seconds)
    deadline = started + PROPOSAL_SHARE * limits.timeout_seconds
    try:
        with mpmath.workdps(DPS):
            result = _run(data, limits, budget, deadline)
    except _OutOfTime:
        result = _fail(
            Status.RESOURCE_LIMIT,
            "The numerical check ran out of time, so nothing is shown (a result that is not checked is never shown).",
            "resource_limit",
        )
    except TimeUp:
        result = _fail(
            Status.RESOURCE_LIMIT, "The symbolic proposal ran out of time.", "resource_limit"
        )
    except RangeNotProvable as exc:
        result = _fail(Status.CONDITIONS_NOT_SATISFIED, str(exc), "unsupported_form")
    except LimitError as exc:
        result = _fail(Status.RESOURCE_LIMIT, str(exc), "resource_limit")
    except UnsupportedInput as exc:
        result = _fail(Status.UNSUPPORTED, str(exc), "unsupported_form")
    except ParseError as exc:
        result = _fail(Status.PARSE_ERROR, str(exc), diagnostic=diagnostic_of(exc, data.format))
    except MinervaMathError as exc:
        result = _fail(Status.PARSE_ERROR, str(exc), diagnostic=diagnostic_of(exc, data.format))
    result.action = data.action
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result


def _run(
    data: IntegralTransformInput, limits: Limits, budget: _Budget, deadline: float
) -> IntegralTransformResult:
    action = data.action
    default_var, default_out = DEFAULT_VARIABLES[action]
    var = data.variable or default_var
    out = data.result_variable or default_out
    if var == out and action != "convolution":
        return _fail(
            Status.PARSE_ERROR,
            "The variable of the function and the variable of the result must have different names.",
            "variable_clash",
        )
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    expr = _read(data.expression, data.format, assumptions, limits)

    needs_order = action in {
        "abel_forward",
        "abel_invert",
        "fractional_integral",
        "fractional_derivative",
    }
    needs_lower = needs_order
    alpha = _read_order(data.order, data.format, limits) if needs_order else None
    if needs_order:
        if data.order is None or not data.order.strip():
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The order is yours to give: state alpha as a rational or decimal number.",
                "order_missing",
            )
        if alpha is None:
            return _fail(
                Status.UNSUPPORTED,
                "The order must be a number (rational or decimal), not a symbol or an expression.",
                "order_not_numeric",
            )
        if action in {"abel_forward", "abel_invert"} and not (0 < alpha < 1):
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The Abel kernel (y-u)^(-alpha) needs 0 < alpha < 1.",
                "order_out_of_range",
            )
        if alpha <= 0:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The order must be positive.",
                "order_out_of_range",
            )

    lower_expr: sp.Expr | None = None
    if needs_lower:
        if data.lower is None or not data.lower.strip():
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The lower terminal a is yours to give: a number or a declared real symbol.",
                "lower_missing",
            )
        try:
            lower_expr = _read(data.lower, data.format, assumptions, limits)
        except MinervaMathError:
            return _fail(
                Status.PARSE_ERROR, "The lower terminal could not be read.", "lower_unreadable"
            )
        if any(s.is_real is not True for s in lower_expr.free_symbols):
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "A symbolic lower terminal must be declared real (assumptions).",
                "lower_not_real",
            )

    integer_order = False
    n = 0
    if action == "fractional_derivative":
        if alpha is None:
            raise AssertionError("alpha")
        n = int(sp.ceiling(alpha))
        integer_order = alpha.q == 1
        if n > MAX_ORDER_N:
            return _fail(
                Status.UNSUPPORTED,
                f"Orders above {MAX_ORDER_N} are not supported.",
                "order_out_of_range",
            )
        if not integer_order and data.kind is None:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "For a non-integer order the Riemann-Liouville and Caputo derivatives differ: say which one you mean.",
                "fractional_kind_missing",
            )

    second_expr: sp.Expr | None = None
    if action == "convolution":
        if data.second is None or not data.second.strip():
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "A convolution needs a second function.",
                "second_missing",
            )
        second_expr = _read(data.second, data.format, assumptions, limits)

    cand_expr: sp.Expr | None = None
    if data.candidate is not None and data.candidate.strip():
        try:
            cand_expr = _read(data.candidate, data.format, assumptions, limits)
        except MinervaMathError:
            return _fail(
                Status.PARSE_ERROR, "The candidate could not be read.", "candidate_unreadable"
            )

    var_symbol = next((x for x in expr.free_symbols if x.name == var), sp.Symbol(var))
    lower_fn = _Fn(lower_expr, "_none_") if lower_expr is not None else None
    st = _Setup(
        data=data,
        var=var,
        out=out,
        fin=_Fn(expr, var),
        fsecond=_Fn(second_expr, var) if second_expr is not None else None,
        alpha=alpha,
        lower=lower_expr,
        lower_fn=lower_fn,
        n=n,
        integer_order=integer_order,
        limits=limits,
        assumptions=assumptions,
        expr=expr,
        second_expr=second_expr,
        derivative=lambda k: _Fn(sp.diff(expr, var_symbol, k), var),
    )
    base: dict[str, Any] = dict(
        variable=var,
        result_variable=out,
        input_latex=to_latex(expr),
    )

    if cand_expr is not None:
        return _verify(st, cand_expr, budget, base, user_candidate=True, deadline=deadline)

    proposal = _propose(st, deadline)
    if proposal is None:
        return _fail(
            Status.UNSUPPORTED,
            "No closed form was found by this method (this does not say that none exists).",
            "no_candidate",
            **base,
        )
    conditions = _laplace_conditions(st, deadline) if action == "laplace" else []
    result = _verify(st, proposal, budget, base, user_candidate=False, deadline=deadline)
    if result.status is Status.OK:
        result.conditions_latex = conditions
        if action == "laplace" and not conditions:
            result.notes.append("The region of convergence was not determined; none is assumed.")
    return result


def _verify(
    st: _Setup,
    cand_expr: sp.Expr,
    budget: _Budget,
    base: dict[str, Any],
    user_candidate: bool,
    deadline: float,
) -> IntegralTransformResult:
    cand = _Fn(cand_expr, st.out)
    names: dict[str, sp.Symbol] = {}
    for e in (st.expr, st.second_expr, cand_expr, st.lower):
        if e is None:
            continue
        for s in e.free_symbols:
            if isinstance(s, sp.Symbol) and s.name not in {st.var, st.out}:
                names.setdefault(s.name, s)
    param_sets = _sample_params(
        names, budget, PARAMETER_SETS if st.data.action not in {"laplace", "inverse_laplace"} else 2
    )
    rels, tried = _evaluate_points(st, cand, budget, param_sets)
    tol = (
        TOL_DIFF
        if (
            st.data.action == "fractional_derivative"
            and not st.integer_order
            and st.data.kind != "caputo"
        )
        else TOL
    )
    method: Literal["quadrature", "quadrature_and_finite_differences"] = (
        "quadrature_and_finite_differences" if tol == TOL_DIFF else "quadrature"
    )
    worst = max((r for _, r in rels), default=None)
    bad = [(p, r) for p, r in rels if r > tol]
    verification = TransformVerification(
        method=method,
        numeric_points=len(rels),
        points_agreed=len(rels) - len(bad),
        parameter_sets=len(param_sets),
        max_rel_error=_fmt(worst, 3) if worst is not None else None,
        tolerance=_fmt(tol, 2),
        symbolic_zero=None,
        passed=bool(rels) and not bad and len(rels) >= MIN_POINTS,
        note="Checked numerically at the sample points (evidence, not a proof).",
    )
    notes: list[str] = []
    if st.data.action == "abel_invert":
        notes += _singularity_note(st, cand, param_sets[0])

    if bad:
        disagreements = [Disagreement(point=p, relative_difference=_fmt(r, 3)) for p, r in bad[:4]]
        if user_candidate:
            return IntegralTransformResult(
                status=Status.NOT_VERIFIED,
                verdict="disagrees",
                disagreements=disagreements,
                verification=verification,
                reason="numeric_disagrees",
                notes=notes,
                message="The candidate does not satisfy the defining relation at the points listed; "
                "no result is shown.",
                **base,
            )
        return IntegralTransformResult(
            status=Status.NOT_VERIFIED,
            verification=verification,
            reason="numeric_disagrees",
            notes=notes,
            message="A proposed closed form failed the independent numerical check, so nothing is shown.",
            **base,
        )
    if len(rels) < MIN_POINTS:
        reason: Reason = "convergence_not_established" if tried else "too_few_points"
        return IntegralTransformResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided" if user_candidate else None,
            verification=verification,
            reason=reason,
            notes=notes,
            message=f"Only {len(rels)} of the sample points could be evaluated (undefined, singular or "
            "not settling numerically): the check is undecided, so nothing is shown.",
            **base,
        )
    if user_candidate:
        return IntegralTransformResult(
            status=Status.OK,
            verdict="agrees",
            verification=verification,
            notes=notes,
            message=f"The candidate satisfies the defining relation at {len(rels)} points "
            f"(checked numerically, max relative difference {verification.max_rel_error}); not a proof.",
            **base,
        )
    return IntegralTransformResult(
        status=Status.OK,
        result_latex=to_latex(cand_expr),
        verification=verification,
        notes=notes,
        message=f"Checked numerically at {len(rels)} points against the defining integral "
        f"(max relative difference {verification.max_rel_error}); not a proof.",
        **base,
    )


def _singularity_note(st: _Setup, cand: _Fn, vals: dict[str, Any]) -> list[str]:
    """How the solution of an Abel equation behaves at the lower terminal (a measurement)."""
    if st.lower_fn is None:
        return []
    try:
        a = st.lower_fn.need(0, vals)
        h1, h2 = mpmath.mpf(10) ** -10, mpmath.mpf(10) ** -8
        v1, v2 = cand.need(a + h1, vals), cand.need(a + h2, vals)
        if abs(v2) == 0 or abs(v1) == 0:
            return []
        p = mpmath.log(abs(v1) / abs(v2)) / mpmath.log(h2 / h1)
    except (_Undefined, ValueError, ZeroDivisionError, OverflowError):
        return []
    if p > 1 - mpmath.mpf("1e-3"):
        return ["The function is singular at the lower terminal and not integrable there."]
    if p > mpmath.mpf("1e-2"):
        return [
            f"The function is singular at the lower terminal (about (u - a)^(-{_fmt(p, 2)})); "
            "the singularity is integrable."
        ]
    return []
