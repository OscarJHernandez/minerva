"""Densities of transformed random variables: change of variables, sums, order statistics.

Every density, support interval and premise is the user's. SymPy only *proposes* a density; it is shown only
if numerical checks that share no code with the derivation agree: the result integrates to one, and its
distribution function equals the probability computed directly from the input density (the set
`{g(x) <= y}` is found by sign changes and bisection, never from the symbolic branches). Agreement is
"numerically checked", never a proof.
"""

from __future__ import annotations

import itertools
import math
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy import integrate, optimize

from ..errors import MinervaMathError, ParseError
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits
from ..notation.models import InputCode, InputDiagnostic
from ..notation.refusals import (
    BARE_E_MESSAGE,
    exception_diagnostic,
    message_diagnostic,
    without_format_hint,
)
from ..ops import parse_expression

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,11}")
_RESERVED = {"E", "I", "pi", "oo", "S", "N", "O", "Q"}
TOL = 5e-8  # one dimension: a 1e-6 relative error in a density is rejected
TOL_2D = 5e-7
MAX_N = 50

Action = Literal["change_of_variables", "sum_independent", "difference", "order_statistic"]


class TransformInput(BaseModel):
    """All fields are the user's. Densities are expressions with exact numeric constants and no free parameters."""

    model_config = ConfigDict(extra="forbid")
    action: Action
    density: str = Field(
        min_length=1,
        max_length=400,
        description="Density of X (or the joint density of X and Y for a two-variable change) in plain text syntax.",
    )
    variable: str = Field(description="Name of X, for example x.")
    support: list[str] = Field(
        min_length=2,
        max_length=2,
        description="Support interval [lower, upper] of X; use -oo and oo for unbounded ends.",
    )
    second_variable: str | None = Field(default=None, description="Name of Y (second variable).")
    second_support: list[str] | None = Field(
        default=None, description="Support [lower, upper] of Y."
    )
    second_density: str | None = Field(
        default=None, description="Density of Y for sum_independent and difference."
    )
    transform: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="change_of_variables: g(x) or [g1(x,y), g2(x,y)], in the names of the variables.",
    )
    outputs: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="Names of the new variable(s), e.g. [y] or [u, v]. Required.",
    )
    inverse: list[str] | None = Field(
        default=None,
        description="Optional two-variable inverse [x(u,v), y(u,v)]; otherwise SymPy must find exactly one.",
    )
    assumptions: dict[str, list[str]] | None = Field(
        default=None,
        description=(
            "sum_independent / difference only: densities may contain symbolic parameters (a rate lam); declare each "
            'as {"lam": ["positive"]} (only `positive` is accepted; never assumed). The result is then checked at '
            "sampled positive values."
        ),
    )
    independent: bool | None = Field(
        default=None,
        description="sum_independent / difference: true only if the USER stated that X and Y are independent.",
    )
    iid: bool | None = Field(
        default=None,
        description="order_statistic: true only if the USER stated the draws are independent and identically distributed.",
    )
    n: int | None = Field(default=None, description="order_statistic: sample size, at most 50.")
    k: int | None = Field(
        default=None, description="order_statistic: rank 1..n (1 minimum, n maximum)."
    )


@dataclass
class _Refusal(Exception):
    status: str
    message: str
    diagnostic: InputDiagnostic | None = None


def _result(
    status: str,
    message: str,
    *,
    rows: list[dict[str, Any]] | None = None,
    checks: list[str] | None = None,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "rows": rows or [],
        "checks": checks or [],
        "conditions": conditions or [],
    }


# ---------------------------------------------------------------- reading


def _symbol(name: str) -> sp.Symbol:
    if not _NAME.fullmatch(name) or name in _RESERVED:
        raise _Refusal("parse_error", "Variable names must be plain letters (not E, I, pi, oo).")
    return sp.Symbol(name, real=True)


def _read(text: str, symbols: Sequence[sp.Symbol], limits: Limits) -> sp.Expr:
    try:
        expr = parse_expression(
            ExpressionInput(
                input=text, format="text", assumptions={s.name: ["real"] for s in symbols}
            ),
            limits,
        )
    except MinervaMathError as exc:
        shown = without_format_hint(exc) if isinstance(exc, ParseError) else exc
        raise _Refusal(
            "parse_error",
            f"Could not read an expression: {shown}",
            exception_diagnostic(shown, field="density"),
        ) from None
    by_name = {s.name: s for s in symbols}
    expr = expr.xreplace({s: by_name[s.name] for s in expr.free_symbols if s.name in by_name})
    return sp.sympify(expr)


def _parameters(declared: dict[str, list[str]] | None) -> list[sp.Symbol]:
    """The symbolic parameters the user declared (each positive; nothing else is accepted, nothing assumed)."""
    params: list[sp.Symbol] = []
    for name, facts in (declared or {}).items():
        if not _NAME.fullmatch(name) or name in _RESERVED or name == "e":
            raise _Refusal(
                "parse_error",
                f"`{name}` cannot be a parameter name (plain letters, not E, I, pi, oo, e).",
                InputDiagnostic(
                    code=InputCode.INPUT_NOT_ACCEPTED,
                    field="assumptions",
                    symbols=[name],
                    suggestions=[],
                    recoverable=True,
                ),
            )
        if [f.strip().lower() for f in facts] != ["positive"]:
            raise _Refusal(
                "parse_error",
                f'The parameter `{name}` needs the assumption ["positive"] (the only one supported; '
                "it is never assumed).",
                InputDiagnostic(
                    code=InputCode.INPUT_NOT_ACCEPTED,
                    field="assumptions",
                    symbols=[name],
                    suggestions=[f'{{"{name}": ["positive"]}}'],
                    recoverable=True,
                ),
            )
        params.append(sp.Symbol(name, positive=True))
    return params


def _read_fixed(
    text: str, symbols: Sequence[sp.Symbol], limits: Limits, params: Sequence[sp.Symbol] = ()
) -> sp.Expr:
    expr = _read(text, [*symbols, *params], limits)
    stray = expr.free_symbols - set(symbols) - set(params)
    if any(sym.name == "e" for sym in stray):
        raise _Refusal(
            "parse_error",
            BARE_E_MESSAGE.replace("`\\mathrm{e}` or `\\exp(...)` in LaTeX and ", "")
            + " (this field is text syntax)",
            InputDiagnostic(
                code=InputCode.BARE_E_SYMBOL,
                field="density",
                symbols=["e"],
                suggestions=["exp(...)", "E"],
                recoverable=True,
            ),
        )
    if stray:
        names = ", ".join(sorted(s.name for s in stray))
        raise _Refusal(
            "unsupported",
            "Every constant must be a number, or a parameter declared in `assumptions` "
            f'(for example {{"{sorted(s.name for s in stray)[0]}": ["positive"]}}): '
            f"give a value or a declaration for {names}.",
        )
    return expr


def _bounds(texts: Sequence[str], limits: Limits) -> tuple[sp.Expr, sp.Expr]:
    lo = _read_fixed(texts[0], (), limits)
    hi = _read_fixed(texts[1], (), limits)
    for value in (lo, hi):
        if not value.is_extended_real:
            raise _Refusal("parse_error", "Support ends must be real numbers or -oo / oo.")
    if not bool(lo < hi):
        raise _Refusal(
            "parse_error", "The support must be an interval with lower end below upper end."
        )
    return lo, hi


def _f(value: sp.Expr) -> float:
    return float(sp.N(value, 30)) if value.is_finite else (math.inf if value > 0 else -math.inf)


def _numeric(expr: sp.Expr, symbols: Sequence[sp.Symbol]) -> Callable[..., float]:
    fn = sp.lambdify(list(symbols), expr, modules=["numpy"])

    def call(*args: float) -> float:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            value = fn(*args)
        value = complex(value) if not isinstance(value, float) else value
        if isinstance(value, complex):
            if abs(value.imag) > 1e-9 * (1 + abs(value.real)):
                return math.nan
            return float(value.real)
        return float(value)

    return call


# ---------------------------------------------------------------- numerics


def _grid(lo: float, hi: float, n: int = 4001) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n + 2)[1:-1]
    if math.isfinite(lo) and math.isfinite(hi):
        return lo + (hi - lo) * t
    if math.isfinite(lo):
        return lo + t / (1 - t)
    if math.isfinite(hi):
        return hi - (1 - t) / t
    return np.tan(math.pi * (t - 0.5))


def _quad(
    fn: Callable[[float], float], lo: float, hi: float, points: Sequence[float] = ()
) -> tuple[float, float]:
    cuts = [lo, *sorted({p for p in points if lo < p < hi}), hi]
    total = err = 0.0
    for a, b in itertools.pairwise(cuts):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            value, e = integrate.quad(fn, a, b, epsabs=1e-12, epsrel=1e-12, limit=500)
        total += value
        err += e
    return total, err


def _bisect(fn: Callable[[float], float], a: float, b: float) -> float:
    fa = fn(a)
    for _ in range(100):
        mid = 0.5 * (a + b)
        fm = fn(mid)
        if (fm <= 0) == (fa <= 0):
            a, fa = mid, fm
        else:
            b = mid
        if b - a <= 1e-15 * max(1.0, abs(a)):
            break
    return 0.5 * (a + b)


def _below_set(
    g: Callable[[float], float], y: float, lo: float, hi: float
) -> list[tuple[float, float]] | None:
    """The set {x in (lo, hi) : g(x) <= y}, from sign changes on a grid and bisection."""
    xs = _grid(lo, hi)
    vals = np.array([g(float(x)) - y for x in xs])
    if not np.all(np.isfinite(vals)):
        return None
    inside = vals <= 0
    out: list[tuple[float, float]] = []
    start: float | None = lo if inside[0] else None
    for i in range(len(xs) - 1):
        if inside[i] != inside[i + 1]:
            edge = _bisect(lambda x: g(x) - y, float(xs[i]), float(xs[i + 1]))
            if inside[i + 1]:
                start = edge
            else:
                assert start is not None  # noqa: S101
                out.append((start, edge))
                start = None
    if start is not None:
        out.append((start, hi))
    return out


@dataclass
class Piece:
    """One row of a candidate density: expr on lo < var < hi (zero elsewhere)."""

    lo: sp.Expr
    hi: sp.Expr
    expr: sp.Expr


def _piece_function(pieces: Sequence[Piece], var: sp.Symbol) -> Callable[[float], float]:
    compiled = [(_f(p.lo), _f(p.hi), _numeric(p.expr, [var])) for p in pieces]

    def density(t: float) -> float:
        total = 0.0
        for lo, hi, fn in compiled:
            if lo < t < hi:
                total += fn(t)
        return total

    return density


def _piece_breaks(pieces: Sequence[Piece]) -> list[float]:
    return sorted({v for p in pieces for v in (_f(p.lo), _f(p.hi)) if math.isfinite(v)})


def _mass_up_to(
    density: Callable[[float], float], breaks: Sequence[float], y: float
) -> tuple[float, float]:
    return _quad(density, -math.inf, y, breaks)


def _quantile_points(
    f: Callable[[float], float], lo: float, hi: float, qs: Sequence[float]
) -> list[float]:
    xs = _grid(lo, hi)
    dens = np.array([max(f(float(x)), 0.0) for x in xs])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(xs))])
    if cum[-1] <= 0:
        return []
    cum /= cum[-1]
    return [float(np.interp(q, cum, xs)) for q in qs]


QUANTILES = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)


def _check_input_density(f: Callable[..., float], lo: float, hi: float) -> None:
    xs = _grid(lo, hi, 801)
    vals = np.array([f(float(x)) for x in xs])
    if not np.all(np.isfinite(vals)):
        raise _Refusal("unsupported", "The density is not a finite real number on its support.")
    if np.any(vals < -1e-12):
        raise _Refusal(
            "conditions_not_satisfied", "The density is negative somewhere on its support."
        )
    total, err = _quad(f, lo, hi)
    if err > 1e-9 or abs(total - 1) > 1e-8:
        raise _Refusal(
            "conditions_not_satisfied",
            f"The input density does not integrate to 1 over its support (it integrates to about {total:.6g}).",
        )


# ---------------------------------------------------------------- one variable


def verify_density_1d(
    f_x: Callable[[float], float],
    g: Callable[[float], float],
    support: tuple[float, float],
    pieces: Sequence[Piece],
    y: sp.Symbol,
) -> list[str] | str:
    """Independent checks of a candidate density of Y = g(X). Returns passed checks or a failure text."""
    density = _piece_function(pieces, y)
    breaks = _piece_breaks(pieces)
    total, err = _quad(density, -math.inf, math.inf, breaks)
    if err > 1e-7 or abs(total - 1) > TOL:
        return f"the density integrates to {total:.9g}, not 1"
    checks = ["The density integrates to 1 over its support (quadrature)."]
    xq = _quantile_points(f_x, *support, QUANTILES)
    ys = sorted({round(g(x), 12) for x in xq if math.isfinite(g(x))})
    if len(ys) < 3:
        return "too few distinct test points for the distribution function"
    for level in ys:
        region = _below_set(g, level, *support)
        if region is None:
            return "g could not be evaluated on the support"
        direct = 0.0
        for a, b in region:
            value, e = _quad(f_x, a, b)
            if e > 1e-7:
                return "quadrature of the input density did not converge"
            direct += value
        cdf, e = _mass_up_to(density, breaks, level)
        if e > 1e-7 or abs(direct - cdf) > TOL:
            return f"P(Y <= {level:.6g}) is {direct:.9g} directly but {cdf:.9g} from the density"
    checks.append(
        f"The distribution function agrees at {len(ys)} points: P(Y <= y) by quadrature of the input "
        "density over the set {g(x) <= y} (found by sign changes and bisection) equals the integral of the result."
    )
    return checks


def _test_point(lo: sp.Expr, hi: sp.Expr) -> sp.Rational:
    if lo.is_infinite and hi.is_infinite:
        return sp.Rational(0)
    if lo.is_infinite:
        return sp.Rational(sp.floor(hi) - 1) if hi.is_finite else sp.Rational(0)
    if hi.is_infinite:
        return sp.Rational(sp.floor(lo) + 1)
    return sp.nsimplify(sp.Rational((sp.N(lo, 30) + sp.N(hi, 30)) / 2), rational=True)


def _finite_set(solution: Any) -> list[sp.Expr]:
    if solution is sp.S.EmptySet:
        return []
    if isinstance(solution, sp.FiniteSet):
        return list(solution)
    raise _Refusal(
        "unsupported",
        "The branch structure of g could not be decided exactly (its critical points are not a finite set).",
    )


def _in_open(value: sp.Expr, lo: sp.Expr, hi: sp.Expr) -> bool:
    return bool(lo < value) and bool(value < hi)


def _branches(
    g: sp.Expr, x: sp.Symbol, lo: sp.Expr, hi: sp.Expr
) -> list[tuple[sp.Expr, sp.Expr, sp.Expr, int]]:
    """Monotone pieces: (lo, hi, smooth g on the piece, sign of g')."""
    forbidden = (
        sp.Piecewise,
        sp.Max,
        sp.Min,
        sp.floor,
        sp.ceiling,
        sp.sign,
        sp.Heaviside,
        sp.DiracDelta,
    )
    if g.has(*forbidden):
        raise _Refusal(
            "unsupported",
            "g must be built from ordinary functions and Abs; Piecewise, Max, Min, floor and sign are not read.",
        )
    interval = sp.Interval.open(lo, hi)
    kinks: list[sp.Expr] = []
    for atom in g.atoms(sp.Abs):
        kinks += [
            k for k in _finite_set(sp.solveset(atom.args[0], x, interval)) if _in_open(k, lo, hi)
        ]
    cuts = sorted({lo, hi, *kinks}, key=lambda v: _f(v))
    out: list[tuple[sp.Expr, sp.Expr, sp.Expr, int]] = []
    for p, q in itertools.pairwise(cuts):
        t = _test_point(p, q)
        smooth = g.replace(
            lambda e: isinstance(e, sp.Abs),
            lambda e, t=t: e.args[0] if (e.args[0].subs(x, t) > 0) == True else -e.args[0],  # noqa: E712
        )
        if smooth.has(sp.Abs):
            raise _Refusal("unsupported", "The sign of an Abs argument could not be decided.")
        piece = sp.Interval.open(p, q)
        if sp.calculus.util.continuous_domain(smooth, x, piece) != piece:
            raise _Refusal("unsupported", "g is not continuous on its support.")
        dg = sp.diff(smooth, x)
        crit = [c for c in _finite_set(sp.solveset(dg, x, piece)) if _in_open(c, p, q)]
        sub = sorted({p, q, *crit}, key=lambda v: _f(v))
        for a, b in itertools.pairwise(sub):
            tt = _test_point(a, b)
            slope = dg.subs(x, tt)
            if not (slope.is_real and slope != 0):
                raise _Refusal("unsupported", "The sign of g' could not be decided exactly.")
            out.append((a, b, smooth, 1 if slope > 0 else -1))
    return out


def _change_1d(inp: TransformInput, limits: Limits) -> dict[str, Any]:
    if len(inp.transform) != 1 or len(inp.outputs) != 1:
        raise _Refusal("parse_error", "Give one transform g(x) and one output name.")
    x, y = _symbol(inp.variable), _symbol(inp.outputs[0])
    if x == y:
        raise _Refusal("parse_error", "The new variable needs a different name from X.")
    a, b = _bounds(inp.support, limits)
    f = _read_fixed(inp.density, [x], limits)
    g = _read_fixed(inp.transform[0], [x], limits)
    if not g.has(x):
        raise _Refusal(
            "unsupported", "g does not depend on x: Y is a constant, not a continuous variable."
        )
    f_num = _numeric(f, [x])
    _check_input_density(f_num, _f(a), _f(b))
    branches = _branches(g, x, a, b)
    if len(branches) > 8:
        raise _Refusal("resource_limit", "g has more than 8 monotone branches.")
    images: list[tuple[sp.Expr, sp.Expr, sp.Expr]] = []  # (ylo, yhi, density piece)
    for p, q, smooth, sign in branches:
        e1 = sp.limit(smooth, x, p, "+")
        e2 = sp.limit(smooth, x, q, "-")
        for e in (e1, e2):
            if not e.is_extended_real:
                raise _Refusal("unsupported", "The range of g on a branch could not be determined.")
        ylo, yhi = (e1, e2) if sign > 0 else (e2, e1)
        if not bool(ylo < yhi):
            raise _Refusal("unsupported", "g is constant on a branch.")
        try:
            roots = sp.solve(smooth - y, x)
        except (NotImplementedError, MinervaMathError, ValueError):
            roots = []
        chosen = _pick_inverse(roots, smooth, x, y, p, q, ylo, yhi)
        dh = sp.diff(chosen, y)
        piece = sp.simplify(f.subs(x, chosen) * (dh if sign > 0 else -dh))
        images.append((ylo, yhi, piece))
    cuts = sorted({v for lo, hi, _ in images for v in (lo, hi)}, key=lambda v: _f(v))
    pieces: list[Piece] = []
    for c, d in itertools.pairwise(cuts):
        parts = [e for lo, hi, e in images if bool(lo <= c) and bool(d <= hi)]
        if parts:
            pieces.append(Piece(c, d, sp.simplify(sum(parts, sp.S.Zero))))
    g_num = _numeric(g, [x])
    verdict = verify_density_1d(f_num, g_num, (_f(a), _f(b)), pieces, y)
    if isinstance(verdict, str):
        return _result(
            "not_verified",
            f"The candidate density failed an independent check: {verdict}. Nothing is shown.",
        )
    name = y.name.upper() if len(y.name) == 1 else y.name
    rows = [
        {
            "label": f"Density of {name} on {_interval_text(p.lo, p.hi, y)}",
            "latex": f"f_{{{name}}}({to_latex(y)}) = {to_latex(p.expr)}",
            "condition": _interval_latex(p.lo, p.hi, y),
        }
        for p in pieces
    ]
    return _result(
        "ok",
        f"Found the density of {name} = g(X) and checked it numerically (not proved). It is zero outside the listed intervals.",
        rows=rows,
        checks=[*verdict, "The input density integrates to 1 and is non-negative on its support."],
        conditions=[
            f"g has {len(branches)} strictly monotone branch(es) on the support; branch contributions are summed where images overlap.",
        ],
    )


def _pick_inverse(
    roots: Sequence[sp.Expr],
    smooth: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    p: sp.Expr,
    q: sp.Expr,
    ylo: sp.Expr,
    yhi: sp.Expr,
) -> sp.Expr:
    probes = [_test_point(ylo, yhi)]
    if ylo.is_finite and yhi.is_finite:
        probes += [ylo + (yhi - ylo) / 5, ylo + 4 * (yhi - ylo) / 5]
    else:
        probes += (
            [probes[0] + 1, probes[0] - 1]
            if yhi.is_infinite and ylo.is_infinite
            else (
                [probes[0] + 1, probes[0] + 3] if ylo.is_finite else [probes[0] - 1, probes[0] - 3]
            )
        )
    lo, hi = _f(p), _f(q)
    good: list[sp.Expr] = []
    for cand in roots:
        ok = True
        for t in probes:
            try:
                val = complex(sp.N(cand.subs(y, t), 25))
            except (TypeError, ValueError, ZeroDivisionError):
                ok = False
                break
            if abs(val.imag) > 1e-12 or not (lo < val.real < hi):
                ok = False
                break
            back = complex(sp.N(smooth.subs(x, val.real), 25))
            if abs(back - complex(sp.N(t, 25))) > 1e-9 * (1 + abs(back)):
                ok = False
                break
        if ok:
            good.append(cand)
    if len(good) != 1:
        raise _Refusal(
            "unsupported",
            "The inverse of g on a monotone branch could not be found exactly and uniquely.",
        )
    return good[0]


def _interval_text(lo: sp.Expr, hi: sp.Expr, var: sp.Symbol) -> str:
    return f"{_endpoint(lo)} < {var.name} < {_endpoint(hi)}"


def _endpoint(v: sp.Expr) -> str:
    return "-oo" if v == -sp.oo else "oo" if v == sp.oo else str(v)


def _interval_latex(lo: sp.Expr, hi: sp.Expr, var: sp.Symbol) -> str:
    left = "" if lo == -sp.oo else f"{to_latex(lo)} < "
    right = "" if hi == sp.oo else f" < {to_latex(hi)}"
    return f"{left}{to_latex(var)}{right}"


# ---------------------------------------------------------------- sums


def _marginal(
    inp: TransformInput, limits: Limits, params: Sequence[sp.Symbol] = ()
) -> tuple[
    sp.Symbol, sp.Expr, tuple[sp.Expr, sp.Expr], sp.Symbol, sp.Expr, tuple[sp.Expr, sp.Expr]
]:
    if not (inp.second_variable and inp.second_density and inp.second_support):
        raise _Refusal(
            "parse_error", "Give second_variable, second_density and second_support for Y."
        )
    x, yv = _symbol(inp.variable), _symbol(inp.second_variable)
    if x == yv:
        raise _Refusal("parse_error", "X and Y need different names.")
    if {p.name for p in params} & {x.name, yv.name}:
        raise _Refusal("parse_error", "A parameter needs a name different from X and Y.")
    fx = _read_fixed(inp.density, [x], limits, params)
    fy = _read_fixed(inp.second_density, [yv], limits, params)
    return x, fx, _bounds(inp.support, limits), yv, fy, _bounds(inp.second_support, limits)


def _sum_pieces(
    s: sp.Symbol,
    t: sp.Symbol,
    fx: sp.Expr,
    x: sp.Symbol,
    sx: tuple[sp.Expr, sp.Expr],
    fy: sp.Expr,
    yv: sp.Symbol,
    sy: tuple[sp.Expr, sp.Expr],
) -> list[Piece]:
    (ax, bx), (ay, by) = sx, sy
    cuts = sorted(
        {v for v in (ax + ay, ax + by, bx + ay, bx + by) if v.is_finite}, key=lambda v: _f(v)
    )
    edges = [-sp.oo, *cuts, sp.oo]
    integrand = fx.subs(x, t) * fy.subs(yv, s - t)
    pieces: list[Piece] = []
    for c, d in itertools.pairwise(edges):
        s0 = _test_point(c, d)
        lo_choices = [v for v in (ax, s - by) if v != -sp.oo and not (v.has(s) and by == sp.oo)]
        hi_choices = [v for v in (bx, s - ay) if v != sp.oo and not (v.has(s) and ay == -sp.oo)]
        lo = max(lo_choices, key=lambda v: _f(v.subs(s, s0))) if lo_choices else -sp.oo
        hi = min(hi_choices, key=lambda v: _f(v.subs(s, s0))) if hi_choices else sp.oo
        if lo != -sp.oo and hi != sp.oo and _f((hi - lo).subs(s, s0)) <= 0:
            continue
        value = sp.integrate(integrand, (t, lo, hi), conds="none")
        if value.has(sp.Integral):
            raise _Refusal("unsupported", "No closed form for the convolution integral was found.")
        pieces.append(Piece(c, d, sp.simplify(value)))
    return pieces


def verify_sum(
    fx: Callable[[float], float],
    sx: tuple[float, float],
    fy: Callable[[float], float],
    sy: tuple[float, float],
    pieces: Sequence[Piece],
    s: sp.Symbol,
    sign: int = 1,
) -> list[str] | str:
    """sign=1: X + Y; sign=-1: X - Y. Direct iterated integral of f_X f_Y over the half plane."""
    density = _piece_function(pieces, s)
    breaks = _piece_breaks(pieces)
    total, err = _quad(density, -math.inf, math.inf, breaks)
    if err > 1e-7 or abs(total - 1) > TOL:
        return f"the density integrates to {total:.9g}, not 1"
    checks = ["The density integrates to 1 over its support (quadrature)."]

    def cdf_y(top: float) -> float:
        return _quad(fy, sy[0], min(top, sy[1]))[0] if top > sy[0] else 0.0

    def direct(level: float) -> float:
        def inner(xv: float) -> float:
            if sign > 0:
                return fx(xv) * cdf_y(level - xv)
            # P(Y >= x - level) = 1 - P(Y < x - level)
            return fx(xv) * (1.0 - cdf_y(xv - level))

        brk = [level - sy[1], level - sy[0], sy[0] + level, sy[1] + level]
        return _quad(inner, sx[0], sx[1], brk)[0]

    qx = _quantile_points(fx, *sx, (0.25, 0.5, 0.75))
    qy = _quantile_points(fy, *sy, (0.25, 0.5, 0.75))
    levels = sorted({round(a + sign * b, 10) for a in qx for b in qy})[
        :: 2 if len(qx) * len(qy) > 6 else 1
    ]
    for level in levels:
        cdf, e = _mass_up_to(density, breaks, level)
        dir_p = direct(level)
        if e > 1e-7 or abs(dir_p - cdf) > TOL:
            return f"P(S <= {level:.6g}) is {dir_p:.9g} by a direct double integral but {cdf:.9g} from the density"
    checks.append(
        f"The distribution function agrees at {len(levels)} points against a direct double integral of "
        "f_X f_Y over the half plane (which uses neither the convolution formula nor its limits)."
    )
    return checks


_SAMPLE_VALUES = (
    sp.Rational(7, 5),
    sp.Rational(13, 4),
    sp.Rational(9, 2),
    sp.Rational(3, 5),
    sp.Rational(11, 3),
)


def _sample_assignments(params: Sequence[sp.Symbol]) -> list[dict[sp.Symbol, sp.Rational]]:
    """Three assignments of distinct positive rationals (so a restriction `lam != mu` holds at each)."""
    out: list[dict[sp.Symbol, sp.Rational]] = []
    for j in range(3):
        chosen: dict[sp.Symbol, sp.Rational] = {}
        for i, p in enumerate(params):
            k = (2 * i + 3 * j) % len(_SAMPLE_VALUES)
            while _SAMPLE_VALUES[k] in chosen.values():
                k = (k + 1) % len(_SAMPLE_VALUES)
            chosen[p] = _SAMPLE_VALUES[k]
        out.append(chosen)
    return out


def _sum_candidate(
    inp: TransformInput,
    s: sp.Symbol,
    x: sp.Symbol,
    fx: sp.Expr,
    sx: tuple[sp.Expr, sp.Expr],
    yv: sp.Symbol,
    fy: sp.Expr,
    sy: tuple[sp.Expr, sp.Expr],
) -> tuple[list[Piece], int, str]:
    t = sp.Symbol("t_", real=True)
    if inp.action == "difference":
        # X - Y = X + (-Y); -Y has density f_Y(-t) on [-b, -a]
        pieces = _sum_pieces(s, t, fx, x, sx, fy.subs(yv, -yv), yv, (-sy[1], -sy[0]))
        return pieces, -1, "X - Y"
    return _sum_pieces(s, t, fx, x, sx, fy, yv, sy), 1, "X + Y"


def _verify_at(
    values: dict[sp.Symbol, sp.Rational],
    x: sp.Symbol,
    fx: sp.Expr,
    sx: tuple[sp.Expr, sp.Expr],
    yv: sp.Symbol,
    fy: sp.Expr,
    sy: tuple[sp.Expr, sp.Expr],
    pieces: Sequence[Piece],
    s: sp.Symbol,
    sign: int,
) -> list[str] | str:
    fx_num, fy_num = _numeric(fx.subs(values), [x]), _numeric(fy.subs(values), [yv])
    _check_input_density(fx_num, _f(sx[0]), _f(sx[1]))
    _check_input_density(fy_num, _f(sy[0]), _f(sy[1]))
    at = [Piece(p.lo, p.hi, p.expr.subs(values)) for p in pieces]
    return verify_sum(fx_num, (_f(sx[0]), _f(sx[1])), fy_num, (_f(sy[0]), _f(sy[1])), at, s, sign)


def _restrictions(
    pieces: Sequence[Piece], s: sp.Symbol, params: Sequence[sp.Symbol]
) -> list[sp.Expr]:
    """Factors of the parameters alone that the pieces divide by (zero there: the formula is not defined)."""
    found: list[sp.Expr] = []
    for p in pieces:
        denominator = sp.denom(sp.together(p.expr))
        for factor, _ in sp.factor_list(denominator)[1]:
            if (
                factor.free_symbols
                and factor.free_symbols <= set(params)
                and factor.is_positive is not True
                and factor not in found
            ):
                found.append(factor)
    return found


def _sum(inp: TransformInput, limits: Limits) -> dict[str, Any]:
    if inp.independent is not True:
        return _result(
            "conditions_not_satisfied",
            "The density of a sum needs the joint law. Ask whether X and Y are independent; set independent=true only if the user says so.",
        )
    if len(inp.outputs) != 1:
        raise _Refusal("parse_error", "Give one output name for the sum.")
    s = _symbol(inp.outputs[0])
    params = _parameters(inp.assumptions)
    x, fx, sx, yv, fy, sy = _marginal(inp, limits, params)
    if s in (x, yv):
        raise _Refusal("parse_error", "The output needs its own name.")
    conditions = [
        "Given that X and Y are independent (stated by the user; Minerva did not check it)."
    ]
    extra_rows: list[dict[str, Any]] = []
    if not params:
        fx_num, fy_num = _numeric(fx, [x]), _numeric(fy, [yv])
        _check_input_density(fx_num, _f(sx[0]), _f(sx[1]))
        _check_input_density(fy_num, _f(sy[0]), _f(sy[1]))
        pieces, sign, symbol_name = _sum_candidate(inp, s, x, fx, sx, yv, fy, sy)
        if not pieces:
            raise _Refusal("unsupported", "The supports leave no overlap to integrate.")
        verdict = verify_sum(
            fx_num, (_f(sx[0]), _f(sx[1])), fy_num, (_f(sy[0]), _f(sy[1])), pieces, s, sign
        )
    else:
        pieces, sign, symbol_name = _sum_candidate(inp, s, x, fx, sx, yv, fy, sy)
        if not pieces:
            raise _Refusal("unsupported", "The supports leave no overlap to integrate.")
        restrictions = _restrictions(pieces, s, params)
        verdict = []
        assignments = _sample_assignments(params)
        for values in assignments:
            one = _verify_at(values, x, fx, sx, yv, fy, sy, pieces, s, sign)
            if isinstance(one, str):
                verdict = one
                break
            verdict = one
        if not isinstance(verdict, str):
            where = "; ".join(
                ", ".join(f"{to_latex(k)} = {v}" for k, v in a.items()) for a in assignments
            )
            verdict = [
                *verdict,
                f"Repeated at {len(assignments)} sampled positive parameter values ({where}), each with its own density checks.",
            ]
            if restrictions:
                shown = ", ".join(f"{to_latex(r)} \\neq 0" for r in restrictions)
                conditions.append(
                    f"The formula holds where {shown}; the sampled values satisfy it."
                )
                extra_rows += _special_cases(
                    inp,
                    s,
                    x,
                    fx,
                    sx,
                    yv,
                    fy,
                    sy,
                    params,
                    restrictions,
                    sign,
                    symbol_name,
                    conditions,
                )
    if isinstance(verdict, str):
        return _result(
            "not_verified",
            f"The candidate density failed an independent check: {verdict}. Nothing is shown.",
        )
    rows = [
        {
            "label": f"Density of {symbol_name} on {_interval_text(p.lo, p.hi, s)}",
            "latex": f"f_{{S}}({to_latex(s)}) = {to_latex(p.expr)}",
            "condition": _interval_latex(p.lo, p.hi, s),
        }
        for p in pieces
    ]
    return _result(
        "ok",
        f"Found the density of S = {symbol_name} and checked it numerically (not proved). It is zero outside the listed intervals.",
        rows=[*rows, *extra_rows],
        checks=[
            *verdict,
            "Both input densities integrate to 1 and are non-negative on their supports.",
        ],
        conditions=conditions,
    )


def _special_cases(
    inp: TransformInput,
    s: sp.Symbol,
    x: sp.Symbol,
    fx: sp.Expr,
    sx: tuple[sp.Expr, sp.Expr],
    yv: sp.Symbol,
    fy: sp.Expr,
    sy: tuple[sp.Expr, sp.Expr],
    params: Sequence[sp.Symbol],
    restrictions: Sequence[sp.Expr],
    sign: int,
    symbol_name: str,
    conditions: list[str],
) -> list[dict[str, Any]]:
    """Where a denominator vanishes (lam = mu), redo the integral with that relation put in, and check it too."""
    rows: list[dict[str, Any]] = []
    for factor in restrictions:
        target = sorted(factor.free_symbols, key=lambda p: p.name)[-1]
        try:
            roots = sp.solve(factor, target)
        except (NotImplementedError, ValueError):
            roots = []
        if len(roots) != 1:
            conditions.append(f"The case {to_latex(factor)} = 0 is not covered.")
            continue
        sub = {target: roots[0]}
        label = f"{to_latex(factor)} = 0"
        try:
            pieces, _, _ = _sum_candidate(inp, s, x, fx.subs(sub), sx, yv, fy.subs(sub), sy)
            rest = [p for p in params if p != target]
            verified: list[str] | str = "no sampled values"
            ok = bool(pieces)
            for values in _sample_assignments(rest) if rest else [{}]:
                verified = _verify_at(
                    {**values, target: roots[0].subs(values)},
                    x,
                    fx,
                    sx,
                    yv,
                    fy,
                    sy,
                    pieces,
                    s,
                    sign,
                )
                if isinstance(verified, str):
                    ok = False
                    break
        except (
            _Refusal,
            sp.SympifyError,
            ArithmeticError,
            ValueError,
            TypeError,
            NotImplementedError,
        ):
            ok = False
        if not ok:
            conditions.append(f"The case {label} is not covered (its density was not verified).")
            continue
        for p in pieces:
            rows.append(
                {
                    "label": f"Special case {label}: density of {symbol_name} on {_interval_text(p.lo, p.hi, s)}",
                    "latex": f"f_{{S}}({to_latex(s)}) = {to_latex(p.expr)}",
                    "condition": _interval_latex(p.lo, p.hi, s),
                }
            )
    return rows


# ---------------------------------------------------------------- order statistics


def verify_order_statistic(
    f: Callable[[float], float],
    support: tuple[float, float],
    pieces: Sequence[Piece],
    var: sp.Symbol,
    n: int,
    k: int,
) -> list[str] | str:
    density = _piece_function(pieces, var)
    breaks = _piece_breaks(pieces)
    total, err = _quad(density, -math.inf, math.inf, breaks)
    if err > 1e-7 or abs(total - 1) > TOL:
        return f"the density integrates to {total:.9g}, not 1"
    checks = ["The density integrates to 1 over its support (quadrature)."]
    points = _quantile_points(f, *support, QUANTILES)
    for level in points:
        base = _quad(f, support[0], level)[0]
        base = min(max(base, 0.0), 1.0)
        binom = sum(math.comb(n, j) * base**j * (1 - base) ** (n - j) for j in range(k, n + 1))
        cdf, e = _mass_up_to(density, breaks, level)
        if e > 1e-7 or abs(binom - cdf) > TOL:
            return f"P(X_({k}) <= {level:.6g}) is {binom:.9g} by the binomial sum but {cdf:.9g} from the density"
    checks.append(
        f"The distribution function agrees at {len(points)} points with the binomial-sum route "
        "sum_{j>=k} C(n,j) F^j (1-F)^(n-j), with F computed by quadrature of the input density."
    )
    return checks


def _order(inp: TransformInput, limits: Limits) -> dict[str, Any]:
    if inp.iid is not True:
        return _result(
            "conditions_not_satisfied",
            "Order statistics need independent, identically distributed draws. Ask the user; set iid=true only if they say so.",
        )
    if inp.n is None or inp.k is None:
        raise _Refusal("parse_error", "Give the sample size n and the rank k.")
    if not (1 <= inp.n <= MAX_N) or not (1 <= inp.k <= inp.n):
        raise _Refusal("parse_error", f"Need integers 1 <= k <= n <= {MAX_N}.")
    n, k = inp.n, inp.k
    x = _symbol(inp.variable)
    a, b = _bounds(inp.support, limits)
    f = _read_fixed(inp.density, [x], limits)
    f_num = _numeric(f, [x])
    _check_input_density(f_num, _f(a), _f(b))
    u = sp.Symbol("u_", real=True)
    cdf = sp.integrate(f.subs(x, u), (u, a, x), conds="none")
    if cdf.has(sp.Integral) or cdf.has(sp.Piecewise):
        raise _Refusal("unsupported", "No closed form for the distribution function F was found.")
    cdf = sp.simplify(cdf)
    coefficient = sp.factorial(n) / (sp.factorial(k - 1) * sp.factorial(n - k))
    dens = sp.simplify(coefficient * cdf ** (k - 1) * (1 - cdf) ** (n - k) * f)
    pieces = [Piece(a, b, dens)]
    verdict = verify_order_statistic(f_num, (_f(a), _f(b)), pieces, x, n, k)
    if isinstance(verdict, str):
        return _result(
            "not_verified",
            f"The candidate density failed an independent check: {verdict}. Nothing is shown.",
        )
    kind = "minimum" if k == 1 else "maximum" if k == n else f"order statistic {k}"
    rows = [
        {
            "label": "Distribution function F of one draw",
            "latex": f"F({to_latex(x)}) = {to_latex(cdf)}",
            "condition": _interval_latex(a, b, x),
        },
        {
            "label": f"Density of the {kind} of {n} draws",
            "latex": f"f_{{({k})}}({to_latex(x)}) = {to_latex(dens)}",
            "condition": _interval_latex(a, b, x),
        },
    ]
    return _result(
        "ok",
        f"Found the density of the {kind} (k={k}, n={n}) and checked it numerically (not proved). It is zero outside the support.",
        rows=rows,
        checks=verdict,
        conditions=[
            "Given that the draws are independent and identically distributed (stated by the user)."
        ],
    )


# ---------------------------------------------------------------- two variables


def _random_points(a: float, b: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _grid(a, b, 997)[rng.integers(0, 997, size=n)]


def _change_2d(inp: TransformInput, limits: Limits) -> dict[str, Any]:
    if (
        not (inp.second_variable and inp.second_support)
        or len(inp.transform) != 2
        or len(inp.outputs) != 2
    ):
        raise _Refusal(
            "parse_error", "Give both variables with supports, two transforms and two output names."
        )
    x, yv = _symbol(inp.variable), _symbol(inp.second_variable)
    u, v = _symbol(inp.outputs[0]), _symbol(inp.outputs[1])
    if len({x, yv, u, v}) != 4:
        raise _Refusal("parse_error", "The four variable names must differ.")
    (ax, bx), (ay, by) = _bounds(inp.support, limits), _bounds(inp.second_support, limits)
    f = _read_fixed(inp.density, [x, yv], limits)
    g1 = _read_fixed(inp.transform[0], [x, yv], limits)
    g2 = _read_fixed(inp.transform[1], [x, yv], limits)
    f_num = _numeric(f, [x, yv])
    fx, bxf, ayf, byf = _f(ax), _f(bx), _f(ay), _f(by)
    _check_density_2d(f_num, (fx, bxf), (ayf, byf))
    if inp.inverse is not None:
        if len(inp.inverse) != 2:
            raise _Refusal("parse_error", "The inverse needs two components [x(u,v), y(u,v)].")
        h1 = _read_fixed(inp.inverse[0], [u, v], limits)
        h2 = _read_fixed(inp.inverse[1], [u, v], limits)
        origin = "the inverse supplied by the user"
    else:
        try:
            sols = sp.solve([g1 - u, g2 - v], [x, yv], dict=True)
        except (NotImplementedError, MinervaMathError, ValueError):
            sols = []
        if len(sols) != 1 or x not in sols[0] or yv not in sols[0]:
            raise _Refusal(
                "unsupported",
                "The map has no single exact inverse (zero or several solutions); give the inverse or restrict the support.",
            )
        h1, h2 = sols[0][x], sols[0][yv]
        origin = "the unique inverse found by SymPy"
    g_fn = sp.lambdify([x, yv], [g1, g2], "numpy")
    h_fn = sp.lambdify([u, v], [h1, h2], "numpy")

    def g_eval(xv: float, yvv: float) -> tuple[float, float] | None:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            try:
                a1, a2 = (complex(t) for t in g_fn(xv, yvv))
            except (TypeError, ValueError, ZeroDivisionError):
                return None
        if abs(a1.imag) > 1e-9 * (1 + abs(a1)) or abs(a2.imag) > 1e-9 * (1 + abs(a2)):
            return None
        if not (math.isfinite(a1.real) and math.isfinite(a2.real)):
            return None
        return a1.real, a2.real

    def h_eval(uv: float, vv: float) -> tuple[float, float] | None:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            try:
                a1, a2 = (complex(t) for t in h_fn(uv, vv))
            except (TypeError, ValueError, ZeroDivisionError):
                return None
        if abs(a1.imag) > 1e-9 * (1 + abs(a1)) or abs(a2.imag) > 1e-9 * (1 + abs(a2)):
            return None
        if not (math.isfinite(a1.real) and math.isfinite(a2.real)):
            return None
        return a1.real, a2.real

    # The inverse must be a two-sided inverse on the box: checked at points, not assumed.
    xs, ys = _random_points(fx, bxf, 14, 1), _random_points(ayf, byf, 14, 2)
    for xv, yvv in zip(xs, ys, strict=True):
        image = g_eval(float(xv), float(yvv))
        back = h_eval(*image) if image else None
        if (
            image is None
            or back is None
            or abs(back[0] - xv) > 1e-8 * (1 + abs(xv))
            or abs(back[1] - yvv) > 1e-8 * (1 + abs(yvv))
        ):
            raise _Refusal(
                "unsupported",
                "The map is not inverted by the given inverse on the whole support box (it is not one-to-one there, or a branch differs).",
            )
    margin = _margin_function(h_eval, (fx, bxf), (ayf, byf))
    # The inequalities on the inverse must describe the image exactly: wherever the inverse lands in the box, the
    # map must bring it back (a square root can land in the box where the map does not).
    gx0, gy0 = _grid(fx, bxf, 60), _grid(ayf, byf, 60)
    imgs = np.array([p for a in gx0 for b in gy0 if (p := g_eval(float(a), float(b))) is not None])
    if imgs.size == 0:
        raise _Refusal("unsupported", "g could not be evaluated on the support.")
    lo_c, hi_c = imgs.min(axis=0), imgs.max(axis=0)
    wide = np.maximum(hi_c - lo_c, 1.0)
    for uu in np.linspace(lo_c[0] - wide[0], hi_c[0] + wide[0], 61):
        for vv in np.linspace(lo_c[1] - wide[1], hi_c[1] + wide[1], 61):
            if margin(float(uu), float(vv)) <= 1e-9:
                continue
            h = h_eval(float(uu), float(vv))
            back = g_eval(*h) if h else None
            if (
                back is None
                or abs(back[0] - uu) > 1e-7 * (1 + abs(uu))
                or abs(back[1] - vv) > 1e-7 * (1 + abs(vv))
            ):
                raise _Refusal(
                    "unsupported",
                    "The inverse formula lands in the support box at points the map does not reach (a branch artefact), "
                    "so the region cannot be described exactly by inequalities on the inverse; nothing is guessed.",
                )
    # g(h(u, v)) = (u, v) at points of the region
    images = [g_eval(float(a), float(b)) for a, b in zip(xs, ys, strict=True)]
    for img in images:
        assert img is not None  # noqa: S101
        gh = g_eval(*h_eval(*img)) if h_eval(*img) else None  # type: ignore[misc]
        if (
            gh is None
            or abs(gh[0] - img[0]) > 1e-8 * (1 + abs(img[0]))
            or abs(gh[1] - img[1]) > 1e-8 * (1 + abs(img[1]))
        ):
            raise _Refusal(
                "unsupported", "The given inverse does not compose with the map to the identity."
            )

    det = sp.Matrix([[sp.diff(h1, u), sp.diff(h1, v)], [sp.diff(h2, u), sp.diff(h2, v)]]).det()
    det = sp.simplify(det)
    if det == 0:
        raise _Refusal("unsupported", "The Jacobian of the inverse is identically zero.")
    jac = det if det.is_positive else -det if det.is_negative else sp.Abs(det)
    density = sp.simplify(f.subs({x: h1, yv: h2}, simultaneous=True) * jac)
    dens_num = _numeric(density, [u, v])
    verdict = _verify_2d(f_num, g_eval, dens_num, margin, (fx, bxf), (ayf, byf))
    if isinstance(verdict, str):
        return _result(
            "not_verified",
            f"The candidate density failed an independent check: {verdict}. Nothing is shown.",
        )
    region = sp.And(ax < h1, h1 < bx, ay < h2, h2 < by) if True else None
    region_latex = ",\\; ".join(
        f"{lo} < {to_latex(h)} < {hi}"
        if lo != -sp.oo and hi != sp.oo
        else f"{to_latex(h)} < {hi}"
        if lo == -sp.oo and hi != sp.oo
        else f"{lo} < {to_latex(h)}"
        if hi == sp.oo and lo != -sp.oo
        else "\\text{(no restriction)}"
        for h, lo, hi in ((h1, ax, bx), (h2, ay, by))
    )
    del region
    rows = [
        {
            "label": "Inverse map",
            "latex": f"{to_latex(x)} = {to_latex(h1)},\\quad {to_latex(yv)} = {to_latex(h2)}",
        },
        {"label": "Jacobian determinant of the inverse", "latex": to_latex(det)},
        {
            "label": "Joint density of (U, V)",
            "latex": f"f_{{U,V}}({to_latex(u)}, {to_latex(v)}) = {to_latex(density)}",
            "condition": region_latex,
        },
    ]
    return _result(
        "ok",
        "Found the joint density of (U, V) = g(X, Y) and checked it numerically (not proved). It is zero outside the stated region.",
        rows=rows,
        checks=[
            *verdict,
            "The input joint density integrates to 1 and is non-negative on its box.",
        ],
        conditions=[
            f"The map is inverted by {origin} on the whole support box (two-sided inverse checked at sample points).",
            "The region is the image of the box: the inequalities on the inverse above.",
        ],
    )


def _check_density_2d(
    f: Callable[..., float], bx: tuple[float, float], by: tuple[float, float]
) -> None:
    gx, gy = _grid(*bx, 31), _grid(*by, 31)
    vals = np.array([[f(float(a), float(b)) for b in gy] for a in gx])
    if not np.all(np.isfinite(vals)):
        raise _Refusal("unsupported", "The joint density is not a finite real number on its box.")
    if np.any(vals < -1e-12):
        raise _Refusal(
            "conditions_not_satisfied", "The joint density is negative somewhere on its box."
        )
    total, err = _dblquad(f, bx, by)
    if err > 1e-8 or abs(total - 1) > 1e-7:
        raise _Refusal(
            "conditions_not_satisfied",
            f"The input joint density does not integrate to 1 over its box (it integrates to about {total:.6g}).",
        )


def _dblquad(
    fn: Callable[..., float], bx: tuple[float, float], by: tuple[float, float]
) -> tuple[float, float]:
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        val, err = integrate.dblquad(
            lambda b, a: fn(a, b), bx[0], bx[1], by[0], by[1], epsabs=1e-11, epsrel=1e-11
        )
    return val, err


def _margin_function(
    h_eval: Callable[[float, float], tuple[float, float] | None],
    bx: tuple[float, float],
    by: tuple[float, float],
) -> Callable[[float, float], float]:
    """>= 0 exactly where the inverse lands in the box (the described region)."""

    def margin(uv: float, vv: float) -> float:
        h = h_eval(uv, vv)
        if h is None:
            return -1.0
        parts = []
        for val, (lo, hi) in ((h[0], bx), (h[1], by)):
            if math.isfinite(lo):
                parts.append(val - lo)
            if math.isfinite(hi):
                parts.append(hi - val)
        return min(parts) if parts else 1.0

    return margin


def _bump(c: Sequence[float]) -> Callable[[float, float], float]:
    def f(a: float, b: float) -> float:
        return math.exp(-((a - c[0]) ** 2 + (b - c[1]) ** 2))

    return f


def _times(
    phi: Callable[[float, float], float], dens: Callable[[float, float], float]
) -> Callable[[float, float], float]:
    def f(a: float, b: float) -> float:
        return phi(a, b) * dens(a, b)

    return f


def _verify_2d(
    f_num: Callable[..., float],
    g_eval: Callable[[float, float], tuple[float, float] | None],
    dens: Callable[..., float],
    margin: Callable[[float, float], float],
    bx: tuple[float, float],
    by: tuple[float, float],
) -> list[str] | str:
    gx, gy = _grid(*bx, 120), _grid(*by, 120)
    pts = [g_eval(float(a), float(b)) for a in gx for b in gy]
    arr = np.array([p for p in pts if p is not None])
    if arr.size == 0:
        return "g could not be evaluated on the support"
    qs = np.quantile(arr, [0.0, 1.0], axis=0)
    ulo, uhi = float(qs[0][0]), float(qs[1][0])
    vlo, vhi = float(qs[0][1]), float(qs[1][1])

    wlo = -math.inf if abs(vlo) > 5e3 else vlo - 0.05 * max(vhi - vlo, 1.0)
    whi = math.inf if abs(vhi) > 5e3 else vhi + 0.05 * max(vhi - vlo, 1.0)

    def best_v(u_val: float) -> tuple[float, float]:
        """The v that maximises the margin for this u, refined beyond the grid."""
        ws = _grid(wlo, whi, 401)
        m = np.array([margin(u_val, float(w)) for w in ws])
        i = int(np.argmax(m))
        a_, b_ = float(ws[max(i - 1, 0)]), float(ws[min(i + 1, len(ws) - 1)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize_scalar(
                lambda w: -margin(u_val, w),
                bounds=(a_, b_),
                method="bounded",
                options={"xatol": 1e-13},
            )
        best = float(res.x)
        return (
            (best, margin(u_val, best))
            if margin(u_val, best) >= m[i]
            else (float(ws[i]), float(m[i]))
        )

    def nonempty(u_val: float) -> bool:
        return best_v(u_val)[1] >= 0

    # Widen the u range to the region's true edge by bisection on non-emptiness.
    span = max(abs(uhi - ulo), 1.0)
    lo_edge = _edge(nonempty, ulo + 1e-12, ulo - span * 0.05)
    hi_edge = _edge(nonempty, uhi - 1e-12, uhi + span * 0.05)
    tail_lo = -math.inf if abs(ulo) > 5e3 else lo_edge
    tail_hi = math.inf if abs(uhi) > 5e3 else hi_edge

    def section(u_val: float) -> list[tuple[float, float]]:
        ws = np.sort(np.append(_grid(wlo, whi, 801), best_v(u_val)[0]))
        m = np.array([margin(u_val, float(w)) for w in ws])
        ins = m >= 0
        out: list[tuple[float, float]] = []
        start: float | None = float(ws[0]) if ins[0] else None
        for i in range(len(ws) - 1):
            if ins[i] != ins[i + 1]:
                edge = _bisect(lambda w: -margin(u_val, w), float(ws[i]), float(ws[i + 1]))
                if ins[i + 1]:
                    start = edge
                else:
                    assert start is not None  # noqa: S101
                    out.append((start, edge))
                    start = None
        if start is not None:
            out.append((start, float(ws[-1])))
        return out

    def over_region(weight: Callable[[float, float], float]) -> tuple[float, float]:
        def inner(u_val: float) -> float:
            total = 0.0
            for a, b in section(u_val):
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    total += integrate.quad(
                        lambda w: weight(u_val, w), a, b, epsabs=1e-11, epsrel=1e-11, limit=200
                    )[0]
            return total

        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            val, err = integrate.quad(
                inner, tail_lo, tail_hi, epsabs=1e-10, epsrel=1e-10, limit=200
            )
        return val, err

    total, err = over_region(lambda a, b: dens(a, b))
    if err > 1e-6 or abs(total - 1) > TOL_2D:
        return f"the density integrates to {total:.9g}, not 1"
    checks = ["The density integrates to 1 over its region (iterated quadrature)."]
    rng = np.random.default_rng(7)
    centres = [g_eval(float(gx[i]), float(gy[j])) for i, j in rng.integers(20, 100, size=(2, 2))]
    tests: list[tuple[str, Callable[[float, float], float]]] = [
        ("tanh(u)", lambda a, b: math.tanh(a)),
        ("tanh(v)", lambda a, b: math.tanh(b)),
        ("tanh(u) tanh(v)", lambda a, b: math.tanh(a) * math.tanh(b)),
    ]
    for c in centres:
        if c is not None:
            tests.append(
                (
                    f"bump at ({c[0]:.3g}, {c[1]:.3g})",
                    _bump(c),
                )
            )
    for name, phi in tests:
        mine, _e = over_region(_times(phi, dens))

        def direct_integrand(xv: float, yvv: float, phi: Callable[..., float] = phi) -> float:
            image = g_eval(xv, yvv)
            return phi(*image) * f_num(xv, yvv) if image else math.nan

        direct, _e2 = _dblquad(direct_integrand, bx, by)
        if err > 1e-6 or abs(mine - direct) > TOL_2D:
            return f"E[{name}] is {direct:.9g} directly but {mine:.9g} from the density"
    checks.append(
        f"E[phi(U, V)] agrees for {len(tests)} bounded test functions: quadrature of phi(g(x, y)) f(x, y) over the "
        "support box equals the integral of phi f_{U,V} over the region (found by sign changes and bisection)."
    )
    return checks


def _edge(inside: Callable[[float], bool], a_in: float, a_out: float) -> float:
    if inside(a_out):
        return a_out
    lo, hi = a_in, a_out
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if inside(mid):
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------- entry


def op_random_variable_transform(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        inp = TransformInput.model_validate(payload.get("input", payload))
    except ValidationError:
        out = _result(
            "parse_error", "Provide an action, a density, its variable name and support interval."
        )
        out["diagnostic"] = message_diagnostic(str(out["message"])).model_dump(mode="json")
        return out
    limits = Limits(**payload["limits"]) if "limits" in payload else Limits()
    try:
        if inp.action == "change_of_variables":
            if len(inp.transform) == 2:
                return _change_2d(inp, limits)
            return _change_1d(inp, limits)
        if inp.action in ("sum_independent", "difference"):
            return _sum(inp, limits)
        return _order(inp, limits)
    except _Refusal as refusal:
        out = _result(refusal.status, refusal.message)
        if refusal.status == "parse_error":
            out["diagnostic"] = (
                refusal.diagnostic or message_diagnostic(refusal.message)
            ).model_dump(mode="json")
        return out
    except (sp.SympifyError, ArithmeticError, ValueError, TypeError, NotImplementedError):
        return _result(
            "unsupported",
            "This transformation could not be derived exactly; Minerva gives no guess.",
        )
