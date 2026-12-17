"""Reading the user's coefficients and sizes, and the numerical helpers shared by the `pde` actions."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mpmath
import numpy as np
import sympy as sp

from ..errors import MinervaMathError
from ..integral_transform import _Budget, _read, _sample_params
from ..models import Limits

# Names the operation uses for coordinates, sources, times and summation indices: a parameter may not take one.
RESERVED = frozenset(
    {"x", "y", "z", "t", "xi", "eta", "zeta", "tau", "r", "r_1", "s", "n", "m", "rho", "k"}
)

X = (sp.Symbol("x", real=True), sp.Symbol("y", real=True), sp.Symbol("z", real=True))
S = (sp.Symbol("xi", real=True), sp.Symbol("eta", real=True), sp.Symbol("zeta", real=True))
T = sp.Symbol("t", real=True)
TAU = sp.Symbol("tau", real=True)
N_INDEX = sp.Symbol("n", integer=True, positive=True)
M_INDEX = sp.Symbol("m", integer=True, positive=True)


class Refusal(Exception):
    """A typed refusal: status, reason and a message safe to show."""

    def __init__(self, status: Any, reason: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


@dataclass
class Params:
    """The user's parameters (diffusivity, speed, sizes) as SymPy expressions, and their sampled values."""

    exprs: dict[str, sp.Expr] = field(default_factory=dict)
    symbols: dict[str, sp.Symbol] = field(default_factory=dict)

    def add(self, key: str, expr: sp.Expr) -> None:
        self.exprs[key] = expr
        for q in expr.free_symbols:
            if isinstance(q, sp.Symbol):
                self.symbols.setdefault(q.name, q)

    def samples(self, budget: _Budget, count: int = 2) -> list[dict[str, Any]]:
        return _sample_params(self.symbols, budget, count)

    def numeric(self, vals: dict[str, Any]) -> dict[str, Any]:
        """Each user quantity (D, c, L, ...) as an mpmath number at the sampled parameter values."""
        out: dict[str, Any] = {}
        for key, expr in self.exprs.items():
            v = expr.xreplace({self.symbols[n]: sp.Float(str(vals[n]), 40) for n in self.symbols})
            out[key] = mpmath.mpf(str(sp.N(v, 40)))
        return out

    def subs(self, vals: dict[str, Any]) -> dict[sp.Symbol, sp.Expr]:
        return {self.symbols[n]: sp.Float(str(vals[n]), 40) for n in self.symbols}


def read_expr(
    text: str,
    field_name: str,
    fmt: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    allowed: frozenset[str] = frozenset(),
) -> sp.Expr:
    from ..models import Status

    try:
        expr = _read(text, fmt, assumptions, limits)
    except MinervaMathError as exc:
        raise Refusal(
            Status.PARSE_ERROR,
            "coefficient_unreadable",
            f"`{field_name}` could not be read: {exc}",
        ) from exc
    clash = sorted(
        q.name
        for q in expr.free_symbols
        if isinstance(q, sp.Symbol) and q.name in RESERVED and q.name not in allowed
    )
    if clash:
        raise Refusal(
            Status.PARSE_ERROR,
            "name_clash",
            f"`{field_name}` uses {', '.join(clash)}, which this operation keeps for coordinates, sources, "
            "times or summation indices: rename the parameter.",
        )
    return expr


def read_positive(
    text: str | None,
    field_name: str,
    fmt: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    what: str,
) -> sp.Expr:
    from ..models import Status

    if text is None or not text.strip():
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "size_missing"
            if field_name in {"length", "height", "radius"}
            else "coefficient_missing",
            f"{what} (`{field_name}`) is yours to give: there is no default.",
        )
    expr = read_expr(text, field_name, fmt, assumptions, limits)
    if expr.is_positive is not True:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "coefficient_not_positive",
            f"{what} (`{field_name}` = {text}) must be provably positive from the declared assumptions "
            "(declare its symbols positive).",
        )
    return expr


def rel(a: Any, b: Any, floor: Any = 0) -> Any:
    scale = max(abs(a), abs(b), floor)
    if scale < mpmath.mpf(10) ** -40:
        return mpmath.mpf(0)
    return abs(a - b) / scale


def lambdify_mp(args: list[sp.Symbol], expr: sp.Expr) -> Callable[..., Any]:
    fn: Callable[..., Any] = sp.lambdify(args, expr, modules="mpmath")
    return fn


def lambdify_np(args: list[sp.Symbol], expr: sp.Expr) -> Callable[..., Any]:
    fn: Callable[..., Any] = sp.lambdify(args, expr, modules="numpy")
    return fn


def gauss_legendre(lo: float, hi: float, panels: int, nodes: int) -> tuple[Any, Any]:
    """Composite Gauss-Legendre nodes and weights on [lo, hi] (float64, numpy)."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    edges = np.linspace(lo, hi, panels + 1)
    xs, ws = [], []
    for a, b in itertools.pairwise(edges):
        xs.append(0.5 * (b - a) * t + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


ROUND_OFF = 1e-14


def worst_label(worst: object, *, round_off: bool = False) -> str:
    """The worst residual as a power-of-ten bound, so the wording is identical on every platform.

    The raw value differs in its last digits between machines (libm, BLAS), which made generated reports
    flap; a bound only changes when the residual crosses a power of ten.
    """
    import math

    value = abs(float(worst))  # type: ignore[arg-type]
    if value == 0.0:
        return "worst 0"
    if not math.isfinite(value):
        return f"worst {value}"
    if (round_off or isinstance(worst, float | np.floating)) and value < ROUND_OFF:
        # A residual at working precision this small is round-off; its power of ten differed between macOS and Linux.
        return f"worst below {ROUND_OFF:.0e}"
    return f"worst below 1e{math.floor(math.log10(value)) + 1}"
