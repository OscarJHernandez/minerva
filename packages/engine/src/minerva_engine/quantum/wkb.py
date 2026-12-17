"""The ``wkb`` tool: Bohr-Sommerfeld quantization, WKB tunneling and the WKB wavefunction in one dimension.

SymPy proposes a closed form; a result is shown only if routes that share no code with the proposal agree:
quadrature of the action integral at 30 digits (mpmath, tanh-sinh) against QUADPACK, a finite-difference
Hamiltonian for the levels, a transfer matrix over a fine piecewise-constant potential for the transmission,
and a nested numerical differentiation of the wavefunction for its residual. The potential, the mass, hbar,
the energy, the hard walls and every number are the user's (``docs/quantum.md``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sympy.core.function import AppliedUndef

from ..errors import LimitError, MinervaMathError, ParseError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexparse import parse_latex
from ..latexprint import to_latex
from ..models import Limits, Status
from ..notation.models import InputCode
from ..notation.refusals import BARE_E_MESSAGE, exception_diagnostic, without_format_hint
from ..report_numbers import small_error
from ..textparse import parse_text
from .common import Outcome, Refusal, refuse

Text = Annotated[str, Field(min_length=1, max_length=300)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,15}$")]

X = sp.Symbol("x", real=True)
RESERVED = frozenset({"x", "E", "I", "pi", "oo", "hbar", "e", "i"})
MU = {0: sp.Rational(1, 2), 1: sp.Rational(3, 4), 2: sp.Integer(1)}
MAX_LEVELS = 8
MAX_LEVEL_INDEX = 40
DPS = 30
ACTION_TOL_CLOSED = 1e-12
ACTION_TOL_NUMERIC = 1e-7
LEVEL_ERROR_LIMIT = 0.35


class WkbInput(BaseModel):
    """Arguments of ``wkb``. The potential, mass, hbar, energy, walls and numbers are the user's; none is invented."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["quantization", "tunneling", "wavefunction"]
    potential: Text = Field(description="V(x) in the variable x (text syntax, or LaTeX)")
    format: Literal["auto", "latex", "text"] = "auto"
    symbols: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Names of positive real symbols in V, the mass or the energy (for example m, omega, V0, En). x, hbar, E, I, pi are reserved.",
    )
    values: dict[Name, Text] = Field(
        default_factory=dict,
        description="The user's numbers for symbols (and hbar). Numerical results need every symbol.",
    )
    mass: Text | None = Field(default=None, description="The mass: a number or a declared symbol")
    hbar: Text | None = Field(
        default=None,
        description="hbar: the word hbar (symbolic, or give its number in values) or a number",
    )
    # quantization
    hard_walls: Literal[0, 1, 2] | None = Field(
        default=None,
        description="Number of hard (infinite) walls among the two ends of the classically allowed region: 0, 1 or 2. It sets the Maslov index: 1/2, 3/4, 1. No default.",
    )
    domain: list[Text] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Where V is defined: [lo, hi], each a number or oo / -oo. A finite end is a hard wall (quantization) or the end of the barrier (tunneling).",
    )
    levels: list[Annotated[int, Field(ge=0, le=MAX_LEVEL_INDEX)]] | None = Field(
        default=None, max_length=MAX_LEVELS, description="Quantum numbers n of the levels wanted"
    )
    # tunneling / wavefunction
    energy: Text | None = Field(
        default=None, description="The energy E: a number or a declared symbol"
    )
    region: Literal["allowed", "forbidden"] | None = Field(
        default=None, description="Region of the WKB wavefunction"
    )


# ---------------------------------------------------------------------------------------------- reading


@dataclass
class Problem:
    V: sp.Expr
    m: sp.Expr
    hbar: sp.Expr
    energy: sp.Expr | None
    syms: dict[str, sp.Symbol]
    values: dict[sp.Symbol, sp.Expr]
    lo: sp.Expr
    hi: sp.Expr
    hbar_sym: sp.Symbol = field(default_factory=lambda: sp.Symbol("hbar", positive=True))


def _parse(
    text: str, fmt: str, assumptions: dict[str, list[str]], field: str = "potential"
) -> sp.Expr:
    use_latex = fmt == "latex" or (fmt == "auto" and "\\" in text)
    try:
        if use_latex:
            return parse_latex(text, assumptions, Limits())
        return parse_text(text, assumptions, Limits())
    except MinervaMathError as exc:
        # only the potential has a `format`: every other field is text syntax and must not be told to set one
        shown = (
            without_format_hint(exc)
            if isinstance(exc, ParseError) and field != "potential"
            else exc
        )
        raise refuse(
            "parse_error",
            f"could not read `{text}`: {shown}",
            Status.PARSE_ERROR,
            field=field,
            parse_error=shown if isinstance(shown, ParseError) else None,
        ) from exc


def _juxtaposed_names(names: list[str], potential: str) -> None:
    """In LaTeX letters side by side are a product: a declared name of several letters (`mpi`) written in the
    potential would be read as m p i, not as the symbol the call declared. Refused, never read as a product."""
    bare = re.sub(r"\\[A-Za-z]+", " ", potential)
    for name in names:
        if len(name) >= 2 and name.isalpha() and f"\\{name}" not in potential and name in bare:
            suggestion = f"{name[0]}_{name[1:]}"
            raise refuse(
                "juxtaposed_name",
                f"in LaTeX `{name}` is the product of the letters {' '.join(name)}, not the declared symbol; declare "
                f"`{suggestion}` (written `{name[0]}_{{\\{name[1:]}}}` or `{suggestion}`) or use a Greek command",
                Status.PARSE_ERROR,
                field="potential",
                parse_error=ParseError(
                    "juxtaposed name",
                    code=InputCode.AMBIGUOUS_NOTATION,
                    symbols=[name],
                    suggestions=[suggestion],
                    recoverable=True,
                ),
            )


def _number(text: str, field: str = "values", name: str | None = None) -> sp.Expr:
    expr = _parse(text, "text", {}, field)
    if expr.free_symbols or expr.is_real is not True:
        shown = sorted(s.name for s in expr.free_symbols) or ([name] if name else [])
        raise refuse(
            "number_expected",
            f"`{text}` is not a real number",
            Status.PARSE_ERROR,
            field=field,
            symbols=shown,
        )
    return sp.nsimplify(expr, rational=True) if expr.is_Float else expr


def _end(text: str, assumptions: dict[str, list[str]]) -> sp.Expr:
    t = text.strip().lower().replace("$", "").replace(" ", "").replace("\\", "")
    t = (
        t.replace("∞", "infty")
        .replace("infinity", "infty")
        .replace("inf", "infty")
        .replace("inftyty", "infty")
    )
    if t in ("oo", "infty", "+oo", "+infty"):
        return sp.oo
    if t in ("-oo", "-infty"):
        return -sp.oo
    expr = _parse(text, "text", assumptions, "domain")
    if expr.free_symbols:
        return expr  # declared names are checked by the caller, which reports every undeclared one at once
    return _number(text, "domain")


def _undeclared(found: dict[str, list[str]]) -> Refusal | None:
    """One refusal naming every undeclared name, field by field (the first field is the diagnostic's)."""
    found = {field: names for field, names in found.items() if names}
    if not found:
        return None
    parts = [
        f"{field} uses " + ", ".join(f"`{n}`" for n in names) for field, names in found.items()
    ]
    first = next(iter(found))
    every = list(dict.fromkeys(n for names in found.values() for n in names))
    return refuse(
        "undeclared_symbol",
        "; ".join(parts) + ", not listed in `symbols`: add the names to `symbols`",
        Status.PARSE_ERROR,
        field=first,
        symbols=every,
    )


def read_problem(args: WkbInput) -> Problem:
    names = list(dict.fromkeys(args.symbols))
    for name in names:
        if name in RESERVED:
            raise refuse(
                "reserved_name",
                f"`{name}` is reserved; choose another name (for example En for an energy)",
                Status.PARSE_ERROR,
            )
    assumptions = {name: ["positive"] for name in names}
    assumptions["hbar"] = ["positive"]
    if args.format == "latex" or (args.format == "auto" and "\\" in args.potential):
        _juxtaposed_names(names, args.potential)
    V = _parse(args.potential, args.format, assumptions)
    V = V.xreplace({s: X for s in V.free_symbols if s.name == "x"})
    syms: dict[str, sp.Symbol] = {}
    missing_names: dict[str, list[str]] = {"potential": []}
    for s in sp.ordered(V.free_symbols - {X}):
        if s.name not in names and s.name != "hbar":
            if s.name == "e":
                raise refuse("bare_e_symbol", BARE_E_MESSAGE, Status.PARSE_ERROR, field="potential")
            missing_names["potential"].append(s.name)
    if V.atoms(AppliedUndef):
        raise refuse(
            "function_not_read", "an undeclared applied function is not read", Status.PARSE_ERROR
        )
    if V.has(sp.I) or V.has(sp.zoo):
        raise refuse("potential_not_real", "V must be a real function of x", Status.PARSE_ERROR)
    hbar_sym = sp.Symbol("hbar", positive=True)
    if args.mass is None:
        raise refuse(
            "missing_argument",
            "supply `mass` (a number or a declared symbol): it is the user's choice and is never invented",
            Status.PARSE_ERROR,
        )
    if args.hbar is None:
        raise refuse(
            "missing_argument",
            "supply `hbar`: the word hbar for the symbol, or a number",
            Status.PARSE_ERROR,
        )
    m = _parse(args.mass, "text", assumptions, "mass")
    hbar = _parse(args.hbar, "text", assumptions, "hbar")
    declared = {sp.Symbol(n, positive=True) for n in names}
    missing_names["mass"] = sorted(s.name for s in m.free_symbols - declared)
    if hbar.free_symbols - {hbar_sym}:
        raise refuse("hbar_form", "hbar is the word hbar or a number", Status.PARSE_ERROR)
    energy = None
    if args.energy is not None:
        energy = _parse(args.energy, "text", assumptions, "energy")
        missing_names["energy"] = sorted(s.name for s in energy.free_symbols - declared)
    lo, hi = -sp.oo, sp.oo
    if args.domain is not None:
        lo, hi = _end(args.domain[0], assumptions), _end(args.domain[1], assumptions)
        missing_names["domain"] = sorted(
            {s.name for s in (lo.free_symbols | hi.free_symbols) if s not in declared}
        )
    refusal = _undeclared(missing_names)
    if refusal is not None:
        raise refusal
    domain_symbols = lo.free_symbols | hi.free_symbols
    if domain_symbols and args.action != "quantization":
        raise refuse(
            "domain_numbers",
            "a symbolic domain end is supported for `quantization` only; give numbers or oo here",
            Status.PARSE_ERROR,
            field="domain",
            symbols=sorted(s.name for s in domain_symbols),
        )
    for s in (
        V.free_symbols
        | m.free_symbols
        | (energy.free_symbols if energy is not None else set())
        | domain_symbols
    ) - {X}:
        syms[s.name] = s
    syms.setdefault("hbar", hbar_sym)
    values: dict[sp.Symbol, sp.Expr] = {}
    for key, text in args.values.items():
        sym = syms.get(key)
        if sym is None:
            if key == "hbar":
                sym = hbar_sym
            else:
                raise refuse(
                    "value_unknown_symbol",
                    f"`{key}` has a value but is not used",
                    Status.PARSE_ERROR,
                    field="values",
                    symbols=[key],
                )
        values[sym] = _number(text, "values", key)
        if values[sym].is_positive is not True:
            raise refuse(
                "value_not_positive", f"`{key}` must be positive", Status.CONDITIONS_NOT_SATISFIED
            )
    if args.domain is not None:
        if domain_symbols and (hi - lo).is_positive is not True:
            raise refuse(
                "domain_order",
                "the domain needs lo < hi, and with a symbol the order must follow from the symbols being positive",
                Status.PARSE_ERROR,
                field="domain",
                symbols=sorted(s.name for s in domain_symbols),
            )
        if not domain_symbols and not lo < hi:
            raise refuse("domain_order", "the domain needs lo < hi", Status.PARSE_ERROR)
    return Problem(V, m, hbar, energy, syms, values, lo, hi, hbar_sym)


# ---------------------------------------------------------------------------------------------- numerics


@dataclass
class Ctx:
    """The potential with every symbol replaced by a number, as float and mpmath callables."""

    V: sp.Expr
    Vf: Any
    Vmp: Any
    m: float
    hbar: float
    m_mp: Any
    hbar_mp: Any
    lo: float
    hi: float
    kinks: list[float]
    energy: float | None = None
    user: bool = False


def _mp() -> Any:
    import mpmath

    mpmath.mp.dps = DPS
    return mpmath


def _to_mp(value: sp.Expr) -> Any:
    mp = _mp()
    return mp.mpf(str(sp.N(value, DPS + 5)))


def _kinks(V: sp.Expr) -> list[float]:
    points: list[float] = []
    for atom in V.atoms(sp.Abs):
        try:
            roots = sp.solve(atom.args[0], X)
        except (NotImplementedError, ValueError):
            continue
        for root in roots:
            if root.is_real:
                points.append(float(root))
    return points


def build_ctx(problem: Problem, subs: dict[sp.Symbol, sp.Expr], user: bool) -> Ctx:
    V = problem.V.xreplace(subs)
    m = problem.m.xreplace(subs)
    hbar = problem.hbar.xreplace(subs)
    if V.free_symbols - {X} or m.free_symbols or hbar.free_symbols:
        raise refuse("missing_argument", "a symbol has no value", Status.PARSE_ERROR)
    mp = _mp()
    Vf = sp.lambdify(X, V, ["numpy"])
    Vmp = sp.lambdify(X, V, "mpmath")
    energy = None
    if problem.energy is not None:
        e = problem.energy.xreplace(subs)
        if e.free_symbols:
            raise refuse("missing_argument", "the energy has no value", Status.PARSE_ERROR)
        energy = float(e)
    del mp
    return Ctx(
        V=V,
        Vf=Vf,
        Vmp=Vmp,
        m=float(m),
        hbar=float(hbar),
        m_mp=_to_mp(m),
        hbar_mp=_to_mp(hbar),
        lo=float(problem.lo.xreplace(subs)) if problem.lo != -sp.oo else -math.inf,
        hi=float(problem.hi.xreplace(subs)) if problem.hi != sp.oo else math.inf,
        kinks=_kinks(V),
        energy=energy,
        user=user,
    )


def _V(ctx: Ctx, xs: Any) -> Any:
    with np.errstate(all="ignore"):
        v = np.asarray(ctx.Vf(np.asarray(xs, dtype=float)), dtype=float)
    if v.ndim == 0:
        v = np.full(np.shape(xs), float(v))
    if np.isnan(v).any() or np.isneginf(v).any():
        raise refuse(
            "potential_undefined",
            "V is not real and finite on the scanned points",
            Status.UNSUPPORTED,
        )
    return v


def _offsets() -> Any:
    parts = [np.linspace(0.0, 10.0**k, 401) for k in range(-12, 13)]
    return np.unique(np.concatenate(parts))


def _grid(lo: float, hi: float) -> Any:
    if math.isfinite(lo) and math.isfinite(hi):
        return np.linspace(lo, hi, 40001)
    off = _offsets()
    if math.isfinite(lo):
        return lo + off
    if math.isfinite(hi):
        return np.sort(hi - off)
    return np.unique(np.concatenate([-off, off]))


def _runs(mask: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _refine(ctx: Ctx, E: float, xa: float, xb: float) -> float:
    from scipy.optimize import brentq

    def g(x: float) -> float:
        return float(E - _V(ctx, np.array([x]))[0])

    return float(brentq(g, xa, xb, xtol=1e-300, rtol=1e-15, maxiter=500))


@dataclass
class Region:
    x1: float
    x2: float
    wall1: bool
    wall2: bool


def find_region(ctx: Ctx, E: float, *, allowed: bool, single: str) -> Region:
    """The one connected region where E - V > 0 (allowed) or < 0 (forbidden), found by a scan; refuses otherwise."""
    xs = _grid(ctx.lo, ctx.hi)
    v = _V(ctx, xs)
    g = (E - v) if allowed else (v - E)
    runs = _runs(g > 0)
    if not runs:
        if allowed:
            raise refuse(
                "no_allowed_region",
                "E is not above the potential anywhere: there is no classically allowed region",
                Status.CONDITIONS_NOT_SATISFIED,
            )
        raise refuse(
            "energy_above_barrier",
            "E is not below the potential anywhere (at or above the barrier top): there is no barrier to tunnel through",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    if len(runs) > 1:
        raise refuse(
            single,
            "the region is not connected (several wells or barriers); a single region is required",
            Status.UNSUPPORTED,
        )
    i0, i1 = runs[0]
    n = len(xs)
    left_edge = i0 == 0
    right_edge = i1 == n - 1
    if left_edge and not math.isfinite(ctx.lo):
        raise refuse(
            "not_confining",
            "the region extends to -infinity: the potential does not confine at this energy",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    if right_edge and not math.isfinite(ctx.hi):
        raise refuse(
            "not_confining",
            "the region extends to +infinity: the potential does not confine at this energy",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    x1 = float(xs[0]) if left_edge else _refine(ctx, E, float(xs[i0 - 1]), float(xs[i0]))
    x2 = float(xs[-1]) if right_edge else _refine(ctx, E, float(xs[i1]), float(xs[i1 + 1]))
    return Region(x1, x2, left_edge, right_edge)


def _check_simple_and_single_well(ctx: Ctx, E: float, region: Region) -> None:
    span = region.x2 - region.x1
    pts = np.linspace(region.x1, region.x2, 4001)
    v = _V(ctx, pts)
    scale = max(float(np.max(np.abs(v - E))), 1e-300)
    for x, edge in ((region.x1, region.wall1), (region.x2, region.wall2)):
        if edge:
            continue
        h = 1e-6 * span
        d = abs(float(_V(ctx, np.array([x + h]))[0] - _V(ctx, np.array([x - h]))[0])) / (2 * h)
        if d * span < 1e-7 * scale:
            raise refuse(
                "degenerate_turning_point",
                "a turning point is not simple (E - V has a double zero there); the WKB connection formulas do not apply",
                Status.UNSUPPORTED,
            )
    dv = np.diff(v)
    tol = 1e-12 * scale
    sign = np.where(np.abs(dv) <= tol, 0, np.sign(dv))
    nz = sign[sign != 0]
    minima = int(np.sum((nz[:-1] < 0) & (nz[1:] > 0))) if len(nz) > 1 else 0
    if minima > 1:
        raise refuse(
            "multi_well",
            "the potential has several wells; a single well is required",
            Status.UNSUPPORTED,
        )


def _kink_points(ctx: Ctx, a: Any, b: Any) -> list[Any]:
    mp = _mp()
    inside = [mp.mpf(k) for k in ctx.kinks if float(a) < k < float(b)]
    inner = [a + (b - a) * mp.mpf(j) / 4 for j in (1, 2, 3)]
    return sorted([a, *inner, *inside, b])


def _refine_mp(ctx: Ctx, E: Any, x: float, width: float) -> Any:
    mp = _mp()
    f = lambda t: E - ctx.Vmp(t)  # noqa: E731
    try:
        return mp.findroot(
            f,
            (mp.mpf(x) - width * 1e-9, mp.mpf(x) + width * 1e-9),
            solver="anderson",
            tol=1e-25,
            maxsteps=100,
        )
    except (ValueError, ZeroDivisionError):
        return mp.mpf(x)


def action_mp(ctx: Ctx, E: float | Any, region: Region, sign: int = 1) -> Any:
    """Integral of sqrt(2m sign (E - V)) between the ends of the region, mpmath at 30 digits."""
    mp = _mp()
    Emp = mp.mpf(E)
    width = region.x2 - region.x1
    a = mp.mpf(region.x1) if region.wall1 else _refine_mp(ctx, Emp, region.x1, width)
    b = mp.mpf(region.x2) if region.wall2 else _refine_mp(ctx, Emp, region.x2, width)

    def f(x: Any) -> Any:
        v = 2 * ctx.m_mp * sign * (Emp - ctx.Vmp(x))
        return mp.sqrt(v) if v > 0 else mp.mpf(0)

    return mp.quad(f, _kink_points(ctx, a, b))


def action_float(ctx: Ctx, E: float, region: Region, sign: int = 1) -> float:
    from scipy.integrate import quad

    def f(x: float) -> float:
        v = 2 * ctx.m * sign * (E - float(_V(ctx, np.array([x]))[0]))
        return math.sqrt(v) if v > 0 else 0.0

    pts = [k for k in ctx.kinks if region.x1 < k < region.x2]
    value, _ = quad(
        f, region.x1, region.x2, points=pts or None, limit=400, epsabs=0.0, epsrel=1e-12
    )
    return float(value)


# ---------------------------------------------------------------------------------------------- finite differences


def fd_levels(ctx: Ctx, nmax: int, region: Region) -> tuple[list[float], float]:
    """Lowest levels of the finite-difference Hamiltonian in a box around the region; also V_min in the box."""
    from scipy.linalg import eigh_tridiagonal

    span = region.x2 - region.x1
    pad = 0.75 * span
    a = region.x1 if region.wall1 else region.x1 - pad
    b = region.x2 if region.wall2 else region.x2 + pad
    n = min(7000, max(2500, 80 * (nmax + 1)))
    h = (b - a) / (n + 1)
    xs = a + h * np.arange(1, n + 1)
    v = _V(ctx, xs)
    scale = (b - a) ** 2
    e0 = ctx.hbar**2 / (2 * ctx.m * scale)
    hh = 1.0 / (n + 1)
    d = 2.0 / hh**2 + v / e0
    off = -np.ones(n - 1) / hh**2
    w = eigh_tridiagonal(d, off, select="i", select_range=(0, nmax), eigvals_only=True)
    return [float(e * e0) for e in w], float(np.min(v))


# ---------------------------------------------------------------------------------------------- quantization


def verify_levels(
    ctx: Ctx,
    mu: sp.Expr,
    ns: list[int],
    energies: list[float],
    *,
    tol: float,
    walls: tuple[bool, bool],
) -> tuple[list[FieldToolCheck], list[tuple[int, float, float]]]:
    """Two independent checks of claimed levels: the action by quadrature and the finite-difference spectrum."""
    mp = _mp()
    checks: list[FieldToolCheck] = []
    worst = 0.0
    regions: list[Region | None] = []
    ok_action = True
    for n, E in zip(ns, energies, strict=True):
        try:
            region = find_region(ctx, E, allowed=True, single="multi_well")
            _check_simple_and_single_well(ctx, E, region)
            if (region.wall1, region.wall2) != walls:
                raise refuse(
                    "walls_mismatch", "walls do not match", Status.CONDITIONS_NOT_SATISFIED
                )
        except Refusal as exc:
            if exc.reason in ("multi_well", "degenerate_turning_point", "walls_mismatch"):
                raise
            ok_action = False
            regions.append(None)
            continue
        regions.append(region)
        S = action_mp(ctx, E, region)
        target = (n + mp.mpf(str(sp.N(mu, 30)))) * mp.pi * ctx.hbar_mp
        scale = target if target != 0 else S
        worst = max(worst, float(abs(S - target) / scale) if scale != 0 else 0.0)
    checks.append(
        FieldToolCheck(
            name=(
                "action integral by mpmath quadrature (30 digits) at each E_n equals "
                f"(n + mu) pi hbar to relative {tol:g} (worst {small_error(worst)})"
            ),
            passed=ok_action and worst <= tol,
        )
    )
    measured: list[tuple[int, float, float]] = []
    good = [r for r in regions if r is not None]
    if good and len(good) == len(ns):
        top = regions[int(np.argmax(energies))]
        if top is None:
            raise refuse("no_allowed_region", "no allowed region", Status.CONDITIONS_NOT_SATISFIED)
        fd, vmin = fd_levels(ctx, max(ns), top)
        errs: list[float] = []
        for n, E in zip(ns, energies, strict=True):
            exact = fd[n]
            denom = abs(exact - vmin) or 1.0
            err = abs(E - exact) / denom
            errs.append(err)
            measured.append((n, exact, err))
        order = np.argsort(ns)
        first, last = errs[int(order[0])], errs[int(order[-1])]
        shrink = len(ns) < 2 or last <= first + 1e-4
        checks.append(
            FieldToolCheck(
                name=(
                    "finite-difference spectrum (the level above V_min): every level within "
                    f"{LEVEL_ERROR_LIMIT:.0%} and the error does not grow from the lowest to the highest n"
                ),
                passed=max(errs) <= LEVEL_ERROR_LIMIT and shrink,
            )
        )
    else:
        checks.append(
            FieldToolCheck(
                name="finite-difference spectrum comparison (no allowed region)", passed=False
            )
        )
    return checks, measured


def _power_split(
    V: sp.Expr, half: Literal["both", "lo", "hi"], w: sp.Expr, symmetric_x0: sp.Expr
) -> tuple[sp.Expr, sp.Expr, sp.Expr] | None:
    """V = V0 + c u^s on the half line u > 0: returns (c, s, V0)."""
    u = sp.Symbol("u", positive=True)
    if half == "both":
        centre = symmetric_x0
        sub = {X: centre + u}
    elif half == "lo":
        sub = {X: w + u}
    else:
        sub = {X: w - u}
    Vh = V.subs(sub).replace(
        lambda e: isinstance(e, sp.Abs),
        lambda e: e.args[0] if e.args[0].is_positive else sp.Abs(e.args[0]),
    )
    Vh = sp.simplify(Vh)
    try:
        V0 = sp.limit(Vh, u, 0, "+")
    except (NotImplementedError, ValueError):
        return None
    if V0.has(sp.oo, sp.zoo, sp.nan) or V0.has(u):
        return None
    rest = sp.expand(sp.simplify(Vh - V0))
    try:
        c, s = rest.as_coeff_exponent(u)
    except (ValueError, TypeError):
        return None
    if c.has(u) or not (s.is_Rational and s > 0):
        return None
    if sp.simplify(rest - c * u**s) != 0:
        return None
    return c, s, V0


def closed_form_levels(
    problem: Problem, walls: int, n: sp.Symbol, mu: sp.Expr, samples: dict[sp.Symbol, sp.Expr]
) -> sp.Expr | None:
    """E_n in closed form when the action integral is a power law, a constant or a shifted oscillator; else None."""
    V, m, hb = problem.V, problem.m, problem.hbar
    target = (n + mu) * sp.pi * hb
    if walls == 2:
        if V.has(X):
            return None
        width = problem.hi - problem.lo
        return sp.simplify(V + (target / width) ** 2 / (2 * m))
    if walls == 1:
        half: Literal["both", "lo", "hi"] = "lo" if problem.lo.is_finite else "hi"
        w = problem.lo if problem.lo.is_finite else problem.hi
        mult = sp.Integer(1)
        x0 = sp.Integer(0)
    else:
        half = "both"
        w = sp.Integer(0)
        mult = sp.Integer(2)
        x0 = sp.Integer(0)
        if sp.degree(sp.expand(V), X) == 2 if V.is_polynomial(X) else False:
            poly = sp.Poly(sp.expand(V), X)
            a2, b1 = poly.coeff_monomial(X**2), poly.coeff_monomial(X)
            x0 = -b1 / (2 * a2)
        else:
            even = sp.simplify(V.subs(X, -X) - V)
            if even != 0:
                return None
    split = _power_split(V, half, w, x0)
    if split is None:
        return None
    c, s, V0 = split
    if c.subs(samples).is_positive is not True:
        return None
    beta = sp.gamma(1 / s) * sp.gamma(sp.Rational(3, 2)) / sp.gamma(1 / s + sp.Rational(3, 2))
    k = mult * sp.sqrt(2 * m) * c ** (-1 / s) * beta / s
    expo = 1 / (sp.Rational(1, 2) + 1 / s)
    energy = V0 + (target / k) ** expo
    return sp.simplify(sp.gammasimp(energy))


_SAMPLE = [
    sp.Rational(3, 2),
    sp.Rational(5, 4),
    sp.Rational(7, 3),
    sp.Integer(2),
    sp.Rational(9, 5),
]


def sample_sets(problem: Problem, count: int = 2) -> list[dict[sp.Symbol, sp.Expr]]:
    symbols = sorted(
        (s for s in problem.syms.values() if s != problem.hbar_sym), key=lambda s: s.name
    )
    sets: list[dict[sp.Symbol, sp.Expr]] = []
    for shift in range(count):
        d: dict[sp.Symbol, sp.Expr] = {problem.hbar_sym: sp.Integer(1)}
        for i, s in enumerate(symbols):
            d[s] = _SAMPLE[(i + shift * 2) % len(_SAMPLE)]
        sets.append(d)
    return sets


def _missing(problem: Problem) -> list[str]:
    needed = (
        set(problem.V.free_symbols) | set(problem.m.free_symbols) | set(problem.hbar.free_symbols)
    )
    if problem.energy is not None:
        needed |= set(problem.energy.free_symbols)
    needed |= set(problem.lo.free_symbols) | set(problem.hi.free_symbols)
    return sorted(s.name for s in needed - {X} if s not in problem.values)


def _decimal(x: float) -> sp.Expr:
    return sp.Float(x, 8)


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _num(value: float | Any) -> str:
    return f"{float(value):.6g}"


def _solve_levels(ctx: Ctx, mu: sp.Expr, ns: list[int], walls: tuple[bool, bool]) -> list[float]:
    """E_n from the action integral by root finding (QUADPACK): a proposal that verify_levels then checks."""
    from scipy.optimize import brentq

    xs = _grid(ctx.lo, ctx.hi)
    v = _V(ctx, xs)
    vmin = float(np.min(v))
    out: list[float] = []
    target_unit = math.pi * ctx.hbar
    for n in ns:
        target = (n + float(mu)) * target_unit

        def f(E: float, target: float = target) -> float:
            try:
                region = find_region(ctx, E, allowed=True, single="multi_well")
            except Refusal as exc:
                if exc.reason == "multi_well":
                    raise
                return -target
            return action_float(ctx, E, region) - target

        gap = max(abs(vmin), 1.0)
        hi_e = vmin + gap * 1e-3
        for _ in range(200):
            if f(hi_e) > 0:
                break
            hi_e = vmin + (hi_e - vmin) * 2
        else:
            raise refuse(
                "not_confining",
                "no level found: the potential does not confine",
                Status.CONDITIONS_NOT_SATISFIED,
            )
        lo_e = vmin
        out.append(float(brentq(f, lo_e, hi_e, xtol=1e-300, rtol=1e-14, maxiter=300)))
    return out


def _maslov_text(walls: int) -> str:
    return {
        0: "mu = 1/2: two smooth turning points",
        1: "mu = 3/4: one hard wall and one smooth turning point",
        2: "mu = 1: two hard walls",
    }[walls]


def _quantization(problem: Problem, args: WkbInput) -> Outcome:
    if args.hard_walls is None:
        raise refuse(
            "missing_argument",
            "supply `hard_walls` (0, 1 or 2): the number of hard walls among the ends of the allowed region sets the Maslov index and is never defaulted",
            Status.PARSE_ERROR,
        )
    walls = args.hard_walls
    finite = int(problem.lo.is_finite) + int(problem.hi.is_finite)
    if finite != walls:
        raise refuse(
            "walls_mismatch",
            f"hard_walls = {walls} but the domain has {finite} finite end(s); each hard wall is a finite end of `domain`",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    mu = MU[walls]
    n = sp.Symbol("n", nonnegative=True, integer=True)
    sample_candidates = sample_sets(problem, 2)
    closed: sp.Expr | None = None
    try:
        closed = closed_form_levels(problem, walls, n, mu, sample_candidates[0])
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        closed = None
    missing = _missing(problem)
    user = not missing
    if not user and closed is None:
        raise refuse(
            "missing_argument",
            "no closed form was found, so numerical levels need a value for: " + ", ".join(missing),
            Status.PARSE_ERROR,
        )
    if args.levels is None and closed is None:
        raise refuse(
            "missing_argument", "supply `levels` (the quantum numbers n wanted)", Status.PARSE_ERROR
        )
    ns = sorted(set(args.levels)) if args.levels else [0, 1, 2, 3]
    out = Outcome()
    wall_flags = (bool(problem.lo.is_finite), bool(problem.hi.is_finite))
    out.rows.append(
        _row(
            "Quantization condition",
            r"\int_{x_1}^{x_2}\sqrt{2m\,(E_n - V(x))}\,dx = \left(n + "
            + to_latex(mu)
            + r"\right)\pi\hbar",
            f"Bohr-Sommerfeld, n = 0, 1, 2, ...; Maslov index {_maslov_text(walls)}",
        )
    )
    contexts: list[Ctx] = []
    if user:
        contexts.append(build_ctx(problem, dict(problem.values), True))
    else:
        for subs in sample_candidates:
            contexts.append(build_ctx(problem, subs, False))
    if closed is not None:
        out.rows.append(
            _row(
                "E_n",
                "E_{n} = " + to_latex(closed),
                "closed form of the action integral (a proposal; verified below)",
            )
        )
    for ctx in contexts:
        subs = dict(problem.values) if ctx.user else sample_candidates[contexts.index(ctx)]
        if closed is not None:
            energies = [float(closed.xreplace({**subs, n: k})) for k in ns]
            tol = ACTION_TOL_CLOSED
        else:
            energies = _solve_levels(ctx, mu, ns, wall_flags)
            tol = ACTION_TOL_NUMERIC
        checks, measured = verify_levels(ctx, mu, ns, energies, tol=tol, walls=wall_flags)
        label = "" if ctx.user else " (at sampled parameter values)"
        for c in checks:
            out.checks.append(FieldToolCheck(name=c.name + label, passed=c.passed))
        if ctx.user and measured:
            for (k, exact, err), E in zip(measured, energies, strict=True):
                out.rows.append(
                    _row(
                        f"E_{k} (WKB)",
                        f"E_{{{k}}} = " + to_latex(_decimal(E)),
                        f"finite-difference level {exact:.6g}; relative error above V_min {small_error(err)} "
                        "(a measurement at these numbers, never a bound)",
                    )
                )
    out.conditions.extend(
        [
            "WKB needs a slowly varying potential: the levels are accurate for large n and not exact for small n, except the oscillator and the infinite well.",
            "Single well with simple turning points; a multi-well potential, a degenerate turning point and an energy that is not confined are refused.",
            f"Maslov index: {_maslov_text(walls)} (the convention of the stated hard walls).",
        ]
    )
    out.message = "Bohr-Sommerfeld levels checked by quadrature and a finite-difference spectrum."
    return out


# ---------------------------------------------------------------------------------------------- tunneling


def exact_transmission(ctx: Ctx, E: float, region: Region, theta: float) -> float:
    """Transfer matrix over a fine piecewise-constant potential (outside the domain V = 0); returns ln T."""
    mp = _mp()
    saved = mp.mp.dps
    mp.mp.dps = max(DPS, int(theta * 0.5) + 30)
    try:
        span = region.x2 - region.x1
        pad = span
        xl = region.x1 - pad
        xr = region.x2 + pad
        if math.isfinite(ctx.lo) and not region.wall1:
            xl = max(xl, ctx.lo - pad)
        nb, npad = 3000, 400
        u = np.linspace(0.0, 1.0, nb + 1)
        barrier = region.x1 + span * (1 - np.cos(np.pi * u)) / 2
        left = np.linspace(xl, region.x1, npad + 1)[:-1]
        right = np.linspace(region.x2, xr, npad + 1)[1:]
        pts = np.unique(np.concatenate([left, barrier, right]))
        extra = [p for p in (ctx.lo, ctx.hi) if math.isfinite(p) and pts[0] < p < pts[-1]]
        pts = np.unique(np.concatenate([pts, np.array(extra)]))
        mids = (pts[:-1] + pts[1:]) / 2
        inside = (mids > ctx.lo) & (mids < ctx.hi)
        with np.errstate(all="ignore"):
            vmid = np.where(inside, _V(ctx, np.where(inside, mids, 0.0)), 0.0)
        hb2 = ctx.hbar_mp**2
        c11, c12, c21, c22 = mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(1)
        k2s = []
        for j in range(len(mids)):
            d = mp.mpf(float(pts[j + 1] - pts[j]))
            k2 = 2 * ctx.m_mp * (mp.mpf(E) - mp.mpf(float(vmid[j]))) / hb2
            k2s.append(k2)
            if k2 > 0:
                kk = mp.sqrt(k2)
                c, s = mp.cos(kk * d), mp.sin(kk * d) / kk
            elif k2 < 0:
                kk = mp.sqrt(-k2)
                c, s = mp.cosh(kk * d), mp.sinh(kk * d) / kk
            else:
                c, s = mp.mpf(1), d
            m11, m12, m21, m22 = c, s, -k2 * s, c
            c11, c12, c21, c22 = (
                m11 * c11 + m12 * c21,
                m11 * c12 + m12 * c22,
                m21 * c11 + m22 * c21,
                m21 * c12 + m22 * c22,
            )
        kl2, kr2 = k2s[0], k2s[-1]
        if kl2 <= 0 or kr2 <= 0:
            raise refuse(
                "no_propagating_wave",
                "outside the barrier the energy must exceed the potential (V = 0 outside the domain: E > 0)",
                Status.CONDITIONS_NOT_SATISFIED,
            )
        kl, kr = mp.sqrt(kl2), mp.sqrt(kr2)
        # state at the right end: psi = 1, psi' = i kr (outgoing wave); propagate back with M^{-1}
        det = c11 * c22 - c12 * c21
        psi = (c22 * 1 - c12 * (1j * kr)) / det
        dpsi = (-c21 * 1 + c11 * (1j * kr)) / det
        a = (psi + dpsi / (1j * kl)) / 2
        transmission = (kr / kl) / abs(a) ** 2
        return float(mp.log(transmission))
    finally:
        mp.mp.dps = saved


def verify_tunneling(
    ctx: Ctx, E: float, region: Region, theta_claimed: Any, *, tol: float
) -> tuple[list[FieldToolCheck], float, float]:
    """Check a claimed WKB exponent: quadrature (two implementations) and the exact transmission."""
    mp = _mp()
    theta_mp = 2 * action_mp(ctx, E, region, sign=-1) / ctx.hbar_mp
    theta_f = 2 * action_float(ctx, E, region, sign=-1) / ctx.hbar
    claimed = mp.mpf(theta_claimed)
    rel_claim = float(abs(claimed - theta_mp) / abs(theta_mp)) if theta_mp != 0 else 1.0
    rel_impl = abs(theta_f - float(theta_mp)) / abs(float(theta_mp))
    checks = [
        FieldToolCheck(
            name=(
                "exponent integral: mpmath tanh-sinh quadrature (30 digits) equals the claimed value "
                f"(relative {small_error(rel_claim)}) and QUADPACK agrees (relative {small_error(rel_impl)})"
            ),
            passed=rel_claim <= tol and rel_impl <= 1e-7,
        )
    ]
    theta = float(claimed)
    lnT = exact_transmission(ctx, E, region, theta)
    half = replace(ctx, hbar=ctx.hbar / 2, hbar_mp=ctx.hbar_mp / 2)
    lnT_half = exact_transmission(half, E, region, 2 * theta)
    slope = lnT_half - lnT + theta
    delta = abs(lnT + theta)
    checks.append(
        FieldToolCheck(
            name=(
                "exact transmission by a transfer matrix over a fine piecewise-constant potential: "
                f"ln T = {lnT:.5g} against -exponent = {-theta:.5g} (difference {delta:.3g}, the prefactor "
                "is not part of the claim, so it must stay within 30% of the exponent plus 4.5)"
            ),
            passed=delta <= 0.3 * theta + 4.5,
        )
    )
    checks.append(
        FieldToolCheck(
            name=(
                "halving hbar doubles the exponent: ln T(hbar/2) - ln T(hbar) = "
                f"{lnT_half - lnT:.5g} against -exponent = {-theta:.5g} (within 5% of the exponent plus 1)"
            ),
            passed=abs(slope) <= 0.05 * theta + 1.0,
        )
    )
    return checks, lnT, theta


def closed_form_exponent(
    problem: Problem, E: sp.Expr, samples: dict[sp.Symbol, sp.Expr]
) -> sp.Expr | None:
    """theta = (2/hbar) int sqrt(2m(V - E)) dx for a constant barrier or a Coulomb barrier c/x; else None."""
    V, m, hb = problem.V, problem.m, problem.hbar
    if not V.has(X):
        if not (problem.lo.is_finite and problem.hi.is_finite):
            return None
        return sp.simplify(2 * (problem.hi - problem.lo) * sp.sqrt(2 * m * (V - E)) / hb)
    c, s = sp.simplify(V).as_coeff_exponent(X)
    if (
        s == -1
        and not c.has(X)
        and problem.hi == sp.oo
        and problem.lo.is_finite
        and problem.lo >= 0
    ):
        R = problem.lo
        b = c / E
        if (b - R).subs(samples).is_positive is not True:
            return None
        integral = sp.sqrt(2 * m * E) * (b * sp.acos(sp.sqrt(R / b)) - sp.sqrt(R * (b - R)))
        return sp.simplify(2 * integral / hb)
    return None


def _tunneling(problem: Problem, args: WkbInput) -> Outcome:
    if problem.energy is None:
        raise refuse(
            "missing_argument",
            "supply `energy` (a number or a declared symbol): it is the user's choice and is never invented",
            Status.PARSE_ERROR,
        )
    sample_candidates = sample_sets(problem, 3)
    missing = _missing(problem)
    user = not missing
    closed = None
    try:
        closed = closed_form_exponent(problem, problem.energy, sample_candidates[0])
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        closed = None
    if not user and closed is None:
        raise refuse(
            "missing_argument",
            "no closed form was found, so a numerical exponent needs a value for: "
            + ", ".join(missing),
            Status.PARSE_ERROR,
        )
    out = Outcome()
    subs_list = [dict(problem.values)] if user else sample_candidates
    verified_any = False
    last_error: Refusal | None = None
    for subs in subs_list:
        try:
            ctx = build_ctx(problem, subs, user)
            if ctx.energy is None:
                raise refuse("missing_argument", "supply `energy`", Status.PARSE_ERROR)
            region = find_region(ctx, ctx.energy, allowed=False, single="multiple_barriers")
        except Refusal as exc:
            last_error = exc
            if user or exc.reason == "multiple_barriers":
                raise
            continue
        for p in (region.x1, region.x2):
            if math.isnan(p):
                raise refuse("no_barrier", "no barrier found", Status.CONDITIONS_NOT_SATISFIED)
        if region.wall1 is False:
            _simple(ctx, ctx.energy, region.x1)
        if region.wall2 is False:
            _simple(ctx, ctx.energy, region.x2)
        mp = _mp()
        theta_num = 2 * action_mp(ctx, ctx.energy, region, sign=-1) / ctx.hbar_mp
        if closed is not None:
            claimed = _to_mp(sp.N(closed.xreplace(subs), DPS))
            tol = 1e-12
        else:
            claimed = theta_num
            tol = 1e-12
        if float(claimed) < 3.0:
            raise refuse(
                "barrier_not_opaque",
                f"the WKB exponent is {float(claimed):.3g} (below 3): the barrier is not opaque and the estimate T ~ exp(-exponent) is not meaningful",
                Status.CONDITIONS_NOT_SATISFIED,
            )
        if float(claimed) > 250:
            raise refuse(
                "exponent_too_large",
                "the exponent exceeds 250; the numerical comparison is not run",
                Status.RESOURCE_LIMIT,
            )
        checks, lnT, theta = verify_tunneling(ctx, ctx.energy, region, claimed, tol=tol)
        label = "" if user else " (at sampled parameter values)"
        out.checks.extend(FieldToolCheck(name=c.name + label, passed=c.passed) for c in checks)
        verified_any = True
        if user:
            ends = []
            if region.wall1:
                ends.append(
                    f"left end of the barrier is the domain end x = {region.x1:.6g} (V = 0 is taken outside the domain)"
                )
            if region.wall2:
                ends.append(
                    f"right end of the barrier is the domain end x = {region.x2:.6g} (V = 0 is taken outside the domain)"
                )
            out.rows.append(
                _row(
                    "WKB exponent",
                    r"\frac{2}{\hbar}\int \sqrt{2m(V - E)}\,dx = " + to_latex(_decimal(theta)),
                    f"turning points / ends {region.x1:.6g}, {region.x2:.6g}; " + "; ".join(ends)
                    if ends
                    else f"turning points {region.x1:.6g}, {region.x2:.6g}",
                )
            )
            out.rows.append(
                _row(
                    "Transmission",
                    r"T \approx \exp\left(-\frac{2}{\hbar}\int_{x_1}^{x_2}\sqrt{2m(V - E)}\,dx\right) = "
                    + to_latex(_decimal(math.exp(-theta))),
                    f"leading exponential order, prefactor not included; exact ln T = {lnT:.6g} "
                    "(transfer matrix), a measurement",
                )
            )
        del mp
    if not verified_any:
        if last_error is not None:
            raise last_error
        raise refuse(
            "no_sample_point",
            "no sampled parameter values gave a barrier; supply numbers in `values`",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    if closed is not None:
        out.rows.insert(
            0,
            _row(
                "Closed form",
                r"T \approx \exp\left(-" + to_latex(closed) + r"\right)",
                "leading exponential order, prefactor not included; the integral is a proposal verified by quadrature",
            ),
        )
    else:
        out.rows.insert(
            0,
            _row(
                "Formula",
                r"T \approx \exp\left(-\frac{2}{\hbar}\int_{x_1}^{x_2}\sqrt{2m\,(V(x) - E)}\,dx\right)",
                "single barrier between the simple turning points x_1 < x_2, E below the barrier",
            ),
        )
    out.conditions.extend(
        [
            "Leading exponential order only: the prefactor (order one) is not included, and the exponent must be large (at least 3).",
            "Exactly one barrier; a finite end of `domain` inside the barrier is taken as the user's start of the barrier, and V = 0 is assumed outside the domain.",
            "The exponent is 2/hbar times the integral between the turning points of sqrt(2m(V - E)), the forbidden-region momentum.",
        ]
    )
    out.message = (
        "WKB barrier exponent checked by two quadratures and an exact transfer-matrix transmission."
    )
    return out


def _simple(ctx: Ctx, E: float, x: float) -> None:
    h = 1e-7 * max(abs(x), 1e-3)
    d = abs(float(_V(ctx, np.array([x + h]))[0] - _V(ctx, np.array([x - h]))[0])) / (2 * h)
    scale = max(abs(E), 1e-300)
    if d * max(abs(x), 1e-3) < 1e-7 * scale:
        raise refuse(
            "degenerate_turning_point",
            "a turning point is not simple (E - V has a double zero there)",
            Status.UNSUPPORTED,
        )


# ---------------------------------------------------------------------------------------------- wavefunction


def residual_symbolic(
    V: sp.Expr, m: sp.Expr, E: sp.Expr, hb: sp.Expr, allowed: bool
) -> tuple[sp.Expr, sp.Expr]:
    """(residual of hbar^2 psi'' + 2m(E-V) psi divided by the phase factor, hbar^2 (p^-1/2)'')."""
    sigma = sp.Function("sigma")(X)
    q = sp.sqrt(2 * m * ((E - V) if allowed else (V - E)))
    phase = sp.exp((sp.I if allowed else -1) * sigma / hb)
    psi = q ** sp.Rational(-1, 2) * phase
    res = hb**2 * sp.diff(psi, X, 2) + 2 * m * (E - V) * psi
    res = res.subs(sp.Derivative(sigma, (X, 2)), sp.diff(q, X)).subs(sp.Derivative(sigma, X), q)
    res = sp.simplify(res / phase)
    claim = sp.simplify(hb**2 * sp.diff(q ** sp.Rational(-1, 2), X, 2))
    return res, claim


def verify_wavefunction(
    ctx: Ctx, allowed: bool, E: float, *, factor: float = 1.0
) -> list[FieldToolCheck]:
    """Numerical independent check: |residual| / hbar^2 is the same for hbar and hbar/2 and equals |(p^-1/2)''|."""
    mp = _mp()
    xs = _grid(ctx.lo, ctx.hi)
    v = _V(ctx, xs)
    g = (E - v) if allowed else (v - E)
    idx = np.where(g > 0)[0]
    if len(idx) < 20:
        raise refuse(
            "no_region",
            "the chosen region does not exist at this energy",
            Status.CONDITIONS_NOT_SATISFIED,
        )
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    run = max(runs, key=len)
    # a point near a turning point of the run (small |g|, away from the far, huge-scale grid)
    near = run[np.argsort(g[run])[: max(3, len(run) // 50)]]
    pick = int(near[len(near) // 2])
    point = float(xs[pick])
    x0 = mp.mpf(point)
    ref = mp.mpf(
        float(xs[run[0]] if abs(xs[run[0]] - point) <= abs(xs[run[-1]] - point) else xs[run[-1]])
    )

    def momentum(x: Any) -> Any:
        return mp.sqrt(abs(2 * ctx.m_mp * (mp.mpf(E) - ctx.Vmp(x))))

    def resid_over_h2(hb: Any) -> tuple[Any, Any]:
        def psi(x: Any) -> Any:
            s = mp.quad(momentum, [ref, x])
            amp = momentum(x) ** (-mp.mpf(1) / 2)
            return amp * (mp.expj(s / hb) if allowed else mp.exp(-s / hb))

        d2 = mp.diff(psi, x0, 2, h=mp.mpf(10) ** -9 * (1 + abs(x0)))
        res = hb**2 * d2 + 2 * ctx.m_mp * (mp.mpf(E) - ctx.Vmp(x0)) * psi(x0)
        s0 = mp.quad(momentum, [ref, x0])
        mag = mp.mpf(1) if allowed else mp.exp(-s0 / hb)
        return abs(res) / hb**2 / mag, abs(psi(x0))

    with mp.workdps(40):
        r1, _ = resid_over_h2(ctx.hbar_mp)
        r2, _ = resid_over_h2(ctx.hbar_mp / 2)
        amp_second = mp.diff(lambda x: momentum(x) ** (-mp.mpf(1) / 2), x0, 2)
        predicted = abs(amp_second)
    scale = max(float(predicted), 1e-300)
    same = abs(float(r1) - float(r2)) <= 1e-4 * scale + 1e-9 * factor
    match = abs(float(r1) - float(predicted)) <= 1e-4 * scale
    return [
        FieldToolCheck(
            name="nested numerical differentiation of the WKB function: residual / hbar^2 is the same for hbar and hbar/2 (order hbar^2)",
            passed=same,
        ),
        FieldToolCheck(
            name="the numerical residual equals |(p^(-1/2))''| times hbar^2 at a sample point",
            passed=match,
        ),
    ]


def _wavefunction(problem: Problem, args: WkbInput) -> Outcome:
    if problem.energy is None:
        raise refuse(
            "missing_argument",
            "supply `energy` (a number or a declared symbol)",
            Status.PARSE_ERROR,
        )
    if args.region is None:
        raise refuse(
            "missing_argument", "supply `region` (allowed or forbidden)", Status.PARSE_ERROR
        )
    allowed = args.region == "allowed"
    V, m, E, hb = problem.V, problem.m, problem.energy, problem.hbar
    out = Outcome()
    res, claim = residual_symbolic(V, m, E, hb, allowed)
    zero = sp.simplify(res - claim)
    symbolic = zero == 0
    out.checks.append(
        FieldToolCheck(
            name="symbolic residual of the Schrodinger equation: hbar^2 psi'' + 2m(E - V) psi = hbar^2 (p^(-1/2))'' times the phase (exact zero of the difference)",
            passed=bool(symbolic),
        )
    )
    free_h = (res / hb**2).free_symbols if hb == problem.hbar_sym else set()
    out.checks.append(
        FieldToolCheck(
            name="the residual divided by hbar^2 contains no hbar: it is of order hbar^2",
            passed=problem.hbar_sym not in sp.simplify(res / hb**2).free_symbols
            if hb == problem.hbar_sym
            else True,
        )
    )
    del free_h
    missing = _missing(problem)
    contexts: list[tuple[Ctx, bool]] = []
    if not missing:
        contexts.append((build_ctx(problem, dict(problem.values), True), True))
    else:
        for subs in sample_sets(problem, 3):
            try:
                ctx = build_ctx(problem, subs, False)
                grid = _grid(ctx.lo, ctx.hi)
                g = (ctx.energy - _V(ctx, grid)) if allowed else (_V(ctx, grid) - ctx.energy)
                if int(np.sum(g > 0)) >= 20:
                    contexts.append((ctx, False))
                    break
            except Refusal:
                continue
        if not contexts:
            raise refuse(
                "missing_argument",
                "no sampled values give this region; supply `values` for: " + ", ".join(missing),
                Status.PARSE_ERROR,
            )
    for ctx, user in contexts:
        if ctx.energy is None:
            raise refuse("missing_argument", "supply `energy`", Status.PARSE_ERROR)
        for c in verify_wavefunction(ctx, allowed, ctx.energy):
            out.checks.append(
                FieldToolCheck(
                    name=c.name + ("" if user else " (at sampled values)"), passed=c.passed
                )
            )
    qs = to_latex(sp.simplify(2 * m * (E - V) if allowed else 2 * m * (V - E)))
    if allowed:
        out.rows.append(
            _row("Momentum", r"p(x) = \sqrt{" + qs + "}", "classically allowed region E > V(x)")
        )
        out.rows.append(
            _row(
                "WKB wavefunction (allowed)",
                r"\psi(x) \approx \frac{1}{\sqrt{p(x)}}\left[C_{+}\,e^{\,i S(x)/\hbar} + C_{-}\,e^{-i S(x)/\hbar}\right],\quad S(x) = \int_{x_1}^{x} p\,dx'",
                "C_+, C_- fixed by the connection formulas or the boundary conditions",
            )
        )
        out.rows.append(
            _row(
                "Connection formula (right turning point x_2)",
                r"\frac{2}{\sqrt{p}}\cos\left(\frac{1}{\hbar}\int_{x}^{x_2} p\,dx' - \frac{\pi}{4}\right) \longleftrightarrow \frac{1}{\sqrt{|p|}}\exp\left(-\frac{1}{\hbar}\int_{x_2}^{x} |p|\,dx'\right)",
                "stated: Airy matching at a simple turning point where the allowed region lies to its left; it is a condition, not checked here",
            )
        )
    else:
        out.rows.append(
            _row("Momentum", r"|p(x)| = \sqrt{" + qs + "}", "classically forbidden region E < V(x)")
        )
        out.rows.append(
            _row(
                "WKB wavefunction (forbidden)",
                r"\psi(x) \approx \frac{1}{\sqrt{|p(x)|}}\left[D_{+}\,e^{\,K(x)/\hbar} + D_{-}\,e^{-K(x)/\hbar}\right],\quad K(x) = \int_{x_2}^{x} |p|\,dx'",
                "D_+, D_- fixed by the connection formulas or by normalisability",
            )
        )
        out.rows.append(
            _row(
                "Connection formula (decaying side)",
                r"\frac{1}{\sqrt{|p|}}\exp\left(-\frac{1}{\hbar}\int_{x_2}^{x} |p|\,dx'\right) \longleftrightarrow \frac{2}{\sqrt{p}}\cos\left(\frac{1}{\hbar}\int_{x}^{x_2} p\,dx' - \frac{\pi}{4}\right)",
                "stated: the decaying solution connects one way only (the growing one is not fixed by this formula)",
            )
        )
    out.rows.append(
        _row(
            "Residual of the Schrodinger equation",
            r"\hbar^{2}\psi'' + 2m(E - V)\psi = \hbar^{2}\,e^{\pm i S/\hbar}\,\frac{d^{2}}{dx^{2}}\left(p^{-1/2}\right),\quad \frac{d^{2}}{dx^{2}}\left(p^{-1/2}\right) = "
            + to_latex(sp.simplify(claim / hb**2)),
            "the residual is proportional to hbar^2 (symbolic zero of the difference)",
        )
    )
    out.conditions.extend(
        [
            "Valid where |hbar p'/p^2| << 1; it fails near the turning points, where the connection formulas replace it.",
            "The connection formulas are stated conditions (Airy matching at simple turning points), not verified here; only the residual is.",
        ]
    )
    out.message = "WKB wavefunction; its residual is proportional to hbar^2 (symbolic, with a numerical cross-check)."
    out.exact = bool(symbolic)
    return out


# ---------------------------------------------------------------------------------------------- entry points

ACTIONS = {"quantization": _quantization, "tunneling": _tunneling, "wavefunction": _wavefunction}


def wkb(request: WkbInput, limits: Limits | None = None) -> FieldToolReport:
    del limits
    try:
        problem = read_problem(request)
        outcome = ACTIONS[request.action](problem, request)
    except Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except LimitError as exc:
        return FieldToolReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(
            status=Status.PARSE_ERROR, message=str(exc), diagnostic=exception_diagnostic(exc)
        )
    failed = [c for c in outcome.checks if not c.passed]
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A candidate was produced but an independent check did not pass, so nothing is shown.",
            checks=outcome.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message=outcome.message or "Computed and checked by an independent route.",
        rows=outcome.rows,
        checks=outcome.checks,
        conditions=outcome.conditions,
    )


def op_wkb(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = WkbInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the wkb arguments (check the action and the field names).",
        ).model_dump(mode="json")
    return wkb(request).model_dump(mode="json")
