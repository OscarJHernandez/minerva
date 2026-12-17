"""Green's functions of a linear second-order operator `L y = a2(x) y'' + a1(x) y' + a0(x) y`.

The convention is fixed and returned with every result: `L_x G(x, s) = delta(x - s)` (not `-delta`), so the
derivative of G in x jumps by `1 / a2(s)` across `x = s`, and `u(x) = int G(x, s) f(s) ds` solves `L u = f`.

Two problems are covered, both with every coefficient, end, boundary condition and starting point given by the
USER (nothing has a default but the names `x` and `s`):

* `boundary_value`: on `[a, b]` with two separated homogeneous conditions `alpha y + beta y' = 0` at each end
  (Dirichlet `y = 0`, Neumann `y' = 0`, Robin);
* `initial_value`: the causal Green's function from the point `a` (`G = 0` for `x < s`, `u(a) = u'(a) = 0`).

SymPy's `dsolve` PROPOSES two homogeneous solutions; each is accepted only if `L y` is an exact symbolic zero (or,
failing that, zero by an independent numerical check). `G` is then assembled from them and the Wronskian
(`u1(x<) u2(x>) / (a2 W)`). A homogeneous problem that has a nontrivial solution has no Green's function and is
refused naming the solution.

The result is shown only if checks that share no code with the construction pass (`check_green_function`):
quadrature of `u(x) = int G f ds` for polynomial `f` satisfies `L u = f` (finite differences of the quadrature)
and the boundary conditions (or `u(a) = u'(a) = 0`); the jump of the derivative at `x = s` is `1 / a2(s)` and `G`
is continuous (zero, for the causal one); and, for a formally self-adjoint operator (`a1 = a2'`) with real data,
`G(x, s) = G(s, x)`. Agreement is numerical evidence ("checked numerically"), never a proof.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, Field

from ..clock import TimeUp, stop_at
from ..errors import MinervaMathError, diagnostic_of
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..integral_transform import _Budget, _OutOfTime, _sample_params
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status

Reason = Literal[
    "interval_missing",
    "boundary_condition_missing",
    "boundary_condition_unreadable",
    "coefficient_unreadable",
    "name_clash",
    "leading_coefficient_vanishes",
    "singular_coefficient",
    "no_homogeneous_solutions",
    "homogeneous_solution_not_verified",
    "zero_mode",
    "wronskian_vanishes",
    "check_failed",
    "interval_not_ordered",
    "resource_limit",
    "weight_missing",
    "terms_missing",
    "numbers_required",
    "unsupported_operator",
    "robin_not_positive",
    "source_unreadable",
]

DPS = 30
TOL = mpmath.mpf(10) ** -10  # relative: L u against f, finite differences of a quadrature
TOL_EXACT = mpmath.mpf(10) ** -12  # jump, continuity and symmetry (no differences of quadratures)
FRACTIONS = (mpmath.mpf("0.23"), mpmath.mpf("0.5"), mpmath.mpf("0.81"))
SOURCES = (mpmath.mpf("0.31"), mpmath.mpf("0.64"))
IVP_OFFSETS = (mpmath.mpf("0.4"), mpmath.mpf("1.3"), mpmath.mpf("2.7"))
GRID = 41
TIME_SHARE = 0.85
PROPOSAL_SHARE = 0.5


class BoundaryCondition(BaseModel):
    """A homogeneous condition `alpha y + beta y' = 0` at one end."""

    kind: Literal["dirichlet", "neumann", "robin"] = Field(
        description="dirichlet: y = 0; neumann: y' = 0; robin: alpha y + beta y' = 0 with alpha and beta given."
    )
    alpha: str | None = Field(
        default=None, max_length=200, description="Robin only: the coefficient of y."
    )
    beta: str | None = Field(
        default=None, max_length=200, description="Robin only: the coefficient of y'."
    )


class GreenFunctionInput(BaseModel):
    """`L y = a2 y'' + a1 y' + a0 y`; every field is the user's (write 0 for a coefficient that vanishes)."""

    kind: Literal["boundary_value", "initial_value", "eigen_expansion"] = Field(
        description="boundary_value: two separated homogeneous conditions on [lower, upper]; initial_value: the "
        "causal Green's function from `lower` (zero value and slope there); eigen_expansion: the eigenfunction "
        "series of G for L y = lambda w y on [lower, upper] (needs weight and terms)."
    )
    a2: str = Field(min_length=1, max_length=2_000, description="Coefficient of y''.")
    a1: str = Field(min_length=1, max_length=2_000, description="Coefficient of y'.")
    a0: str = Field(min_length=1, max_length=2_000, description="Coefficient of y.")
    variable: str = Field(default="x", max_length=32)
    source: str = Field(default="s", max_length=32)
    lower: str = Field(
        min_length=1, max_length=200, description="The left end a (a number or a symbol)."
    )
    upper: str | None = Field(
        default=None, max_length=200, description="The right end b (boundary_value)."
    )
    left: BoundaryCondition | None = None
    right: BoundaryCondition | None = None
    format: Literal["latex", "text"] = "latex"
    assumptions: dict[str, list[str]] = Field(default_factory=dict)
    weight: str | None = Field(
        default=None, max_length=200, description="eigen_expansion: the weight w(x), the user's."
    )
    terms: int | None = Field(
        default=None,
        ge=1,
        le=40,
        description="eigen_expansion: the number N of terms kept, the user's.",
    )
    forcing: str | None = Field(
        default=None,
        max_length=500,
        description="eigen_expansion: optional source f(x) of L u = w f.",
    )


class GreenFunctionResult(FieldToolReport):
    kind: Literal["boundary_value", "initial_value", "eigen_expansion"] | None = None
    reason: Reason | None = None
    below_latex: str | None = None  # G(x, s) for x < s
    above_latex: str | None = None  # G(x, s) for x > s
    self_adjoint: bool | None = None


def _fail(status: Status, message: str, reason: Reason, **extra: Any) -> GreenFunctionResult:
    return GreenFunctionResult(status=status, message=message, reason=reason, **extra)


# --- numeric side ------------------------------------------------------------------------------------------
@dataclass
class Branches:
    """The two branches of G as numbers (lambdified from the printed expressions) and the operator."""

    below: Callable[..., Any]  # G(x, s) for x < s
    above: Callable[..., Any]  # G(x, s) for x > s
    a2: Callable[..., Any]
    a1: Callable[..., Any]
    a0: Callable[..., Any]
    names: list[str]
    causal: bool

    def g(self, x: Any, s: Any, vals: dict[str, Any]) -> Any:
        args = [vals[n] for n in self.names]
        if x < s:
            return mpmath.mpf(0) if self.causal else self.below(x, s, *args)
        return self.above(x, s, *args)


def _lambdify(
    expr: sp.Expr, x: sp.Symbol, s: sp.Symbol, names: list[str], syms: dict[str, sp.Symbol]
) -> Callable[..., Any]:
    fn: Callable[..., Any] = sp.lambdify([x, s, *[syms[n] for n in names]], expr, modules="mpmath")
    return fn


def _u_of(
    br: Branches, vals: dict[str, Any], f: Callable[[Any], Any], a: Any, b: Any
) -> Callable[[Any], Any]:
    args = [vals[n] for n in br.names]
    if br.causal:

        def u_causal(x: Any) -> Any:
            if x == a:
                return mpmath.mpf(0)
            return mpmath.quad(
                lambda s: br.above(x, s, *args) * f(s), [a, x], method="gauss-legendre"
            )

        return u_causal

    def u(x: Any) -> Any:
        left = (
            mpmath.quad(lambda s: br.above(x, s, *args) * f(s), [a, x], method="gauss-legendre")
            if x != a
            else 0
        )
        right = (
            mpmath.quad(lambda s: br.below(x, s, *args) * f(s), [x, b], method="gauss-legendre")
            if x != b
            else 0
        )
        return left + right

    return u


def _rel(a: Any, b: Any, floor: Any = 0) -> Any:
    scale = max(abs(a), abs(b), floor)
    if scale < mpmath.mpf(10) ** -30:
        return mpmath.mpf(0)
    return abs(a - b) / scale


@dataclass
class CheckOutcome:
    passed: bool
    checks: list[FieldToolCheck]
    worst: Any
    self_adjoint: bool


TEST_SOURCES: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("1", lambda s: mpmath.mpf(1)),
    ("s", lambda s: s),
    ("s^2", lambda s: s * s),
)


def check_green_function(
    br: Branches,
    vals: dict[str, Any],
    a: Any,
    b: Any | None,
    conditions: tuple[tuple[Any, Any], tuple[Any, Any]] | None,
    budget: _Budget,
    self_adjoint: bool,
) -> CheckOutcome:
    """Checks that share no code with the construction. `conditions` = ((alpha, beta) at a, (alpha, beta) at b)."""
    causal = br.causal
    args = [vals[n] for n in br.names]

    def a2(t: Any) -> Any:
        return br.a2(t, t, *args)

    def a1(t: Any) -> Any:
        return br.a1(t, t, *args)

    def a0(t: Any) -> Any:
        return br.a0(t, t, *args)

    worst_diff = mpmath.mpf(0)
    worst_bc = mpmath.mpf(0)
    worst_jump = mpmath.mpf(0)
    worst_cont = mpmath.mpf(0)
    worst_sym = mpmath.mpf(0)
    checks: list[FieldToolCheck] = []
    top = a + IVP_OFFSETS[-1] if causal else b
    if top is None:
        raise ValueError("no upper end")
    xs = [a + o for o in IVP_OFFSETS] if causal else [a + fr * (top - a) for fr in FRACTIONS]
    # (i) L u = f and the boundary (or initial) conditions
    for _name, f in TEST_SOURCES:
        budget.check()
        u = _u_of(br, vals, f, a, top)
        for x in xs:
            budget.check()
            u0, u1, u2 = u(x), mpmath.diff(u, x, 1), mpmath.diff(u, x, 2)
            lu = a2(x) * u2 + a1(x) * u1 + a0(x) * u0
            worst_diff = max(
                worst_diff, _rel(lu, f(x), abs(a2(x) * u2) + abs(a1(x) * u1) + abs(a0(x) * u0))
            )
        if causal:
            worst_bc = max(worst_bc, abs(u(a)), abs(mpmath.diff(u, a, 1, direction=1)))
        else:
            if conditions is None:
                raise ValueError("no conditions")
            (al, be), (ar, br_) = conditions
            ua, dua = u(a), mpmath.diff(u, a, 1, direction=1)
            ub, dub = u(top), mpmath.diff(u, top, 1, direction=-1)
            size = max(abs(u(xs[1])), abs(mpmath.diff(u, xs[1], 1)), mpmath.mpf(10) ** -8)
            worst_bc = max(
                worst_bc,
                abs(al * ua + be * dua) / size,
                abs(ar * ub + br_ * dub) / size,
            )
    checks.append(
        FieldToolCheck(
            name="the quadrature u(x) = int G(x, s) f(s) ds satisfies L u = f for f = 1, s, s^2 "
            f"(finite differences of the quadrature; worst relative error {mpmath.nstr(worst_diff, 2)})",
            passed=bool(worst_diff <= TOL),
        )
    )
    cond_text = (
        "u(a) = u'(a) = 0" if causal else "both boundary conditions (measured from the quadrature)"
    )
    checks.append(
        FieldToolCheck(
            name=f"the quadrature satisfies {cond_text} (worst {mpmath.nstr(worst_bc, 2)})",
            passed=bool(worst_bc <= TOL),
        )
    )
    # (iii) the jump of dG/dx at x = s, and continuity
    for s in [a + fr * (top - a) for fr in SOURCES]:
        budget.check()
        d_above = mpmath.diff(lambda t, s=s: br.above(t, s, *args), s, 1, direction=1)
        d_below = (
            mpmath.mpf(0)
            if causal
            else mpmath.diff(lambda t, s=s: br.below(t, s, *args), s, 1, direction=-1)
        )
        worst_jump = max(worst_jump, _rel(d_above - d_below, 1 / a2(s)))
        g_above = br.above(s, s, *args)
        g_below = mpmath.mpf(0) if causal else br.below(s, s, *args)
        worst_cont = max(
            worst_cont, _rel(g_above, g_below, mpmath.mpf(1)) if g_above != g_below else 0
        )
    checks.append(
        FieldToolCheck(
            name="dG/dx jumps by 1/a2(s) across x = s (finite differences of each printed branch; "
            f"worst relative error {mpmath.nstr(worst_jump, 2)})",
            passed=bool(worst_jump <= TOL_EXACT),
        )
    )
    checks.append(
        FieldToolCheck(
            name="G is continuous at x = s" + (" (and zero there)" if causal else ""),
            passed=bool(
                worst_cont <= TOL_EXACT
                and (not causal or abs(br.above(a + 1, a + 1, *args)) <= TOL_EXACT)
            ),
        )
    )
    # (ii) symmetry of a self-adjoint operator
    if self_adjoint and not causal:
        for fx in FRACTIONS:
            for fs in SOURCES:
                budget.check()
                x, s = a + fx * (top - a), a + fs * (top - a)
                worst_sym = max(worst_sym, _rel(br.g(x, s, vals), br.g(s, x, vals)))
        checks.append(
            FieldToolCheck(
                name=f"G(x, s) = G(s, x), as the operator is formally self-adjoint (a1 = a2'); worst {mpmath.nstr(worst_sym, 2)}",
                passed=bool(worst_sym <= TOL_EXACT),
            )
        )
    passed = all(c.passed for c in checks)
    return CheckOutcome(passed, checks, worst_diff, self_adjoint)


# --- construction -------------------------------------------------------------------------------------------
def _read(text: str, fmt: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr:
    from ..ops import parse_expression

    return parse_expression(
        ExpressionInput(
            input=text, format="latex" if fmt == "latex" else "text", assumptions=assumptions
        ),
        limits,
    )


def _functional(
    kind: str, alpha: sp.Expr, beta: sp.Expr, u: sp.Expr, x: sp.Symbol, at: sp.Expr
) -> sp.Expr:
    return sp.simplify(alpha * u.subs(x, at) + beta * sp.diff(u, x).subs(x, at))


def _homogeneous_basis(
    a2: sp.Expr, a1: sp.Expr, a0: sp.Expr, x: sp.Symbol, deadline: float
) -> list[sp.Expr] | None:
    y = sp.Function("y")
    eq = sp.Eq(a2 * y(x).diff(x, 2) + a1 * y(x).diff(x) + a0 * y(x), 0)
    try:
        with stop_at(deadline):
            sol = sp.dsolve(eq, y(x))
    except (TimeUp, NotImplementedError, ValueError, RecursionError):
        return None
    if not isinstance(sol, sp.Eq):
        return None
    rhs = sp.expand(sol.rhs)
    consts = sorted((c for c in rhs.free_symbols if c.name in {"C1", "C2"}), key=lambda c: c.name)
    if len(consts) != 2:
        return None
    basis = [sp.simplify(sp.diff(rhs, c)) for c in consts]
    if any(b.has(*consts) or b == 0 for b in basis):
        return None
    return basis


def _nice(expr: sp.Expr) -> sp.Expr:
    """The shortest of a few equivalent forms (SymPy's `simplify` leaves `(e^{2k} + e^{2kx}) e^{-k(x+1)}`)."""
    forms = [expr]
    for make in (
        sp.simplify,
        lambda e: sp.simplify(e.rewrite(sp.cosh)),
        lambda e: sp.simplify(e.rewrite(sp.sinh)),
        lambda e: sp.simplify(e.rewrite(sp.cos)),
        lambda e: sp.simplify(e.rewrite(sp.sin)),
        lambda e: sp.simplify(sp.powsimp(sp.expand(e))),
        sp.factor,
    ):
        try:
            forms.append(make(expr))
        except (ValueError, NotImplementedError, RecursionError, TypeError):
            continue
    return min(forms, key=lambda e: (sp.count_ops(e), len(str(e))))


def _unit(u: sp.Expr) -> sp.Expr:
    """Drop a rational constant factor of a homogeneous solution (G does not depend on it)."""
    coeff, rest = u.as_coeff_Mul()
    return rest if coeff.is_Rational and coeff != 0 else u


def _operator(a2: sp.Expr, a1: sp.Expr, a0: sp.Expr, u: sp.Expr, x: sp.Symbol) -> sp.Expr:
    return a2 * sp.diff(u, x, 2) + a1 * sp.diff(u, x) + a0 * u


def green_function(data: GreenFunctionInput, limits: Limits) -> GreenFunctionResult:
    started = time.monotonic()
    budget = _Budget(started + TIME_SHARE * limits.timeout_seconds)
    deadline = started + PROPOSAL_SHARE * limits.timeout_seconds
    try:
        with mpmath.workdps(DPS):
            result = _run(data, limits, budget, deadline)
    except _OutOfTime:
        result = _fail(
            Status.RESOURCE_LIMIT,
            "The numerical check ran out of time, so nothing is shown.",
            "resource_limit",
        )
    except TimeUp:
        result = _fail(
            Status.RESOURCE_LIMIT, "The symbolic step ran out of time.", "resource_limit"
        )
    except MinervaMathError as exc:
        result = _fail(
            Status.PARSE_ERROR,
            str(exc),
            "coefficient_unreadable",
            diagnostic=diagnostic_of(exc, data.format),
        )
    result.kind = data.kind
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result


def _bc_pair(
    bc: BoundaryCondition, fmt: str, assumptions: dict[str, list[str]], limits: Limits
) -> tuple[sp.Expr, sp.Expr] | None:
    if bc.kind == "dirichlet":
        return sp.Integer(1), sp.Integer(0)
    if bc.kind == "neumann":
        return sp.Integer(0), sp.Integer(1)
    if bc.alpha is None or bc.beta is None:
        return None
    try:
        al, be = _read(bc.alpha, fmt, assumptions, limits), _read(bc.beta, fmt, assumptions, limits)
    except MinervaMathError:
        return None
    if al == 0 and be == 0:
        return None
    return al, be


def _run(
    data: GreenFunctionInput, limits: Limits, budget: _Budget, deadline: float
) -> GreenFunctionResult:
    if data.kind == "eigen_expansion":
        from .green_eigen import eigen_run

        return eigen_run(data, limits, budget, deadline)
    xn, sn = data.variable, data.source
    if xn == sn:
        return _fail(
            Status.PARSE_ERROR,
            "The variable and the source variable need different names.",
            "name_clash",
        )
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    for name in (xn, sn):
        assumptions.setdefault(name, ["real"])
    try:
        a2 = _read(data.a2, data.format, assumptions, limits)
        a1 = _read(data.a1, data.format, assumptions, limits)
        a0 = _read(data.a0, data.format, assumptions, limits)
    except MinervaMathError as exc:
        return _fail(
            Status.PARSE_ERROR,
            f"A coefficient could not be read: {exc}",
            "coefficient_unreadable",
            diagnostic=diagnostic_of(exc, data.format),
        )
    if any(s.name == sn for e in (a2, a1, a0) for s in e.free_symbols):
        return _fail(
            Status.PARSE_ERROR,
            f"The coefficients may not contain the source variable `{sn}`.",
            "name_clash",
        )
    x = sp.Symbol(xn, real=True)
    s_sym = sp.Symbol(sn, real=True)

    def tox(e: sp.Expr) -> sp.Expr:
        return e.xreplace({q: x for q in e.free_symbols if q.name == xn})

    a2, a1, a0 = tox(a2), tox(a1), tox(a0)
    if a2 == 0:
        return _fail(
            Status.CONDITIONS_NOT_SATISFIED,
            "The coefficient of y'' is zero: this is not a second-order operator.",
            "leading_coefficient_vanishes",
        )
    try:
        lower = _read(data.lower, data.format, assumptions, limits)
        upper = _read(data.upper, data.format, assumptions, limits) if data.upper else None
    except MinervaMathError:
        return _fail(
            Status.PARSE_ERROR, "An end of the interval could not be read.", "interval_missing"
        )
    causal = data.kind == "initial_value"
    pairs: list[tuple[sp.Expr, sp.Expr]] = []
    if not causal:
        if upper is None:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "A boundary-value problem needs both ends of the interval.",
                "interval_missing",
            )
        if data.left is None or data.right is None:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The boundary condition at each end is yours to give (Dirichlet, Neumann or Robin).",
                "boundary_condition_missing",
            )
        for bc in (data.left, data.right):
            pair = _bc_pair(bc, data.format, assumptions, limits)
            if pair is None:
                return _fail(
                    Status.PARSE_ERROR,
                    "A Robin condition needs both coefficients, not both zero, readable.",
                    "boundary_condition_unreadable",
                )
            pairs.append(pair)

    names = sorted(
        {
            q.name
            for e in (a2, a1, a0, lower, upper, *[p for pr in pairs for p in pr])
            if e is not None
            for q in e.free_symbols
            if isinstance(q, sp.Symbol) and q.name not in {xn, sn}
        }
    )
    syms: dict[str, sp.Symbol] = {}
    for e in (a2, a1, a0, lower, upper, *[p for pr in pairs for p in pr]):
        if e is None:
            continue
        for q in e.free_symbols:
            if isinstance(q, sp.Symbol) and q.name in names:
                syms.setdefault(q.name, q)
    param_sets = _sample_params(syms, budget, 2)

    # the interval and the leading coefficient on it, at the sampled parameters
    lam = sp.lambdify(
        [*[syms[n] for n in names]],
        [lower, upper if upper is not None else lower + 1],
        modules="mpmath",
    )
    a2f = sp.lambdify([x, *[syms[n] for n in names]], a2, modules="mpmath")
    for vals in param_sets:
        lo, hi = lam(*[vals[n] for n in names])
        if (mpmath.im(lo) != 0 or mpmath.im(hi) != 0 or not (hi > lo)) and not causal:
            ends = sorted(
                str(s)
                for s in (sp.Add(lower, upper if upper is not None else 0)).free_symbols
                if s.name in names
            )
            hint = (
                f" The ends depend on {', '.join(ends)}: declare in the assumptions what makes a < b"
                f" (for [0, {ends[0]}]: {{'{ends[0]}': ['positive']}})."
                if ends
                else ""
            )
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The interval must be real with a < b (at the parameter values sampled from your assumptions)."
                + hint,
                "interval_not_ordered",
            )
        if causal:
            hi = lo + IVP_OFFSETS[-1]
        signs = set()
        for k in range(GRID):
            t = lo + (hi - lo) * k / (GRID - 1)
            try:
                v = a2f(t, *[vals[n] for n in names])
            except (ZeroDivisionError, ValueError):
                return _fail(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "The leading coefficient is undefined on the interval.",
                    "singular_coefficient",
                )
            if mpmath.im(v) != 0 or v == 0:
                return _fail(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "The leading coefficient a2 vanishes (or is not real) on the interval: the Green's function is not defined by this construction.",
                    "leading_coefficient_vanishes",
                )
            signs.add(v > 0)
        if len(signs) > 1:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The leading coefficient a2 changes sign on the interval.",
                "leading_coefficient_vanishes",
            )

    basis = _homogeneous_basis(a2, a1, a0, x, deadline)
    if basis is None:
        return _fail(
            Status.UNSUPPORTED,
            "No pair of homogeneous solutions was found by this method (this does not say that none exists).",
            "no_homogeneous_solutions",
        )
    for phi in basis:
        residual = sp.simplify(_operator(a2, a1, a0, phi, x))
        if residual != 0:
            return _fail(
                Status.NOT_VERIFIED,
                "A proposed homogeneous solution does not satisfy L y = 0 exactly, so nothing is shown.",
                "homogeneous_solution_not_verified",
            )
    conditions: list[str] = []
    rows: list[FieldToolRow] = []
    if causal:
        u1, u2 = basis
        if mpmath.mpf(0):  # pragma: no cover
            pass
    else:
        (al, be), (ar, br_) = pairs
        fa = [_functional("left", al, be, p, x, lower) for p in basis]
        u1 = _unit(_nice(fa[1] * basis[0] - fa[0] * basis[1]))
        if u1 == 0:
            return _fail(
                Status.UNSUPPORTED,
                "The left condition could not be imposed on the homogeneous solutions.",
                "no_homogeneous_solutions",
            )
        fb = [_functional("right", ar, br_, p, x, upper) for p in basis]
        u2 = _unit(_nice(fb[1] * basis[0] - fb[0] * basis[1]))
        if u2 == 0:
            return _fail(
                Status.UNSUPPORTED,
                "The right condition could not be imposed on the homogeneous solutions.",
                "no_homogeneous_solutions",
            )
        mode = sp.simplify(_functional("right", ar, br_, u1, x, upper))
        if mode == 0:
            return _fail(
                Status.CONDITIONS_NOT_SATISFIED,
                "The homogeneous problem L y = 0 with these boundary conditions has the nontrivial solution "
                f"y = {to_latex(u1)}: there is no Green's function (the problem L u = f is solvable only for "
                "f orthogonal to that mode, and then not uniquely).",
                "zero_mode",
                rows=[FieldToolRow(label="Zero mode", latex=to_latex(u1))],
            )
        if mode.free_symbols - {x}:
            conditions.append(f"{to_latex(mode)} \\neq 0")
        mf = sp.lambdify([*[syms[n] for n in names]], mode, modules="mpmath")
        for vals in param_sets:
            if abs(mf(*[vals[n] for n in names])) < mpmath.mpf(10) ** -12:
                return _fail(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "For these parameter values the homogeneous problem has a nontrivial solution: there is no Green's function.",
                    "zero_mode",
                )
    wronskian = _nice(u1 * sp.diff(u2, x) - sp.diff(u1, x) * u2)
    if wronskian == 0:
        return _fail(
            Status.UNSUPPORTED,
            "The two homogeneous solutions are dependent (zero Wronskian).",
            "wronskian_vanishes",
        )
    sub_s = {x: s_sym}
    norm = _nice(a2.xreplace(sub_s) * wronskian.xreplace(sub_s))
    u1s, u2s = u1.xreplace(sub_s), u2.xreplace(sub_s)
    if causal:
        below_expr = sp.Integer(0)
        above_expr = _nice((u1s * u2 - u1 * u2s) / norm)
    else:
        below_expr = _nice(u1 * u2s / norm)
        above_expr = _nice(u1s * u2 / norm)
    self_adjoint = sp.simplify(a1 - sp.diff(a2, x)) == 0
    names_all = names
    sym_lookup = dict(syms)
    br = Branches(
        below=_lambdify(below_expr, x, s_sym, names_all, sym_lookup),
        above=_lambdify(above_expr, x, s_sym, names_all, sym_lookup),
        a2=_lambdify(a2, x, s_sym, names_all, sym_lookup),
        a1=_lambdify(a1, x, s_sym, names_all, sym_lookup),
        a0=_lambdify(a0, x, s_sym, names_all, sym_lookup),
        names=names_all,
        causal=causal,
    )
    outcomes: list[CheckOutcome] = []
    for vals in param_sets:
        lo, hi = lam(*[vals[n] for n in names])
        cond = None
        if not causal:
            cf = sp.lambdify([*[syms[n] for n in names]], [*pairs[0], *pairs[1]], modules="mpmath")
            al_, be_, ar_, br2 = cf(*[vals[n] for n in names])
            cond = ((al_, be_), (ar_, br2))
        outcomes.append(
            check_green_function(br, vals, lo, None if causal else hi, cond, budget, self_adjoint)
        )
    checks = outcomes[0].checks
    all_passed = all(o.passed for o in outcomes)
    if not all_passed:
        failed = [c.name for o in outcomes for c in o.checks if not c.passed]
        return _fail(
            Status.NOT_VERIFIED,
            "A constructed Green's function failed the independent numerical checks, so nothing is shown: "
            + "; ".join(sorted(set(failed))[:3]),
            "check_failed",
            checks=checks,
        )
    rows += [
        FieldToolRow(label="G(x, s) for x < s", latex=to_latex(below_expr)),
        FieldToolRow(label="G(x, s) for x > s", latex=to_latex(above_expr)),
    ]
    rows.append(
        FieldToolRow(
            label="Homogeneous solution " + ("1" if causal else "(left condition)"),
            latex=to_latex(u1),
        )
    )
    rows.append(
        FieldToolRow(
            label="Homogeneous solution " + ("2" if causal else "(right condition)"),
            latex=to_latex(u2),
        )
    )
    rows.append(FieldToolRow(label="Wronskian W = u_1 u_2' - u_1' u_2", latex=to_latex(wronskian)))
    rows.append(
        FieldToolRow(
            label="Jump of dG/dx at x = s", latex=to_latex(sp.simplify(1 / a2.xreplace(sub_s)))
        )
    )
    notes = [
        "Convention: L_x G(x, s) = delta(x - s), so u(x) = int G(x, s) f(s) ds solves L u = f.",
        "Checked numerically (evidence, not a proof): the homogeneous solutions are exact symbolic zeros of L y.",
    ]
    if causal:
        notes.append("Causal: G = 0 for x < s; u(a) = u'(a) = 0.")
    return GreenFunctionResult(
        status=Status.OK,
        message="The Green's function was built from two exact homogeneous solutions and passed the "
        "independent numerical checks (checked numerically, not proved).",
        rows=rows,
        checks=list(checks),
        conditions=notes + conditions,
        below_latex=to_latex(below_expr),
        above_latex=to_latex(above_expr),
        self_adjoint=self_adjoint,
    )
