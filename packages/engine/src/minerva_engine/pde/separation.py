"""Separation of variables (action `separate` of the `pde` operation).

* heat `u_t = D u_xx` and wave `u_tt = c^2 u_xx` on `0 < x < L` with a homogeneous Dirichlet or Neumann condition at
  each end and the user's initial data;
* Laplace `u_xx + u_yy = 0` on the rectangle `[0, a] x [0, b]` with `u = 0` on `x = 0`, `x = a`, `y = 0` and the
  user's data `u(x, b) = f(x)`.

SymPy PROPOSES each coefficient as a closed form in the mode number n. The result is shown only if (i) at every mode
up to 8 (and the constant mode) the closed form equals the projection of the data onto that eigenfunction computed by
mpmath quadrature (numerator and norm both by quadrature), (ii) the truncated series satisfies the equation at
sampled interior points (finite differences) and (iii) the boundary conditions. How well the truncated series
reproduces the data is a measurement on a grid, reported, never a bound.
"""

from __future__ import annotations

from typing import Any

import mpmath
import sympy as sp

from ..clock import TimeUp, stop_at
from ..field_report import FieldToolCheck, FieldToolRow
from ..integral_transform import _Budget
from ..latexprint import to_latex
from ..models import Limits, Status
from .common import (
    N_INDEX,
    Params,
    Refusal,
    T,
    X,
    lambdify_mp,
    read_expr,
    read_positive,
    rel,
    worst_label,
)
from .models import PdeInput, PdeResult

TOL = mpmath.mpf(10) ** -9
MODES_CHECKED = 8


def _eigen(left: str, right: str, length: sp.Expr) -> tuple[sp.Expr, sp.Expr, bool]:
    """(phi_n(x), k_n, has a constant mode) for n >= 1."""
    x, n = X[0], N_INDEX
    if left == "dirichlet" and right == "dirichlet":
        k = n * sp.pi / length
        return sp.sin(k * x), k, False
    if left == "neumann" and right == "neumann":
        k = n * sp.pi / length
        return sp.cos(k * x), k, True
    k = (2 * n - 1) * sp.pi / (2 * length)
    if left == "dirichlet":
        return sp.sin(k * x), k, False
    return sp.cos(k * x), k, False


def _coefficient(f: sp.Expr, phi: sp.Expr, length: sp.Expr, deadline: float) -> sp.Expr:
    x = X[0]
    try:
        with stop_at(deadline):
            value = sp.simplify(2 / length * sp.integrate(f * phi, (x, 0, length)))
    except (TimeUp, NotImplementedError, ValueError, RecursionError) as exc:
        raise Refusal(
            Status.UNSUPPORTED,
            "no_closed_form",
            "The coefficients have no closed form found by this method (this does not say none exists).",
        ) from exc
    if value.has(sp.Integral):
        raise Refusal(
            Status.UNSUPPORTED,
            "no_closed_form",
            "The coefficients have no closed form found by this method (this does not say none exists).",
        )
    return value


def _mean(f: sp.Expr, length: sp.Expr, deadline: float) -> sp.Expr:
    x = X[0]
    with stop_at(deadline):
        value = sp.simplify(sp.integrate(f, (x, 0, length)) / length)
    if value.has(sp.Integral):
        raise Refusal(
            Status.UNSUPPORTED, "no_closed_form", "The mean of the data has no closed form found."
        )
    return value


def separate(
    data: PdeInput,
    assumptions: dict[str, list[str]],
    limits: Limits,
    budget: _Budget,
    deadline: float,
) -> PdeResult:
    eq = data.equation
    if eq is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "equation_missing",
            "`equation` (heat, wave or laplace) is yours to choose.",
        )
    if data.terms is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "terms_missing",
            "The number of terms of the truncated series (`terms`) is yours to give: there is no default.",
        )
    fmt = data.format
    p = Params()
    t = T
    allowed = frozenset({"x"})
    if eq == "laplace":
        a = read_positive(data.length, "length", fmt, assumptions, limits, "The width a")
        b = read_positive(data.height, "height", fmt, assumptions, limits, "The height b")
        p.add("length", a)
        p.add("height", b)
        if not data.boundary_data:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "data_missing",
                "`boundary_data`, u(x, height), is yours to give (u = 0 on the other three sides).",
            )
        f = _in_x(read_expr(data.boundary_data, "boundary_data", fmt, assumptions, limits, allowed))
        _only_x(f, p, "boundary_data")
        phi, k, _ = _eigen("dirichlet", "dirichlet", a)
        bn = _coefficient(f, phi, a, deadline)
        y = X[1]
        term = bn * phi * sp.sinh(k * y) / sp.sinh(k * b)
        return _verify(
            data, p, f, None, phi, k, False, bn, None, None, None, term, budget, length_key="length"
        )
    if data.left is None or data.right is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "boundary_missing",
            "The condition at each end (`left`, `right`: dirichlet or neumann) is yours to choose.",
        )
    length = read_positive(data.length, "length", fmt, assumptions, limits, "The length L")
    p.add("length", length)
    if eq == "heat":
        coef = read_positive(
            data.diffusivity, "diffusivity", fmt, assumptions, limits, "The diffusivity D"
        )
        p.add("diffusivity", coef)
    else:
        coef = read_positive(
            data.wave_speed, "wave_speed", fmt, assumptions, limits, "The wave speed c"
        )
        p.add("wave_speed", coef)
    if not data.initial:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED, "data_missing", "`initial`, u(x, 0), is yours to give."
        )
    f = _in_x(read_expr(data.initial, "initial", fmt, assumptions, limits, allowed))
    _only_x(f, p, "initial")
    g = None
    if eq == "wave":
        if not data.initial_velocity:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "data_missing",
                "`initial_velocity`, u_t(x, 0), is yours to give (write 0 if the string starts at rest).",
            )
        g = _in_x(
            read_expr(data.initial_velocity, "initial_velocity", fmt, assumptions, limits, allowed)
        )
        _only_x(g, p, "initial_velocity")
    phi, k, const_mode = _eigen(data.left, data.right, length)
    bn = _coefficient(f, phi, length, deadline)
    b0 = _mean(f, length, deadline) if const_mode else None
    dn = _coefficient(g, phi, length, deadline) if g is not None else None
    d0 = _mean(g, length, deadline) if (g is not None and const_mode) else None
    if eq == "heat":
        term = bn * sp.exp(-coef * k**2 * t) * phi
    else:
        assert dn is not None  # noqa: S101
        term = (bn * sp.cos(coef * k * t) + dn / (coef * k) * sp.sin(coef * k * t)) * phi
    return _verify(
        data, p, f, g, phi, k, const_mode, bn, b0, dn, d0, term, budget, length_key="length"
    )


def _in_x(expr: sp.Expr) -> sp.Expr:
    """The parsed expression with its `x` as the operation's own real symbol."""
    return expr.xreplace(
        {q: X[0] for q in expr.free_symbols if isinstance(q, sp.Symbol) and q.name == "x"}
    )


def _only_x(f: sp.Expr, p: Params, name: str) -> None:
    for q in f.free_symbols:
        if isinstance(q, sp.Symbol) and q.name != "x":
            p.symbols.setdefault(q.name, q)


def _verify(
    data: PdeInput,
    p: Params,
    f: sp.Expr,
    g: sp.Expr | None,
    phi: sp.Expr,
    k: sp.Expr,
    const_mode: bool,
    bn: sp.Expr,
    b0: sp.Expr | None,
    dn: sp.Expr | None,
    d0: sp.Expr | None,
    term: sp.Expr,
    budget: _Budget,
    length_key: str,
) -> PdeResult:
    eq = data.equation
    assert data.terms is not None  # noqa: S101
    count = data.terms
    x, y, t = X[0], X[1], T
    second = y if eq == "laplace" else t
    worst = {"coefficients": mpmath.mpf(0), "equation": mpmath.mpf(0), "boundary": mpmath.mpf(0)}
    measured: list[str] = []

    def one(vals: dict[str, Any]) -> None:
        sub = p.subs(vals)
        num = p.numeric(vals)
        length = num[length_key]
        f_n = lambdify_mp([x], f.xreplace(sub))
        g_n = lambdify_mp([x], g.xreplace(sub)) if g is not None else None
        phi_n = lambdify_mp([N_INDEX, x], phi.xreplace(sub))
        bn_n = lambdify_mp([N_INDEX], bn.xreplace(sub))
        dn_n = lambdify_mp([N_INDEX], dn.xreplace(sub)) if dn is not None else None
        term_n = lambdify_mp([N_INDEX, x, second], term.xreplace(sub))
        const = b0.xreplace(sub) if b0 is not None else sp.Integer(0)
        const_v = mpmath.mpf(str(sp.N(const, 40)))
        d0_v = mpmath.mpf(str(sp.N(d0.xreplace(sub), 40))) if d0 is not None else mpmath.mpf(0)
        fscale = (
            mpmath.sqrt(mpmath.quad(lambda q: abs(f_n(q)) ** 2, [0, length]) / length)
            + mpmath.mpf(10) ** -30
        )
        # (i) coefficients against quadrature projections
        for j in range(1, MODES_CHECKED + 1):
            budget.check()
            norm = mpmath.quad(lambda q, j=j: phi_n(j, q) ** 2, [0, length])
            proj = (
                mpmath.quad(lambda q, j=j: f_n(q) * phi_n(j, q), mpmath.linspace(0, length, 4))
                / norm
            )
            worst["coefficients"] = max(worst["coefficients"], rel(bn_n(j), proj, fscale))
            if g_n is not None and dn_n is not None:
                projg = (
                    mpmath.quad(lambda q, j=j: g_n(q) * phi_n(j, q), mpmath.linspace(0, length, 4))
                    / norm
                )
                gscale = (
                    mpmath.sqrt(mpmath.quad(lambda q: abs(g_n(q)) ** 2, [0, length]) / length)
                    + mpmath.mpf(10) ** -30
                )
                worst["coefficients"] = max(worst["coefficients"], rel(dn_n(j), projg, gscale))
        if const_mode:
            mean = mpmath.quad(f_n, [0, length]) / length
            worst["coefficients"] = max(worst["coefficients"], rel(const_v, mean, fscale))
            if g_n is not None:
                worst["coefficients"] = max(
                    worst["coefficients"], rel(d0_v, mpmath.quad(g_n, [0, length]) / length, fscale)
                )

        def u(q: Any, w: Any) -> Any:
            base = const_v + (d0_v * w if eq == "wave" else 0)
            return base + mpmath.fsum(term_n(j, q, w) for j in range(1, count + 1))

        # (ii) the equation at interior points
        if eq == "laplace":
            height = num["height"]
            pts = [(length * a_, height * b_) for a_, b_ in ((0.3, 0.4), (0.62, 0.77), (0.45, 0.2))]
        else:
            coef = num["diffusivity" if eq == "heat" else "wave_speed"]
            tscale = length**2 / coef if eq == "heat" else length / coef
            pts = [(length * a_, tscale * b_) for a_, b_ in ((0.3, 0.05), (0.62, 0.2), (0.45, 0.7))]
        for q, w in pts:
            budget.check()
            uxx = mpmath.diff(u, (q, w), (2, 0))
            if eq == "laplace":
                other = mpmath.diff(u, (q, w), (0, 2))
                lhs, rhs = uxx, -other
            elif eq == "heat":
                lhs, rhs = mpmath.diff(u, (q, w), (0, 1)), coef * uxx
            else:
                lhs, rhs = mpmath.diff(u, (q, w), (0, 2)), coef**2 * uxx
            worst["equation"] = max(
                worst["equation"],
                rel(lhs, rhs, abs(lhs) + abs(rhs) + fscale * mpmath.mpf(10) ** -6),
            )
        # (iii) boundary conditions
        if eq == "laplace":
            height = num["height"]
            for q, w in ((0, height * 0.4), (length, height * 0.7), (length * 0.35, 0)):
                worst["boundary"] = max(
                    worst["boundary"], abs(u(mpmath.mpf(q), mpmath.mpf(w))) / fscale
                )
        else:
            assert data.left is not None and data.right is not None  # noqa: S101
            for end, kind in ((mpmath.mpf(0), data.left), (length, data.right)):
                for w in (tscale * mpmath.mpf("0.1"), tscale * mpmath.mpf("0.4")):
                    value = (
                        u(end, w)
                        if kind == "dirichlet"
                        else mpmath.diff(lambda q, w=w: u(q, w), end) * length
                    )
                    worst["boundary"] = max(worst["boundary"], abs(value) / fscale)
        # measured: the data reproduced by the truncated series
        grid = [length * mpmath.mpf(j) / 40 for j in range(41)]
        if eq == "laplace":
            err = max(abs(u(q, num["height"]) - f_n(q)) for q in grid)
            measured.append(
                f"{count} terms: max |u(x, b) - f(x)| on a 41-point grid = {mpmath.nstr(err, 3)}"
            )
        else:
            err = max(abs(u(q, 0) - f_n(q)) for q in grid)
            measured.append(
                f"{count} terms: max |u(x, 0) - f(x)| on a 41-point grid = {mpmath.nstr(err, 3)}"
            )
            if g_n is not None:
                errg = max(abs(mpmath.diff(lambda w, q=q: u(q, w), 0) - g_n(q)) for q in grid[1:-1])
                measured.append(
                    f"{count} terms: max |u_t(x, 0) - g(x)| on the interior grid = {mpmath.nstr(errg, 3)}"
                )

    for vals in p.samples(budget):
        one(vals)
    names = {
        "coefficients": "each coefficient (modes 1 to 8"
        + (", and the constant mode" if const_mode else "")
        + ") equals the projection of the data computed by quadrature",
        "equation": "the truncated series satisfies the equation at sampled interior points (finite differences)",
        "boundary": "the truncated series satisfies the boundary conditions",
    }
    checks = []
    ok = True
    for key, label in names.items():
        passed = bool(worst[key] <= TOL)
        ok = ok and passed
        checks.append(FieldToolCheck(name=f"{label} ({worst_label(worst[key])})", passed=passed))
    if not ok:
        return PdeResult(
            status=Status.NOT_VERIFIED,
            reason="check_failed",
            message="The proposed series failed an independent numerical check, so nothing is shown: "
            + "; ".join(c.name for c in checks if not c.passed),
            checks=checks,
        )
    n = N_INDEX
    if eq == "laplace":
        series = sp.Sum(term, (n, 1, sp.oo))
    else:
        head = (b0 or 0) + ((d0 or 0) * t if eq == "wave" else 0)
        series = head + sp.Sum(term, (n, 1, sp.oo))
    rows = [
        FieldToolRow(label="Solution (series)", latex=f"u = {to_latex(series)}"),
        FieldToolRow(
            label="Eigenfunctions (n = 1, 2, ...)",
            latex=f"\\phi_n(x) = {to_latex(phi)},\\quad k_n = {to_latex(k)}",
        ),
        FieldToolRow(
            label="Coefficient of the data"
            if eq != "laplace"
            else "Coefficient of the boundary data",
            latex=f"b_n = {to_latex(bn)}",
        ),
    ]
    if dn is not None:
        rows.append(
            FieldToolRow(label="Coefficient of the initial velocity", latex=f"d_n = {to_latex(dn)}")
        )
    if b0 is not None:
        rows.append(
            FieldToolRow(label="Constant mode (mean of the data)", latex=f"b_0 = {to_latex(b0)}")
        )
    conv = {
        "heat": "u_t = D u_{xx},\\ 0 < x < L",
        "wave": "u_{tt} = c^2 u_{xx},\\ 0 < x < L",
        "laplace": "u_{xx} + u_{yy} = 0 \\text{ on } [0, a]\\times[0, b],\\ u = 0 \\text{ on } x = 0, x = a, y = 0",
    }[eq or "heat"]
    return PdeResult(
        status=Status.OK,
        message="The separated series passed the independent numerical checks (checked numerically, not proved). "
        "The truncation error is a measurement on a grid, not a bound.",
        rows=rows,
        checks=checks,
        conditions=[
            "Checked numerically (evidence, not a proof). SymPy proposed the coefficients; they were compared "
            "with quadrature projections of your data.",
            "Near a jump of the data, or where the data break a boundary condition, the series converges slowly "
            "and overshoots (Gibbs); the measured error says how far the truncation is.",
        ],
        convention=conv,
        result_latex=rows[0].latex,
        measured=measured,
    )
