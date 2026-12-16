"""The method of characteristics (action `characteristics` of the `pde` operation).

One linear first-order equation `u_t + a(x, t) u_x = b(x, t) u + h(x, t)` on the whole line with `u(x, 0) = f(x)`.
SymPy PROPOSES: it solves the characteristic equation `dX/dt = a(X, t)`, `X(0) = xi`, inverts `x = X(t; xi)` for
`xi`, and integrates the linear equation for u along the curve. The result is shown only if, at sampled points of a
stated window, (i) its residual in the PDE by finite differences of the candidate vanishes, (ii) it reproduces the
initial data, and (iii) it agrees with a numerical integration of the characteristic system (SciPy, no SymPy) from
the foot of the characteristic. A coefficient that contains u is nonlinear and refused.
"""

from __future__ import annotations

from typing import Any

import mpmath
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from ..clock import TimeUp, stop_at
from ..field_report import FieldToolCheck, FieldToolRow
from ..integral_transform import _Budget
from ..latexprint import to_latex
from ..models import Limits, Status
from .common import (
    TAU,
    Params,
    Refusal,
    S,
    T,
    X,
    lambdify_mp,
    lambdify_np,
    read_expr,
    rel,
    worst_label,
)
from .models import PdeInput, PdeResult

TOL = mpmath.mpf(10) ** -9
TOL_ODE = 1e-8
X_WINDOW = (-1.5, 1.5)
T_WINDOW = (0.1, 1.0)
POINTS = ((-1.2, 0.15), (-0.4, 0.5), (0.3, 0.3), (0.9, 0.8), (1.3, 1.0), (0.0, 0.65))
MIN_POINTS = 4


def _rename(expr: sp.Expr) -> sp.Expr:
    table = {"x": X[0], "t": T}
    return expr.xreplace(
        {
            q: table[q.name]
            for q in expr.free_symbols
            if isinstance(q, sp.Symbol) and q.name in table
        }
    )


def _read(
    text: str | None, name: str, data: PdeInput, assumptions: dict[str, list[str]], limits: Limits
) -> sp.Expr:
    if text is None or not text.strip():
        return sp.Integer(0)
    expr = read_expr(text, name, data.format, assumptions, limits, frozenset({"x", "t"}))
    if any(isinstance(q, sp.Symbol) and q.name == "u" for q in expr.free_symbols) or expr.has(
        sp.Function("u")
    ):
        raise Refusal(
            Status.UNSUPPORTED,
            "nonlinear",
            f"`{name}` contains u: only linear equations u_t + a(x,t) u_x = b(x,t) u + h(x,t) are supported "
            "(nonlinear equations such as Burgers' develop shocks this tool does not handle).",
        )
    return _rename(expr)


def characteristics(
    data: PdeInput,
    assumptions: dict[str, list[str]],
    limits: Limits,
    budget: _Budget,
    deadline: float,
) -> PdeResult:
    if data.speed is None or not data.speed.strip():
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "coefficient_missing",
            "`speed`, the coefficient a(x, t) of u_x, is yours to give: there is no default.",
        )
    if data.initial is None or not data.initial.strip():
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "data_missing",
            "`initial`, u(x, 0) = f(x), is yours to give.",
        )
    a = _read(data.speed, "speed", data, assumptions, limits)
    b = _read(data.rate, "rate", data, assumptions, limits)
    h = _read(data.forcing, "forcing", data, assumptions, limits)
    f = _read(data.initial, "initial", data, assumptions, limits)
    if f.has(T):
        raise Refusal(
            Status.PARSE_ERROR, "coefficient_unreadable", "`initial` may depend on x only."
        )
    p = Params()
    for expr in (a, b, h, f):
        for q in expr.free_symbols:
            if isinstance(q, sp.Symbol) and q not in (X[0], T):
                if q.is_real is not True:
                    raise Refusal(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "parameter_not_real",
                        f"The parameter {q.name} must be declared real (or positive): characteristics are real "
                        "curves.",
                    )
                p.symbols.setdefault(q.name, q)
    x, t, xi, tau = X[0], T, S[0], TAU
    try:
        with stop_at(deadline):
            curve, foot = _curve(a, xi)
            along_b = b.xreplace({x: curve.xreplace({t: tau}), t: tau})
            big_b = sp.integrate(along_b, (tau, 0, t))
            along_h = h.xreplace({x: curve.xreplace({t: tau}), t: tau}) * sp.exp(
                -big_b.xreplace({t: tau})
            )
            source = sp.integrate(along_h, (tau, 0, t))
            if big_b.has(sp.Integral) or source.has(sp.Integral):
                raise Refusal(
                    Status.UNSUPPORTED,
                    "no_closed_form",
                    "The integral along the characteristics has no closed form found by this method (this does "
                    "not say none exists).",
                )
            u_xi = sp.exp(big_b) * (f.xreplace({x: xi}) + source)
            u = sp.simplify(u_xi.xreplace({xi: foot}))
    except TimeUp as exc:
        raise Refusal(
            Status.RESOURCE_LIMIT, "resource_limit", "The symbolic step ran out of time."
        ) from exc
    return _verify(a, b, h, f, curve, foot, u, p, budget)


def _curve(a: sp.Expr, xi: sp.Symbol) -> tuple[sp.Expr, sp.Expr]:
    x, t = X[0], T
    if not a.has(x):
        curve = xi + sp.integrate(a, (t, 0, t))
    else:
        func = sp.Function("X")
        try:
            sol = sp.dsolve(
                sp.Eq(func(t).diff(t), a.xreplace({x: func(t)})), func(t), ics={func(0): xi}
            )
        except (NotImplementedError, ValueError) as exc:
            raise Refusal(
                Status.UNSUPPORTED,
                "no_closed_form",
                "The characteristic equation dX/dt = a(X, t) has no closed-form solution found by this method.",
            ) from exc
        if isinstance(sol, list):
            raise Refusal(
                Status.UNSUPPORTED,
                "characteristics_not_invertible",
                "The characteristic equation has several solutions through a point.",
            )
        curve = sol.rhs
    if curve.has(sp.Integral):
        raise Refusal(
            Status.UNSUPPORTED, "no_closed_form", "The characteristics have no closed form found."
        )
    feet = sp.solve(sp.Eq(x, curve), xi)
    if len(feet) != 1:
        raise Refusal(
            Status.UNSUPPORTED,
            "characteristics_not_invertible",
            "x = X(t; xi) could not be inverted for a unique foot xi (characteristics may cross or the "
            "inverse is not in closed form).",
        )
    return sp.simplify(curve), sp.simplify(feet[0])


def _verify(
    a: sp.Expr,
    b: sp.Expr,
    h: sp.Expr,
    f: sp.Expr,
    curve: sp.Expr,
    foot: sp.Expr,
    u: sp.Expr,
    p: Params,
    budget: _Budget,
) -> PdeResult:
    x, t = X[0], T
    worst = {"equation": mpmath.mpf(0), "initial": mpmath.mpf(0), "ode": 0.0}
    used = 0
    for vals in p.samples(budget):
        sub = p.subs(vals)
        u_n = lambdify_mp([x, t], u.xreplace(sub))
        a_n, b_n, h_n = (lambdify_mp([x, t], e.xreplace(sub)) for e in (a, b, h))
        f_n = lambdify_mp([x], f.xreplace(sub))
        foot_n = lambdify_mp([x, t], foot.xreplace(sub))
        a_f, b_f, h_f = (lambdify_np([x, t], e.xreplace(sub)) for e in (a, b, h))
        f_f = lambdify_np([x], f.xreplace(sub))
        for q0 in (-1.2, -0.3, 0.4, 1.1):
            q = mpmath.mpf(q0)
            try:
                worst["initial"] = max(worst["initial"], rel(u_n(q, 0), f_n(q), 1))
            except (ZeroDivisionError, ValueError, TypeError):
                worst["initial"] = mpmath.inf
        for q0, w0 in POINTS:
            budget.check()
            q, w = mpmath.mpf(q0), mpmath.mpf(w0)
            try:
                value = u_n(q, w)
                ut = mpmath.diff(u_n, (q, w), (0, 1))
                ux = mpmath.diff(u_n, (q, w), (1, 0))
                lhs = ut + a_n(q, w) * ux
                rhs = b_n(q, w) * value + h_n(q, w)
                start = float(mpmath.re(foot_n(q, w)))
            except (ZeroDivisionError, ValueError, TypeError, OverflowError):
                continue
            if not all(mpmath.isfinite(v) and mpmath.im(v) == 0 for v in (value, ut, ux, lhs, rhs)):
                continue
            used += 1
            worst["equation"] = max(worst["equation"], rel(lhs, rhs, abs(ut) + abs(value) + 1))

            def system(
                s: float, y: Any, a_f: Any = a_f, b_f: Any = b_f, h_f: Any = h_f
            ) -> list[float]:
                return [
                    float(np.real(a_f(y[0], s))),
                    float(np.real(b_f(y[0], s))) * y[1] + float(np.real(h_f(y[0], s))),
                ]

            sol = solve_ivp(
                system,
                (0.0, float(w)),
                [start, float(np.real(f_f(start)))],
                rtol=1e-12,
                atol=1e-14,
                method="DOP853",
            )
            if not sol.success:
                worst["ode"] = float("inf")
                continue
            end_x, end_u = sol.y[0][-1], sol.y[1][-1]
            gap = max(
                abs(end_x - float(q)), abs(end_u - float(value)) / max(1.0, abs(float(value)))
            )
            worst["ode"] = max(worst["ode"], gap)
    names = {
        "equation": "the candidate satisfies the equation at sampled points (finite differences)",
        "initial": "the candidate equals the initial data at t = 0",
        "ode": "the candidate agrees with a numerical integration along each characteristic from its foot",
    }
    tolerance = {"equation": TOL, "initial": TOL, "ode": TOL_ODE}
    checks: list[FieldToolCheck] = []
    ok = used >= MIN_POINTS * max(1, len(p.samples(budget)))
    for key, label in names.items():
        passed = bool(worst[key] <= tolerance[key]) and used > 0
        ok = ok and passed
        checks.append(FieldToolCheck(name=f"{label} ({worst_label(worst[key])})", passed=passed))
    if not ok:
        detail = "; ".join(c.name for c in checks if not c.passed) or (
            f"too few usable points in the window x in {X_WINDOW}, t in {T_WINDOW}"
        )
        return PdeResult(
            status=Status.NOT_VERIFIED,
            reason="check_failed",
            message="The proposed solution failed an independent numerical check, so nothing is shown: "
            + detail,
            checks=checks,
        )
    xi = S[0]
    rows = [
        FieldToolRow(label="Solution", latex=f"u(x, t) = {to_latex(u)}"),
        FieldToolRow(label="Characteristic through \\xi", latex=f"x = {to_latex(curve)}"),
        FieldToolRow(
            label="Foot of the characteristic", latex=f"{to_latex(xi)} = {to_latex(foot)}"
        ),
    ]
    return PdeResult(
        status=Status.OK,
        message="The solution passed the independent numerical checks (checked numerically, not proved).",
        rows=rows,
        checks=checks,
        conditions=[
            f"Checked numerically at sampled points with x in [{X_WINDOW[0]}, {X_WINDOW[1]}] and t in "
            f"[{T_WINDOW[0]}, {T_WINDOW[1]}] (evidence, not a proof); points where the formula is undefined "
            "were skipped.",
            "SymPy proposed the characteristics and the solution; the checks do not use them.",
        ],
        convention="u_t + a(x,t)\\,u_x = b(x,t)\\,u + h(x,t),\\quad u(x,0) = f(x)",
        result_latex=rows[0].latex,
    )
