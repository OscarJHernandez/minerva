"""Eigenfunction expansion of the Green's function of a regular Sturm-Liouville problem (`green_function`, kind
`eigen_expansion`).

The user gives the operator `L y = a2 y'' + a1 y' + a0 y` (formally self-adjoint, `a1 = a2'`), the weight `w`, the
interval, one separated condition at each end and the number `N` of terms. The eigenproblem is `L phi = lambda w phi`,
the Green's function is `L G = delta`, and with `phi_n` orthonormal for `int w phi^2 = 1`

    G(x, s) = sum_n phi_n(x) phi_n(s) / lambda_n,     u = sum_n b_n phi_n,  b_n = <f, phi_n>_w / lambda_n,

where `u` solves `L u = w f`. Two operator shapes are read, with numbers only: constant coefficients (`a1 = 0`) and the
Euler form `a2 = P x`, `a1 = P`, `a0 = Q/x`, `w = W/x` (the substitution `t = ln x` makes it constant). Both become
`P psi'' + Q psi = lambda W psi` on an interval of length `ell`.

SymPy and the closed forms only PROPOSE. A result is shown only if checks that use the ORIGINAL coefficients in `x` and
share no code with the construction agree: each eigenpair substituted into the ODE and both conditions (finite
differences), orthonormality by quadrature, the truncated series against the closed-form Green's function of the
`boundary_value` route (the error must fall as `N` grows: a measurement, never a bound), and each `b_n` by quadrature.
An eigenvalue with no closed form (Robin) is a numerical root, labelled so, and a scan with no skipped root is checked
by counting the zeros of each eigenfunction (Sturm). A zero mode is refused with its solvability condition.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mpmath
import sympy as sp

from ..clock import TimeUp, stop_at
from ..errors import MinervaMathError
from ..field_report import FieldToolCheck, FieldToolRow
from ..integral_transform import _Budget
from ..latexprint import to_latex
from ..models import Limits, Status

if TYPE_CHECKING:
    from .green import GreenFunctionInput, GreenFunctionResult

TOL = mpmath.mpf(10) ** -12
FRACTIONS = (mpmath.mpf("0.23"), mpmath.mpf("0.5"), mpmath.mpf("0.81"))
PAIRS = (
    (mpmath.mpf("0.2"), mpmath.mpf("0.35")),
    (mpmath.mpf("0.5"), mpmath.mpf("0.35")),
    (mpmath.mpf("0.8"), mpmath.mpf("0.65")),
    (mpmath.mpf("0.2"), mpmath.mpf("0.65")),
    (mpmath.mpf("0.5"), mpmath.mpf("0.9")),
)
ORTHO_MAX = 8


@dataclass
class End:
    """One end after the reduction to `t`: Dirichlet, or `phi' = h phi` (left) / `phi' + h phi = 0` (right)."""

    dirichlet: bool
    h: sp.Expr  # the Robin number, 0 for Neumann


@dataclass
class Mode:
    n: int
    k: Any  # sympy exact for a closed form, else a sympy Float
    lam: sp.Expr
    norm: sp.Expr  # W * int psi^2 dtau
    numerical: bool


def _f(status: Status, message: str, reason: str, **extra: Any) -> GreenFunctionResult:
    from .green import GreenFunctionResult

    return GreenFunctionResult(status=status, message=message, reason=reason, **extra)


def _num(v: sp.Expr) -> Any:
    return mpmath.mpf(sp.N(v, 40))


def _reduce(
    a2: sp.Expr, a1: sp.Expr, a0: sp.Expr, w: sp.Expr, x: sp.Symbol
) -> tuple[str, sp.Expr, sp.Expr, sp.Expr] | None:
    """('constant' | 'euler', P, Q, W) with `P psi'' + Q psi = lambda W psi`, or None."""
    if not any(e.has(x) for e in (a2, a1, a0, w)) and a1 == 0:
        return "constant", a2, a0, w
    p = sp.simplify(a2 / x)
    q = sp.simplify(a0 * x)
    ww = sp.simplify(w * x)
    if not any(e.has(x) for e in (p, q, ww)) and sp.simplify(a1 - p) == 0:
        return "euler", p, q, ww
    return None


def _end(alpha: sp.Expr, beta: sp.Expr, scale: sp.Expr, left: bool) -> End | str:
    """The condition `alpha phi + beta phi_x = 0` in `t` (`phi_x = phi_t / scale`). A string is a refusal."""
    beta_t = sp.simplify(beta / scale)
    if sp.simplify(beta_t) == 0:
        return End(True, sp.Integer(0))
    h = sp.simplify(alpha / beta_t) * (
        -1 if left else 1
    )  # left: phi' = h phi; right: phi' + h phi = 0
    if h.is_real is not True and not h.is_number:
        return "numbers"
    if h < 0:
        return "negative"
    return End(False, h)


def _psi(k: Any, tau: sp.Expr, left: End) -> sp.Expr:
    if left.dirichlet:
        return sp.sin(k * tau)
    if left.h == 0:
        return sp.cos(k * tau)
    return k * sp.cos(k * tau) + left.h * sp.sin(k * tau)


def _modes(
    left: End, right: End, ell: sp.Expr, p: sp.Expr, q: sp.Expr, w: sp.Expr, count: int
) -> list[Mode] | str:
    """`count` eigenvalues in increasing order; closed forms when both ends are Dirichlet or Neumann."""
    n_sym = sp.Integer
    out: list[Mode] = []

    def lam_of(k: sp.Expr) -> sp.Expr:
        return (
            sp.nsimplify(sp.simplify((q - p * k**2) / w))
            if k.is_Rational
            else sp.simplify((q - p * k**2) / w)
        )

    if (left.dirichlet or left.h == 0) and (right.dirichlet or right.h == 0):
        for j in range(count):
            if left.dirichlet and right.dirichlet:
                n, k, nm = j + 1, (j + 1) * sp.pi / ell, w * ell / 2
            elif not left.dirichlet and not right.dirichlet:
                n, k = j, j * sp.pi / ell
                nm = w * ell if j == 0 else w * ell / 2
            else:
                n, k, nm = j + 1, (n_sym(2 * j + 1) / 2) * sp.pi / ell, w * ell / 2
            out.append(Mode(n, k, sp.simplify((q - p * k**2) / w), sp.simplify(nm), False))
        return out
    # a Robin end: roots of the transcendental equation, found by scanning and bisecting
    lf = float(_num(ell))

    def residual(k: Any) -> Any:
        kk = sp.Float(str(k), 30)
        tau = sp.Symbol("tau")
        psi = _psi(kk, tau, left)
        d = sp.diff(psi, tau)
        e = psi.subs(tau, ell) if right.dirichlet else (d + right.h * psi).subs(tau, ell)
        return mpmath.mpf(sp.N(e, 35))

    step = mpmath.pi / (8 * lf)
    k_lo = mpmath.mpf(10) ** -8
    f_lo = residual(k_lo)
    roots: list[Any] = []
    k_hi = k_lo
    guard = 0
    while len(roots) < count and guard < 6000:
        guard += 1
        k_hi = k_lo + step
        f_hi = residual(k_hi)
        if f_lo == 0:
            roots.append(k_lo)
        elif f_lo * f_hi < 0:
            a, b, fa = k_lo, k_hi, f_lo
            for _ in range(110):
                m = (a + b) / 2
                fm = residual(m)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            roots.append((a + b) / 2)
        k_lo, f_lo = k_hi, f_hi
    if len(roots) < count:
        return "roots"
    for j, kr in enumerate(roots):
        k = sp.Float(str(kr), 30)
        nm = sp.Float(
            str(
                mpmath.quad(
                    lambda t, k=k: sp.N(w * _psi(k, sp.Float(str(t), 30), left) ** 2, 30), [0, lf]
                )
            ),
            30,
        )
        out.append(
            Mode(j + 1, k, sp.Float(str((_num(q) - _num(p) * kr**2) / _num(w)), 30), nm, True)
        )
    return out


def _no_green(*_a: Any) -> Any:
    raise ValueError("no closed-form G")


def _zero_crossings(psi: Callable[[Any], Any], ell: float, samples: int = 1500) -> int:
    count, prev = 0, None
    for i in range(1, samples):
        v = psi(mpmath.mpf(ell) * i / samples)
        if prev is not None and v * prev < 0:
            count += 1
        if v != 0:
            prev = v
    return count


def eigen_run(
    data: GreenFunctionInput, limits: Limits, budget: _Budget, deadline: float
) -> GreenFunctionResult:
    from .green import (
        GreenFunctionInput,
        _bc_pair,
        _lambdify,
        _read,
        green_function,
    )

    xn, sn = data.variable, data.source
    if xn == sn:
        return _f(
            Status.PARSE_ERROR,
            "The variable and the source variable need different names.",
            "name_clash",
        )
    if data.weight is None:
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The weight w(x) of the eigenproblem L y = lambda w y is yours to give (write 1 for none).",
            "weight_missing",
        )
    if data.terms is None:
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The number of terms N to keep in the series is yours to give.",
            "terms_missing",
        )
    if data.upper is None:
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "An eigenproblem needs both ends of the interval.",
            "interval_missing",
        )
    if data.left is None or data.right is None:
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The boundary condition at each end is yours to give (Dirichlet, Neumann or Robin).",
            "boundary_condition_missing",
        )
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    for name in (xn, sn):
        assumptions.setdefault(name, ["real"])
    x = sp.Symbol(xn, real=True)
    s_sym = sp.Symbol(sn, real=True)

    def tox(e: sp.Expr) -> sp.Expr:
        return e.xreplace({q: x for q in e.free_symbols if q.name == xn})

    try:
        a2, a1, a0, w = (
            tox(_read(t, data.format, assumptions, limits))
            for t in (data.a2, data.a1, data.a0, data.weight)
        )
        lower = _read(data.lower, data.format, assumptions, limits)
        upper = _read(data.upper, data.format, assumptions, limits)
    except MinervaMathError as exc:
        return _f(
            Status.PARSE_ERROR, f"An input could not be read: {exc}", "coefficient_unreadable"
        )
    forcing: sp.Expr | None = None
    if data.forcing:
        try:
            forcing = tox(_read(data.forcing, data.format, assumptions, limits))
        except MinervaMathError:
            return _f(Status.PARSE_ERROR, "The source f(x) could not be read.", "source_unreadable")
        if any(q != x for q in forcing.free_symbols):
            return _f(
                Status.CONDITIONS_NOT_SATISFIED,
                "The source may contain only the variable.",
                "numbers_required",
            )
    pairs = [_bc_pair(bc, data.format, assumptions, limits) for bc in (data.left, data.right)]
    if any(p is None for p in pairs):
        return _f(
            Status.PARSE_ERROR,
            "A Robin condition needs both coefficients, not both zero, readable.",
            "boundary_condition_unreadable",
        )
    (al, be), (ar, br_) = pairs  # type: ignore[misc]
    free = {
        q for e in (a2, a1, a0, w, lower, upper, al, be, ar, br_) for q in e.free_symbols if q != x
    }
    if free or any(e.has(sp.zoo, sp.nan) for e in (a2, a1, a0, w)):
        return _f(
            Status.UNSUPPORTED,
            "The eigenfunction expansion takes numbers only (no free parameters in the coefficients, the weight, "
            "the ends or the conditions).",
            "numbers_required",
        )
    if lower.is_real is not True or upper.is_real is not True or not (upper > lower):
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The interval must be real with a < b.",
            "interval_not_ordered",
        )
    red = _reduce(a2, a1, a0, w, x)
    if red is None:
        return _f(
            Status.UNSUPPORTED,
            "Only constant coefficients (a1 = 0) and the Euler form a2 = P x, a1 = P, a0 = Q/x, w = W/x are "
            "read; the operator must also be formally self-adjoint (a1 = a2'). Nothing else is guessed.",
            "unsupported_operator",
        )
    mode, p, q, wc = red
    if (
        p == 0
        or wc.is_real is not True
        or p.is_real is not True
        or q.is_real is not True
        or not wc > 0
    ):
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The leading coefficient must be real and nonzero and the weight positive on the interval.",
            "leading_coefficient_vanishes",
        )
    if mode == "euler" and not lower > 0:
        return _f(
            Status.CONDITIONS_NOT_SATISFIED, "The Euler form needs 0 < a.", "interval_not_ordered"
        )
    t0, t1 = (sp.log(lower), sp.log(upper)) if mode == "euler" else (lower, upper)
    t0, t1 = sp.simplify(t0), sp.simplify(t1)
    ell = sp.simplify(t1 - t0)
    ends: list[End] = []
    for i, (alpha, beta, at) in enumerate(((al, be, lower), (ar, br_, upper))):
        scale = at if mode == "euler" else sp.Integer(1)
        e = _end(alpha, beta, scale, left=(i == 0))
        if e == "numbers":
            return _f(
                Status.UNSUPPORTED, "A Robin condition needs real numbers.", "numbers_required"
            )
        if e == "negative":
            return _f(
                Status.UNSUPPORTED,
                "This Robin condition may give a mode with a nonpositive eigenvalue of -psi''; the "
                "scan here is only for conditions that keep the problem positive (alpha/beta of the right "
                "sign at each end), and no root is guessed.",
                "robin_not_positive",
            )
        if isinstance(e, End):
            ends.append(e)
    left, right = ends
    n_terms = data.terms
    got = _modes(
        left,
        right,
        ell,
        p,
        q,
        wc,
        n_terms
        + (
            1
            if (not left.dirichlet and left.h == 0 and not right.dirichlet and right.h == 0)
            else 0
        ),
    )
    if isinstance(got, str):
        return _f(
            Status.NOT_VERIFIED,
            "The eigenvalue scan did not find all the roots requested.",
            "check_failed",
        )
    modes = got
    tau = sp.Symbol("tau", real=True)

    def tau_of(xx: sp.Expr) -> sp.Expr:
        return (sp.log(xx) - t0) if mode == "euler" else (xx - t0)

    def phi_x(m: Mode) -> sp.Expr:
        return _psi(m.k, tau_of(x), left) / sp.sqrt(m.norm)

    zero = [m for m in modes if abs(complex(sp.N(m.lam, 20))) < 1e-14]
    if zero:
        z = zero[0]
        z_phi = sp.simplify(_psi(z.k, tau_of(x), left))
        cond = f"\\int_{{{to_latex(lower)}}}^{{{to_latex(upper)}}} w(x) f(x) \\left({to_latex(z_phi)}\\right) dx = 0"
        return _f(
            Status.CONDITIONS_NOT_SATISFIED,
            "The eigenvalue 0 occurs: L y = 0 has a nontrivial solution with these conditions, so there is no "
            "Green's function and the series would divide by zero. L u = w f is solvable only for f satisfying "
            f"{cond}, and then not uniquely.",
            "zero_mode",
            rows=[FieldToolRow(label="Zero mode", latex=to_latex(z_phi), condition=cond)],
        )

    # ---- numeric versions in the ORIGINAL variable
    def lam_x(e: sp.Expr, *extra: sp.Symbol) -> Callable[..., Any]:
        fn: Callable[..., Any] = sp.lambdify([x, *extra], e, modules="mpmath")
        return fn

    fa2, fa1, fa0, fw = lam_x(a2), lam_x(a1), lam_x(a0), lam_x(w)
    a, b = _num(lower), _num(upper)
    phis: list[Callable[[Any], Any]] = [lam_x(phi_x(m)) for m in modes]
    lams = [_num(m.lam) for m in modes]
    checks: list[FieldToolCheck] = []

    # (1) each eigenpair in the ODE and both conditions, with the user's coefficients
    worst_ode = worst_bc = mpmath.mpf(0)
    for phi, lam in zip(phis, lams, strict=True):
        budget.check()
        amp = max(abs(phi(a + k / 20 * (b - a))) for k in range(1, 20))
        for fr in FRACTIONS:
            xx = a + fr * (b - a)
            f0, f1, f2 = phi(xx), mpmath.diff(phi, xx, 1), mpmath.diff(phi, xx, 2)
            terms = (
                abs(fa2(xx) * f2) + abs(fa1(xx) * f1) + abs(fa0(xx) * f0) + abs(lam * fw(xx)) * amp
            )
            worst_ode = max(
                worst_ode,
                abs(fa2(xx) * f2 + fa1(xx) * f1 + fa0(xx) * f0 - lam * fw(xx) * f0) / terms,
            )
        for alpha, beta, at, side in ((al, be, a, 1), (ar, br_, b, -1)):
            f0, f1 = phi(at), mpmath.diff(phi, at, 1, direction=side)
            mid = a + (b - a) / 2
            size = max(abs(phi(mid)), abs(mpmath.diff(phi, mid, 1)))
            worst_bc = max(worst_bc, abs(_num(alpha) * f0 + _num(beta) * f1) / size)
    checks.append(
        FieldToolCheck(
            name="each eigenpair satisfies L phi = lambda w phi and both boundary conditions (finite differences "
            f"in x with your coefficients; worst relative errors {mpmath.nstr(worst_ode, 2)}, {mpmath.nstr(worst_bc, 2)})",
            passed=bool(worst_ode <= TOL and worst_bc <= TOL),
        )
    )
    # (2) orthonormality by quadrature
    worst_orth = mpmath.mpf(0)
    for i in range(min(ORTHO_MAX, len(phis))):
        for j in range(i + 1):
            budget.check()
            val = mpmath.quad(
                lambda t, i=i, j=j: fw(t) * phis[i](t) * phis[j](t), [a, b], method="gauss-legendre"
            )
            worst_orth = max(worst_orth, abs(val - (1 if i == j else 0)))
    checks.append(
        FieldToolCheck(
            name=f"the eigenfunctions are orthonormal for the weight (quadrature, first {min(ORTHO_MAX, len(phis))}; "
            f"worst deviation {mpmath.nstr(worst_orth, 2)})",
            passed=bool(worst_orth <= TOL),
        )
    )
    # (3) a scan with no skipped root: the n-th eigenfunction has n - 1 interior zeros (Sturm)
    if any(m.numerical for m in modes):
        ell_f = float(_num(ell))
        sturm = all(
            _zero_crossings(sp.lambdify(tau, _psi(m.k, tau, left), modules="mpmath"), ell_f)
            == m.n - 1
            for m in modes
        )
        checks.append(
            FieldToolCheck(
                name="the n-th eigenfunction has n - 1 interior zeros, so no eigenvalue was skipped (Sturm)",
                passed=bool(sturm),
            )
        )
    # (4) the truncated series against the closed-form Green's function of the boundary_value route
    closed = green_function(
        GreenFunctionInput.model_validate(
            data.model_dump(exclude={"kind", "weight", "terms", "forcing"})
            | {"kind": "boundary_value"}
        ),
        limits,
    )
    gx: Callable[..., Any] | None = None
    below_e = above_e = None
    if closed.status == Status.OK and closed.below_latex and closed.above_latex:
        try:
            below_e, above_e = (
                _read(t, "latex", assumptions, limits)
                for t in (closed.below_latex, closed.above_latex)
            )
            below_e, above_e = (
                e.xreplace(
                    {
                        q: (x if q.name == xn else s_sym)
                        for q in e.free_symbols
                        if q.name in (xn, sn)
                    }
                )
                for e in (below_e, above_e)
            )
            fb, fab = _lambdify(below_e, x, s_sym, [], {}), _lambdify(above_e, x, s_sym, [], {})

            def gx(xv: Any, sv: Any) -> Any:
                return fb(xv, sv) if xv < sv else fab(xv, sv)
        except MinervaMathError:
            gx = None
    first_nonneg = modes[0].n
    series_modes = [(m, phi, lam) for m, phi, lam in zip(modes, phis, lams, strict=True)]
    series_modes = series_modes[:n_terms] if first_nonneg == 1 else series_modes[: n_terms + 1]
    ns = sorted({max(1, n_terms // 4), max(1, n_terms // 2), n_terms})

    def partial(count: int, xv: Any, sv: Any) -> Any:
        keep = series_modes[: count if first_nonneg == 1 else count + 1]
        return sum(phi(xv) * phi(sv) / lam for _m, phi, lam in keep)

    series_note = "no closed form of G was available to compare with"
    if gx is not None:
        errs: list[Any] = []
        scale = mpmath.mpf(0)
        for cnt in ns:
            budget.check()
            worst = mpmath.mpf(0)
            for fx, fs in PAIRS:
                xv, sv = a + fx * (b - a), a + fs * (b - a)
                ref = gx(xv, sv)
                scale = max(scale, abs(ref))
                worst = max(worst, abs(partial(cnt, xv, sv) - ref))
            errs.append(worst)
        decays = len(ns) == 1 or errs[-1] < errs[0] or errs[-1] < mpmath.mpf(10) ** -14
        close = n_terms < 8 or errs[-1] <= mpmath.mpf("0.35") * scale
        checks.append(
            FieldToolCheck(
                name="the truncated series sum phi_n(x) phi_n(s)/lambda_n agrees with the closed-form G at sample "
                f"points and the worst error falls as N grows ({', '.join(f'N={c}: {mpmath.nstr(e, 2)}' for c, e in zip(ns, errs, strict=True))}; "
                "a measurement, not a bound)",
                passed=bool(decays and close),
            )
        )
        series_note = "the series was compared with the closed-form Green's function"
    # ---- the source: b_n exactly, checked by quadrature
    rows: list[FieldToolRow] = []
    n_sym = sp.Symbol("n", integer=True, positive=True)
    bn_exact: list[sp.Expr | None] = []
    u_exact: sp.Expr | None = None
    if forcing is not None:
        t = sp.Symbol("t", real=True)
        f_t = forcing.subs(x, sp.exp(t)) if mode == "euler" else forcing.subs(x, t)
        worst_b = mpmath.mpf(0)
        for m, phi, lam in zip(modes, phis, lams, strict=True):
            budget.check()
            integrand = wc * f_t * _psi(m.k, t - t0, left) / sp.sqrt(m.norm)
            exact: sp.Expr | None = None
            if not m.numerical:
                try:
                    with stop_at(deadline):
                        val = sp.integrate(integrand, (t, t0, t1))
                    if not val.has(sp.Integral):
                        exact = sp.simplify(val / m.lam)
                except (TimeUp, NotImplementedError, ValueError, RecursionError, TypeError):
                    exact = None
            bn_exact.append(exact)
            q_x = mpmath.quad(
                lambda xv, phi=phi: fw(xv) * lam_x(forcing)(xv) * phi(xv),
                [a, b],
                method="gauss-legendre",
            )
            ref = q_x / lam
            claimed = _num(exact) if exact is not None else ref
            worst_b = max(
                worst_b,
                abs(claimed - ref) / max(abs(ref), mpmath.mpf(10) ** -20)
                if abs(ref) > 1e-20
                else abs(claimed - ref),
            )
        checks.append(
            FieldToolCheck(
                name="each b_n = <f, phi_n>_w / lambda_n agrees with quadrature of the original integral in x "
                f"(worst relative error {mpmath.nstr(worst_b, 2)})",
                passed=bool(worst_b <= TOL),
            )
        )
        # the exact solution, only if it is an exact zero of L u - w f and of both conditions
        if closed.status == Status.OK and below_e is not None and above_e is not None:
            try:
                with stop_at(deadline):
                    wf = sp.simplify(w * forcing).xreplace({x: s_sym})
                    u_try = sp.simplify(
                        sp.integrate(above_e * wf, (s_sym, lower, x))
                        + sp.integrate(below_e * wf, (s_sym, x, upper))
                    )
                    resid = sp.simplify(
                        a2 * sp.diff(u_try, x, 2)
                        + a1 * sp.diff(u_try, x)
                        + a0 * u_try
                        - w * forcing
                    )
                    cond_l = sp.simplify(
                        al * u_try.subs(x, lower) + be * sp.diff(u_try, x).subs(x, lower)
                    )
                    cond_r = sp.simplify(
                        ar * u_try.subs(x, upper) + br_ * sp.diff(u_try, x).subs(x, upper)
                    )
                if resid == 0 and cond_l == 0 and cond_r == 0 and not u_try.has(sp.Integral):
                    u_exact = u_try
            except (TimeUp, NotImplementedError, ValueError, RecursionError, TypeError):
                u_exact = None
        if gx is not None or u_exact is not None:
            fu = lam_x(forcing)
            ref_fn: Callable[[Any], Any]
            if u_exact is not None:
                ref_fn = lam_x(u_exact)
            else:
                g_local: Callable[..., Any] = gx if gx is not None else _no_green

                def ref_fn(xv: Any) -> Any:
                    return mpmath.quad(
                        lambda sv: g_local(xv, sv) * fw(sv) * fu(sv),
                        [a, xv, b],
                        method="gauss-legendre",
                    )

            eu: list[Any] = []
            su = mpmath.mpf(0)
            for cnt in ns:
                budget.check()
                worst = mpmath.mpf(0)
                for fr in FRACTIONS:
                    xv = a + fr * (b - a)
                    ref = ref_fn(xv)
                    su = max(su, abs(ref))
                    keep = series_modes[: cnt if first_nonneg == 1 else cnt + 1]
                    val = sum(
                        mpmath.quad(
                            lambda sv, phi=phi: fw(sv) * fu(sv) * phi(sv),
                            [a, b],
                            method="gauss-legendre",
                        )
                        / lam
                        * phi(xv)
                        for _m, phi, lam in keep
                    )
                    worst = max(worst, abs(val - ref))
                eu.append(worst)
            checks.append(
                FieldToolCheck(
                    name="the partial sums u_N = sum b_n phi_n agree with the solution of L u = w f "
                    + (
                        "(the exact u)"
                        if u_exact is not None
                        else "(quadrature of the closed-form G against w f)"
                    )
                    + f" and the error falls as N grows ({', '.join(f'N={c}: {mpmath.nstr(e, 2)}' for c, e in zip(ns, eu, strict=True))}; a measurement)",
                    passed=bool(
                        (len(ns) == 1 or eu[-1] < eu[0] or eu[-1] < mpmath.mpf(10) ** -14)
                        and (n_terms < 8 or eu[-1] <= mpmath.mpf("0.35") * su)
                    ),
                )
            )
    if not all(c.passed for c in checks):
        return _f(
            Status.NOT_VERIFIED,
            "The expansion failed an independent check, so nothing is shown: "
            + "; ".join(c.name for c in checks if not c.passed)[:300],
            "check_failed",
            checks=checks,
        )
    # ---- rows
    closed_forms = not any(m.numerical for m in modes)
    kind_word = (
        "closed form" if closed_forms else "numerical (roots of the transcendental equation)"
    )
    if closed_forms:
        m0 = modes[0]
        n_expr = sp.Symbol("n", integer=True)
        shift = 0 if first_nonneg == 0 else 1
        if (left.dirichlet and right.dirichlet) or (not left.dirichlet and not right.dirichlet):
            kn = n_expr * sp.pi / ell
        else:
            kn = (n_expr - sp.Rational(1, 2)) * sp.pi / ell
        lam_sym = sp.simplify((q - p * kn**2) / wc)
        norm_sym = sp.simplify(wc * ell / 2)
        phi_sym = _psi(kn, tau_of(x), left) / sp.sqrt(norm_sym)
        rows.append(
            FieldToolRow(
                label=f"Eigenvalues \\lambda_n ({kind_word})",
                latex=to_latex(sp.Eq(sp.Symbol("lambda_n"), lam_sym)),
                condition=f"n = {m0.n}, 2, ..." if not shift else "n = 1, 2, ...",
            )
        )
        rows.append(
            FieldToolRow(label="Normalised eigenfunctions \\varphi_n(x)", latex=to_latex(phi_sym))
        )
        if first_nonneg == 0:
            rows.append(
                FieldToolRow(
                    label="n = 0 mode",
                    latex=f"\\lambda_0 = {to_latex(modes[0].lam)},\\quad \\varphi_0 = {to_latex(phi_x(modes[0]))}",
                )
            )
    else:
        kk, tt = sp.Symbol("k"), sp.Symbol("\\tau")
        psi_k = _psi(kk, tt, left)
        dpsi = sp.diff(psi_k, tt)
        eq_expr = psi_k.subs(tt, ell) if right.dirichlet else (dpsi + right.h * psi_k).subs(tt, ell)
        eq = to_latex(sp.simplify(eq_expr)) + " = 0"
        rows.append(
            FieldToolRow(
                label="Eigenvalue equation (k > 0, \\lambda = (Q - P k^2)/W; \\tau = "
                + ("\\ln x - \\ln a" if mode == "euler" else "x - a")
                + ")",
                latex=eq,
            )
        )
        rows.append(
            FieldToolRow(
                label=f"Eigenvalues \\lambda_1..\\lambda_{n_terms} (numerical)",
                latex=",\\ ".join(mpmath.nstr(v, 12) for v in lams[:n_terms]),
            )
        )
    start = "n=0" if first_nonneg == 0 else "n=1"
    rows.append(
        FieldToolRow(
            label="Green's function (series), \\, L_x G = \\delta(x - s)",
            latex=f"G(x, s) = \\sum_{{{start}}}^{{{n_terms}}} \\frac{{\\varphi_n(x)\\varphi_n(s)}}{{\\lambda_n}}",
        )
    )
    if closed.status == Status.OK:
        rows.append(
            FieldToolRow(label="Closed-form G(x, s) for x < s", latex=closed.below_latex or "")
        )
        rows.append(
            FieldToolRow(label="Closed-form G(x, s) for x > s", latex=closed.above_latex or "")
        )
    if forcing is not None:
        exacts = [e for e in bn_exact if e is not None]
        formula: sp.Expr | None = None
        if closed_forms and len(exacts) == len(modes) and modes[0].n == 1:
            try:
                tt2 = sp.Symbol("t", real=True)
                f_t2 = forcing.subs(x, sp.exp(tt2)) if mode == "euler" else forcing.subs(x, tt2)
                kn2 = (
                    (n_sym * sp.pi / ell)
                    if left.dirichlet == right.dirichlet
                    else ((n_sym - sp.Rational(1, 2)) * sp.pi / ell)
                )
                nrm = sp.simplify(wc * ell / 2)
                with stop_at(deadline):
                    val = sp.integrate(
                        wc * f_t2 * _psi(kn2, tt2 - t0, left) / sp.sqrt(nrm), (tt2, t0, t1)
                    )
                    cand = sp.simplify(val / sp.simplify((q - p * kn2**2) / wc))
                if not cand.has(sp.Integral) and all(
                    sp.simplify(cand.subs(n_sym, m.n) - e) == 0
                    for m, e in zip(modes, bn_exact, strict=True)
                    if e is not None
                ):
                    formula = cand
            except (TimeUp, NotImplementedError, ValueError, RecursionError, TypeError):
                formula = None
        if formula is not None:
            rows.append(
                FieldToolRow(
                    label="Coefficients b_n = \\langle f, \\varphi_n\\rangle_w / \\lambda_n (exact)",
                    latex=to_latex(sp.Eq(sp.Symbol("b_n"), formula)),
                )
            )
        else:
            vals = [
                to_latex(e) if e is not None else mpmath.nstr(_num(sp.Float(0)), 3)
                for e in bn_exact[:6]
            ]
            rows.append(
                FieldToolRow(
                    label="Coefficients b_n"
                    + (" (exact, first six)" if closed_forms else " (numerical, first six)"),
                    latex=",\\ ".join(vals)
                    if closed_forms
                    else ",\\ ".join(
                        mpmath.nstr(
                            mpmath.quad(
                                lambda xv, phi=phi: fw(xv) * lam_x(forcing)(xv) * phi(xv),
                                [a, b],
                                method="gauss-legendre",
                            )
                            / lam,
                            12,
                        )
                        for phi, lam in list(zip(phis, lams, strict=True))[:6]
                    ),
                )
            )
        rows.append(
            FieldToolRow(
                label="Solution of L u = w f (series)",
                latex=f"u(x) = \\sum_{{{start}}}^{{{n_terms}}} b_n \\varphi_n(x)",
            )
        )
        if u_exact is not None:
            rows.append(
                FieldToolRow(
                    label="u(x) in closed form (L u - w f and both conditions are exact zeros)",
                    latex=to_latex(u_exact),
                )
            )
    notes = [
        "Convention: L phi = lambda w phi with phi_n orthonormal for the weight, L_x G = delta(x - s), "
        "so G = sum phi_n(x) phi_n(s) / lambda_n and L u = w f has u = int G w f ds.",
        f"{n_terms} terms: your truncation; the error against the closed form is a measurement on sampled points, never a bound.",
        "Checked numerically (evidence, not a proof): " + series_note + ".",
        "Reduced to constant coefficients by t = ln x (Euler form)."
        if mode == "euler"
        else "Constant coefficients.",
    ]
    if not closed_forms:
        notes.append(
            "The eigenvalues come from numerical roots (30 digits); a scan with no skipped root was checked by zero counts."
        )
    from .green import GreenFunctionResult

    return GreenFunctionResult(
        status=Status.OK,
        message="The eigenfunction expansion passed the independent numerical checks (checked numerically, not proved).",
        rows=rows,
        checks=list(checks),
        conditions=notes,
        self_adjoint=True,
        below_latex=closed.below_latex if closed.status == Status.OK else None,
        above_latex=closed.above_latex if closed.status == Status.OK else None,
    )
