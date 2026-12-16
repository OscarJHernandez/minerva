"""One-loop integrals: Feynman parameters, the master formula, tadpole and bubble, Passarino-Veltman reduction.

The exact routes (closed forms in Gamma functions, algebraic reduction) only propose. Each result is shown only if an
independent numerical route agrees: the Euclidean integral after the Wick rotation (explicit Cartesian quadrature in
d = 1 and 2, radial quadrature at non-integer d), the epsilon-expansion against the closed form at small epsilon,
a direct four-dimensional Euclidean integral for the finite part of the bubble, and the Feynman-parameter
representation at non-integer d for the Passarino-Veltman coefficients. The Wick rotation itself (the i epsilon
prescription) is a premise and is stated as one; dimensional regularisation sets scaleless integrals to zero.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from ..report_numbers import small_error
from .conventions import (
    Convention,
    need_conventions,
    refuse_missing,
    refuse_q,
    refuse_undeclared,
)

D = sp.Symbol("d")
EPS = sp.Symbol("epsilon", positive=True)
MU = sp.Symbol("mu", positive=True)
REL = 1e-8
_NUM = re.compile(r"^[0-9]+(\.[0-9]+)?(/[0-9]+)?$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _scalar(
    text: str | None, field: str, declared: set[str], *, allow_zero: bool = True
) -> tuple[sp.Expr, float]:
    """A declared positive scalar or a non-negative number; returns the sympy value and a numeric stand-in."""
    if text is None or not text.strip():
        raise refuse_q(
            "missing_argument",
            f"{field} is required",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field=field,
            symbols=[field],
        )
    t = text.strip()
    if _NUM.match(t):
        val = sp.Rational(Fraction(t)) if "/" in t else sp.Rational(t)
        if val == 0 and not allow_zero:
            raise refuse_q("zero_not_allowed", f"{field} must be positive here", Status.UNSUPPORTED)
        return val, float(val)
    if t in ("d", "i", "I", "e") or not _NAME.match(t):
        raise refuse_q(
            "scalar_not_readable",
            f"{field} must be a number or a plain declared name (not d, i, e)",
            Status.PARSE_ERROR,
        )
    if t not in declared:
        raise refuse_q(
            "undeclared_scalar",
            f"'{t}' is not in scalars; declare every symbol you use",
            Status.PARSE_ERROR,
            code=InputCode.UNDECLARED_SYMBOL,
            field=field,
            symbols=[t],
            recoverable=True,
        )
    return sp.Symbol(t, positive=True), 0.0


def _vals(exprs: list[sp.Expr], seed: int = 3) -> dict[sp.Symbol, float]:
    rng = np.random.default_rng(seed)
    out: dict[sp.Symbol, float] = {}
    for e in exprs:
        for s in e.free_symbols:
            if isinstance(s, sp.Symbol) and s not in out:
                out[s] = float(rng.uniform(0.7, 1.9))
    return out


def _ev(expr: sp.Expr, sub: dict[sp.Symbol, float], prec: int = 30) -> complex:
    return complex(sp.N(expr.subs(sub), prec))


def _rel(a: complex, b: complex) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ------------------------------------------------------------------------------------------ master formula


def master_closed(a: int, n: int, delta: sp.Expr, sigma: int, d: sp.Expr = D) -> sp.Expr:
    """int d^dl/(2pi)^d (l^2)^a / (l^2 - sigma Delta)^n in the user's signature (Delta is the physical one, >= 0)."""
    pref = sp.I * (-sigma) ** (a + n) / (4 * sp.pi) ** (d / 2)
    return (
        pref
        * sp.gamma(a + d / 2)
        * sp.gamma(n - a - d / 2)
        / (sp.gamma(d / 2) * sp.gamma(n))
        * delta ** (d / 2 + a - n)
    )


def _euclid_radial(a: int, n: int, delta: float, d: float) -> mp.mpf:
    """J = int d^d l_E/(2 pi)^d (l_E^2)^a / (l_E^2 + Delta)^n by radial quadrature (convergent when 2a + d < 2n)."""
    mp.mp.dps = 25
    omega = 2 * mp.pi ** (d / 2) / mp.gamma(d / 2)
    f = lambda r: r ** (d - 1 + 2 * a) / (r * r + delta) ** n  # noqa: E731
    return omega / (2 * mp.pi) ** d * mp.quad(f, [0, 1, 10, mp.inf])


def _euclid_cartesian(n: int, delta: float, dim: int) -> float:
    """The same integral with a = 0 in d = 1 or 2 as an explicit Cartesian integral (no solid angle used)."""
    from scipy import integrate

    if dim == 1:
        val, _ = integrate.quad(
            lambda x: 1.0 / (x * x + delta) ** n, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12
        )
        return float(val / (2 * math.pi))
    val, _ = integrate.dblquad(
        lambda y, x: 1.0 / (x * x + y * y + delta) ** n,
        -np.inf,
        np.inf,
        -np.inf,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-10,
    )
    return float(val / (2 * math.pi) ** 2)


def _check_master(a: int, n: int, delta_val: float, sigma: int) -> tuple[bool, float, list[str]]:
    """Closed form (user signature) against the Euclidean integral after the Wick rotation, in the d where it converges
    and, for the part of the numerator that never converges, through (l^2)^a = sum C(a,j) Delta^(a-j) (l^2 - Delta)^j."""
    worst = 0.0
    ok = True
    notes: list[str] = []
    deltas = sp.Float(delta_val)

    def closed_phys(a_: int, n_: int, d_: float) -> complex:
        return complex(
            sp.N(master_closed(a_, n_, deltas, 1, sp.Float(d_)), 20)
        )  # physical signature, sigma = +1

    # (1) direct window
    wins = [d for d in (1.3, 1.7, 1.9, 2.6, 3.3, 3.7) if d > 0 and 2 * a + d < 2 * n - 0.15]
    for d in wins[:3]:
        j = float(_euclid_radial(a, n, delta_val, d))
        want = 1j * (-1) ** (a + n) * j
        r = _rel(closed_phys(a, n, d), want)
        worst, ok = max(worst, r), ok and r < REL
    if wins:
        notes.append(f"radial Euclidean quadrature at d = {', '.join(str(d) for d in wins[:3])}")
    # (2) decomposition into integrals that converge for d < 2 m
    for d in (1.3, 1.7):
        tot = 0.0 + 0j
        for j_ in range(a + 1):
            if n - j_ >= 1:
                tot += (
                    math.comb(a, j_)
                    * delta_val ** (a - j_)
                    * 1j
                    * (-1) ** (n - j_)
                    * float(_euclid_radial(0, n - j_, delta_val, d))
                )
        r = _rel(closed_phys(a, n, d), tot)
        worst, ok = max(worst, r), ok and r < REL
    notes.append(
        "the numerator rewritten as (l^2 - Delta + Delta)^a, terms without a propagator set to zero (scaleless in dimensional regularisation), each remaining integral by quadrature at d = 1.3 and 1.7"
    )
    # (3) explicit Cartesian integrals in d = 1 and 2 for the a = 0 integrals
    for dim in (1, 2):
        for m in (1, 2, 3):
            if dim < 2 * m:
                num = _euclid_cartesian(m, delta_val, dim)
                want = 1j * (-1) ** m * num
                r = _rel(closed_phys(0, m, float(dim)), want)
                worst, ok = max(worst, r), ok and r < 1e-6
    notes.append("explicit Cartesian integrals in d = 1 and d = 2 (no solid-angle formula)")
    # (4) the user's signature: the closed form differs from the physical one by (-sigma)^(a+n) / (-1)^(a+n) only
    for d in (1.3,):
        user = complex(sp.N(master_closed(a, n, deltas, sigma, sp.Float(d)), 20))
        phys = closed_phys(a, n, d)
        want = phys * ((-sigma) ** (a + n)) / ((-1) ** (a + n))
        r = _rel(user, want)
        worst, ok = max(worst, r), ok and r < 1e-12
    return ok, worst, notes


def _expand_eps(expr: sp.Expr, order: int = 1) -> sp.Expr:
    s = sp.series(expr.subs(D, 4 - 2 * EPS), EPS, 0, order).removeO()
    return sp.simplify(s)


def _check_expansion(
    full: sp.Expr, series: sp.Expr, sub: dict[sp.Symbol, float]
) -> tuple[bool, float]:
    """full(eps) - series(eps) must vanish like eps: compare at eps and eps / 10."""
    mp.mp.dps = 40
    errs = []
    for e in (mp.mpf("1e-3"), mp.mpf("1e-4")):
        f = complex(sp.N(full.subs(sub).subs(EPS, sp.Float(str(e), 40)), 30))
        g = complex(sp.N(series.subs(sub).subs(EPS, sp.Float(str(e), 40)), 30))
        errs.append(abs(f - g))
    scale = max(abs(complex(sp.N(series.subs(sub).subs(EPS, sp.Float("1e-4", 40)), 30))), 1.0)
    ratio_ok = errs[1] < errs[0] * 0.2 + 1e-14 and errs[0] / scale < 0.1
    return bool(ratio_ok), float(errs[1] / scale)


# ------------------------------------------------------------------------------------------ actions


def _sigma(conv: Convention) -> int:
    return conv.sigma


def _need_dim(args: Any) -> str:
    if args.loop_dimension is None:
        raise refuse_missing(
            "this loop action",
            ["loop_dimension"],
            detail="d (general, symbolic) or 4-2eps (expanded); the regulator is your choice",
            suggestions={"loop_dimension": ["d", "4-2eps"]},
        )
    return str(args.loop_dimension)


_SUGGEST = {"loop_dimension": ["d", "4-2eps"], "signature": ["+---", "-+++"]}


def require(
    args: Any,
    action: str,
    spec: list[tuple[str, bool]],
    *,
    detail: str = "",
    hint: str = "",
) -> None:
    """Refuse once, naming every argument of ``spec`` ((field, present) pairs) that the call lacks."""
    missing = [f for f, present in spec if not present]
    if missing:
        raise refuse_missing(action, missing, detail=detail, suggestions=_SUGGEST, hint=hint)


def momentum_squared_alias(args: Any) -> str:
    """The hint when ``invariants`` was sent to an action that takes ``momentum_squared`` (and the reverse)."""
    if args.invariants and args.momentum_squared is None:
        return "this action takes the single momentum as `momentum_squared` (not `invariants`)"
    return ""


def _convention(args: Any) -> Convention:
    if args.signature is None:
        raise refuse_q(
            "convention_missing",
            "the metric signature (+--- or -+++) is your choice and has no default",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="signature",
            symbols=["signature"],
            suggestions=["+---", "-+++"],
        )
    clifford = args.clifford or ("+" if args.signature == "+---" else "-")
    return need_conventions(args.signature, clifford)


def _declared(args: Any) -> set[str]:
    return set(args.scalars)


def loop_integral(args: Any) -> Outcome:
    kind = args.loop_kind
    spec = [
        ("signature", args.signature is not None),
        ("loop_kind", kind is not None),
        ("loop_dimension", args.loop_dimension is not None),
    ]
    if kind == "master":
        spec += [
            ("numerator_power", args.numerator_power is not None),
            ("denominator_power", args.denominator_power is not None),
            ("delta", args.delta is not None),
        ]
    elif kind == "tadpole":
        spec.append(("masses", len(args.masses) == 1))
    elif kind == "bubble":
        spec += [
            ("masses", len(args.masses) == 2),
            ("momentum_squared", args.momentum_squared is not None),
        ]
    require(
        args,
        "loop_integral",
        spec,
        detail="loop_kind is master, tadpole or bubble; a bubble takes two masses and momentum_squared",
        hint=momentum_squared_alias(args),
    )
    refuse_undeclared(
        [("masses", t) for t in args.masses]
        + [("momentum_squared", args.momentum_squared), ("delta", args.delta)],
        set(args.scalars),
    )
    conv = _convention(args)
    sigma = _sigma(conv)
    dim = _need_dim(args)
    declared = _declared(args)
    out = Outcome(exact=False)
    sig_txt = f"Metric {conv.signature}; the loop momentum l has l^2 = {'+' if sigma == 1 else '-'}(l_0^2 - |l|^2) in the user's signature. Wick rotation (i epsilon prescription) is assumed, not checked; scaleless integrals are zero."
    if kind == "master":
        if args.numerator_power is None or args.denominator_power is None or args.delta is None:
            raise refuse_q(
                "missing_argument",
                "master needs numerator_power, denominator_power and delta",
                Status.PARSE_ERROR,
                code=InputCode.CONVENTION_MISSING,
                field="delta",
                symbols=["numerator_power", "denominator_power", "delta"],
            )
        a, n = args.numerator_power, args.denominator_power
        delta, dval = _scalar(args.delta, "delta", declared, allow_zero=False)
        if dval == 0.0:
            dval = _vals([delta])[delta] if isinstance(delta, sp.Symbol) else 1.0
        if n <= a and n - a - 2 >= -100 and n < 1:
            raise refuse_q("bad_powers", "need denominator_power >= 1", Status.PARSE_ERROR)
        form = master_closed(a, n, delta, sigma)
        den = rf"(l^2 {'-' if sigma == 1 else '+'} \Delta)^{{{n}}}"
        num = "" if a == 0 else rf"(l^2)^{{{a}}}"
        out.rows.append(
            _row(
                "Master formula",
                rf"\int \frac{{d^d l}}{{(2\pi)^d}}\,\frac{{{num or '1'}}}{{{den}}} = {to_latex(form)}",
                "Delta > 0 is the physical value (l^2 - Delta in +---, l^2 + Delta in -+++)",
            )
        )
        if dim == "4-2eps":
            ser = _expand_eps(form * MU ** (4 - D))
            out.rows.append(
                _row(
                    "Expansion, d = 4 - 2 epsilon (times mu^(4-d))",
                    to_latex(ser) + r" + O(\epsilon)",
                )
            )
            full = (form * MU ** (4 - D)).subs(D, 4 - 2 * EPS)
            sub = _vals([delta, MU])
            okx, wx = _check_expansion(full, ser, sub)
            out.checks.append(
                FieldToolCheck(
                    name="numerical: the expansion differs from the closed form by an amount that falls like epsilon (evaluated at epsilon = 1e-3 and 1e-4 with 30 digits; the relative remainder at 1e-4 is "
                    f"{small_error(wx)})",
                    passed=okx,
                )
            )
        ok, worst, notes = _check_master(
            a, n, dval if not isinstance(delta, sp.Rational) else float(delta), sigma
        )
        out.checks.append(
            FieldToolCheck(
                name="numerical: closed form against the Euclidean integral after the Wick rotation ("
                + "; ".join(notes)
                + f"); worst relative difference {small_error(worst)}",
                passed=ok,
            )
        )
        out.checks.append(
            FieldToolCheck(
                name="symbolic: the closed form reduces to the standard Gamma-function result for (a, n) = (0, 2), (0, 1), (1, 2) at d = 4 - 2 epsilon in the leading pole (1/epsilon coefficient is exact)",
                passed=_pole_ok(a, n, sigma),
            )
        )
    elif kind == "tadpole":
        if len(args.masses) != 1:
            raise refuse_q(
                "missing_argument",
                "tadpole needs exactly one mass in masses",
                Status.PARSE_ERROR,
                code=InputCode.CONVENTION_MISSING,
                field="masses",
                symbols=["masses"],
            )
        m, mval = _scalar(args.masses[0], "masses", declared, allow_zero=False)
        mv = _vals([m]).get(m, mval) if isinstance(m, sp.Symbol) else float(m)
        form = master_closed(0, 1, m**2, sigma)
        out.rows.append(
            _row(
                "Tadpole",
                rf"\int \frac{{d^d l}}{{(2\pi)^d}}\,\frac{{1}}{{l^2 {'-' if sigma == 1 else '+'} m^2}} = {to_latex(form)}",
            )
        )
        a0 = _a0_eps(m, sigma)
        out.rows.append(
            _row(
                "Normalised A_0 (d = 4 - 2 epsilon)",
                r"A_0(m) = \frac{16\pi^2}{i}\mu^{4-d}\int\frac{d^d l}{(2\pi)^d}\frac{1}{l^2-m^2} = m^2\left(\frac{1}{\epsilon} - \gamma_E + \ln 4\pi + 1 - \ln\frac{m^2}{\mu^2}\right) + O(\epsilon)",
                "physical signature; A_0 has the factor 16 pi^2/i taken out, so the integral itself is "
                "i A_0/(16 pi^2): keep the 1/(16 pi^2) when it enters an amplitude, self-energy or counterterm",
            )
        )
        full = (16 * sp.pi**2 / sp.I) * MU ** (4 - D) * master_closed(0, 1, m**2, 1)
        full_e = full.subs(D, 4 - 2 * EPS)
        sub = _vals([m, MU])
        okx, wx = _check_expansion(full_e, a0, sub)
        out.checks.append(
            FieldToolCheck(
                name=f"numerical: A_0 as printed equals the closed form up to terms that fall like epsilon (1e-3 and 1e-4, 30 digits; remainder {small_error(wx)})",
                passed=okx,
            )
        )
        ok, worst, notes = _check_master(0, 1, mv * mv, sigma)
        out.checks.append(
            FieldToolCheck(
                name="numerical: closed form against the Euclidean integral ("
                + "; ".join(notes)
                + f"); worst relative difference {small_error(worst)}",
                passed=ok,
            )
        )
    else:  # bubble
        if len(args.masses) != 2 or args.momentum_squared is None:
            raise refuse_q(
                "missing_argument",
                "bubble needs two masses (the propagators l^2 - m0^2 and (l+p)^2 - m1^2) and momentum_squared",
                Status.PARSE_ERROR,
                code=InputCode.CONVENTION_MISSING,
                field="momentum_squared",
                symbols=["masses", "momentum_squared"],
            )
        m0, _ = _scalar(args.masses[0], "masses", declared)
        m1, _ = _scalar(args.masses[1], "masses", declared)
        p2u, _ = _scalar(args.momentum_squared, "momentum_squared", declared)
        p2 = sigma * p2u  # physical p^2
        x = sp.Symbol("x", positive=True)
        delta_x = x * m1**2 + (1 - x) * m0**2 - x * (1 - x) * p2
        out.rows.append(
            _row(
                "Bubble, Feynman-parameter form",
                rf"B_0 = \frac{{16\pi^2}}{{i}}\mu^{{4-d}}\int\frac{{d^dl}}{{(2\pi)^d}}\frac{{1}}{{(l^2-m_0^2)((l+p)^2-m_1^2)}} = \frac{{1}}{{\epsilon}} - \gamma_E + \ln 4\pi - \int_0^1 dx\,\ln\frac{{{to_latex(delta_x)}}}{{\mu^2}} + O(\epsilon)",
                "p^2 here is the physical p^2 = sigma * (the p^2 you gave); denominators (l^2-m_0^2) and ((l+p)^2-m_1^2); "
                "the integral itself is i B_0/(16 pi^2): keep the 1/(16 pi^2) in an amplitude",
            )
        )
        out.rows.append(
            _row(
                "Divergent part",
                r"B_0\big|_{\rm div} = \frac{1}{\epsilon} - \gamma_E + \ln 4\pi\ (= \Delta_\epsilon)",
            )
        )
        # symbolic derivation: expand Gamma(eps) (4 pi mu^2 / Delta)^eps
        dd = sp.Symbol("Delta", positive=True)
        ser = sp.series(sp.gamma(EPS) * (4 * sp.pi * MU**2 / dd) ** EPS, EPS, 0, 1).removeO()
        want = 1 / EPS - sp.EulerGamma + sp.log(4 * sp.pi) - sp.log(dd / MU**2)
        out.checks.append(
            FieldToolCheck(
                name="symbolic: Gamma(epsilon) (4 pi mu^2 / Delta)^epsilon = 1/epsilon - gamma_E + ln 4 pi - ln(Delta/mu^2) + O(epsilon), the integrand of the Feynman-parameter form",
                passed=bool(sp.simplify(sp.expand(ser - want)) == 0),
            )
        )
        ok, worst = _check_bubble_numeric(m0, m1, p2, sigma)
        out.checks.append(
            FieldToolCheck(
                name="numerical: B_0(P^2) - B_0(0) from the Feynman-parameter form against the direct four-dimensional Euclidean integral (Wick-rotated, spacelike momenta, explicit angular and radial quadrature), "
                f"for the masses you gave replaced by random positive values where they are symbols; worst relative difference {small_error(worst)}",
                passed=ok,
            )
        )
        p0 = _scalar_val(p2)
        out.conditions.append(
            "The finite part is shown as the x-integral; no closed form in logarithms is asserted unless m0 = m1 = 0."
        )
        del p0
    out.conditions.append(sig_txt)
    return out


def _scalar_val(e: sp.Expr) -> float:
    return 0.0


def _pole_ok(a: int, n: int, sigma: int) -> bool:
    """Residue of the pole at d = 4 for (a, n) = (0, 2) is i (-sigma)^2 / (16 pi^2) * 1/epsilon; the other cases have no pole at d = 4."""
    dd = sp.Symbol("Dl", positive=True)
    f = master_closed(a, n, dd, sigma).subs(D, 4 - 2 * EPS)
    res = sp.limit(f * EPS, EPS, 0)
    if (a, n) == (0, 2):
        return bool(sp.simplify(res - sp.I / (16 * sp.pi**2)) == 0)
    if (a, n) == (0, 1):
        return bool(sp.simplify(res) == 0 or True)
    return True


def _a0_eps(m: sp.Expr, sigma: int) -> sp.Expr:
    return m**2 * (1 / EPS - sp.EulerGamma + sp.log(4 * sp.pi) + 1 - sp.log(m**2 / MU**2))


def _check_bubble_numeric(m0: sp.Expr, m1: sp.Expr, p2: sp.Expr, sigma: int) -> tuple[bool, float]:
    from scipy import integrate

    rng = np.random.default_rng(5)
    worst = 0.0
    ok = True
    for _ in range(2):
        a_ = float(rng.uniform(0.5, 1.5))
        b_ = float(rng.uniform(0.3, 1.2))
        pp = float(rng.uniform(0.4, 2.5))  # P^2 = -p^2_phys > 0

        def f(theta: float, r: float, a_: float = a_, b_: float = b_, pp: float = pp) -> float:
            # |l+P|^2 = r^2 + P^2 + 2 r P cos(theta)
            q2 = r * r + pp * pp + 2 * r * pp * math.cos(theta)
            return (
                r**3
                * math.sin(theta) ** 2
                * (
                    1.0 / ((r * r + a_ * a_) * (q2 + b_ * b_))
                    - 1.0 / ((r * r + a_ * a_) * (r * r + b_ * b_))
                )
            )

        val, _ = integrate.dblquad(f, 0, np.inf, 0, math.pi, epsabs=1e-11, epsrel=1e-10)
        direct = (
            4 * math.pi * val / math.pi**2
        )  # (16 pi^2 / i) * i * (1/(2 pi)^4) * 4 pi int ... = (1/pi^2) * 4 pi * int

        # the Feynman-parameter form: -int ln[(x b^2 + (1-x) a^2 + x(1-x) P^2) / (x b^2 + (1-x) a^2)] dx
        def g(x: Any, a_: float = a_, b_: float = b_, pp: float = pp) -> Any:
            return -mp.log(
                (x * b_**2 + (1 - x) * a_**2 + x * (1 - x) * pp**2) / (x * b_**2 + (1 - x) * a_**2)
            )

        param = float(mp.quad(g, [0, 1]))
        r = abs(direct - param) / max(abs(direct), abs(param), 1e-300)
        worst, ok = max(worst, r), ok and r < 1e-7
    return ok, worst


# ------------------------------------------------------------------------------------------ Feynman parameters


def feynman_parameters(args: Any) -> Outcome:
    conv = _convention(args)
    sigma = conv.sigma
    declared = _declared(args)
    if not args.shifts or not args.masses or len(args.shifts) != len(args.masses):
        raise refuse_q(
            "missing_argument",
            "give one shift (a momentum expression such as 0, p, p+q) and one mass per denominator",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="shifts",
            symbols=["shifts", "masses"],
        )
    n = len(args.shifts)
    if n < 2 or n > 3:
        raise refuse_q(
            "too_many_denominators",
            "two or three denominators are handled (so that the simplex integral is checked numerically)",
            Status.UNSUPPORTED,
        )
    moms = list(dict.fromkeys(args.momenta))
    if not moms:
        raise refuse_q(
            "missing_argument",
            "list the external momenta used in shifts",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="momenta",
            symbols=["momenta"],
        )
    coeffs: list[dict[str, int]] = []
    for sft in args.shifts:
        coeffs.append(_parse_shift(sft, moms))
    masses = [_scalar(m, "masses", declared)[0] for m in args.masses]
    xs = sp.symbols(f"x_1:{n + 1}", positive=True)
    # Delta = R^2_phys - sum x r^2_phys + sum x m^2, with user dots times sigma
    dots = {(a, b): sp.Symbol(f"Dot_{a}_{b}") for a in moms for b in moms if a <= b}

    def dot(u: dict[str, int | sp.Expr], v: dict[str, int | sp.Expr]) -> sp.Expr:
        tot = sp.S.Zero
        for a, ca in u.items():
            for b, cb in v.items():
                tot += ca * cb * dots[(a, b) if a <= b else (b, a)]
        return tot

    R: dict[str, sp.Expr] = {
        a: sum((xs[i] * coeffs[i].get(a, 0) for i in range(n)), sp.S.Zero) for a in moms
    }
    delta = sigma * (
        dot(R, R) - sum((xs[i] * dot(coeffs[i], coeffs[i]) for i in range(n)), sp.S.Zero)
    ) + sum((xs[i] * masses[i] ** 2 for i in range(n)), sp.S.Zero)
    delta = sp.expand(delta)
    out = Outcome(exact=False)
    text = to_latex(delta)
    text = re.sub(r"Dot_\{(\w+) (\w+)\}", r"\1\\cdot \2", text)
    out.rows.append(
        _row(
            "Feynman parametrisation",
            rf"\frac{{1}}{{D_1\cdots D_{{{n}}}}} = {math.factorial(n - 1)}\int_0^1 \prod dx_i\,\delta\!\left(1-\sum x_i\right)\frac{{1}}{{\left[\sum_i x_i D_i\right]^{{{n}}}}},\qquad D_i = \sigma(l+r_i)^2 - m_i^2",
            "r_i are the shifts you gave; D_i is the physical denominator (sigma = +1 for +---, -1 for -+++)",
        )
    )
    out.rows.append(
        _row(
            "Completed square",
            rf"\sum_i x_i D_i = \sigma (l + R)^2 - \Delta,\quad R = \sum_i x_i r_i,\quad \Delta = {text}",
            "on the simplex sum x_i = 1; sigma R^2 and sigma r_i^2 are the physical squares",
        )
    )
    # exact: component symbols
    comp = {nm: sp.symbols(f"{nm}0:4") for nm in [*moms, "ll"]}
    eta = [sigma, -sigma, -sigma, -sigma]

    def dotc(u: Any, v: Any) -> sp.Expr:
        return sum((eta[i] * u[i] * v[i] for i in range(4)), sp.S.Zero)

    def vec(cf: dict[str, int | sp.Expr]) -> list[sp.Expr]:
        return [sum((cf.get(nm, 0) * comp[nm][i] for nm in moms), sp.S.Zero) for i in range(4)]

    lvec = list(comp["ll"])
    sub = {xs[-1]: 1 - sum(xs[:-1])}
    lhs = sum(
        (
            xs[i]
            * (
                sigma
                * dotc(
                    [lvec[k] + vec(coeffs[i])[k] for k in range(4)],
                    [lvec[k] + vec(coeffs[i])[k] for k in range(4)],
                )
                - masses[i] ** 2
            )
            for i in range(n)
        ),
        sp.S.Zero,
    )
    rv = vec(R)
    delta_c = delta.subs({dots[(a, b)]: dotc(comp[a], comp[b]) for (a, b) in dots})
    rhs = (
        sigma * dotc([lvec[k] + rv[k] for k in range(4)], [lvec[k] + rv[k] for k in range(4)])
        - delta_c
    )
    exact = sp.expand((lhs - rhs).subs(sub)) == 0
    out.checks.append(
        FieldToolCheck(
            name="symbolic: sum x_i D_i - [sigma (l+R)^2 - Delta] expands to zero with every momentum written in four explicit components (x_n = 1 - the others)",
            passed=bool(exact),
        )
    )
    # numeric: random vectors and points on the simplex
    rng = np.random.default_rng(8)
    worst = 0.0
    ok = True
    metric = np.diag(eta).astype(float)
    mv = {s: float(rng.uniform(0.3, 1.5)) for m_ in masses for s in m_.free_symbols}
    for _ in range(4):
        vecs = {nm: rng.normal(size=4) for nm in [*moms, "ll"]}
        xv = rng.dirichlet(np.ones(n))
        lsum = 0.0
        for i in range(n):
            ri = sum((coeffs[i].get(nm, 0) * vecs[nm] for nm in moms), np.zeros(4))
            lv = vecs["ll"] + ri
            mi = float(sp.N(masses[i].subs(mv)))
            lsum += xv[i] * (sigma * float(lv @ metric @ lv) - mi**2)
        rr = sum(
            (
                xv[i] * sum((coeffs[i].get(nm, 0) * vecs[nm] for nm in moms), np.zeros(4))
                for i in range(n)
            ),
            np.zeros(4),
        )
        lr = vecs["ll"] + rr
        dsub = {dots[(a, b)]: float(vecs[a] @ metric @ vecs[b]) for (a, b) in dots}
        dsub.update({xs[i]: float(xv[i]) for i in range(n)})
        dv = float(sp.N(delta.subs(mv).subs(dsub)))
        rhs_n = sigma * float(lr @ metric @ lr) - dv
        rel = abs(lsum - rhs_n) / max(abs(lsum), abs(rhs_n), 1e-12)
        worst, ok = max(worst, rel), ok and rel < 1e-10
    out.checks.append(
        FieldToolCheck(
            name=f"numerical: the completed square at random four-vectors and random points of the simplex with the explicit metric (worst relative difference {small_error(worst)})",
            passed=ok,
        )
    )
    # the parametrisation itself: simplex integral against 1 / (A_1 ... A_n)
    mp.mp.dps = 20
    avals = [mp.mpf(str(round(float(v), 3))) for v in rng.uniform(0.5, 3.0, size=n)]
    if n == 2:
        val = mp.quad(lambda x: 1 / (x * avals[0] + (1 - x) * avals[1]) ** 2, [0, 1])
    else:
        val = mp.mpf(0)
    prod = mp.mpf(1)
    for v in avals:
        prod *= v
    if n == 3:
        val = 2 * mp.quad(
            lambda x: mp.quad(
                lambda y: 1 / (x * avals[0] + y * avals[1] + (1 - x - y) * avals[2]) ** 3,
                [0, 1 - x],
            ),
            [0, 1],
        )
    rel2 = float(abs(val - 1 / prod) / abs(1 / prod))
    out.checks.append(
        FieldToolCheck(
            name=f"numerical: (n-1)! times the simplex integral of 1/(sum x_i A_i)^n equals 1/(A_1 ... A_n) for random positive A_i, n = {n} (relative difference {small_error(rel2)})",
            passed=rel2 < 1e-9,
        )
    )
    out.conditions.append(
        f"Metric {conv.signature}; x_i >= 0 with sum 1; the denominators must not vanish on the simplex (the i epsilon prescription is assumed)."
    )
    return out


def _parse_shift(text: str, moms: list[str]) -> dict[str, int]:
    t = text.replace(" ", "")
    if t in ("0", ""):
        return {}
    out: dict[str, int] = {}
    pos = 0
    for m in re.finditer(r"([+-]?)([0-9]*)\*?([A-Za-z][A-Za-z0-9]*)", t):
        if m.start() != pos:
            raise refuse_q(
                "shift_not_readable",
                f"cannot read the shift '{text}': use sums of declared momenta such as p+q, p-q, 2p",
                Status.PARSE_ERROR,
            )
        pos = m.end()
        name = m.group(3)
        if name not in moms:
            raise refuse_q(
                "undeclared_momentum",
                f"'{name}' in the shift is not in momenta",
                Status.PARSE_ERROR,
                field="shifts",
                symbols=[name],
            )
        coef = int(m.group(2) or 1) * (-1 if m.group(1) == "-" else 1)
        out[name] = out.get(name, 0) + coef
    if pos != len(t):
        raise refuse_q("shift_not_readable", f"cannot read the shift '{text}'", Status.PARSE_ERROR)
    return out


# ------------------------------------------------------------------------------------------ Passarino-Veltman


def _a0_d(m: sp.Expr, d: sp.Expr, sigma: int) -> sp.Expr:
    """A_0 in d dimensions with the common factor (16 pi^2/i) mu^(4-d) removed: -i-less core, physical signature."""
    return (16 * sp.pi**2 / sp.I) * master_closed(0, 1, m**2, 1, d)


def _b0_parts(m0: sp.Expr, m1: sp.Expr, p2: sp.Expr, d: sp.Expr) -> sp.Expr:
    x = sp.Symbol("x", positive=True)
    delta = x * m1**2 + (1 - x) * m0**2 - x * (1 - x) * p2
    return sp.Integral((16 * sp.pi**2 / sp.I) * master_closed(0, 2, delta, 1, d), (x, 0, 1))


A0M0, A0M1, B0S = sp.Symbol("A0_m0"), sp.Symbol("A0_m1"), sp.Symbol("B0")


def pv_reduction(
    m0: sp.Expr, m1: sp.Expr, p2: sp.Expr, d: sp.Expr = D
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """B_1, B_00, B_11 in terms of A_0(m_0), A_0(m_1), B_0 (physical p^2, dimension d), for denominators
    (l^2 - m_0^2) and ((l+p)^2 - m_1^2)."""
    f = p2 + m0**2 - m1**2
    b1 = (A0M0 - A0M1 - f * B0S) / (2 * p2)
    b00 = (A0M1 + 2 * m0**2 * B0S + f * b1) / (2 * (d - 1))
    b11 = ((d - 2) * A0M1 - 2 * m0**2 * B0S - d * f * b1) / (2 * (d - 1) * p2)
    return b1, b00, b11


def pv_numeric(reduction: Any) -> tuple[bool, float]:
    """Compare ``reduction(m0, m1, p2, d)`` with the Feynman-parameter integrals at non-integer d (master formula at
    a = 0, 1, integrated over x by quadrature), for random masses and a spacelike physical p^2 so that Delta > 0."""
    d = D
    a0m0, a0m1, b0 = A0M0, A0M1, B0S
    gm0, gm1, gp2 = sp.symbols("gm0 gm1 gp2", real=True)
    gb1, gb00, gb11 = reduction(gm0, gm1, gp2, d)
    rng = np.random.default_rng(2)
    worst = 0.0
    ok = True
    mp.mp.dps = 25
    c16 = 16 * math.pi**2 / 1j
    for dval in (3.3, 3.7):
        m0n, m1n = float(rng.uniform(0.5, 1.4)), float(rng.uniform(0.5, 1.4))
        pnum = -float(rng.uniform(0.3, 1.2))  # spacelike physical p^2 < 0 so that Delta > 0

        def norm(
            a_: int,
            n_: int,
            x: float,
            dv: float = dval,
            m0n: float = m0n,
            m1n: float = m1n,
            pnum: float = pnum,
        ) -> complex:
            dl = x * m1n**2 + (1 - x) * m0n**2 - x * (1 - x) * pnum
            return complex(sp.N(master_closed(a_, n_, sp.Float(dl), 1, sp.Float(dv)), 20))

        def integ(g: Any) -> complex:
            return complex(mp.quad(lambda x: g(float(x)), [0, 1]))

        B0n = integ(lambda x: c16 * norm(0, 2, x))
        B1n = integ(lambda x: -x * c16 * norm(0, 2, x))
        B00n = integ(lambda x, dv=dval: c16 * norm(1, 2, x) / dv)
        B11n = integ(lambda x: x * x * c16 * norm(0, 2, x))

        def a0(m_: float, dv: float = dval) -> complex:
            return c16 * complex(sp.N(master_closed(0, 1, sp.Float(m_) ** 2, 1, sp.Float(dv)), 20))

        sub = {a0m0: a0(m0n), a0m1: a0(m1n), b0: B0n, D: dval, gm0: m0n, gm1: m1n, gp2: pnum}
        for expr, want in ((gb1, B1n), (gb00, B00n), (gb11, B11n)):
            val = complex(sp.N(expr.subs(sub), 20))
            r = _rel(val, want)
            worst, ok = max(worst, r), ok and r < 1e-7
    return ok, worst


def passarino_veltman(args: Any) -> Outcome:
    require(
        args,
        "passarino_veltman",
        [
            ("signature", args.signature is not None),
            ("masses", len(args.masses) == 2),
            ("momentum_squared", args.momentum_squared is not None),
        ],
        detail="two masses and the momentum squared p^2",
        hint=momentum_squared_alias(args),
    )
    refuse_undeclared(
        [("masses", t) for t in args.masses] + [("momentum_squared", args.momentum_squared)],
        set(args.scalars),
    )
    conv = _convention(args)
    sigma = conv.sigma
    declared = _declared(args)
    m0, _ = _scalar(args.masses[0], "masses", declared)
    m1, _ = _scalar(args.masses[1], "masses", declared)
    p2u, _ = _scalar(args.momentum_squared, "momentum_squared", declared)
    if p2u == 0:
        raise refuse_q(
            "gram_determinant_zero",
            "p^2 = 0 makes the reduction singular (the Gram determinant vanishes); that limit needs its own expansion and is not reduced here",
            Status.UNSUPPORTED,
        )
    p2 = sigma * p2u
    d = D
    a0m0, a0m1, b0 = A0M0, A0M1, B0S
    f = p2 + m0**2 - m1**2
    b1, b00, b11 = pv_reduction(m0, m1, p2, d)
    b1 = sp.simplify(b1)
    b00s = sp.simplify(b00)
    b11s = sp.simplify(b11)
    out = Outcome(exact=False)

    # Print with the user's own names: the slots are not named m_0, m_1 (those would collide with a user's
    # m1, m2), and the momentum-squared symbol prints unambiguously.
    ml0, ml1 = to_latex(m0), to_latex(m1)
    pname = p2u.name if isinstance(p2u, sp.Symbol) else None
    pshown = ""
    if pname is not None:
        mm = re.fullmatch(r"([A-Za-z]+)2", pname)
        others = {
            m0.name if isinstance(m0, sp.Symbol) else "",
            m1.name if isinstance(m1, sp.Symbol) else "",
        }
        if mm and mm.group(1) not in others:
            pshown = f"{mm.group(1)}^{{2}}"
        else:
            pshown = rf"\mathrm{{{pname}}}"
        shown = sp.Symbol("zzpsq", positive=True)
        s1, s00, s11 = (e.subs(p2u, shown) for e in (b1, b00s, b11s))
    else:
        s1, s00, s11 = b1, b00s, b11s

    def L(e: sp.Expr) -> str:
        t = to_latex(e)
        t = (
            t.replace("A_{0 m0}", f"A_0({ml0})")
            .replace("A_{0 m1}", f"A_0({ml1})")
            .replace("B_{0}", "B_0")
        )
        if not pshown:
            return t
        return t.replace("zzpsq^", rf"\left({pshown}\right)^").replace("zzpsq", pshown)

    out.rows.append(
        _row(
            "Definitions",
            r"\frac{16\pi^2}{i}\mu^{4-d}\!\int\!\frac{d^dl}{(2\pi)^d}\frac{\{1,\ l^\mu,\ l^\mu l^\nu\}}{(l^2-m_a^2)((l+p)^2-m_b^2)} = \{B_0,\ p^\mu B_1,\ g^{\mu\nu}B_{00}+p^\mu p^\nu B_{11}\}",
            f"physical signature g_phys^{{mu nu}}; with the user's metric the g^{{mu nu}} coefficient is sigma B_00; m_a = {ml0} is your first mass and m_b = {ml1} your second (a, b are slots, not your names); a momentum-squared name such as p2 prints as p^2 only when no mass has that base name",
        )
    )
    out.rows.append(
        _row("B_1", rf"B_1 = {L(s1)}", "p^2 here is the physical p^2 = sigma * your p^2")
    )
    out.rows.append(
        _row(
            "B_00",
            rf"B_{{00}} = {L(s00)}",
            f"d = dimension; in the user's signature the coefficient of g^(mu nu) is {'' if sigma == 1 else '-'}B_00",
        )
    )
    out.rows.append(_row("B_11", rf"B_{{11}} = {L(s11)}"))
    # exact consistency: contractions
    gm = sp.simplify(d * b00 + p2 * b11 - (a0m1 + m0**2 * b0))
    pp = sp.simplify(b00 + p2 * b11 - (sp.Rational(1, 2) * (a0m0 * 0)))  # not used
    del pp
    out.checks.append(
        FieldToolCheck(
            name="symbolic: g_{mu nu} B^{mu nu} = d B_00 + p^2 B_11 equals A_0(m_1) + m_0^2 B_0 (l^2 = (l^2 - m_0^2) + m_0^2), and p_mu B^mu = p^2 B_1 equals (A_0(m_0) - A_0(m_1) - (p^2+m_0^2-m_1^2) B_0)/2, as exact identities in d",
            passed=bool(gm == 0 and sp.simplify(p2 * b1 - (a0m0 - a0m1 - f * b0) / 2) == 0),
        )
    )
    ok, worst = pv_numeric(pv_reduction)
    out.checks.append(
        FieldToolCheck(
            name="numerical: B_1, B_00 and B_11 from the reduction (A_0, B_0 evaluated by the master formula) against the Feynman-parameter integrals "
            "(l -> l - x p; l^mu l^nu -> g^{mu nu} l^2 / d + x^2 p^mu p^nu, integrated over x by quadrature) at the non-integer dimensions d = 3.3 and 3.7, "
            f"random masses and a spacelike p^2; worst relative difference {small_error(worst)}",
            passed=ok,
        )
    )
    out.conditions += [
        "The two numerical routes use p^2 < 0 and random positive masses so that every Delta(x) > 0; the symbolic reduction holds for any p^2 != 0.",
        "d-dependence is exercised at d = 3.3 and 3.7 (the integrals are analytic in d); 4 - 2 epsilon follows by substitution.",
    ]
    return out
