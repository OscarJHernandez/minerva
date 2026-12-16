"""Ideal quantum gases with a power-law density of states: Sommerfeld, fugacity and condensation.

The density of states per internal state is ``A En^a`` (``a > -1``, a number the user gives; ``A`` may be a
symbol) and ``degeneracy`` is the user's number of internal states, so the total is ``D En^a`` with
``D = degeneracy * A`` (per unit volume, when ``n`` is a number density). Nothing here is a default: ``A``,
``a``, the degeneracy, the density ``n`` and the order are the user's, and a missing one is a refusal.

Three methods, each an expansion that is **proposed** by SymPy (the Sommerfeld lemma, the series of the
polylogarithms and their reversion, the zeta formulas) and **decided** by an independent numerical route:

- ``sommerfeld`` (Fermi, ``kT << mu``): ``E_F``, ``mu(T)``, ``U(T)`` and ``C_V(T)`` to order ``(kT/E_F)^order``
  (``order`` 2 or 4), against mpmath quadrature of the exact Fermi-Dirac integrals, with the error shown to fall
  like ``(kT/E_F)^(order+2)`` for ``mu`` and ``U`` and ``(kT/E_F)^(order+1)`` for ``C_V``.
- ``fugacity`` (Bose or Fermi): the series of the density and pressure in the fugacity ``z``, the inverse series
  ``z(nu)`` and the virial form of ``P/(n kT)``, against mpmath's polylogarithm and a quadrature of the
  pressure integral.
- ``bec`` (Bose, ``a > 0``): ``T_c`` from the zeta formula, the condensate fraction below it and ``mu -> 0``,
  against quadrature of the Bose integral and a numerical solution of the density equation above ``T_c``.

An approximation is never an identity; the error tables are measurements on the sampled points, never bounds.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import mpmath as mp
import sympy as sp

from ..distributions.models import Condition
from ..latexprint import to_latex, to_text
from ..models import Limits
from .models import (
    Approximation,
    DosSystem,
    ErrorRow,
    StatCheck,
    StatMechInput,
    StatQuantity,
    StatStep,
)
from .setup import Refusal, _parse

GAS_METHODS = frozenset({"sommerfeld", "fugacity", "bec"})
DPS = 40
SHOWN = 6
_TINY = mp.mpf(10) ** -(DPS - 14)  # below this an error is the working precision, not a measurement
_SPREAD = 130  # the Fermi and Bose weights are below 1e-56 beyond this many kT
_SAMPLES = (sp.Rational(13, 10), sp.Rational(7, 4), sp.Rational(9, 7), sp.Rational(5, 3))
_SCALES = (sp.Integer(1), sp.Rational(3, 2), sp.Rational(7, 10))


def _nstr(x: Any) -> str:
    return str(mp.nstr(x, SHOWN))


@dataclass
class Gas:
    """The user's gas, read and validated."""

    a: sp.Rational
    amp: sp.Expr  # A, the density of states per internal state: A En^a
    g: sp.Expr  # the degeneracy
    n: sp.Expr | None
    symbols: list[sp.Symbol]  # the free symbols of A and n, sampled in the checks
    kB: sp.Symbol
    T: sp.Symbol
    format: str

    @property
    def D(self) -> sp.Expr:
        return self.g * self.amp


def _read_gas(request: StatMechInput, limits: Limits, *, need_n: bool) -> Gas:
    system = request.system
    method = request.method
    if not isinstance(system, DosSystem):
        raise Refusal(
            "unsupported_system",
            f"{method} takes the power-law density of states of one internal state as a "
            "density_of_states system, for example density `A*En**a` with lower bound 0 and upper bound oo",
        )
    if system.lower.strip() != "0" or system.upper.strip() not in {"oo", "+oo"}:
        raise Refusal("unsupported_system", "the density of states must run over 0 to oo")
    assumptions = {k: list(v) for k, v in request.assumptions.items()}
    for name in (request.beta, request.T, request.k_B, system.variable):
        if "positive" not in assumptions.get(name, []):
            assumptions[name] = [*assumptions.get(name, []), "positive"]

    def parse(text: str) -> sp.Expr:
        return _parse(request, limits, assumptions, text, request.format)

    density = parse(system.density)
    energy = [
        s for s in density.free_symbols if isinstance(s, sp.Symbol) and s.name == system.variable
    ]
    if len(energy) > 1:
        raise Refusal("unsupported_system", "the density of states has a repeated energy symbol")
    if energy:
        en = energy[0]
        amp, power = density.as_independent(en, as_Add=False)
        base, exponent = power.as_base_exp() if power != 1 else (en, sp.Integer(0))
        if base != en or not isinstance(exponent, sp.Rational) or en in amp.free_symbols:
            raise Refusal(
                "unsupported_system",
                "the density of states must be a constant times a power of the energy, A*En**a, with "
                "a rational number a (A may be a symbol)",
            )
    else:  # a constant density of states is a = 0 (two dimensions)
        amp, exponent = density, sp.Integer(0)
    if exponent <= -1:
        raise Refusal(
            "divergent",
            "the number of states diverges at En = 0 unless a > -1",
        )
    if amp.is_positive is not True:
        raise Refusal(
            "assumptions_insufficient",
            "declare A positive (for example in assumptions) so that the density of states is positive",
        )
    if request.degeneracy is None:
        raise Refusal(
            "invalid_degeneracy",
            "give the degeneracy (the number of internal states, for example 2 for spin 1/2, 1 for "
            "spin 0): it is a choice only you can make",
        )
    g = parse(request.degeneracy)
    if g.is_integer is not True or g.is_positive is not True:
        raise Refusal("invalid_degeneracy", "the degeneracy must be a positive integer")
    n: sp.Expr | None = None
    if request.number_density is None:
        if need_n:
            raise Refusal(
                "assumptions_insufficient",
                "give the number density n (particles per volume, the same normalisation as the "
                "density of states): it fixes E_F or T_c",
            )
    else:
        n = parse(request.number_density)
        if n.is_positive is not True:
            raise Refusal("assumptions_insufficient", "declare the number density positive")
    kb, temp = parse(request.k_B), parse(request.T)
    if not isinstance(kb, sp.Symbol) or not isinstance(temp, sp.Symbol):
        raise Refusal("parse_error", "k_B and T must be plain symbols")
    used = amp.free_symbols | g.free_symbols | (n.free_symbols if n is not None else set())
    if {kb, temp} & used:
        raise Refusal("unsupported_system", "A, the degeneracy and n must not depend on T or k_B")
    symbols = sorted(
        {
            s
            for s in amp.free_symbols | (n.free_symbols if n is not None else set())
            if isinstance(s, sp.Symbol)
        },
        key=lambda s: s.name,
    )
    return Gas(exponent, amp, g, n, symbols, kb, temp, request.format)


def _sample(gas: Gas, k: int) -> dict[sp.Symbol, sp.Rational]:
    scale = _SCALES[k % len(_SCALES)]
    return {s: _SAMPLES[(i + k) % len(_SAMPLES)] * scale for i, s in enumerate(gas.symbols)}


def _value(expr: sp.Expr, values: dict[sp.Symbol, sp.Rational]) -> Any:
    return mp.mpf(str(sp.N(expr.subs(values), DPS + 5)))


def _exponent_check(
    name: str,
    subject: str,
    steps: list[tuple[Any, Any]],
    power: int,
    detail: str,
    *,
    slack: float = 1.0,
) -> StatCheck:
    """Errors at a ladder of small parameters must fall at least like parameter^(power - slack).

    ``steps`` are ``(parameter, error)``; a pair whose smaller error is at the working precision is exact.
    """
    ok = True
    agreed = 0
    for (big_x, big_e), (small_x, small_e) in itertools.pairwise(steps):
        if abs(small_e) <= _TINY:
            agreed += 1
            continue
        observed = mp.log(abs(big_e) / abs(small_e)) / mp.log(big_x / small_x)
        if abs(big_e) > _TINY and observed >= power - slack:
            agreed += 1
        elif abs(big_e) <= _TINY:
            ok = False
        else:
            ok = False
    return StatCheck(
        name=name,
        subject=subject,
        passed=ok and agreed == len(steps) - 1,
        points=len(steps) - 1,
        agreed=agreed,
        detail=detail,
    )


# -- Fermi-Dirac and Bose-Einstein integrals by quadrature ---------------------------------------------------
def _fermi_moment(s: Any, mu: Any, t: Any) -> Any:
    """Integral of E^s / (exp((E - mu)/t) + 1) over (0, oo) by adaptive quadrature."""

    def f(e: Any) -> Any:
        return e**s / (mp.exp((e - mu) / t) + 1)

    hi = mu + _SPREAD * t
    cuts = [mu - 60 * t, mu - 20 * t, mu - 5 * t, mu, mu + 5 * t, mu + 20 * t]
    points = [mp.mpf(0), *[c for c in cuts if c > 0], hi]
    return mp.quad(f, sorted(set(points)))


def _fermi_heat(a: Any, mu: Any, x: Any) -> Any:
    """C_V / (n k) = d(U/(n E_F))/dx at fixed n, from the exact Fermi-Dirac integrals alone: with
    w = f (1 - f), dU/dT = int g E d f/dT and the constraint int g d f/dT = 0 fixes d mu/dT."""

    def weight(e: Any) -> Any:
        u = mp.exp((e - mu) / x)
        return u / (u + 1) ** 2

    hi = mu + _SPREAD * x
    cuts = [mu - 60 * x, mu - 20 * x, mu - 5 * x, mu, mu + 5 * x, mu + 20 * x]
    pts = sorted({mp.mpf(0), *[c for c in cuts if c > 0], hi})

    def moment(s: Any, j: int) -> Any:
        return mp.quad(lambda e: e**s * weight(e) * (e - mu) ** j, pts)

    dmu = -moment(a, 1) / (x * moment(a, 0))  # d mu / d x
    return (a + 1) * (moment(a + 1, 1) / x**2 + dmu * moment(a + 1, 0) / x)


def _fermi_mu(a: Any, x: Any, guess: Any) -> Any:
    """mu (units of E_F, D = a + 1, n = 1) from the exact density equation at kT = x."""

    def residual(mu: Any) -> Any:
        return (a + 1) * _fermi_moment(a, mu, x) - 1

    return mp.findroot(residual, guess, tol=mp.mpf(10) ** -(DPS - 8), maxsteps=40)


def _poly_value(poly: sp.Expr, x_sym: sp.Symbol, x: Any) -> Any:
    return mp.mpf(str(sp.N(poly.subs(x_sym, sp.Float(str(x), DPS + 5)), DPS + 5)))


X_LADDER = (mp.mpf("0.1"), mp.mpf("0.03"), mp.mpf("0.01"), mp.mpf("0.001"), mp.mpf("0.0001"))


def measure_sommerfeld(
    a: sp.Rational,
    order: int,
    x_sym: sp.Symbol,
    mu_poly: sp.Expr,
    u_poly: sp.Expr,
    cv_poly: sp.Expr,
) -> tuple[list[ErrorRow], list[StatCheck]]:
    """Compare ``mu/E_F``, ``U/(n E_F)`` and ``C_V/(n k)`` as polynomials in ``x = kT/E_F`` with the exact
    Fermi-Dirac integrals at the units ``E_F = 1``, ``n = 1`` (``D = a + 1``)."""
    rows: list[ErrorRow] = []
    mu_steps: list[tuple[Any, Any]] = []
    u_steps: list[tuple[Any, Any]] = []
    cv_steps: list[tuple[Any, Any]] = []
    with mp.workdps(DPS):
        af = mp.mpf(a.p) / mp.mpf(a.q)
        for x in X_LADDER:
            mu_series = _poly_value(mu_poly, x_sym, x)
            mu_ex = _fermi_mu(af, x, mu_series)
            u_ex = (af + 1) * _fermi_moment(af + 1, mu_ex, x)
            u_series = _poly_value(u_poly, x_sym, x)
            mu_steps.append((x, mu_series - mu_ex))
            u_steps.append((x, u_series - u_ex))
            du = _fermi_heat(af, mu_ex, x)
            cv_series = _poly_value(cv_poly, x_sym, x)
            cv_steps.append((x, cv_series - du))
            rows.append(
                ErrorRow(
                    label=f"kT/E_F = {_nstr(x)}",
                    exact=f"mu/E_F = {_nstr(mu_ex)}; U/(n E_F) = {_nstr(u_ex)}; C_V/(n k) = {_nstr(du)}",
                    approximate=f"{_nstr(mu_series)}; {_nstr(u_series)}; {_nstr(cv_series)}",
                    error=f"{_nstr(mu_series - mu_ex)}; {_nstr(u_series - u_ex)}; {_nstr(cv_series - du)}",
                    note="mu, U, C_V (series minus the quadrature of the Fermi-Dirac integrals)",
                )
            )
        checks = [
            _exponent_check(
                "residual_order",
                "mu",
                mu_steps,
                order + 2,
                f"the error of mu/E_F to order {order} falls like (kT/E_F)^{order + 2}, measured against "
                "the quadrature of the exact density equation",
            ),
            _exponent_check(
                "residual_order",
                "U",
                u_steps,
                order + 2,
                f"the error of U/(n E_F) to order {order} falls like (kT/E_F)^{order + 2}, against the "
                "quadrature of the exact energy integral",
            ),
            _exponent_check(
                "residual_order",
                "C_V",
                cv_steps,
                order + 1,
                f"the error of C_V/(n k) falls like (kT/E_F)^{order + 1}, against dU/dT at fixed n "
                "from the exact Fermi-Dirac integrals (with d mu/dT from the density equation)",
            ),
        ]
    return rows, checks


def _sommerfeld_candidate(
    a: sp.Rational, order: int, x: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """mu/E_F, U/(n E_F) and C_V/(n k) as polynomials in x = kT/E_F from the Sommerfeld lemma
    ``int H f = int_0^mu H + (pi^2/6) t^2 H' + (7 pi^4/360) t^4 H''' + ...``."""
    c2, c4 = sp.symbols("c2 c4")
    m = 1 + c2 * x**2 + (c4 * x**4 if order >= 4 else 0)
    pi = sp.pi
    num = (
        m ** (a + 1) / (a + 1)
        + pi**2 / 6 * a * x**2 * m ** (a - 1)
        + (7 * pi**4 / 360 * a * (a - 1) * (a - 2) * x**4 * m ** (a - 3) if order >= 4 else 0)
    )
    expansion = sp.series(num - 1 / (a + 1), x, 0, order + 1).removeO()
    poly = sp.Poly(sp.expand(expansion), x)
    sol: dict[sp.Symbol, sp.Expr] = {}
    for k, c in ((2, c2), (4, c4)):
        if k > order:
            break
        coefficient = poly.coeff_monomial(x**k).subs(sol)
        found = sp.solve(coefficient, c)
        sol[c] = sp.simplify(found[0])
    mu_poly = sp.expand(m.subs(sol))
    u_full = (a + 1) * (
        m ** (a + 2) / (a + 2)
        + pi**2 / 6 * (a + 1) * x**2 * m**a
        + (7 * pi**4 / 360 * (a + 1) * a * (a - 1) * x**4 * m ** (a - 2) if order >= 4 else 0)
    )
    u_poly = sp.expand(sp.series(u_full.subs(sol), x, 0, order + 1).removeO())
    return mu_poly, u_poly, sp.expand(sp.diff(u_poly, x))


def _density(gas: Gas) -> sp.Expr:
    if gas.n is None:
        raise Refusal("assumptions_insufficient", "give the number density n")
    return gas.n


def _fermi_energy(gas: Gas) -> sp.Expr:
    return sp.simplify(((gas.a + 1) * _density(gas) / gas.D) ** (1 / (gas.a + 1)))


def sommerfeld(
    request: StatMechInput, limits: Limits
) -> tuple[list[StatStep], list[StatQuantity], list[Condition], Approximation]:
    if request.gas_statistics == "bose":
        raise Refusal("ensemble_mismatch", "the Sommerfeld expansion is for Fermi statistics")
    gas = _read_gas(request, limits, need_n=True)
    density = _density(gas)
    order = request.order
    if order not in (2, 4):
        raise Refusal(
            "assumptions_insufficient",
            "give the order: the highest even power of kT/E_F to keep, 2 or 4",
        )
    a = gas.a
    x = sp.Symbol("x", positive=True)
    ef_sym = sp.Symbol("E_F", positive=True)
    kt = gas.kB * gas.T
    e_f = _fermi_energy(gas)
    mu_poly, u_poly, cv_poly = _sommerfeld_candidate(a, order, x)
    rows, checks = measure_sommerfeld(a, order, x, mu_poly, u_poly, cv_poly)
    # E_F: the Fermi sea n = int_0^{E_F} D E^a dE by quadrature, at three sets of the user's symbols
    agreed = 0
    with mp.workdps(30):
        for k in range(3):
            vals = _sample(gas, k)
            ef = _value(e_f, vals)
            d, n_value = _value(gas.D, vals), _value(density, vals)
            af = mp.mpf(a.p) / mp.mpf(a.q)
            sea = d * mp.quad(lambda e, p=af: e**p, [0, ef])
            agreed += abs(sea - n_value) <= mp.mpf(10) ** -24 * abs(n_value)
    ef_check = StatCheck(
        name="quadrature",
        subject="E_F",
        passed=agreed == 3,
        points=3,
        agreed=agreed,
        detail="n equals the integral of D E^a from 0 to E_F (quadrature), at three sets of sampled values",
    )
    subs = {x: kt / ef_sym}
    mu_expr = ef_sym * mu_poly.subs(subs)
    u_expr = density * ef_sym * u_poly.subs(subs)
    cv_expr = density * gas.kB * cv_poly.subs(subs)

    def latex(e: sp.Expr) -> str:
        return to_latex(e)

    ef_lhs = to_latex(ef_sym)
    quantities = [
        StatQuantity(
            name="E_F",
            title="Fermi energy",
            latex=rf"{ef_lhs} = {latex(e_f)}",
            text=f"E_F = {to_text(e_f)}",
            result_kind="exact",
            route="n = int_0^{E_F} D E^a dE at T = 0",
            checks=[ef_check],
        ),
        StatQuantity(
            name="mu_series",
            title=f"Chemical potential, order {order} in kT/E_F",
            latex=rf"\mu \simeq {latex(mu_expr)}",
            text=f"mu ~ {to_text(mu_expr)}",
            result_kind="asymptotic",
            route="Sommerfeld expansion of the density equation, inverted for mu",
            checks=[checks[0]],
        ),
        StatQuantity(
            name="U_series",
            title=f"Internal energy at fixed n, order {order} in kT/E_F",
            latex=rf"U/V \simeq {latex(u_expr)}",
            text=f"U/V ~ {to_text(u_expr)}",
            result_kind="asymptotic",
            route="Sommerfeld expansion of the energy integral with mu(T) substituted",
            checks=[checks[1]],
        ),
        StatQuantity(
            name="CV_series",
            title=f"Heat capacity at fixed n, order {order - 1} in kT/E_F",
            latex=rf"C_V/V \simeq {latex(cv_expr)}",
            text=f"C_V/V ~ {to_text(cv_expr)}",
            result_kind="asymptotic",
            route="the derivative of U with respect to T at fixed n",
            checks=[checks[2]],
        ),
    ]
    steps = [_gas_step(gas, "Fermi gas with a power-law density of states")]
    steps.append(
        StatStep(
            name="expansion",
            title=f"Sommerfeld expansion to order {order}",
            latex=r"\int_0^\infty H(E)\,f(E)\,dE = \int_0^{\mu} H\,dE + \frac{\pi^2}{6}(kT)^2 H'(\mu)"
            + (r" + \frac{7\pi^4}{360}(kT)^4 H'''(\mu)" if order >= 4 else "")
            + r" + O\!\left((kT)^{"
            + str(order + 2)
            + r"}\right)",
            result_kind="asymptotic",
            conditions=[
                Condition(
                    latex=r"kT \ll \mu",
                    established=False,
                    how="an assumption about the temperature, not something the engine can establish; "
                    "the measured error table is below",
                )
            ],
        )
    )
    approx = Approximation(
        method="sommerfeld",
        assumptions=[
            "Fermi statistics with the user's degeneracy and density of states A En^a (a > -1)",
            "kT is much less than mu (and than E_F); the particle density n is held fixed",
            "the corrections that are exponentially small in E_F/kT are neglected",
        ],
        parameter="kT/E_F",
        order=(
            f"mu and U to order (kT/E_F)^{order}, truncation error O((kT/E_F)^{order + 2}); "
            f"C_V to order (kT/E_F)^{order - 1}, error O((kT/E_F)^{order + 1})"
        ),
        validity="an asymptotic series in (kT/E_F)^2, not convergent in general; it says nothing for "
        "kT comparable to E_F (the table shows the measured error at small kT/E_F only)",
        error_table=rows,
    )
    return steps, quantities, _gas_conditions(gas), approx


def _gas_step(gas: Gas, title: str) -> StatStep:
    states = to_latex(gas.g)
    amp = to_latex(gas.amp)
    return StatStep(
        name="levels",
        title=title,
        latex=rf"g(E) = {states}\,\left({amp}\right) E^{{{to_latex(gas.a)}}}",
        text=f"g(E) = ({to_text(gas.g)})*({to_text(gas.amp)})*E**({gas.a})",
        result_kind="exact",
    )


def _gas_conditions(gas: Gas) -> list[Condition]:
    return [
        Condition(
            latex=rf"a = {to_latex(gas.a)} > -1",
            established=True,
            how="the exponent of the density of states is a rational number above -1",
        ),
        Condition(
            latex=r"A > 0,\ g \in \mathbb{N}_{>0}",
            established=True,
            how="the amplitude is provably positive and the degeneracy a provable positive integer",
        ),
    ]


# -- fugacity series ---------------------------------------------------------------------------------------------
def _fugacity_series(
    a: sp.Rational, eta: int, order: int, z: sp.Symbol, nu: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """nu(z), the reduced pressure p(z), the reversion z(nu) and the virial form P/(n kT) in nu."""
    nu_z = sum(
        sp.Integer(eta) ** (k - 1) * z**k / sp.Integer(k) ** (a + 1) for k in range(1, order + 1)
    )
    p_z = sum(
        sp.Integer(eta) ** (k - 1) * z**k / sp.Integer(k) ** (a + 2) for k in range(1, order + 1)
    )
    # reversion by successive coefficients
    z_nu: sp.Expr = nu
    for k in range(2, order + 1):
        c = sp.Symbol("c")
        trial = z_nu + c * nu**k
        residual = sp.series(sp.expand(nu_z.subs(z, trial)) - nu, nu, 0, k + 1).removeO()
        coefficient = sp.Poly(sp.expand(residual), nu).coeff_monomial(nu**k)
        z_nu = trial.subs(c, sp.simplify(sp.solve(coefficient, c)[0]))
    z_nu = sp.expand(z_nu)
    virial: sp.Expr = sp.Integer(1)
    if order >= 2:
        ratio = sp.series(p_z.subs(z, z_nu) / nu, nu, 0, order).removeO()
        virial = sp.expand(sp.simplify(ratio))
    return nu_z, p_z, z_nu, virial


def _polylog(s: Any, z: Any, eta: int) -> Any:
    """sum eta^(k-1) z^k / k^s: Li_s(z) for Bose, -Li_s(-z) for Fermi."""
    return mp.polylog(s, z) if eta == 1 else -mp.polylog(s, -z)


def measure_fugacity(
    a: sp.Rational,
    eta: int,
    order: int,
    z: sp.Symbol,
    nu: sp.Symbol,
    nu_z: sp.Expr,
    p_z: sp.Expr,
    z_nu: sp.Expr,
    virial: sp.Expr,
) -> tuple[list[ErrorRow], list[StatCheck]]:
    rows: list[ErrorRow] = []
    z_ladder = (mp.mpf("0.1"), mp.mpf("0.03"), mp.mpf("0.01"), mp.mpf("0.001"), mp.mpf("0.0001"))
    with mp.workdps(DPS):
        af = mp.mpf(a.p) / mp.mpf(a.q)
        nu_steps: list[tuple[Any, Any]] = []
        p_steps: list[tuple[Any, Any]] = []
        inv_steps: list[tuple[Any, Any]] = []
        vir_steps: list[tuple[Any, Any]] = []
        for x in z_ladder:
            exact_nu = _polylog(af + 1, x, eta)
            series_nu = _poly_value(nu_z, z, x)
            nu_steps.append((x, series_nu - exact_nu))

            # the pressure integral by quadrature: P/(D Gamma(a+1) t^(a+2)) = int u^a g(u) du / Gamma(a+1)
            def weight(u: Any, zz: Any = x) -> Any:
                return u**af * (-eta * mp.log(1 - eta * zz * mp.exp(-u)))

            exact_p = mp.quad(weight, [0, 1, 10, 60, 160]) / mp.gamma(af + 1)
            series_p = _poly_value(p_z, z, x)
            p_steps.append((x, series_p - exact_p))
            rows.append(
                ErrorRow(
                    label=f"z = {_nstr(x)}",
                    exact=f"nu = {_nstr(exact_nu)}; p = {_nstr(exact_p)}",
                    approximate=f"{_nstr(series_nu)}; {_nstr(series_p)}",
                    error=f"{_nstr(series_nu - exact_nu)}; {_nstr(series_p - exact_p)}",
                    note="the series in z minus the polylogarithm (nu) and the quadrature (p)",
                )
            )
        # the inverse series, checked by substitution into the exact nu(z)
        for x in z_ladder:
            series_z = _poly_value(z_nu, nu, x)
            back = _polylog(af + 1, series_z, eta)
            inv_steps.append((x, back - x))
            rows.append(
                ErrorRow(
                    label=f"nu = {_nstr(x)}",
                    exact=f"nu = {_nstr(x)}",
                    approximate=f"nu(z(nu)) = {_nstr(back)}",
                    error=_nstr(back - x),
                    note="the truncated inverse series put into the exact polylogarithm",
                )
            )
        if order >= 2:
            for x in z_ladder:
                exact_z = mp.findroot(
                    lambda zz, t=x: _polylog(af + 1, zz, eta) - t,
                    _poly_value(z_nu, nu, x),
                    tol=mp.mpf(10) ** -(DPS - 8),
                )
                exact_ratio = _polylog(af + 2, exact_z, eta) / x
                series_ratio = _poly_value(virial, nu, x)
                vir_steps.append((x, series_ratio - exact_ratio))
                rows.append(
                    ErrorRow(
                        label=f"nu = {_nstr(x)} (virial)",
                        exact=f"P/(n kT) = {_nstr(exact_ratio)}",
                        approximate=_nstr(series_ratio),
                        error=_nstr(series_ratio - exact_ratio),
                        note="the virial series against the root of the exact density equation",
                    )
                )
    checks = [
        _exponent_check(
            "residual_order",
            "nu",
            nu_steps,
            order + 1,
            f"the error of the order-{order} series for nu falls like z^{order + 1} against mpmath's "
            "polylogarithm",
        ),
        _exponent_check(
            "residual_order",
            "p",
            p_steps,
            order + 1,
            f"the error of the order-{order} series for the pressure falls like z^{order + 1} against "
            "a quadrature of the pressure integral",
        ),
        _exponent_check(
            "residual_order",
            "z",
            inv_steps,
            order + 1,
            f"substituting the inverse series into the exact nu(z) leaves an error of order nu^{order + 1}",
        ),
    ]
    if order >= 2:
        checks.append(
            _exponent_check(
                "residual_order",
                "virial",
                vir_steps,
                order,
                f"the virial series to nu^{order - 1} has error O(nu^{order}) against the exact "
                "P/(n kT) at the root of the density equation",
            )
        )
    return rows, checks


def fugacity(
    request: StatMechInput, limits: Limits
) -> tuple[list[StatStep], list[StatQuantity], list[Condition], Approximation]:
    if request.gas_statistics is None:
        raise Refusal(
            "assumptions_insufficient",
            "give the statistics of the gas, bose or fermi: it is your choice",
        )
    gas = _read_gas(request, limits, need_n=False)
    eta = 1 if request.gas_statistics == "bose" else -1
    order = request.order
    z = sp.Symbol("z", positive=True)
    nu = sp.Symbol("nu", positive=True)
    nu_z, p_z, z_nu, virial = _fugacity_series(gas.a, eta, order, z, nu)
    rows, checks = measure_fugacity(gas.a, eta, order, z, nu, nu_z, p_z, z_nu, virial)

    def quantity(
        name: str, title: str, lhs: str, expr: sp.Expr, route: str, chk: StatCheck
    ) -> StatQuantity:
        return StatQuantity(
            name=name,
            title=title,
            latex=rf"{lhs} \simeq {to_latex(expr)}",
            text=f"{lhs} ~ {to_text(expr)}",
            result_kind="asymptotic",
            route=route,
            checks=[chk],
        )

    quantities = [
        quantity(
            "nu_series",
            f"Density in the fugacity, order {order}",
            r"\nu",
            nu_z,
            "sum over k of eta^(k-1) z^k / k^(a+1): the polylogarithm of the density integral",
            checks[0],
        ),
        quantity(
            "p_series",
            f"Pressure in the fugacity, order {order}",
            r"\tilde{p}",
            p_z,
            "sum over k of eta^(k-1) z^k / k^(a+2), from the grand potential",
            checks[1],
        ),
        quantity(
            "z_series",
            f"Fugacity in the density, order {order}",
            "z",
            z_nu,
            "reversion of the series for nu",
            checks[2],
        ),
    ]
    if order >= 2:
        quantities.append(
            quantity(
                "virial",
                f"Virial form P/(n kT), order {order - 1} in nu",
                r"\frac{P}{n k T}",
                virial,
                "the ratio of the two series with z eliminated",
                checks[3],
            )
        )
    steps = [
        _gas_step(
            gas, f"{request.gas_statistics.capitalize()} gas with a power-law density of states"
        )
    ]
    steps.append(
        StatStep(
            name="expansion",
            title="Fugacity expansion",
            latex=r"\nu \equiv \frac{n}{D\,\Gamma(a+1)\,(kT)^{a+1}},\qquad "
            r"\tilde p \equiv \frac{P}{D\,\Gamma(a+1)\,(kT)^{a+2}},\qquad "
            r"\eta = " + ("+1" if eta == 1 else "-1"),
            result_kind="asymptotic",
            conditions=[
                Condition(
                    latex=r"z \ll 1" + (r",\ z < 1" if eta == 1 else ""),
                    established=False,
                    how="an assumption: the gas is far from degenerate; the measured error table is below",
                )
            ],
        )
    )
    approx = Approximation(
        method="fugacity",
        assumptions=[
            f"{request.gas_statistics.capitalize()} statistics with the user's degeneracy and density of states",
            "the fugacity z is small (a non-degenerate gas); D is the degeneracy times A, per unit volume",
            "nu is the density in units of D Gamma(a+1) (kT)^(a+1); for 3-D free particles a = 1/2 and "
            "nu = n lambda^3 / (degeneracy) with the thermal wavelength lambda",
        ],
        parameter="z (or nu)",
        order=f"truncation error O(z^{order + 1}) for nu and the pressure, O(nu^{order + 1}) for z(nu)"
        + (f", O(nu^{order}) for the virial form" if order >= 2 else ""),
        validity="radius of convergence z < 1 (Bose: the series ends at the condensation point for a > 0); an "
        "expansion of a non-degenerate gas, never of a degenerate one",
        error_table=rows,
    )
    return steps, quantities, _gas_conditions(gas), approx


# -- Bose-Einstein condensation ------------------------------------------------------------------------------
def _bose_integral(s: Any, mu: Any = 0, t: Any = 1) -> Any:
    """Integral of E^s / (exp((E - mu)/t) - 1) over (0, oo) by quadrature (mu <= 0)."""

    def f(e: Any) -> Any:
        return e**s / mp.expm1((e - mu) / t)

    points = [mp.mpf(0), t / 4, t, 5 * t, 20 * t, 60 * t, (_SPREAD + 30) * t]
    return mp.quad(f, points)


def measure_bec(
    a: sp.Rational,
    tc_value: Any,
    d_value: Any,
    n_value: Any,
    fraction: Any,
) -> tuple[list[ErrorRow], list[StatCheck]]:
    """Checks in the user's units: ``tc_value`` (kT_c), ``d_value`` (D) and ``n_value`` come from one sample
    of the user's symbols; ``fraction(r)`` is the candidate condensate fraction as a function of T/T_c."""
    rows: list[ErrorRow] = []
    with mp.workdps(DPS):
        af = mp.mpf(a.p) / mp.mpf(a.q)
        tc = mp.mpf(tc_value)
        # n at T_c and mu = 0 against the quadrature of the Bose integral
        n_tc = d_value * _bose_integral(af, 0, tc)
        rows.append(
            ErrorRow(
                label="T = T_c, mu = 0",
                exact=f"n from quadrature = {_nstr(n_tc)}",
                approximate=f"n = {_nstr(n_value)}",
                error=_nstr(n_value - n_tc),
                note="the Bose integral at mu = 0 against the density that defines T_c",
            )
        )
        tc_ok = abs(n_tc - n_value) <= mp.mpf(10) ** -20 * abs(n_value)
        frac_agreed = 0
        ratios = (mp.mpf("0.5"), mp.mpf("0.8"), mp.mpf("0.95"))
        for r in ratios:
            n_excited = d_value * _bose_integral(af, 0, r * tc)
            exact_fraction = 1 - n_excited / n_value
            candidate = mp.mpf(str(fraction(r)))
            good = abs(candidate - exact_fraction) <= mp.mpf(10) ** -20
            frac_agreed += bool(good)
            rows.append(
                ErrorRow(
                    label=f"T/T_c = {_nstr(r)}",
                    exact=f"N_0/N = {_nstr(exact_fraction)}",
                    approximate=_nstr(candidate),
                    error=_nstr(candidate - exact_fraction),
                    note="condensate fraction: 1 - (excited states at mu = 0 by quadrature)/n",
                )
            )
        # mu(T) above T_c from the density equation, by the polylogarithm, then confirmed by quadrature
        deltas = (mp.mpf("0.1"), mp.mpf("0.01"), mp.mpf("0.001"))
        mus: list[Any] = []
        quad_agreed = 0
        for delta in deltas:
            t = tc * (1 + delta)
            target = n_value / (d_value * mp.gamma(af + 1) * t ** (af + 1))
            eps = mp.findroot(
                lambda e, tt=target: mp.polylog(af + 1, mp.exp(-e)) - tt,
                (mp.mpf(10) ** -30, mp.mpf(60)),
                solver="illinois",
                tol=mp.mpf(10) ** -(DPS - 8),
                maxsteps=400,
            )
            mu = -eps * t
            mus.append(mu)
            n_back = d_value * _bose_integral(af, mu, t)
            quad_agreed += abs(n_back - n_value) <= mp.mpf(10) ** -20 * abs(n_value)
            rows.append(
                ErrorRow(
                    label=f"T/T_c = 1 + {_nstr(delta)}",
                    exact=f"mu/(kT) = {_nstr(-eps)}",
                    approximate="0 at T_c",
                    error=_nstr(-eps),
                    note="mu from the density equation (polylogarithm), checked by quadrature",
                )
            )
        shrinking = all(m < 0 for m in mus) and all(
            abs(big) > abs(small) for big, small in itertools.pairwise(mus)
        )
    checks = [
        StatCheck(
            name="quadrature",
            subject="T_c",
            passed=bool(tc_ok),
            points=1,
            agreed=int(bool(tc_ok)),
            detail="the Bose integral at mu = 0 and T = T_c, by quadrature, gives the density n",
        ),
        StatCheck(
            name="quadrature",
            subject="condensate_fraction",
            passed=frac_agreed == len(ratios),
            points=len(ratios),
            agreed=frac_agreed,
            detail="1 - (excited states at mu = 0 by quadrature)/n equals the formula at T/T_c = 0.5, 0.8, 0.95",
        ),
        StatCheck(
            name="quadrature",
            subject="mu",
            passed=bool(shrinking) and quad_agreed == len(deltas),
            points=len(deltas),
            agreed=quad_agreed if shrinking else 0,
            detail="for T just above T_c the density equation gives mu < 0 that shrinks towards 0 as T "
            "approaches T_c, and the quadrature of the Bose integral at that mu returns n",
        ),
    ]
    return rows, checks


def bec(
    request: StatMechInput, limits: Limits
) -> tuple[list[StatStep], list[StatQuantity], list[Condition], Approximation]:
    if request.gas_statistics == "fermi":
        raise Refusal("ensemble_mismatch", "Bose-Einstein condensation needs Bose statistics")
    gas = _read_gas(request, limits, need_n=True)
    density = _density(gas)
    a = gas.a
    if a <= 0:
        raise Refusal(
            "divergent",
            "no condensation transition: the Bose integral at mu = 0 behaves like the integral of "
            f"E^({a - 1}) near E = 0, which diverges unless a > 0, so mu stays below 0 at every T > 0",
        )
    s = a + 1
    t_c_formula = (density / (gas.D * sp.gamma(s) * sp.zeta(s))) ** (1 / s)
    tc_expr = sp.simplify(t_c_formula / gas.kB)
    ratio = sp.Symbol("t", positive=True)
    fraction_expr = 1 - ratio**s
    ok_all: list[StatCheck] = []
    rows: list[ErrorRow] = []
    for k in range(2):
        vals = _sample(gas, k)
        r, c = measure_bec(
            a,
            _value(t_c_formula, vals),
            _value(gas.D, vals),
            _value(density, vals),
            lambda q: sp.N(fraction_expr.subs(ratio, sp.Float(str(q), DPS + 5)), DPS + 5),
        )
        rows += r
        ok_all = (
            c
            if not ok_all
            else [
                old.model_copy(
                    update={
                        "passed": bool(old.passed) and bool(new.passed),
                        "points": old.points + new.points,
                        "agreed": old.agreed + new.agreed,
                    }
                )
                for old, new in zip(ok_all, c, strict=True)
            ]
        )
    quantities = [
        StatQuantity(
            name="T_c",
            title="Condensation temperature",
            latex=rf"T_c = {to_latex(tc_expr)}",
            text=f"T_c = {to_text(tc_expr)}",
            result_kind="exact",
            route="n = D Gamma(a+1) zeta(a+1) (k T_c)^(a+1) (Bose integral at mu = 0)",
            checks=[ok_all[0]],
        ),
        StatQuantity(
            name="condensate_fraction",
            title="Condensate fraction below T_c",
            latex=rf"\frac{{N_0}}{{N}} = 1 - \left(\frac{{T}}{{T_c}}\right)^{{{to_latex(s)}}}",
            text=f"N_0/N = 1 - (T/T_c)**({s})",
            result_kind="exact",
            route="the excited states at mu = 0 scale like T^(a+1)",
            checks=[ok_all[1]],
        ),
        StatQuantity(
            name="mu_at_tc",
            title="Chemical potential at and below T_c",
            latex=r"\mu \to 0^{-}\ \text{as } T \to T_c^{+},\quad \mu = 0\ \text{for } T \le T_c",
            text="mu -> 0 as T -> T_c from above; mu = 0 for T <= T_c (thermodynamic limit)",
            result_kind="exact",
            route="the density equation solved above T_c",
            checks=[ok_all[2]],
        ),
    ]
    steps = [_gas_step(gas, "Bose gas with a power-law density of states")]
    conditions = [
        *_gas_conditions(gas),
        Condition(
            latex=r"a > 0",
            established=True,
            how="the Bose integral at mu = 0 converges only for a > 0 (the exponent is a rational number "
            "above 0), so a condensation transition exists",
        ),
    ]
    approx = Approximation(
        method="bec",
        assumptions=[
            "Bose statistics with the user's degeneracy and density of states A En^a",
            "the thermodynamic limit: the ground state is macroscopically occupied below T_c and mu = 0",
            "the density of states is the continuum one (the ground state is counted separately)",
        ],
        parameter="T/T_c",
        order="the formulas are exact in the thermodynamic limit for this density of states; "
        "finite-size and interaction corrections are not described",
        validity="a noninteracting gas whose density of states is A En^a; the fraction applies for T < T_c",
        error_table=rows,
    )
    return steps, quantities, conditions, approx


def gas_method(
    request: StatMechInput, limits: Limits
) -> tuple[list[StatStep], list[StatQuantity], list[Condition], Approximation]:
    runners = {"sommerfeld": sommerfeld, "fugacity": fugacity, "bec": bec}
    if request.method not in runners:
        raise Refusal("parse_error", "name a gas method: sommerfeld, fugacity or bec")
    return runners[request.method](request, limits)
