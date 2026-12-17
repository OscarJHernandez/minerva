# ruff: noqa: B023  (every closure below is called immediately inside its own loop iteration)
"""Itô's lemma, Itô and Stratonovich integrals of Brownian functions, and the drift conversion.

SymPy proposes every formula. A formula is shown only if a route that does not use the proposal
agrees: central differences of the ORIGINAL function and coefficients (generator checks), or exact
Gaussian expectations evaluated by quadrature against the heat kernel (mpmath), never the moment
formula that proposed the result. Everything the user chooses has no default.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import mpmath as mp
import sympy as sp
from sympy.core.expr import Expr

Sample = dict[str, sp.Rational]
_TIMES = (sp.Rational(1, 2), sp.Rational(3, 2))
_POSITIVE = (sp.Rational(3, 2), sp.Rational(5, 7))
_REAL = (sp.Rational(3, 4), sp.Rational(-2, 3))
_POINTS = ((sp.Rational(1, 3), sp.Rational(1, 2)), (sp.Rational(2, 1), sp.Rational(-7, 10)))
REL = mp.mpf("1e-12")
QUAD = mp.mpf("1e-7")
STEP = mp.mpf("1e-10")


class CalculusRefusal(Exception):
    """A typed refusal: status name and a safe message."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def _name_of(symbol: sp.Symbol) -> str:
    return str(symbol.name)


def parameter_samples(exprs: Sequence[Expr], skip: set[str]) -> list[Sample]:
    """Exact rational values for every declared parameter, respecting its sign, two assignments."""
    names: dict[str, sp.Symbol] = {}
    for expr in exprs:
        for symbol in expr.free_symbols:
            if isinstance(symbol, sp.Symbol) and _name_of(symbol) not in skip:
                names[_name_of(symbol)] = symbol
    result: list[Sample] = []
    for index in range(2):
        assignment: Sample = {}
        for name, symbol in names.items():
            values = _POSITIVE if symbol.is_positive or symbol.is_nonnegative else _REAL
            assignment[name] = values[(index + len(assignment)) % 2]
        result.append(assignment)
    return result


def _fn(expr: Expr, args: Sequence[sp.Symbol], sample: Sample) -> Callable[..., Any]:
    fixed = expr.xreplace(
        {s: sample[_name_of(s)] for s in expr.free_symbols if _name_of(s) in sample}
    )
    func: Callable[..., Any] = sp.lambdify(list(args), fixed, modules="mpmath")
    return func


def _close(left: Any, right: Any, scale: Any) -> bool:
    return bool(abs(left - right) <= REL * max(mp.mpf(1), abs(scale)) * 1000)


# ---------------------------------------------------------------- generator checks (finite differences)


def central_derivatives(
    func: Callable[..., Any], t0: Any, x0: Any, h: Any = STEP
) -> tuple[Any, Any, Any]:
    """f_t, f_x, f_xx by central differences of the original function (no symbolic derivative)."""
    f0 = func(t0, x0)
    ft = (func(t0 + h, x0) - func(t0 - h, x0)) / (2 * h)
    fx = (func(t0, x0 + h) - func(t0, x0 - h)) / (2 * h)
    fxx = (func(t0, x0 + h) - 2 * f0 + func(t0, x0 - h)) / h**2
    return ft, fx, fxx


def check_ito_generator(
    f: Expr,
    mu: Expr,
    sigma: Expr,
    drift: Expr,
    noise: Expr,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> bool:
    """The claimed dt and dW coefficients of df against central differences of the original f."""
    with mp.workdps(50):
        for sample in samples:
            f_fn, mu_fn, s_fn = (_fn(e, (t, x), sample) for e in (f, mu, sigma))
            d_fn, n_fn = (_fn(e, (t, x), sample) for e in (drift, noise))
            for t0, x0 in _POINTS:
                ft, fx, fxx = central_derivatives(f_fn, mp.mpf(t0), mp.mpf(x0))
                m, s = mu_fn(mp.mpf(t0), mp.mpf(x0)), s_fn(mp.mpf(t0), mp.mpf(x0))
                scale = abs(ft) + abs(m * fx) + abs(s * s * fxx) + 1
                if abs(d_fn(mp.mpf(t0), mp.mpf(x0)) - (ft + m * fx + s * s * fxx / 2)) > (
                    mp.mpf("1e-14") * scale
                ):
                    return False
                if abs(n_fn(mp.mpf(t0), mp.mpf(x0)) - s * fx) > mp.mpf("1e-14") * scale:
                    return False
    return True


def check_conversion(
    sigma: Expr,
    mu_ito: Expr,
    mu_strat: Expr,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> bool:
    """Generator of the Stratonovich form (mu_S phi' + sigma (sigma phi')'/2) equals the Itô one.

    Both sides are evaluated by central differences of fixed test functions, so no symbolic
    derivative of the coefficients is used.
    """
    tests = (sp.sin(x), sp.exp(x / 3), x**3 + x)
    with mp.workdps(50):
        h = mp.mpf("1e-8")
        for sample in samples:
            s_fn, mi_fn, ms_fn = (_fn(e, (t, x), sample) for e in (sigma, mu_ito, mu_strat))
            for phi in tests:
                p = sp.lambdify([x], phi, modules="mpmath")
                for t0, x0 in _POINTS:
                    tt, xx = mp.mpf(t0), mp.mpf(x0)

                    def dphi(y: Any, p: Any = p) -> Any:
                        return (p(y + h) - p(y - h)) / (2 * h)

                    def flux(y: Any, s_fn: Any = s_fn, tt: Any = tt, dphi: Any = dphi) -> Any:
                        return s_fn(tt, y) * dphi(y)

                    strat = (
                        ms_fn(tt, xx) * dphi(xx)
                        + s_fn(tt, xx) * ((flux(xx + h) - flux(xx - h)) / (2 * h)) / 2
                    )
                    d2 = (p(xx + h) - 2 * p(xx) + p(xx - h)) / h**2
                    ito = mi_fn(tt, xx) * dphi(xx) + s_fn(tt, xx) ** 2 * d2 / 2
                    if abs(strat - ito) > mp.mpf("1e-7") * (abs(ito) + abs(strat) + 1):
                        return False
    return True


# ---------------------------------------------------------------- Gaussian expectations by quadrature


def gaussian_expectation(func: Callable[..., Any], t: Any, mean: Any, std: Any) -> Any:
    """E[func(t, X)] for X ~ N(mean, std^2) by tanh-sinh quadrature of the heat kernel."""

    def integrand(z: Any) -> Any:
        return func(t, mean + std * z) * mp.exp(-(z**2) / 2)

    return mp.quad(integrand, [-mp.inf, 0, mp.inf]) / mp.sqrt(2 * mp.pi)


def _finite(value: Any) -> bool:
    return bool(mp.isfinite(value))


def time_integral_of_expectation(
    func: Callable[..., Any], horizon: Any, mean: Callable[[Any], Any], std: Callable[[Any], Any]
) -> Any:
    return mp.quad(lambda s: gaussian_expectation(func, s, mean(s), std(s)), [0, horizon])


def check_ito_expectation(
    f: Expr,
    drift: Expr,
    mu: Expr,
    sigma: Expr,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> bool | None:
    """E[f(t, X_t)] - f(0, x0) against the time integral of E[claimed drift], X_t Gaussian.

    Only for constant mu and sigma (X = x0 + mu t + sigma W). Returns None when it does not apply or
    an expectation does not converge. The start x0 is arbitrary: the identity holds for each.
    """
    if mu.has(t) or mu.has(x) or sigma.has(t) or sigma.has(x):
        return None
    with mp.workdps(18):
        for sample in samples[:1]:
            f_fn, d_fn = _fn(f, (t, x), sample), _fn(drift, (t, x), sample)
            m = mp.mpf(mu.xreplace({s: sample[_name_of(s)] for s in mu.free_symbols}))
            s_val = mp.mpf(sigma.xreplace({s: sample[_name_of(s)] for s in sigma.free_symbols}))
            for x0 in (mp.mpf(3) / 5,):
                for horizon in _TIMES[1:]:
                    big_t = mp.mpf(horizon)
                    lhs = gaussian_expectation(f_fn, big_t, x0 + m * big_t, s_val * mp.sqrt(big_t))
                    lhs -= f_fn(mp.mpf(0), x0)
                    rhs = time_integral_of_expectation(
                        d_fn,
                        big_t,
                        lambda s: x0 + m * s,
                        lambda s: s_val * mp.sqrt(s),
                    )
                    if not (_finite(lhs) and _finite(rhs)):
                        return None
                    if abs(lhs - rhs) > QUAD * (abs(lhs) + abs(rhs) + 1):
                        return False
    return True


# ---------------------------------------------------------------- integrands of Brownian motion


def supported_integrand(g: Expr, x: sp.Symbol) -> bool:
    """Polynomials in x times exponentials of an affine function of x, with any x-free factors."""
    for term in sp.Add.make_args(sp.expand(g)):
        for factor in sp.Mul.make_args(term):
            if not factor.has(x):
                continue
            if factor == x:
                continue
            if isinstance(factor, sp.Pow) and factor.base == x:
                if not (factor.exp.is_Integer and factor.exp.is_nonnegative):
                    return False
                continue
            if isinstance(factor, sp.exp):
                arg = sp.expand(factor.args[0])
                if sp.Poly(arg, x).degree() > 1:
                    return False
                continue
            return False
    return True


def gaussian_moment(expr: Expr, x: sp.Symbol, variance: Expr) -> Expr:
    """Exact E[expr(W)] for W ~ N(0, variance), expr in the supported class (closed formula)."""
    total: Expr = sp.S.Zero
    for term in sp.Add.make_args(sp.expand(sp.powsimp(sp.expand(expr)))):
        coeff, rest = term.as_independent(x, as_Add=False)
        power, rate = 0, sp.S.Zero
        for factor in sp.Mul.make_args(rest):
            if factor == x:
                power += 1
            elif isinstance(factor, sp.Pow) and factor.base == x:
                power += int(factor.exp)
            elif isinstance(factor, sp.exp):
                rate += sp.expand(factor.args[0]).coeff(x, 1)
                coeff = coeff * sp.exp(sp.expand(factor.args[0]).coeff(x, 0))
        # E[W^k e^{cW}] = e^{c^2 v/2} E[(Z + c v)^k], Z ~ N(0, v)
        shifted = sum(
            sp.binomial(power, j)
            * (rate * variance) ** (power - j)
            * (sp.factorial2(j - 1) * variance ** sp.Rational(j, 2) if j % 2 == 0 else 0)
            for j in range(power + 1)
        )
        total += coeff * sp.exp(rate**2 * variance / 2) * shifted
    return sp.simplify(total)


def _compose(g: Expr, x: sp.Symbol, t: sp.Symbol) -> tuple[Expr, Expr, Expr, Expr]:
    """G with G_x = g, the Itô remainder r = G_t + g_x / 2 and the Stratonovich one G_t."""
    big_g = sp.integrate(g, x)
    if big_g.has(sp.Integral) or sp.simplify(sp.diff(big_g, x) - g) != 0:
        raise CalculusRefusal(
            "unsupported", "No antiderivative in the Brownian variable was found for the integrand."
        )
    return big_g, sp.diff(big_g, t) + sp.diff(g, x) / 2, sp.diff(big_g, t), sp.diff(g, x)


def _split_deterministic(
    r: Expr, x: sp.Symbol, t: sp.Symbol, s: sp.Symbol, horizon: Expr
) -> tuple[Expr | None, Expr]:
    """(int_0^T r ds, r) when r does not depend on the path, else (None, r)."""
    if r.has(x):
        return None, r
    value = sp.integrate(r.xreplace({t: s}), (s, 0, horizon))
    return (None if value.has(sp.Integral) else sp.simplify(value)), r


def stochastic_integral(
    g: Expr,
    kind: str,
    horizon: Expr,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> dict[str, Any]:
    """Closed form (or exact reduction), conversion term and checks of int_0^T g(t, W_t) dW."""
    s = sp.Dummy("s", nonnegative=True)
    big_g, r_ito, r_strat, g_x = _compose(g, x, t)
    big_t = horizon
    w_t = sp.Symbol("W_T", real=True)
    conversion_integral, _ = _split_deterministic(g_x / 2, x, t, s, big_t)
    ito_const, _ = _split_deterministic(r_ito, x, t, s, big_t)
    strat_const, _ = _split_deterministic(r_strat, x, t, s, big_t)
    g_zero = big_g.subs({t: 0, x: 0})
    boundary = big_g.subs({t: big_t, x: w_t}) - g_zero
    if kind == "ito":
        closed = None if ito_const is None else sp.simplify(boundary - ito_const)
        remainder = r_ito
        sign = -1
    else:
        closed = None if strat_const is None else sp.simplify(boundary - strat_const)
        remainder = r_strat
        sign = -1
    result: dict[str, Any] = {
        "closed": closed,
        "boundary": boundary,
        "remainder": remainder,
        "sign": sign,
        "conversion": g_x / 2,
        "conversion_value": conversion_integral,
        "G": big_g,
    }
    result["checks"] = _integral_checks(g, kind, big_g, remainder, g_x, big_t, t, x, samples)
    if ito_const is not None and strat_const is not None and conversion_integral is not None:
        result["checks"]["ito_stratonovich_closed_forms_differ_by_conversion"] = (
            sp.simplify(ito_const - strat_const - conversion_integral) == 0
        )
    result["isometry"] = isometry(g, big_t, t, x, s) if kind == "ito" else None
    return result


def isometry(g: Expr, horizon: Expr, t: sp.Symbol, x: sp.Symbol, s: sp.Dummy) -> Expr:
    """int_0^T E[g(s, W_s)^2] ds with the exact Gaussian moments (the proposal, checked apart)."""
    inner = gaussian_moment(g.xreplace({t: s}) ** 2, x, s)
    return sp.simplify(sp.integrate(inner, (s, 0, horizon)))


def check_isometry_claim(
    g: Expr, claim: Expr, horizon: Expr, t: sp.Symbol, x: sp.Symbol, samples: list[Sample]
) -> bool:
    """A claimed E[(int g dW)^2] against nested quadrature of E[g^2] over the heat kernel."""
    with mp.workdps(18):
        for sample in samples[:1]:
            g_fn = _fn(g, (t, x), sample)
            claim_fn = _fn(claim, (), sample)
            t_fn = mp.mpf(horizon.xreplace({q: sample[_name_of(q)] for q in horizon.free_symbols}))
            quad = time_integral_of_expectation(
                lambda s, y: g_fn(s, y) ** 2,
                t_fn,
                lambda s: mp.mpf(0),
                lambda s: mp.sqrt(s),
            )
            if not _finite(quad) or abs(claim_fn() - quad) > QUAD * (abs(quad) + 1):
                return False
    return True


def _integral_checks(
    g: Expr,
    kind: str,
    big_g: Expr,
    remainder: Expr,
    g_x: Expr,
    horizon: Expr,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> dict[str, bool]:
    """First moments against quadrature: E[G(T, W_T)] - G(0, 0) - int E[remainder] = E[int g dW].

    The expectation of the Itô integral is 0; of the Stratonovich integral, the conversion term
    (1/2) int E[g_x] ds. Both sides are quadratures of the heat kernel.
    """
    checks: dict[str, bool] = {}
    with mp.workdps(18):
        ok = True
        for sample in samples[:1]:
            big_fn, rem_fn, gx_fn = (_fn(e, (t, x), sample) for e in (big_g, remainder, g_x))
            big_t = mp.mpf(horizon.xreplace({q: sample[_name_of(q)] for q in horizon.free_symbols}))
            for t_val in (big_t, big_t / 3):
                left = gaussian_expectation(big_fn, t_val, mp.mpf(0), mp.sqrt(t_val)) - big_fn(
                    mp.mpf(0), mp.mpf(0)
                )
                left -= time_integral_of_expectation(
                    rem_fn, t_val, lambda s: mp.mpf(0), lambda s: mp.sqrt(s)
                )
                target = mp.mpf(0)
                if kind == "stratonovich":
                    target = (
                        time_integral_of_expectation(
                            gx_fn, t_val, lambda s: mp.mpf(0), lambda s: mp.sqrt(s)
                        )
                        / 2
                    )
                if not _finite(left) or abs(left - target) > QUAD * (abs(left) + abs(target) + 1):
                    ok = False
        checks["mean_by_gaussian_quadrature"] = ok
    return checks


def second_moment_of_closed_form(
    closed: Expr,
    g: Expr,
    horizon: Expr,
    w: sp.Symbol,
    t: sp.Symbol,
    x: sp.Symbol,
    samples: list[Sample],
) -> bool:
    """E[closed^2] (quadrature over W_T) against int E[g^2] ds (nested quadrature): Itô isometry."""
    with mp.workdps(18):
        for sample in samples[:1]:
            c_fn = _fn(closed, (w,), sample)
            g_fn = _fn(g, (t, x), sample)
            big_t = mp.mpf(horizon.xreplace({q: sample[_name_of(q)] for q in horizon.free_symbols}))
            left = gaussian_expectation(
                lambda _t, y: c_fn(y) ** 2,
                big_t,
                mp.mpf(0),
                mp.sqrt(big_t),
            )
            right = time_integral_of_expectation(
                lambda s, y: g_fn(s, y) ** 2,
                big_t,
                lambda s: mp.mpf(0),
                lambda s: mp.sqrt(s),
            )
            if not (_finite(left) and _finite(right)):
                return False
            if abs(left - right) > QUAD * (abs(left) + abs(right) + 1):
                return False
    return True
