"""Time series on the user's explicit numbers: sample ACF, ARMA theory, spectral density, Yule-Walker, Kalman.

Exact rational arithmetic (SymPy) is the main route. Every result is shown only after checks that share no code
with it: a direct numerical sum at 60 digits (mpmath), a defining identity (the psi-weight series, the spectral
integral, the normal equations), a second algorithm (Levinson-Durbin, the Joseph form) or the joint Gaussian
of all states and observations conditioned directly. A failed check withholds every row.

Conventions are the user's or are stated in the result: the ARMA sign convention is
phi(B) X_t = theta(B) Z_t with phi(z) = 1 - phi_1 z - phi_2 z^2 and theta(z) = 1 + theta_1 z + theta_2 z^2
(Brockwell & Davis), and the state space model is x_t = F x_{t-1} + w_t, y_t = H x_t + v_t with x_0 ~ N(m0, P0).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import mpmath as mp
import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field
from sympy.polys.matrices import DomainMatrix

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import (
    DIGITS,
    InputError,
    all_passed,
    check,
    column,
    matrix,
    rational,
    row,
)

Action = Literal["acf", "arma", "spectral_density", "yule_walker", "kalman", "rts"]

MAX_STATE = 2
MAX_STEPS = 8
MAX_LAG = 10
MAX_ORDER = 2


class TimeSeriesInput(BaseModel):
    """One action on the user's series, ARMA coefficients or state space model (exact numbers as text)."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "acf: sample autocovariance and autocorrelation of `series` up to `max_lag` with the user's `divisor`. "
            "arma: stationarity, invertibility, psi-weights and the theoretical autocovariances of AR(p)/MA(q)/"
            "ARMA(p,q) (p, q <= 2). spectral_density: closed-form spectral density of the same model. "
            "yule_walker: AR(p) from sample autocovariances. kalman: filtered means and covariances and the "
            "innovations log-likelihood of a linear Gaussian state space model. rts: the same plus the "
            "Rauch-Tung-Striebel smoothed estimates."
        )
    )
    series: Vector | None = Field(
        default=None, description="acf: the observed series (at most 8 values)."
    )
    max_lag: int | None = Field(default=None, ge=0, le=7, description="acf: the largest lag k.")
    divisor: Literal["n", "n-k"] | None = Field(
        default=None,
        description="acf: divide the lag-k sum by n or by n-k. The user's convention: ask, never pick.",
    )
    ar: Vector | None = Field(
        default=None,
        description="arma, spectral_density: phi_1..phi_p in phi(z) = 1 - phi_1 z - ... (p <= 2).",
    )
    ma: Vector | None = Field(
        default=None,
        description="arma, spectral_density: theta_1..theta_q in theta(z) = 1 + theta_1 z + ... (q <= 2).",
    )
    sigma2: Entry | None = Field(
        default=None, description="arma, spectral_density: the noise variance sigma^2 > 0."
    )
    nlags: int | None = Field(
        default=None,
        ge=0,
        le=MAX_LAG,
        description="arma, spectral_density: the largest lag h to show.",
    )
    frequencies_over_pi: Vector | None = Field(
        default=None,
        description="spectral_density: optional frequencies w = pi r, given as the rationals r in [0, 1].",
    )
    autocovariances: Vector | None = Field(
        default=None,
        description="yule_walker: sample autocovariances gamma(0), gamma(1), ..., gamma(p).",
    )
    order: int | None = Field(default=None, ge=1, le=7, description="yule_walker: the AR order p.")
    f: Grid | None = Field(
        default=None, description="kalman, rts: transition matrix F (n x n, n <= 2)."
    )
    h: Grid | None = Field(
        default=None, description="kalman, rts: observation matrix H (m x n, m <= 2)."
    )
    q: Grid | None = Field(
        default=None, description="kalman, rts: state noise covariance Q (n x n)."
    )
    r: Grid | None = Field(
        default=None, description="kalman, rts: observation noise covariance R (m x m)."
    )
    initial_mean: Vector | None = Field(
        default=None, description="kalman, rts: the mean m0 of x_0."
    )
    initial_cov: Grid | None = Field(
        default=None, description="kalman, rts: the covariance P0 of x_0."
    )
    observations: Grid | None = Field(
        default=None, description="kalman, rts: y_1..y_T as rows (at most 8 rows of m numbers)."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "convention_missing",
    "not_stationary",
    "not_positive_definite",
    "not_symmetric",
    "singular",
    "constant_series",
    "verification_failed",
    "resource_limit",
]


class TimeSeriesResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: str, status: Status, reason: Reason, message: str) -> TimeSeriesResult:
    return TimeSeriesResult(status=status, action=action, reason=reason, message=message)


def _missing(action: str, what: str) -> TimeSeriesResult:
    return _refuse(
        action,
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"Ask the user for {what}; it is not chosen here.",
    )


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> TimeSeriesResult:
    if not all_passed(checks):
        return TimeSeriesResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=list(checks),
        )
    return TimeSeriesResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=list(checks),
        conditions=conditions or [],
    )


def _dec(value: sp.Basic | mp.mpf, digits: int = 30) -> str:
    with mp.workdps(DIGITS):
        number = mp.mpmathify(sp.N(value, DIGITS + 10)) if isinstance(value, sp.Basic) else value
        return str(mp.nstr(number, digits))


def _mpq(value: sp.Rational | sp.Basic) -> mp.mpf:
    with mp.workdps(DIGITS):
        return mp.mpf(int(value.p)) / mp.mpf(int(value.q))


# --- sample autocovariance -------------------------------------------------------------------------


def _sample_acov(x: Sequence[sp.Rational], k: int, divisor: str) -> list[sp.Rational]:
    """gamma_hat(h) = (1/D) sum_{t=1}^{n-h} (x_t - xbar)(x_{t+h} - xbar), D = n or n - h."""
    n = len(x)
    mean = sum(x, sp.Integer(0)) / n
    d = [v - mean for v in x]
    out: list[sp.Rational] = []
    for h in range(k + 1):
        total = sum((d[t] * d[t + h] for t in range(n - h)), sp.Integer(0))
        out.append(sp.Rational(total / (n if divisor == "n" else n - h)))
    return out


def _acov_numeric(
    x: Sequence[sp.Rational], k: int, divisor: str
) -> tuple[list[mp.mpf], list[float]]:
    """The same quantity from a direct sum at 60 digits and from numpy's correlate at float precision."""
    with mp.workdps(DIGITS):
        xs = [_mpq(v) for v in x]
        n = len(xs)
        mean = mp.fsum(xs) / n
        d = [v - mean for v in xs]
        direct = [
            mp.fsum(a * b for a, b in zip(d, d[h:], strict=False))
            / (n if divisor == "n" else n - h)
            for h in range(k + 1)
        ]
    arr = np.array([float(v) for v in x])
    arr = arr - arr.mean()
    full = np.correlate(arr, arr, mode="full")
    centre = len(arr) - 1
    floats = [
        float(full[centre + h]) / (len(arr) if divisor == "n" else len(arr) - h)
        for h in range(k + 1)
    ]
    return direct, floats


def _acf(series: Sequence[sp.Rational], k: int, divisor: str) -> TimeSeriesResult:
    n = len(series)
    if k > n - 1:
        return _refuse(
            "acf", Status.PARSE_ERROR, "shape_mismatch", f"max_lag must be at most n - 1 = {n - 1}."
        )
    gammas = _sample_acov(series, k, divisor)
    if gammas[0] == 0:
        return _refuse(
            "acf",
            Status.UNSUPPORTED,
            "constant_series",
            "The series is constant, so no autocorrelation is defined.",
        )
    rhos = [g / gammas[0] for g in gammas]
    direct, floats = _acov_numeric(series, k, divisor)
    with mp.workdps(DIGITS):
        agrees_direct = all(
            abs(_mpq(g) - dv) <= mp.mpf("1e-40") for g, dv in zip(gammas, direct, strict=True)
        )
    scale = max(1.0, abs(floats[0]))
    agrees_numpy = all(
        abs(float(g) - fv) <= 1e-9 * scale for g, fv in zip(gammas, floats, strict=True)
    )
    checks = [
        check("Autocovariances agree with a direct sum at 60 digits (mpmath)", agrees_direct),
        check("Autocovariances agree with numpy's correlate (float precision)", agrees_numpy),
        check("rho(0) = 1", rhos[0] == 1),
    ]
    conditions = [
        f"Divisor {'n' if divisor == 'n' else 'n - k'} as the user chose; the mean is the sample mean of all n values."
    ]
    if divisor == "n":
        toeplitz = sp.Matrix(k + 1, k + 1, lambda i, j: gammas[abs(i - j)])
        pd = all(toeplitz[: m + 1, : m + 1].det() >= 0 for m in range(k + 1))
        checks.append(
            check(
                "The (k+1) x (k+1) Toeplitz matrix of autocovariances has nonnegative leading minors",
                pd,
            )
        )
        conditions.append(
            "With divisor n the sample autocovariance sequence is nonnegative definite, so |rho(h)| <= 1."
        )
        checks.append(check("|rho(h)| <= 1 for every lag", all(abs(r) <= 1 for r in rhos)))
    else:
        conditions.append(
            "With divisor n - k the sequence need not be nonnegative definite, and |rho(h)| can exceed 1."
        )
    rows = [
        row("Sample mean", sp.Rational(sum(series, sp.Integer(0)) / len(series))),
        row("Autocovariances gamma_hat(0..k)", sp.Matrix([gammas])),
        row("Autocorrelations rho_hat(0..k)", sp.Matrix([rhos])),
    ]
    for h, (g, r) in enumerate(zip(gammas, rhos, strict=True)):
        rows.append(
            row(
                f"Lag {h}",
                f"\\hat\\gamma({h}) = {sp.latex(g)},\\quad \\hat\\rho({h}) = {sp.latex(r)}",
            )
        )
    return _finish(
        "acf",
        rows,
        checks,
        "Sample autocovariance and autocorrelation from the given series.",
        conditions,
    )


# --- ARMA ------------------------------------------------------------------------------------------


def _causal_exact(coefs: Sequence[sp.Rational]) -> bool:
    """All roots of 1 - c_1 z - c_2 z^2 lie strictly outside the unit circle (Jury conditions, exact)."""
    if not coefs:
        return True
    if len(coefs) == 1:
        return bool(abs(coefs[0]) < 1)
    c1, c2 = coefs
    return bool(abs(c2) < 1 and c2 + c1 < 1 and c2 - c1 < 1)


def _min_root_modulus(coefs: Sequence[sp.Rational]) -> mp.mpf | None:
    """Smallest |z| over the roots of 1 - c_1 z - c_2 z^2 at 60 digits (None: no roots)."""
    cs = list(coefs)
    while cs and cs[-1] == 0:
        cs.pop()
    if not cs:
        return None
    with mp.workdps(DIGITS):
        poly = [-_mpq(c) for c in reversed(cs)] + [mp.mpf(1)]
        roots = mp.polyroots(poly, maxsteps=500, extraprec=200)
        return min(abs(r) for r in roots)


def _causal_numeric(coefs: Sequence[sp.Rational]) -> bool:
    smallest = _min_root_modulus(coefs)
    return True if smallest is None else bool(smallest > 1 + mp.mpf("1e-30"))


def _psi_exact(
    phi: Sequence[sp.Rational], theta: Sequence[sp.Rational], count: int
) -> list[sp.Rational]:
    psi: list[sp.Rational] = []
    for j in range(count):
        value = sp.Integer(1) if j == 0 else (theta[j - 1] if j <= len(theta) else sp.Integer(0))
        for k in range(1, min(j, len(phi)) + 1):
            value += phi[k - 1] * psi[j - k]
        psi.append(sp.Rational(value))
    return psi


def _autocov_exact(
    phi: Sequence[sp.Rational], theta: Sequence[sp.Rational], sigma2: sp.Rational, lags: int
) -> list[sp.Rational]:
    """gamma(0..lags) from the Yule-Walker equations for ARMA (Brockwell & Davis, Section 3.3)."""
    p, q = len(phi), len(theta)
    psi = _psi_exact(phi, theta, q + 1)
    th = [sp.Integer(1), *theta]

    def rhs(h: int) -> sp.Rational:
        return sp.Rational(
            sigma2 * sum((th[j] * psi[j - h] for j in range(h, q + 1)), sp.Integer(0))
        )

    unknown = sp.symbols(f"g0:{p + 1}")
    equations = []
    for h in range(p + 1):
        lhs = unknown[h] - sum(
            (phi[k - 1] * unknown[abs(h - k)] for k in range(1, p + 1)), sp.Integer(0)
        )
        equations.append(sp.Eq(lhs, rhs(h)))
    solution = sp.solve(equations, unknown, dict=True)[0]
    gammas = [sp.Rational(solution[g]) for g in unknown]
    for h in range(p + 1, lags + 1):
        gammas.append(
            sp.Rational(
                sum((phi[k - 1] * gammas[h - k] for k in range(1, p + 1)), sp.Integer(0)) + rhs(h)
                if h <= q
                else sum((phi[k - 1] * gammas[h - k] for k in range(1, p + 1)), sp.Integer(0))
            )
        )
    return gammas[: lags + 1]


def _autocov_from_psi_series(
    phi: Sequence[sp.Rational],
    theta: Sequence[sp.Rational],
    sigma2: sp.Rational,
    lags: int,
    terms: int,
) -> list[mp.mpf]:
    """sigma^2 sum_j psi_j psi_{j+h} with the psi recursion in mpmath at 60 digits (no shared code)."""
    with mp.workdps(DIGITS):
        ph = [_mpq(v) for v in phi]
        th = [_mpq(v) for v in theta]
        psi = [mp.mpf(1)]
        for j in range(1, terms + lags + 1):
            value = th[j - 1] if j <= len(th) else mp.mpf(0)
            for k in range(1, min(j, len(ph)) + 1):
                value += ph[k - 1] * psi[j - k]
            psi.append(value)
        s2 = _mpq(sigma2)
        return [s2 * mp.fsum(psi[j] * psi[j + h] for j in range(terms)) for h in range(lags + 1)]


def _read_arma(
    action: str, data: TimeSeriesInput
) -> tuple[list[sp.Rational], list[sp.Rational], sp.Rational, int] | TimeSeriesResult:
    if data.ar is None and data.ma is None:
        return _missing(action, "the AR coefficients, the MA coefficients or both")
    if data.sigma2 is None:
        return _missing(action, "the noise variance sigma^2")
    if data.nlags is None:
        return _missing(action, "the largest lag to show (nlags)")
    try:
        phi = [rational(v) for v in (data.ar or [])]
        theta = [rational(v) for v in (data.ma or [])]
        sigma2 = rational(data.sigma2)
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    if len(phi) > MAX_ORDER or len(theta) > MAX_ORDER:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "too_large",
            f"At most {MAX_ORDER} AR and {MAX_ORDER} MA coefficients are supported.",
        )
    if not phi and not theta:
        return _missing(action, "at least one AR or MA coefficient")
    if sigma2 <= 0:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "parse_error",
            "The noise variance sigma^2 must be positive.",
        )
    if (phi and phi[-1] == 0) or (theta and theta[-1] == 0):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "parse_error",
            "Leave out trailing zero coefficients: the order is the last nonzero one.",
        )
    if not _causal_exact(phi):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_stationary",
            "The AR polynomial has a root on or inside the unit circle, so there is no stationary solution.",
        )
    return phi, theta, sigma2, data.nlags


def _arma(data: TimeSeriesInput) -> TimeSeriesResult:
    read = _read_arma("arma", data)
    if isinstance(read, TimeSeriesResult):
        return read
    phi, theta, sigma2, nlags = read
    p, q = len(phi), len(theta)
    minus_theta = [-t for t in theta]
    invertible = _causal_exact(minus_theta)
    smallest = _min_root_modulus(phi)
    terms = 40
    if smallest is not None:
        with mp.workdps(DIGITS):
            terms = int(mp.ceil(mp.mpf(170) / mp.log(smallest))) + 20
    if terms > 6000:
        return _refuse(
            "arma",
            Status.RESOURCE_LIMIT,
            "resource_limit",
            "An AR root is too close to the unit circle to check by a numerical psi-weight sum here.",
        )
    gammas = _autocov_exact(phi, theta, sigma2, nlags)
    psi = _psi_exact(phi, theta, max(nlags, q) + 4)
    series = _autocov_from_psi_series(phi, theta, sigma2, nlags, terms)
    with mp.workdps(DIGITS):
        agrees = all(
            abs(_mpq(g) - s) <= mp.mpf("1e-40") * max(1, abs(s))
            for g, s in zip(gammas, series, strict=True)
        )
    rhos = [g / gammas[0] for g in gammas]
    z = sp.Symbol("z")
    phi_poly = 1 - sum((c * z ** (k + 1) for k, c in enumerate(phi)), sp.Integer(0))
    theta_poly = 1 + sum((c * z ** (k + 1) for k, c in enumerate(theta)), sp.Integer(0))
    checks = [
        check(
            "Autocovariances equal sigma^2 sum psi_j psi_(j+h), summed at 60 digits (mpmath)",
            agrees,
        ),
        check(
            "Exact stationarity (Jury conditions) agrees with the numerical AR roots at 60 digits",
            _causal_exact(phi) == _causal_numeric(phi) and _causal_exact(phi),
        ),
        check(
            "Exact invertibility agrees with the numerical MA roots at 60 digits",
            invertible == _causal_numeric(minus_theta),
        ),
        check(
            "gamma(0) = sigma^2 (1 + psi_1^2 + ...) is positive and |gamma(h)| <= gamma(0)",
            gammas[0] > 0 and all(abs(g) <= gammas[0] for g in gammas),
        ),
    ]
    toeplitz = sp.Matrix(nlags + 1, nlags + 1, lambda i, j: gammas[abs(i - j)])
    checks.append(
        check(
            "The Toeplitz matrix of gamma(0..h) is positive definite (leading minors)",
            all(toeplitz[: m + 1, : m + 1].det() > 0 for m in range(nlags + 1)),
        )
    )
    if p == 1 and q == 0:
        closed = [sigma2 * phi[0] ** h / (1 - phi[0] ** 2) for h in range(nlags + 1)]
        checks.append(
            check(
                "AR(1): gamma(h) = sigma^2 phi^h / (1 - phi^2) exactly",
                all(a == b for a, b in zip(gammas, closed, strict=True)),
            )
        )
    if p == 0:
        direct = [
            sigma2
            * sum(([1, *theta][j] * [1, *theta][j + h] for j in range(q + 1 - h)), sp.Integer(0))
            if h <= q
            else sp.Integer(0)
            for h in range(nlags + 1)
        ]
        checks.append(
            check(
                "MA(q): gamma(h) = sigma^2 sum theta_j theta_(j+h), and gamma(h) = 0 for h > q",
                all(a == b for a, b in zip(gammas, direct, strict=True)),
            )
        )
    common = sp.gcd(sp.Poly(phi_poly, z), sp.Poly(theta_poly, z))
    conditions = [
        "Convention: phi(B) X_t = theta(B) Z_t with phi(z) = 1 - phi_1 z - phi_2 z^2 and theta(z) = 1 + theta_1 z + theta_2 z^2; Z_t is white noise with variance sigma^2.",
        "Causal (stationary): every root of phi(z) is outside the unit circle."
        if p
        else "Pure MA: stationary for any theta.",
        "Invertible: every root of theta(z) is outside the unit circle."
        if invertible
        else "Not invertible: a root of theta(z) is on or inside the unit circle (the autocovariances above are unchanged by reflecting such a root, but Z_t is not recoverable from the past of X_t).",
    ]
    if common.degree() > 0:
        conditions.append(
            "phi and theta share a common factor: the model is over-parametrised and reduces to a lower order."
        )
    if p == 0:
        conditions.append(f"MA({q}): the autocorrelation is exactly zero after lag {q}.")
    rows = [
        row("phi(z)", phi_poly),
        row("theta(z)", theta_poly),
        row("psi-weights psi_0, psi_1, ...", sp.Matrix([psi])),
        row("Autocovariances gamma(0..h)", sp.Matrix([gammas])),
        row("Autocorrelations rho(0..h)", sp.Matrix([rhos])),
    ]
    if p:
        rows.append(
            row(
                "Smallest AR root modulus (60-digit numerical value)",
                _dec(smallest if smallest is not None else mp.mpf(0)),
            )
        )
    return _finish(
        "arma",
        rows,
        checks,
        "Theoretical second-order structure of the given ARMA model.",
        conditions,
    )


# --- spectral density ------------------------------------------------------------------------------


def _modulus_squared(coefs: Sequence[sp.Rational], w: sp.Symbol) -> sp.Expr:
    """|sum_k a_k e^{-ikw}|^2 = c_0 + 2 sum_h c_h cos(hw), c_h = sum_k a_k a_(k+h)."""
    c = [
        sum((coefs[k] * coefs[k + h] for k in range(len(coefs) - h)), sp.Integer(0))
        for h in range(len(coefs))
    ]
    return c[0] + 2 * sum((c[h] * sp.cos(h * w) for h in range(1, len(coefs))), sp.Integer(0))


def _spectral(data: TimeSeriesInput) -> TimeSeriesResult:
    read = _read_arma("spectral_density", data)
    if isinstance(read, TimeSeriesResult):
        return read
    phi, theta, sigma2, nlags = read
    w = sp.Symbol("omega", real=True)
    density = (
        sigma2
        / (2 * sp.pi)
        * _modulus_squared([sp.Integer(1), *theta], w)
        / _modulus_squared([sp.Integer(1), *[-c for c in phi]], w)
    )
    f_closed = sp.lambdify(w, density, modules="mpmath")

    def direct(omega: mp.mpf) -> mp.mpf:
        e = mp.expj(-omega)
        num = abs(1 + sum((_mpq(c) * e ** (k + 1) for k, c in enumerate(theta)), mp.mpf(0))) ** 2
        den = abs(1 - sum((_mpq(c) * e ** (k + 1) for k, c in enumerate(phi)), mp.mpf(0))) ** 2
        return _mpq(sigma2) / (2 * mp.pi) * num / den

    gammas = _autocov_exact(phi, theta, sigma2, nlags)
    with mp.workdps(DIGITS):
        samples = [mp.pi * mp.mpf(k) / 7 for k in range(-7, 8)]
        pointwise = all(abs(mp.mpf(f_closed(s)) - direct(s)) <= mp.mpf("1e-40") for s in samples)
    with mp.workdps(40):
        cuts = [-mp.pi + 2 * mp.pi * i / 16 for i in range(17)]
        integrals = [
            mp.quad(lambda x, h=h: direct(x) * mp.cos(h * x), cuts) for h in range(nlags + 1)
        ]
        quad_ok = all(
            abs(i - _mpq(g)) <= mp.mpf("1e-20") * max(1, abs(_mpq(g)))
            for i, g in zip(integrals, gammas, strict=True)
        )
    checks = [
        check(
            "The closed form equals |theta(e^{-iw})|^2 / |phi(e^{-iw})|^2 evaluated with complex numbers at 60 digits (15 frequencies)",
            pointwise,
        ),
        check(
            "The integral of f(w) cos(h w) over [-pi, pi] equals gamma(h) by quadrature, h = 0..nlags",
            quad_ok,
        ),
        check(
            "f is nonnegative and even (checked on the sample frequencies)",
            all(direct(s) >= 0 and abs(direct(s) - direct(-s)) < mp.mpf("1e-40") for s in samples),
        ),
    ]
    rows = [
        row("Spectral density f(omega), -pi <= omega <= pi", density),
        row("f(0)", sp.simplify(density.subs(w, 0))),
        row("f(pi)", sp.simplify(density.subs(w, sp.pi))),
    ]
    if data.frequencies_over_pi:
        try:
            for text in data.frequencies_over_pi:
                r = rational(text)
                if not 0 <= r <= 1:
                    raise InputError(
                        "Give each frequency as a rational r with 0 <= r <= 1 (omega = pi r)."
                    )
                rows.append(
                    row(
                        f"f(pi * {sp.latex(r)}) (numerical, 30 digits)",
                        _dec(direct(mp.pi * _mpq(r))),
                    )
                )
        except InputError as exc:
            return _refuse("spectral_density", Status.PARSE_ERROR, "parse_error", str(exc))
    rows.append(row("Autocovariances gamma(0..h) (exact)", sp.Matrix([gammas])))
    conditions = [
        "f(w) = sigma^2/(2 pi) |theta(e^{-iw})|^2 / |phi(e^{-iw})|^2 with the convention phi(z) = 1 - phi_1 z - ..., theta(z) = 1 + theta_1 z + ...; gamma(h) = integral of e^{ihw} f(w) over [-pi, pi].",
    ]
    return _finish(
        "spectral_density", rows, checks, "Spectral density of the given ARMA model.", conditions
    )


# --- Yule-Walker -----------------------------------------------------------------------------------


def _levinson(
    gamma: Sequence[sp.Rational], p: int
) -> tuple[list[sp.Rational], sp.Rational, list[sp.Rational]]:
    """Levinson-Durbin: AR(p) coefficients, innovations variance and partial autocorrelations."""
    phi: list[sp.Rational] = []
    v = gamma[0]
    pacf: list[sp.Rational] = []
    for m in range(1, p + 1):
        acc = gamma[m] - sum((phi[j] * gamma[m - 1 - j] for j in range(m - 1)), sp.Integer(0))
        k = sp.Rational(acc / v)
        phi = [phi[j] - k * phi[m - 2 - j] for j in range(m - 1)] + [k]
        v = sp.Rational(v * (1 - k * k))
        pacf.append(k)
    return phi, v, pacf


def _yule_walker(data: TimeSeriesInput) -> TimeSeriesResult:
    if data.autocovariances is None:
        return _missing("yule_walker", "the sample autocovariances gamma(0..p)")
    if data.order is None:
        return _missing("yule_walker", "the AR order p")
    try:
        gamma = [rational(v) for v in data.autocovariances]
    except InputError as exc:
        return _refuse("yule_walker", Status.PARSE_ERROR, "parse_error", str(exc))
    p = data.order
    if len(gamma) != p + 1:
        return _refuse(
            "yule_walker",
            Status.PARSE_ERROR,
            "shape_mismatch",
            f"Give exactly p + 1 = {p + 1} autocovariances gamma(0..p).",
        )
    big = sp.Matrix(p, p, lambda i, j: gamma[abs(i - j)])
    if not all(big[: m + 1, : m + 1].det() > 0 for m in range(p)):
        return _refuse(
            "yule_walker",
            Status.UNSUPPORTED,
            "not_positive_definite",
            "The Toeplitz matrix of gamma(0..p-1) is not positive definite, so the normal equations have no unique AR solution.",
        )
    rhs = sp.Matrix(gamma[1:])
    phi_vec = big.LUsolve(rhs)
    sigma2 = sp.Rational(gamma[0] - (phi_vec.T * rhs)[0])
    lev_phi, lev_v, pacf = _levinson(gamma, p)
    with mp.workdps(DIGITS):
        gb = mp.matrix(p, p)
        for i in range(p):
            for j in range(p):
                gb[i, j] = _mpq(gamma[abs(i - j)])
        solved = mp.lu_solve(gb, mp.matrix([_mpq(g) for g in gamma[1:]]))
        mp_ok = all(abs(solved[i] - _mpq(phi_vec[i])) <= mp.mpf("1e-40") for i in range(p))
    flo = np.linalg.solve(
        np.array([[float(gamma[abs(i - j)]) for j in range(p)] for i in range(p)]),
        np.array([float(g) for g in gamma[1:]]),
    )
    np_ok = all(abs(float(phi_vec[i]) - flo[i]) <= 1e-9 * max(1, abs(flo[i])) for i in range(p))
    stationary = _numeric_causal_general([sp.Rational(c) for c in phi_vec])
    checks = [
        check(
            "Normal equations Gamma_p phi = gamma_p hold exactly",
            (big * phi_vec - rhs).is_zero_matrix,
        ),
        check(
            "Levinson-Durbin (a second algorithm) gives the same coefficients and variance exactly",
            list(phi_vec) == lev_phi and sigma2 == lev_v,
        ),
        check(
            "The solution agrees with mpmath's LU solve at 60 digits and with numpy.linalg.solve",
            mp_ok and np_ok,
        ),
        check("sigma^2 = gamma(0) - phi . gamma_p is positive", sigma2 > 0),
        check(
            "The fitted AR polynomial has all roots outside the unit circle (60-digit numerical roots)",
            stationary,
        ),
    ]
    rows = [
        row("Gamma_p", big),
        row("AR coefficients phi_1..phi_p (Gamma_p phi = gamma_p)", sp.Matrix(phi_vec)),
        row("Innovations variance sigma^2 = gamma(0) - phi^T gamma_p", sigma2),
        row("Partial autocorrelations alpha(1..p) (Levinson-Durbin)", sp.Matrix([pacf])),
    ]
    return _finish(
        "yule_walker",
        rows,
        checks,
        "Yule-Walker estimates from the given sample autocovariances.",
        [
            "phi(z) = 1 - phi_1 z - ... - phi_p z^p; the estimates solve the normal equations built from the supplied autocovariances."
        ],
    )


def _numeric_causal_general(coefs: Sequence[sp.Rational]) -> bool:
    cs = list(coefs)
    while cs and cs[-1] == 0:
        cs.pop()
    if not cs:
        return True
    with mp.workdps(DIGITS):
        poly = [-_mpq(c) for c in reversed(cs)] + [mp.mpf(1)]
        roots = mp.polyroots(poly, maxsteps=500, extraprec=200)
        return all(abs(r) > 1 + mp.mpf("1e-30") for r in roots)


# --- Kalman filter and RTS smoother ----------------------------------------------------------------


def _dm(m: sp.Matrix) -> DomainMatrix:
    return DomainMatrix.from_Matrix(m).convert_to(sp.QQ)


def _symmetric_psd(m: sp.Matrix) -> bool:
    return bool(m == m.T and m.is_positive_semidefinite)


def _filter(
    f: sp.Matrix,
    h: sp.Matrix,
    q: sp.Matrix,
    r: sp.Matrix,
    m0: sp.Matrix,
    p0: sp.Matrix,
    ys: list[sp.Matrix],
) -> dict[str, list[sp.Matrix]] | None:
    n = f.rows
    ident = sp.eye(n)
    out: dict[str, list[sp.Matrix]] = {k: [] for k in ("xp", "pp", "nu", "s", "k", "x", "p", "pj")}
    out["x"].append(m0)
    out["p"].append(p0)
    x, p = m0, p0
    for y in ys:
        xp = f * x
        pp = f * p * f.T + q
        s = h * pp * h.T + r
        if s != s.T or not s.is_positive_definite:
            return None
        gain = pp * h.T * s.inv()
        nu = y - h * xp
        x = xp + gain * nu
        p = (ident - gain * h) * pp
        joseph = (ident - gain * h) * pp * (ident - gain * h).T + gain * r * gain.T
        for key, val in (
            ("xp", xp),
            ("pp", pp),
            ("nu", nu),
            ("s", s),
            ("k", gain),
            ("x", x),
            ("p", p),
            ("pj", joseph),
        ):
            out[key].append(val)
    return out


def _joint(
    f: sp.Matrix,
    h: sp.Matrix,
    q: sp.Matrix,
    r: sp.Matrix,
    m0: sp.Matrix,
    p0: sp.Matrix,
    ys: list[sp.Matrix],
) -> dict[str, object]:
    """Condition the joint Gaussian of (x_0..x_T, y_1..y_T) directly (no recursion, no gain)."""
    n, m, steps = f.rows, h.rows, len(ys)
    dim = n + steps * n + steps * m
    cov_xi = sp.zeros(dim, dim)
    cov_xi[:n, :n] = p0
    for t in range(steps):
        cov_xi[n + t * n : n + (t + 1) * n, n + t * n : n + (t + 1) * n] = q
        base = n + steps * n + t * m
        cov_xi[base : base + m, base : base + m] = r
    mean_xi = sp.zeros(dim, 1)
    mean_xi[:n, :] = m0
    cx: list[sp.Matrix] = []
    start = sp.zeros(n, dim)
    start[:, :n] = sp.eye(n)
    cx.append(start)
    cy: list[sp.Matrix] = []
    for t in range(1, steps + 1):
        sel = sp.zeros(n, dim)
        sel[:, n + (t - 1) * n : n + t * n] = sp.eye(n)
        cx.append(f * cx[t - 1] + sel)
        selv = sp.zeros(m, dim)
        base = n + steps * n + (t - 1) * m
        selv[:, base : base + m] = sp.eye(m)
        cy.append(h * cx[t] + selv)
    d_cov = _dm(cov_xi)
    d_mean = _dm(mean_xi)

    def condition(upto: int, targets: list[int]) -> list[tuple[sp.Matrix, sp.Matrix]]:
        ymat = sp.Matrix.vstack(*cy[:upto])
        yvec = sp.Matrix.vstack(*ys[:upto])
        d_y = _dm(ymat)
        sigma_yy = d_y * d_cov * d_y.transpose()
        inv = sigma_yy.inv()
        mean_y = d_y * d_mean
        resid = _dm(yvec) - mean_y
        out: list[tuple[sp.Matrix, sp.Matrix]] = []
        for s in targets:
            d_x = _dm(cx[s])
            cross = d_x * d_cov * d_y.transpose()
            mean = (d_x * d_mean + cross * inv * resid).to_Matrix()
            cov = (d_x * d_cov * d_x.transpose() - cross * inv * cross.transpose()).to_Matrix()
            out.append((mean, cov))
        return out

    full_y = sp.Matrix.vstack(*cy)
    d_full = _dm(full_y)
    sigma_full = d_full * d_cov * d_full.transpose()
    resid_full = _dm(sp.Matrix.vstack(*ys)) - d_full * d_mean
    quad = (resid_full.transpose() * sigma_full.inv() * resid_full).to_Matrix()[0, 0]
    return {
        "filtered": [condition(t, [t])[0] for t in range(1, steps + 1)],
        "smoothed": condition(steps, list(range(steps + 1))),
        "det": sigma_full.det(),
        "quad": quad,
    }


def _rts(
    f: sp.Matrix, q: sp.Matrix, fil: dict[str, list[sp.Matrix]]
) -> tuple[list[sp.Matrix], list[sp.Matrix]] | None:
    steps = len(fil["xp"])
    xs = [fil["x"][t] for t in range(steps + 1)]
    ps = [fil["p"][t] for t in range(steps + 1)]
    sm_x = list(xs)
    sm_p = list(ps)
    for t in range(steps - 1, -1, -1):
        pred_p = fil["pp"][t]
        if pred_p.det() == 0:
            return None
        gain = ps[t] * f.T * pred_p.inv()
        sm_x[t] = xs[t] + gain * (sm_x[t + 1] - fil["xp"][t])
        sm_p[t] = ps[t] + gain * (sm_p[t + 1] - pred_p) * gain.T
    return sm_x, sm_p


def _read_state_space(
    action: str, data: TimeSeriesInput
) -> (
    tuple[sp.Matrix, sp.Matrix, sp.Matrix, sp.Matrix, sp.Matrix, sp.Matrix, list[sp.Matrix]]
    | TimeSeriesResult
):
    for name, value in (
        ("the transition matrix F", data.f),
        ("the observation matrix H", data.h),
        ("the state noise covariance Q", data.q),
        ("the observation noise covariance R", data.r),
        ("the initial mean m0", data.initial_mean),
        ("the initial covariance P0", data.initial_cov),
        ("the observations y_1..y_T", data.observations),
    ):
        if value is None:
            return _missing(action, name)
    try:
        f = matrix(data.f, "F")  # type: ignore[arg-type]
        h = matrix(data.h, "H")  # type: ignore[arg-type]
        q = matrix(data.q, "Q")  # type: ignore[arg-type]
        r = matrix(data.r, "R")  # type: ignore[arg-type]
        m0 = column(data.initial_mean, "m0")  # type: ignore[arg-type]
        p0 = matrix(data.initial_cov, "P0")  # type: ignore[arg-type]
        obs = matrix(data.observations, "the observations")  # type: ignore[arg-type]
    except InputError as exc:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
    n, m = f.rows, h.rows
    if (
        f.cols != n
        or h.cols != n
        or q.shape != (n, n)
        or r.shape != (m, m)
        or m0.rows != n
        or p0.shape != (n, n)
        or obs.cols != m
    ):
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Shapes must fit: F n x n, H m x n, Q n x n, R m x m, m0 length n, P0 n x n, each observation of length m.",
        )
    if n > MAX_STATE or m > MAX_STATE or obs.rows > MAX_STEPS:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "too_large",
            f"State and observation dimension at most {MAX_STATE}, at most {MAX_STEPS} observations.",
        )
    if not (q == q.T and r == r.T and p0 == p0.T):
        return _refuse(
            action, Status.PARSE_ERROR, "not_symmetric", "Q, R and P0 must be symmetric."
        )
    if not (_symmetric_psd(q) and _symmetric_psd(r) and _symmetric_psd(p0)):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_positive_definite",
            "Q, R and P0 must be positive semidefinite covariance matrices.",
        )
    ys = [obs[t, :].T for t in range(obs.rows)]
    return f, h, q, r, m0, p0, ys


def _kalman(data: TimeSeriesInput, smooth: bool) -> TimeSeriesResult:
    action: Action = "rts" if smooth else "kalman"
    read = _read_state_space(action, data)
    if isinstance(read, TimeSeriesResult):
        return read
    f, h, q, r, m0, p0, ys = read
    fil = _filter(f, h, q, r, m0, p0, ys)
    if fil is None:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_positive_definite",
            "An innovation covariance H P H^T + R is not positive definite, so the update is not defined here.",
        )
    steps, m = len(ys), h.rows
    det_s = sp.Integer(1)
    quad_s = sp.Integer(0)
    for s, nu in zip(fil["s"], fil["nu"], strict=True):
        det_s *= s.det()
        quad_s += (nu.T * s.inv() * nu)[0, 0]
    loglik = -sp.Rational(steps * m, 2) * sp.log(2 * sp.pi) - sp.log(det_s) / 2 - quad_s / 2
    joint = _joint(f, h, q, r, m0, p0, ys)
    filtered_joint: list[tuple[sp.Matrix, sp.Matrix]] = joint["filtered"]  # type: ignore[assignment]
    filtered_ok = all(
        fil["x"][t + 1] == jm and fil["p"][t + 1] == jc for t, (jm, jc) in enumerate(filtered_joint)
    )
    joseph_ok = all(a == b for a, b in zip(fil["p"][1:], fil["pj"], strict=True))
    loglik_joint = (
        -sp.Rational(steps * m, 2) * sp.log(2 * sp.pi)
        - sp.log(sp.sympify(joint["det"])) / 2
        - sp.sympify(joint["quad"]) / 2
    )
    checks = [
        check("The Joseph-form covariance equals (I - K H) P exactly at every step", joseph_ok),
        check(
            "Filtered means and covariances equal the exact Gaussian conditional of the joint distribution of all states and observations",
            filtered_ok,
        ),
        check(
            "The innovations log-likelihood equals the log-density of the joint Gaussian of the observations (determinant and quadratic form)",
            sp.simplify(loglik - loglik_joint) == 0,
        ),
        check(
            "Filtered covariances are symmetric positive semidefinite",
            all(c == c.T and c.is_positive_semidefinite for c in fil["p"]),
        ),
    ]
    rows: list[FieldToolRow] = [row("Filtered x_0 (the initial mean)", m0), row("P_0", p0)]
    for t in range(steps):
        label = f"t = {t + 1}"
        rows += [
            row(f"{label}: predicted mean F x", fil["xp"][t]),
            row(f"{label}: predicted covariance F P F^T + Q", fil["pp"][t]),
            row(f"{label}: innovation y - H x", fil["nu"][t]),
            row(f"{label}: innovation covariance S", fil["s"][t]),
            row(f"{label}: gain K", fil["k"][t]),
            row(f"{label}: filtered mean", fil["x"][t + 1]),
            row(f"{label}: filtered covariance", fil["p"][t + 1]),
        ]
    rows.append(row("Log-likelihood (innovations form), exact", loglik))
    rows.append(row("Log-likelihood, 30 digits", _dec(loglik)))
    conditions = [
        "Model: x_t = F x_{t-1} + w_t, y_t = H x_t + v_t, w ~ N(0, Q), v ~ N(0, R), x_0 ~ N(m0, P0), observations y_1..y_T."
    ]
    if smooth:
        result = _rts(f, q, fil)
        if result is None:
            return _refuse(
                "rts",
                Status.UNSUPPORTED,
                "singular",
                "A predicted covariance is singular, so the Rauch-Tung-Striebel gain is not defined here.",
            )
        sm_x, sm_p = result
        smoothed_joint: list[tuple[sp.Matrix, sp.Matrix]] = joint["smoothed"]  # type: ignore[assignment]
        smooth_ok = all(
            sm_x[t] == jm and sm_p[t] == jc for t, (jm, jc) in enumerate(smoothed_joint)
        )
        checks.append(
            check(
                "RTS smoothed means and covariances equal the exact Gaussian conditional on all observations (t = 0..T)",
                smooth_ok,
            )
        )
        checks.append(
            check(
                "At t = T the smoothed estimate equals the filtered one",
                sm_x[steps] == fil["x"][steps] and sm_p[steps] == fil["p"][steps],
            )
        )
        for t in range(steps + 1):
            rows.append(row(f"Smoothed mean x_{t}|T", sm_x[t]))
            rows.append(row(f"Smoothed covariance P_{t}|T", sm_p[t]))
    return _finish(
        action,
        rows,
        checks,
        "Kalman filter"
        + (" and RTS smoother" if smooth else "")
        + " for the given linear Gaussian model.",
        conditions,
    )


# --- entry point -----------------------------------------------------------------------------------


def time_series(data: TimeSeriesInput) -> TimeSeriesResult:
    action = data.action
    runners: dict[str, Callable[[], TimeSeriesResult]] = {
        "arma": lambda: _arma(data),
        "spectral_density": lambda: _spectral(data),
        "yule_walker": lambda: _yule_walker(data),
        "kalman": lambda: _kalman(data, smooth=False),
        "rts": lambda: _kalman(data, smooth=True),
    }
    if action == "acf":
        if data.series is None:
            return _missing(action, "the series")
        if data.max_lag is None:
            return _missing(action, "the largest lag k")
        if data.divisor is None:
            return _missing(action, "the divisor convention (n or n-k)")
        try:
            series = [rational(v) for v in data.series]
        except InputError as exc:
            return _refuse(action, Status.PARSE_ERROR, "parse_error", str(exc))
        return _acf(series, data.max_lag, data.divisor)
    return runners[action]()
