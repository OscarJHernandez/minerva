"""Time series on explicit numbers: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

import math

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import time_series as ts


def run(**kwargs: object) -> ts.TimeSeriesResult:
    return ts.time_series(ts.TimeSeriesInput(**kwargs))  # type: ignore[arg-type]


def rows(result: ts.TimeSeriesResult) -> dict[str, str]:
    return {r.label: r.latex for r in result.rows}


def entries(latex: str) -> list[sp.Expr]:
    """Read a one-row matrix printed by the tool back into numbers."""
    body = latex.replace("\\left[\\begin{matrix}", "").replace("\\end{matrix}\\right]", "")
    return [
        sp.Rational(sp.sympify(part.replace("\\frac{", "(").replace("}{", ")/(").replace("}", ")")))
        for part in body.split("&")
    ]


def row_starting(result: ts.TimeSeriesResult, prefix: str) -> str:
    return next(r.latex for r in result.rows if r.label.startswith(prefix))


# --- acf -------------------------------------------------------------------------------------------


def test_acf_with_divisor_n_by_hand() -> None:
    # x = 1, 3, 2, 5, 4: mean 3, deviations -2, 0, -1, 2, 1.
    result = run(action="acf", series=["1", "3", "2", "5", "4"], max_lag=2, divisor="n")
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert entries(rows(result)["Autocovariances gamma_hat(0..k)"]) == [2, 0, sp.Rational(1, 5)]
    assert entries(rows(result)["Autocorrelations rho_hat(0..k)"]) == [1, 0, sp.Rational(1, 10)]


def test_acf_divisor_n_minus_k_changes_the_answer() -> None:
    result = run(action="acf", series=["1", "3", "2", "5", "4"], max_lag=2, divisor="n-k")
    assert result.status is Status.OK
    assert entries(rows(result)["Autocovariances gamma_hat(0..k)"]) == [2, 0, sp.Rational(1, 3)]
    assert any("n - k" in c for c in result.conditions)


def test_acf_needs_every_convention_from_the_user() -> None:
    missing_divisor = run(action="acf", series=["1", "2", "4"], max_lag=1)
    assert (
        missing_divisor.status is Status.CONDITIONS_NOT_SATISFIED
        and missing_divisor.reason == "convention_missing"
    )
    assert run(action="acf", series=["1", "2", "4"], divisor="n").reason == "convention_missing"
    assert run(action="acf", max_lag=1, divisor="n").reason == "convention_missing"


def test_acf_refusals() -> None:
    assert (
        run(action="acf", series=["2", "2", "2"], max_lag=1, divisor="n").reason
        == "constant_series"
    )
    assert (
        run(action="acf", series=["1", "2", "4"], max_lag=3, divisor="n").reason == "shape_mismatch"
    )
    assert (
        run(action="acf", series=["1", "x", "4"], max_lag=1, divisor="n").status
        is Status.PARSE_ERROR
    )


def test_wrong_sample_autocovariance_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ts._sample_acov

    def wrong(x, k, divisor):  # type: ignore[no-untyped-def]
        out = real(x, k, divisor)
        return [out[0], *[g + sp.Rational(1, 10**6) for g in out[1:]]]

    monkeypatch.setattr(ts, "_sample_acov", wrong)
    result = run(action="acf", series=["1", "3", "2", "5", "4"], max_lag=2, divisor="n")
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- arma ------------------------------------------------------------------------------------------


def test_ar1_autocovariance_is_geometric() -> None:
    result = run(action="arma", ar=["1/2"], sigma2="1", nlags=3)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    # gamma(h) = sigma^2 phi^h / (1 - phi^2) = (4/3) (1/2)^h
    assert entries(rows(result)["Autocovariances gamma(0..h)"]) == [
        sp.Rational(4, 3) / 2**h for h in range(4)
    ]
    assert entries(rows(result)["Autocorrelations rho(0..h)"]) == [
        sp.Rational(1, 2) ** h for h in range(4)
    ]


def test_ma_acf_cuts_off_after_q() -> None:
    result = run(action="arma", ma=["1/2", "1/3"], sigma2="1", nlags=4)
    assert result.status is Status.OK
    # gamma(0) = 1 + 1/4 + 1/9, gamma(1) = theta1 (1 + theta2) = 2/3, gamma(2) = theta2 = 1/3, then 0
    assert entries(rows(result)["Autocovariances gamma(0..h)"]) == [
        sp.Rational(49, 36),
        sp.Rational(2, 3),
        sp.Rational(1, 3),
        0,
        0,
    ]
    assert any("exactly zero after lag 2" in c for c in result.conditions)


def test_arma11_by_hand() -> None:
    # psi_1 = phi + theta = 5/6; gamma(0) = 1 + (5/6)^2 / (1 - 1/4) = 52/27; gamma(1) = phi gamma(0) + theta = 35/27
    result = run(action="arma", ar=["1/2"], ma=["1/3"], sigma2="1", nlags=2)
    assert result.status is Status.OK
    gammas = entries(rows(result)["Autocovariances gamma(0..h)"])
    assert gammas[:2] == [sp.Rational(52, 27), sp.Rational(35, 27)]
    assert gammas[2] == gammas[1] / 2
    assert entries(rows(result)["psi-weights psi_0, psi_1, ..."])[:3] == [
        1,
        sp.Rational(5, 6),
        sp.Rational(5, 12),
    ]


def test_ar2_stationary_and_the_scale_of_sigma() -> None:
    one = run(action="arma", ar=["1/2", "1/4"], sigma2="1", nlags=3)
    two = run(action="arma", ar=["1/2", "1/4"], sigma2="2", nlags=3)
    assert one.status is Status.OK and two.status is Status.OK
    a = entries(rows(one)["Autocovariances gamma(0..h)"])
    b = entries(rows(two)["Autocovariances gamma(0..h)"])
    assert [2 * x for x in a] == b
    # Yule-Walker: gamma(1) = phi1 gamma(0) + phi2 gamma(1) -> rho(1) = phi1 / (1 - phi2) = 2/3
    assert a[1] / a[0] == sp.Rational(2, 3)


def test_non_stationary_and_non_invertible() -> None:
    assert run(action="arma", ar=["1"], sigma2="1", nlags=2).reason == "not_stationary"
    assert run(action="arma", ar=["3/2"], sigma2="1", nlags=2).reason == "not_stationary"
    assert run(action="arma", ar=["1/2", "1/2"], sigma2="1", nlags=2).reason == "not_stationary"
    result = run(action="arma", ma=["3/2"], sigma2="1", nlags=2)
    assert result.status is Status.OK and any("Not invertible" in c for c in result.conditions)


def test_common_factor_is_reported() -> None:
    # phi(z) = 1 - z/2 and theta(z) = 1 - z/2 share a factor: the model is white noise.
    result = run(action="arma", ar=["1/2"], ma=["-1/2"], sigma2="1", nlags=2)
    assert result.status is Status.OK and any("common factor" in c for c in result.conditions)
    assert entries(rows(result)["Autocovariances gamma(0..h)"]) == [1, 0, 0]


def test_arma_conventions_are_the_users() -> None:
    assert run(action="arma", ar=["1/2"], nlags=2).reason == "convention_missing"
    assert run(action="arma", ar=["1/2"], sigma2="1").reason == "convention_missing"
    assert run(action="arma", sigma2="1", nlags=2).reason == "convention_missing"
    assert run(action="arma", ar=["1/2", "1/4", "1/8"], sigma2="1", nlags=2).reason == "too_large"
    assert run(action="arma", ar=["1/2"], sigma2="0", nlags=2).status is Status.PARSE_ERROR


def test_wrong_autocovariance_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ts._autocov_exact

    def wrong(phi, theta, sigma2, lags):  # type: ignore[no-untyped-def]
        out = real(phi, theta, sigma2, lags)
        return [out[0] + sp.Rational(1, 10**6), *out[1:]]

    monkeypatch.setattr(ts, "_autocov_exact", wrong)
    assert (
        run(action="arma", ar=["1/2"], ma=["1/3"], sigma2="1", nlags=2).status
        is Status.NOT_VERIFIED
    )
    assert (
        run(action="spectral_density", ar=["1/2"], sigma2="1", nlags=2).status
        is Status.NOT_VERIFIED
    )


# --- spectral density ------------------------------------------------------------------------------


def test_spectral_density_of_ar1() -> None:
    result = run(
        action="spectral_density", ar=["1/2"], sigma2="1", nlags=3, frequencies_over_pi=["0", "1"]
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    # f(0) = sigma^2 / (2 pi (1 - phi)^2) = 2/pi and f(pi) = sigma^2 / (2 pi (1 + phi)^2) = 2/(9 pi)
    assert (
        sp.simplify(
            sp.sympify(found["f(0)"].replace("\\pi", "pi").replace("\\frac{2}{pi}", "2/pi"))
            - 2 / sp.pi
        )
        == 0
    )
    assert "\\frac{2}{9 \\pi}" in found["f(pi)"]
    expected_zero = 2 / math.pi
    assert float(row_starting(result, "f(pi * 0)")) == pytest.approx(expected_zero, rel=1e-12)
    assert float(row_starting(result, "f(pi * 1)")) == pytest.approx(2 / (9 * math.pi), rel=1e-12)


def test_spectral_density_of_white_noise_is_flat() -> None:
    # theta(z) = 1, phi(z) = 1 cannot be given (at least one coefficient); an MA coefficient 0 is refused as trailing.
    result = run(action="spectral_density", ma=["1"], sigma2="2", nlags=2)
    assert result.status is Status.OK
    # |1 + e^{-iw}|^2 = 2 + 2 cos w, so f = (2/(2 pi)) (2 + 2 cos w) = (2 + 2 cos w) / pi
    assert "\\cos" in rows(result)["Spectral density f(omega), -pi <= omega <= pi"]


def test_spectral_density_refuses_a_bad_frequency() -> None:
    assert (
        run(
            action="spectral_density", ar=["1/2"], sigma2="1", nlags=1, frequencies_over_pi=["3/2"]
        ).status
        is Status.PARSE_ERROR
    )
    assert run(action="spectral_density", ar=["1"], sigma2="1", nlags=1).reason == "not_stationary"


# --- Yule-Walker -----------------------------------------------------------------------------------


def test_yule_walker_recovers_ar1() -> None:
    result = run(action="yule_walker", autocovariances=["4/3", "2/3", "1/3"], order=2)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert rows(result)["Innovations variance sigma^2 = gamma(0) - phi^T gamma_p"] == "1"
    assert "\\frac{1}{2}" in row_starting(result, "AR coefficients")
    order1 = run(action="yule_walker", autocovariances=["4/3", "2/3"], order=1)
    assert rows(order1)["Innovations variance sigma^2 = gamma(0) - phi^T gamma_p"] == "1"


def test_yule_walker_ar2_by_hand() -> None:
    # gamma = (1, 1/2, 1/8): phi1 + phi2/2 = 1/2 and phi1/2 + phi2 = 1/8 -> phi = (7/12, -1/6); sigma^2 = 1 - 7/24 + 1/48 = 35/48
    result = run(action="yule_walker", autocovariances=["1", "1/2", "1/8"], order=2)
    assert result.status is Status.OK
    assert (
        rows(result)["Innovations variance sigma^2 = gamma(0) - phi^T gamma_p"] == "\\frac{35}{48}"
    )
    assert "\\frac{7}{12}" in row_starting(
        result, "AR coefficients"
    ) and "\\frac{1}{6}" in row_starting(result, "AR coefficients")


def test_yule_walker_refusals() -> None:
    assert run(action="yule_walker", autocovariances=["1", "1/2"]).reason == "convention_missing"
    assert (
        run(action="yule_walker", autocovariances=["1", "1/2"], order=2).reason == "shape_mismatch"
    )
    # gamma(1) > gamma(0): not a covariance sequence
    assert (
        run(action="yule_walker", autocovariances=["1", "2", "1"], order=2).reason
        == "not_positive_definite"
    )


def test_wrong_levinson_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ts._levinson

    def wrong(gamma, p):  # type: ignore[no-untyped-def]
        phi, v, pacf = real(gamma, p)
        return [phi[0] + sp.Rational(1, 10**6), *phi[1:]], v, pacf

    monkeypatch.setattr(ts, "_levinson", wrong)
    assert (
        run(action="yule_walker", autocovariances=["1", "1/2", "1/8"], order=2).status
        is Status.NOT_VERIFIED
    )


# --- Kalman and RTS --------------------------------------------------------------------------------

LOCAL_LEVEL = {
    "f": [["1"]],
    "h": [["1"]],
    "q": [["1"]],
    "r": [["1"]],
    "initial_mean": ["0"],
    "initial_cov": [["1"]],
}


def test_local_level_first_step_by_hand() -> None:
    # Predicted variance 1 + 1 = 2, S = 3, K = 2/3; y = 3 gives mean 2 and variance 2/3.
    result = run(action="kalman", observations=[["3"]], **LOCAL_LEVEL)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert (
        found["t = 1: predicted covariance F P F^T + Q"]
        == "\\left[\\begin{matrix}2\\end{matrix}\\right]"
    )
    assert found["t = 1: innovation covariance S"] == "\\left[\\begin{matrix}3\\end{matrix}\\right]"
    assert found["t = 1: gain K"] == "\\left[\\begin{matrix}\\frac{2}{3}\\end{matrix}\\right]"
    assert found["t = 1: filtered mean"] == "\\left[\\begin{matrix}2\\end{matrix}\\right]"
    assert (
        found["t = 1: filtered covariance"]
        == "\\left[\\begin{matrix}\\frac{2}{3}\\end{matrix}\\right]"
    )
    # y_1 ~ N(0, 3): log density = -(1/2) ln(6 pi) - 9/6
    expected = -mp.log(6 * mp.pi) / 2 - mp.mpf(3) / 2
    assert mp.mpf(found["Log-likelihood, 30 digits"]) == pytest.approx(float(expected), rel=1e-12)


def test_rts_smooths_the_initial_state() -> None:
    # x_0 ~ N(0, 1), y_1 = x_0 + w + v has variance 3 and covariance 1 with x_0: E[x_0 | y] = y / 3, Var = 2/3.
    result = run(action="rts", observations=[["3"]], **LOCAL_LEVEL)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["Smoothed mean x_0|T"] == "\\left[\\begin{matrix}1\\end{matrix}\\right]"
    assert (
        found["Smoothed covariance P_0|T"]
        == "\\left[\\begin{matrix}\\frac{2}{3}\\end{matrix}\\right]"
    )
    assert found["Smoothed mean x_1|T"] == found["t = 1: filtered mean"]


def test_two_dimensional_constant_velocity_model() -> None:
    result = run(
        action="rts",
        f=[["1", "1"], ["0", "1"]],
        h=[["1", "0"]],
        q=[["1/10", "0"], ["0", "1/20"]],
        r=[["1/2"]],
        initial_mean=["0", "0"],
        initial_cov=[["1", "0"], ["0", "1"]],
        observations=[["1"], ["2"], ["2"], ["4"], ["5"], ["5"], ["7"], ["8"]],
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert len(result.checks) >= 6


def test_kalman_refusals() -> None:
    assert (
        run(action="kalman", observations=[["3"]], **{**LOCAL_LEVEL, "r": None}).reason
        == "convention_missing"
    )
    assert run(action="kalman", observations=[["3", "4"]], **LOCAL_LEVEL).reason == "shape_mismatch"
    singular = {**LOCAL_LEVEL, "q": [["0"]], "r": [["0"]], "initial_cov": [["0"]]}
    assert run(action="kalman", observations=[["3"]], **singular).reason == "not_positive_definite"
    assert (
        run(action="kalman", observations=[["3"]], **{**LOCAL_LEVEL, "q": [["-1"]]}).reason
        == "not_positive_definite"
    )
    # Q = 0 and P0 = 0 make the predicted covariance singular, which the smoother cannot invert.
    deterministic = {**LOCAL_LEVEL, "q": [["0"]], "initial_cov": [["0"]]}
    assert run(action="kalman", observations=[["3"]], **deterministic).status is Status.OK
    assert run(action="rts", observations=[["3"]], **deterministic).reason == "singular"


def test_wrong_filter_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ts._filter

    def wrong(*args):  # type: ignore[no-untyped-def]
        out = real(*args)
        assert out is not None
        out["x"][1] = out["x"][1] + sp.Matrix([[sp.Rational(1, 10**6)]])
        return out

    monkeypatch.setattr(ts, "_filter", wrong)
    assert run(action="kalman", observations=[["3"]], **LOCAL_LEVEL).status is Status.NOT_VERIFIED


def test_wrong_smoother_is_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    real = ts._rts

    def wrong(f, q, fil):  # type: ignore[no-untyped-def]
        out = real(f, q, fil)
        assert out is not None
        xs, ps = out
        return [xs[0] + sp.Matrix([[sp.Rational(1, 10**6)]]), *xs[1:]], ps

    monkeypatch.setattr(ts, "_rts", wrong)
    assert (
        run(action="rts", observations=[["3"], ["2"]], **LOCAL_LEVEL).status is Status.NOT_VERIFIED
    )
