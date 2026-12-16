"""Itô's lemma, Itô and Stratonovich integrals of Brownian functions and drift conversion."""

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Engine, Limits
from minerva_engine import stochastic_calculus as sc
from minerva_engine.stochastic_process import StochasticProcessInput, op_stochastic_process

T = sp.Symbol("T", positive=True)
t = sp.Symbol("t", nonnegative=True)
x = sp.Symbol("x", real=True)


def _run(**kwargs: Any) -> dict[str, Any]:
    return op_stochastic_process({"input": kwargs})


def _rows(report: dict[str, Any]) -> dict[str, str]:
    assert report["status"] == "ok", report
    assert report["checks"] and all(c["passed"] for c in report["checks"])
    return {row["label"]: row["latex"] for row in report["rows"]}


def test_ito_lemma_square_of_brownian_motion() -> None:
    rows = _rows(_run(action="ito_lemma", drift="0", diffusion="1", function="x^2", calculus="ito"))
    assert rows["dt_coefficient"] == "1"
    assert rows["dW_coefficient"] == "2 x"


def test_ito_lemma_geometric_brownian_motion_log() -> None:
    rows = _rows(
        _run(
            action="ito_lemma",
            drift="mu*x",
            diffusion="sigma*x",
            function="log(x)",
            calculus="ito",
            state_domain="positive",
            parameters={"mu": "real", "sigma": "positive"},
        )
    )
    assert rows["dt_coefficient"] == r"\mu - \frac{\sigma^{2}}{2}"


def test_ito_lemma_stratonovich_input_is_converted() -> None:
    rows = _rows(
        _run(
            action="ito_lemma",
            drift="mu*x",
            diffusion="sigma*x",
            function="log(x)",
            calculus="stratonovich",
            state_domain="positive",
            parameters={"mu": "real", "sigma": "positive"},
        )
    )
    assert rows["dt_coefficient"] == r"\mu"


def test_wrong_ito_coefficients_are_rejected() -> None:
    f, mu, sigma = x**2 * t, sp.S(1) / 3, sp.S(2)
    samples: list[sc.Sample] = [{}]
    good = (
        sp.diff(f, t) + mu * sp.diff(f, x) + sigma**2 * sp.diff(f, x, 2) / 2,
        sigma * sp.diff(f, x),
    )
    assert sc.check_ito_generator(f, mu, sigma, good[0], good[1], t, x, samples)
    missing_half = sp.diff(f, t) + mu * sp.diff(f, x) + sigma**2 * sp.diff(f, x, 2)
    assert not sc.check_ito_generator(f, mu, sigma, missing_half, good[1], t, x, samples)
    missing_sigma_sq = sp.diff(f, t) + mu * sp.diff(f, x) + sp.diff(f, x, 2) / 2
    assert not sc.check_ito_generator(f, mu, sigma, missing_sigma_sq, good[1], t, x, samples)
    assert not sc.check_ito_generator(f, mu, sigma, good[0], sp.diff(f, x), t, x, samples)
    # the Gaussian expectation route rejects them independently
    assert sc.check_ito_expectation(f, good[0], mu, sigma, t, x, samples) is True
    assert sc.check_ito_expectation(f, missing_half, mu, sigma, t, x, samples) is False
    assert sc.check_ito_expectation(f, missing_sigma_sq, mu, sigma, t, x, samples) is False


def test_ito_integral_w_dw() -> None:
    rows = _rows(_run(action="ito_integral", function="x", horizon="T"))
    assert rows["closed_form"] == r"- \frac{T}{2} + \frac{W_{T}^{2}}{2}"
    assert rows["isometry"] == r"\frac{T^{2}}{2}"


def test_stratonovich_integral_w_dw() -> None:
    rows = _rows(_run(action="stratonovich_integral", function="x", horizon="T"))
    assert rows["closed_form"] == r"\frac{W_{T}^{2}}{2}"
    assert rows["conversion_integrand"] == r"\frac{1}{2}"


def test_isometry_pin_and_wrong_twin() -> None:
    samples: list[sc.Sample] = [{}]
    assert sc.check_isometry_claim(x, T**2 / 2, T, t, x, [{"T": sp.Rational(3, 2)}])
    assert not sc.check_isometry_claim(x, T**2 / 3, T, t, x, [{"T": sp.Rational(3, 2)}])
    assert samples == [{}]


def test_second_moment_of_closed_form_and_wrong_twin() -> None:
    w = sp.Symbol("W_T", real=True)
    samples: list[sc.Sample] = [{"T": sp.Rational(3, 2)}]
    assert sc.second_moment_of_closed_form((w**2 - T) / 2, x, T, w, t, x, samples)
    assert not sc.second_moment_of_closed_form(w**2 / 2, x, T, w, t, x, samples)
    assert not sc.second_moment_of_closed_form((w**2 - 2 * T) / 2, x, T, w, t, x, samples)


def test_reduction_when_remainder_is_a_path_functional() -> None:
    rows = _rows(_run(action="ito_integral", function="x^2", horizon="2"))
    assert rows["boundary_term"] == r"\frac{W_{T}^{3}}{3}"
    assert "closed_form" not in rows
    assert rows["isometry"] == "8"


def test_conversion_pins_and_wrong_twin() -> None:
    rows = _rows(_run(action="convert", drift="0", diffusion="x", calculus="ito"))
    assert rows["stratonovich_drift"] == r"- \frac{x}{2}"
    sigma, mu_i = x, sp.S(0)
    assert sc.check_conversion(sigma, mu_i, -x / 2, t, x, [{}])
    assert not sc.check_conversion(sigma, mu_i, -x, t, x, [{}])
    assert not sc.check_conversion(sigma, mu_i, x / 2, t, x, [{}])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action": "ito_lemma", "drift": "0", "diffusion": "1", "function": "x^2"},
        {"action": "ito_integral", "function": "x"},
        {"action": "convert", "drift": "0", "diffusion": "x"},
        {"action": "ito_integral", "function": "x", "horizon": "T", "drift": "1"},
    ],
)
def test_missing_choices_are_refused(kwargs: dict[str, Any]) -> None:
    assert _run(**kwargs)["status"] == "parse_error"


def test_unsupported_integrand_and_horizon() -> None:
    assert _run(action="ito_integral", function="sin(x)", horizon="1")["status"] == "unsupported"
    assert (
        _run(action="ito_integral", function="x", horizon="-1")["status"]
        == "conditions_not_satisfied"
    )


def test_through_engine_sandbox() -> None:
    report = Engine(Limits(timeout_seconds=20)).stochastic_process(
        StochasticProcessInput(action="ito_integral", function="x", horizon="T")
    )
    assert report.status == "ok"
