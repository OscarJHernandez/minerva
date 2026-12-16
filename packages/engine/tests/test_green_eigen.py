"""Eigenfunction expansion of a Green's function (`green_function`, kind `eigen_expansion`)."""

from __future__ import annotations

from typing import Any

import mpmath
import pytest
from minerva_engine.models import Status
from minerva_engine.ode import green_eigen
from minerva_engine.ode.green import GreenFunctionInput, GreenFunctionResult, green_function
from minerva_engine.testing import budget_limits

DD = {"left": {"kind": "dirichlet"}, "right": {"kind": "dirichlet"}}


def run(**k: Any) -> GreenFunctionResult:
    base: dict[str, Any] = {
        "kind": "eigen_expansion",
        "a2": "-1",
        "a1": "0",
        "a0": "0",
        "weight": "1",
        "lower": "0",
        "upper": "1",
        "terms": 8,
        **DD,
    }
    return green_function(GreenFunctionInput.model_validate(base | k), budget_limits())


def row(r: GreenFunctionResult, start: str) -> str:
    return next(w.latex for w in r.rows if w.label.startswith(start))


def test_dirichlet_sine_series_and_the_forced_solution() -> None:
    r = run(forcing="x")
    assert r.status == Status.OK and all(c.passed for c in r.checks if not isinstance(c, str))  # type: ignore[union-attr]
    assert "\\pi^{2} n^{2}" in row(r, "Eigenvalues")
    assert row(r, "Normalised").startswith("\\sqrt{2} \\sin")
    assert row(r, "Closed-form G(x, s) for x < s") == "x \\left(1 - s\\right)"
    # b_n of the orthonormal sqrt(2) sin(n pi x): sqrt(2) (-1)^(n+1) / (n pi)^3, so the coefficient of sin is
    # 2 (-1)^(n+1) / (n pi)^3 (hand integral of x sin(n pi x))
    assert "\\sqrt{2}" in row(r, "Coefficients") and "n + 1" in row(r, "Coefficients")
    assert row(r, "u(x) in closed form") == "\\frac{x \\left(1 - x^{2}\\right)}{6}"


def test_the_series_coefficient_sign_by_quadrature() -> None:
    for n in (1, 2, 3):
        b = (
            mpmath.quad(lambda x, n=n: x * mpmath.sin(n * mpmath.pi * x), [0, 1])
            * 2
            / (n * mpmath.pi) ** 2
        )
        assert b == pytest.approx(2 * (-1) ** (n + 1) / (n * mpmath.pi) ** 3, rel=1e-12)


def test_euler_form_with_weight_over_x() -> None:
    r = run(a2="-x", a1="-1", weight="\\frac{1}{x}", lower="1", upper="\\exponentialE", forcing="1")
    assert r.status == Status.OK
    assert "\\pi^{2} n^{2}" in row(r, "Eigenvalues") and "\\log" in row(r, "Normalised")


def test_robin_roots_are_numerical_and_checked_for_skips() -> None:
    r = run(right={"kind": "robin", "alpha": "1", "beta": "1"}, terms=4)
    assert r.status == Status.OK
    assert any("interior zeros" in c.name for c in r.checks if not isinstance(c, str))
    assert "numerical" in next(w.label for w in r.rows if w.label.startswith("Eigenvalues"))
    # the first root of k cos k + sin k = 0 is 2.0287578381...
    assert row(r, "Eigenvalues").startswith("4.1158583")


def test_zero_mode_and_missing_inputs_are_typed() -> None:
    r = run(left={"kind": "neumann"}, right={"kind": "neumann"})
    assert r.status == Status.CONDITIONS_NOT_SATISFIED and r.reason == "zero_mode"
    assert "dx = 0" in r.message and not r.rows[0].latex.startswith("G")
    assert run(weight=None).reason == "weight_missing"
    assert run(terms=None).reason == "terms_missing"
    assert run(a1="1", a0="0", a2="-x").reason == "unsupported_operator"
    assert run(right={"kind": "robin", "alpha": "-1", "beta": "1"}).reason == "robin_not_positive"


def test_wrong_series_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    real = green_eigen._modes

    def dropped(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        for m in out:
            m.lam = m.lam / m.lam  # a dropped 1/lambda_n: the series is sum phi phi
        return out

    monkeypatch.setattr(green_eigen, "_modes", dropped)
    assert run(forcing="x").status == Status.NOT_VERIFIED


def test_wrong_sign_of_the_eigenvalue_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    real = green_eigen._modes

    def flipped(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        for m in out:
            m.lam = -m.lam
        return out

    monkeypatch.setattr(green_eigen, "_modes", flipped)
    assert run().status == Status.NOT_VERIFIED


def test_wrong_normalisation_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    real = green_eigen._modes

    def scaled(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        for m in out:
            m.norm = m.norm * 2
        return out

    monkeypatch.setattr(green_eigen, "_modes", scaled)
    assert run().status == Status.NOT_VERIFIED
