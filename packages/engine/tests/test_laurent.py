"""Laurent coefficients in an annulus (`complex_plane`, action `laurent`)."""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine.complex_plane import ComplexPlaneInput, complex_plane
from minerva_engine.complex_plane import laurent as laurent_mod
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

F = "1/((z-1)*(z-2))"


def run(expression: str = F, **k: Any) -> Any:
    k.setdefault("center", "0")
    return complex_plane(
        ComplexPlaneInput(action="laurent", expression=expression, **k), budget_limits()
    )


def coefficients(result: Any) -> dict[int, sp.Expr]:
    return {
        t.power: sp.sympify(
            t.coefficient_latex.replace("\\frac{", "(")
            .replace("}{", ")/(")
            .replace("}", ")")
            .replace(" ", "")
        )
        for t in result.laurent
    }


def test_between_the_poles_hand_derived() -> None:
    r = run(r_inner="1", r_outer="2", n_min=-4, n_max=4)
    assert r.status == Status.OK
    got = coefficients(r)
    for n in range(-4, 0):
        assert got[n] == -1  # -sum_{n>=1} z^-n
    for n in range(0, 5):
        assert got[n] == sp.Rational(-1, 2 ** (n + 1))  # -sum z^n / 2^(n+1)
    assert all(t.kind == "exact" for t in r.laurent)
    assert all(c.passed is not False for c in r.laurent_checks)


def test_inside_and_outside_regions_differ() -> None:
    inside = coefficients(run(r_inner="0", r_outer="1", n_min=-2, n_max=3))
    assert [inside[n] for n in range(-2, 4)] == [0, 0] + [
        1 - sp.Rational(1, 2 ** (n + 1)) for n in range(4)
    ]
    outside = coefficients(run(r_inner="2", r_outer="oo", n_min=-5, n_max=1))
    assert [outside[n] for n in range(-5, 2)] == [15, 7, 3, 1, 0, 0, 0]  # 2^(m-1) - 1 at z^-m


def test_singularity_in_annulus_is_refused() -> None:
    r = run(r_inner="0.5", r_outer="1.5", n_min=-2, n_max=2)
    assert r.status == Status.CONDITIONS_NOT_SATISFIED and r.reason == "singularity_in_annulus"
    assert not r.laurent


def test_branch_cut_in_annulus_is_refused() -> None:
    r = run("log(z)", r_inner="1", r_outer="2", n_min=-1, n_max=1)
    assert r.reason == "crosses_branch_cut"


def test_missing_inputs_are_typed() -> None:
    r = complex_plane(
        ComplexPlaneInput(action="laurent", expression=F, center="0", n_min=0, n_max=1),
        budget_limits(),
    )
    assert r.reason == "annulus_missing"
    r = run(r_inner="2", r_outer="1", n_min=0, n_max=1)
    assert r.reason == "annulus_invalid"
    r = run(r_inner="1", r_outer="2", n_min=3, n_max=1)
    assert r.reason == "index_range_invalid"


def test_series_about_the_centre_and_numerical_labelling() -> None:
    r = run("exp(z)/(z*(z-2))", r_inner="0", r_outer="2", n_min=-1, n_max=2)
    got = coefficients(r)
    assert got[-1] == sp.Rational(-1, 2) and got[0] == sp.Rational(-3, 4)
    r = run("exp(1/z)", r_inner="0", r_outer="oo", n_min=-3, n_max=0)
    assert all(t.kind == "numerical" for t in r.laurent)
    assert float(r.laurent[0].coefficient_latex) == pytest.approx(1 / 6, abs=1e-11)  # 1/3!
    assert r.evidence == "numerical_estimate"


def test_wrong_region_coefficients_fail_the_quadrature() -> None:
    setup = laurent_mod.read_function(
        ComplexPlaneInput(action="laurent", expression=F), budget_limits()
    )
    ann, _, _ = laurent_mod._read_annulus(
        ComplexPlaneInput(
            action="laurent", expression=F, center="0", r_inner="1", r_outer="2", n_min=-2, n_max=2
        ),
        budget_limits(),
    )
    quad = laurent_mod.Quadrature(setup, ann)
    right = {-2: -1, -1: -1, 0: -0.5, 1: -0.25, 2: -0.125}
    assert all(quad.agrees(right).values())
    inside = {-2: 0, -1: 0, 0: 0.5, 1: 0.75, 2: 0.875}  # the |z| < 1 expansion
    assert not any(quad.agrees({n: v for n, v in inside.items() if n in (-1, 0, 1)}).values())
    outside = {-2: 1, -1: 0, 0: 0, 1: 0, 2: 0}  # the |z| > 2 expansion
    assert not quad.agrees({-2: 1})[-2] and not quad.agrees({-1: 0})[-1]
    nudged = dict(right) | {1: -0.25 * (1 + 1e-6)}
    assert quad.agrees(nudged)[1] is False and outside


def test_wrong_exact_proposal_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        laurent_mod,
        "propose_exact",
        lambda *a, **k: lambda n: sp.Rational(1, 2) if n >= 0 else sp.Integer(0),
    )
    r = run(r_inner="1", r_outer="2", n_min=-2, n_max=1)
    assert r.status == Status.OK and all(t.kind == "numerical" for t in r.laurent)
    assert float(r.laurent[0].coefficient_latex) == pytest.approx(-1)
    assert any("dropped" in n for n in r.notes)
