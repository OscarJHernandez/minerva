"""Separation of variables and characteristics: hand-derived answers, wrong twins, refusals.

Expected series are the textbook ones (Haberman, Applied PDEs, 5th ed., §2.3-2.5 and §4.4; Strauss, PDE: An
Introduction, 2nd ed., §4.1-4.2): for u_t = u_xx on (0, pi) with u(x, 0) = x(pi - x), b_n = 4(1 - (-1)^n)/(pi n^3).
The twins are a coefficient off by 1e-6, a missing factor 2, a wrong sign, wrong eigenvalues and, for
characteristics, a foot that runs the wrong way and a 1e-6 error."""

from __future__ import annotations

import pytest
import sympy as sp
from minerva_engine import Engine, PdeInput, Status
from minerva_engine.pde import characteristics as chars
from minerva_engine.pde import pde
from minerva_engine.pde import separation as sep
from minerva_engine.pde.common import N_INDEX, X
from minerva_engine.testing import budget_limits

L = budget_limits()


def run(**kw):  # type: ignore[no-untyped-def]
    return pde(PdeInput(**kw), L)


HEAT = {
    "action": "separate",
    "equation": "heat",
    "left": "dirichlet",
    "right": "dirichlet",
    "length": "\\pi",
    "diffusivity": "1",
    "initial": "x(\\pi - x)",
    "terms": 10,
}
WAVE = {
    "action": "separate",
    "equation": "wave",
    "left": "dirichlet",
    "right": "dirichlet",
    "length": "1",
    "wave_speed": "c",
    "initial": "x(1 - x)",
    "initial_velocity": "x",
    "terms": 12,
    "assumptions": {"c": ["positive"]},
}
NEUMANN = {**HEAT, "left": "neumann", "right": "neumann", "length": "1", "initial": "x"}
MIXED = {**HEAT, "left": "dirichlet", "right": "neumann", "length": "1", "initial": "x"}
LAPLACE = {
    "action": "separate",
    "equation": "laplace",
    "length": "1",
    "height": "2",
    "boundary_data": "\\sin(\\pi x)",
    "terms": 4,
}


def test_heat_series_matches_the_hand_derived_coefficients() -> None:
    from minerva_engine.integral_transform import _read

    r = run(**HEAT)
    assert r.status is Status.OK, r.message
    coeff = next(row for row in r.rows if row.label.startswith("Coefficient"))
    got = _read(coeff.latex.split("=", 1)[1], "latex", {}, L)
    (n,) = got.free_symbols
    for k in range(1, 7):
        hand = sp.Rational(4 * (1 - (-1) ** k), k**3) / sp.pi
        assert sp.simplify(got.subs(n, k) - hand) == 0
    assert any("max |u(x, 0) - f(x)|" in m for m in r.measured)
    assert "checked numerically" in r.message


@pytest.mark.parametrize(
    "kw", [HEAT, WAVE, NEUMANN, MIXED, LAPLACE, {**MIXED, "left": "neumann", "right": "dirichlet"}]
)
def test_separated_series_pass(kw):  # type: ignore[no-untyped-def]
    r = run(**kw)
    assert r.status is Status.OK, r.message
    assert all(c.passed for c in r.checks)
    assert r.result_latex and r.convention


def test_neumann_series_keeps_the_mean() -> None:
    r = run(**NEUMANN)
    assert any(
        row.label.startswith("Constant mode") and "\\frac{1}{2}" in row.latex for row in r.rows
    )


@pytest.mark.parametrize("factor", [1 + sp.Rational(1, 10**6), sp.Rational(1, 2), -1])
@pytest.mark.parametrize("kw", [HEAT, WAVE, LAPLACE])
def test_coefficient_twins_are_rejected(monkeypatch, kw, factor):  # type: ignore[no-untyped-def]
    original = sep._coefficient
    monkeypatch.setattr(sep, "_coefficient", lambda *a: original(*a) * factor)
    r = run(**kw)
    assert r.status is Status.NOT_VERIFIED, r.message
    assert not r.rows and r.result_latex is None


def test_wrong_eigenvalues_are_rejected(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # Dirichlet-Neumann needs (2n - 1) pi / (2L); the Dirichlet-Dirichlet modes n pi / L break the Neumann end
    monkeypatch.setattr(
        sep,
        "_eigen",
        lambda left, right, length: (
            sp.sin(N_INDEX * sp.pi * X[0] / length),
            N_INDEX * sp.pi / length,
            False,
        ),
    )
    assert run(**MIXED).status is Status.NOT_VERIFIED


def test_heat_with_the_wrong_decay_is_rejected(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    original = sep._eigen
    monkeypatch.setattr(
        sep,
        "_eigen",
        lambda *a: (
            original(*a)[0],
            original(*a)[1] * (1 + sp.Rational(1, 10**6)),
            original(*a)[2],
        ),
    )
    assert run(**HEAT).status is Status.NOT_VERIFIED


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({**HEAT, "equation": None}, "equation_missing"),
        ({**HEAT, "terms": None}, "terms_missing"),
        ({**HEAT, "left": None}, "boundary_missing"),
        ({**HEAT, "length": None}, "size_missing"),
        ({**HEAT, "diffusivity": None}, "coefficient_missing"),
        ({**HEAT, "diffusivity": "q"}, "coefficient_not_positive"),
        ({**HEAT, "initial": None}, "data_missing"),
        ({**WAVE, "initial_velocity": None}, "data_missing"),
        ({**LAPLACE, "boundary_data": None}, "data_missing"),
        ({**HEAT, "initial": "\\exp(-x^2) \\cos(x^3)"}, "no_closed_form"),
    ],
)
def test_separation_refusals(kw, reason):  # type: ignore[no-untyped-def]
    r = run(**kw)
    assert r.status is not Status.OK
    assert r.reason == reason, (r.reason, r.message)
    assert not r.rows


# --- characteristics -------------------------------------------------------------------------------------------
CH = {"action": "characteristics"}


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"speed": "2", "initial": "\\sin(x)"}, "sin(x - 2*t)"),
        ({"speed": "x", "initial": "x^2", "rate": "-1"}, "x**2*exp(-3*t)"),
        ({"speed": "t", "initial": "\\exp(-x^2)", "forcing": "1"}, "t + exp(-(x - t**2/2)**2)"),
        (
            {
                "speed": "a",
                "initial": "x",
                "rate": "b",
                "assumptions": {"a": ["real"], "b": ["real"]},
            },
            "(x - a*t)*exp(b*t)",
        ),
    ],
)
def test_characteristics_solutions(kw, expected):  # type: ignore[no-untyped-def]
    r = run(**CH, **kw)
    assert r.status is Status.OK, r.message
    x, t = X[0], sp.Symbol("t", real=True)
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
    want = sp.sympify(expected, {"x": x, "t": t, "a": a, "b": b})
    # the printed solution, read back by the engine's own LaTeX parser, equals the hand solution
    from minerva_engine.integral_transform import _read

    got = _read(r.result_latex.split("=", 1)[1], "latex", {k: ["real"] for k in "xtab"}, L)
    names = {q.name: q for q in got.free_symbols}
    want = want.xreplace({q: names[q.name] for q in want.free_symbols if q.name in names})
    assert sp.simplify(got - want) == 0


def test_characteristics_twins_are_rejected(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    original = chars._verify
    monkeypatch.setattr(
        chars,
        "_verify",
        lambda a, b, h, f, c, foot, u, p, bud: original(
            a, b, h, f, c, foot, u * (1 + sp.Rational(1, 10**6)), p, bud
        ),
    )
    assert run(**CH, speed="2", initial="\\sin(x)").status is Status.NOT_VERIFIED


def test_characteristics_with_the_foot_the_wrong_way_is_rejected(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    original = chars._curve
    t = sp.Symbol("t", real=True)

    def wrong(a, xi):  # type: ignore[no-untyped-def]
        curve, foot = original(a, xi)
        return curve, foot.subs(t, -t)

    monkeypatch.setattr(chars, "_curve", wrong)
    assert run(**CH, speed="2", initial="\\sin(x)").status is Status.NOT_VERIFIED


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"initial": "x"}, "coefficient_missing"),
        ({"speed": "1"}, "data_missing"),
        ({"speed": "u", "initial": "x"}, "nonlinear"),
        ({"speed": "1", "rate": "u^2", "initial": "x"}, "nonlinear"),
        ({"speed": "a", "initial": "x"}, "parameter_not_real"),
        ({"speed": "1", "initial": "x t"}, "coefficient_unreadable"),
    ],
)
def test_characteristics_refusals(kw, reason):  # type: ignore[no-untyped-def]
    r = run(**CH, **kw)
    assert r.status is not Status.OK
    assert r.reason == reason, (r.reason, r.message)


def test_sandboxed_separation() -> None:
    r = Engine(L).pde(PdeInput(**HEAT))
    assert r.status is Status.OK and r.action == "separate"
