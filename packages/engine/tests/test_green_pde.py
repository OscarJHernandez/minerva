"""PDE Green's functions (heat, wave, Laplace): textbook forms, wrong twins, refusals.

Every expected form is a textbook one (Evans, PDE, 2nd ed., §2.2.1, §2.3.1, §2.4.1; Stakgold & Holst, Green's
Functions and Boundary Value Problems, 3rd ed., ch. 7-9; Jackson, Classical Electrodynamics, 3rd ed., §2.6, §6.4).
The wrong twins are the mistakes the independent checks exist for: a wrong sign, a missing 1/(4 pi) or 1/(2 pi), a
wrong image sign (Dirichlet against Neumann), a wrong image strength, a wrong speed scaling and an error of 1e-6.
Each twin goes through the same `verify` as the catalogue form and must be `not_verified`."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest
import sympy as sp
from minerva_engine import Engine, PdeInput, Status
from minerva_engine.integral_transform import _Budget
from minerva_engine.pde import pde
from minerva_engine.pde.green import R1, RHO, SS, R, propose, require_green, verify
from minerva_engine.testing import budget_limits

L = budget_limits()


def run(**kw):  # type: ignore[no-untyped-def]
    return pde(PdeInput(action="green", **kw), L)


def twin(change, **kw):  # type: ignore[no-untyped-def]
    """Verify the catalogue proposal after `change` has damaged it."""
    data = PdeInput(action="green", **kw)
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    p = require_green(data, assumptions, L)
    prop = change(propose(data, p))
    return verify(data, prop, p, _Budget(time.monotonic() + 60))


LAP3 = {"equation": "laplace", "dimension": 3, "domain": "free", "sign": "delta"}
LAP2 = {"equation": "laplace", "dimension": 2, "domain": "free", "sign": "delta"}
HEAT1 = {
    "equation": "heat",
    "dimension": 1,
    "domain": "free",
    "sign": "delta",
    "diffusivity": "D",
    "assumptions": {"D": ["positive"]},
}
WAVE = {
    "equation": "wave",
    "domain": "free",
    "sign": "delta",
    "wave_operator": "d_tt_minus_c2_laplacian",
    "wave_speed": "c",
    "assumptions": {"c": ["positive"]},
}


# --- the catalogue -------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (LAP3, -1 / (4 * sp.pi * R)),
        (LAP2, sp.log(R) / (2 * sp.pi)),
        ({**LAP3, "dimension": 1}, R / 2),
        ({**LAP3, "sign": "minus_delta"}, 1 / (4 * sp.pi * R)),
        (
            {**LAP3, "domain": "half", "boundary": "dirichlet"},
            -1 / (4 * sp.pi * R) + 1 / (4 * sp.pi * R1),
        ),
        (
            {**LAP3, "domain": "half", "boundary": "neumann"},
            -1 / (4 * sp.pi * R) - 1 / (4 * sp.pi * R1),
        ),
        (
            {**LAP2, "domain": "half", "boundary": "dirichlet"},
            (sp.log(R) - sp.log(R1)) / (2 * sp.pi),
        ),
    ],
)
def test_laplace_closed_forms(kw, expected):  # type: ignore[no-untyped-def]
    data = PdeInput(action="green", **kw)
    prop = propose(data, require_green(data, {}, L))
    assert sp.simplify(prop.aux - expected) == 0
    r = run(**kw)
    assert r.status is Status.OK, r.message
    assert all(c.passed for c in r.checks)
    assert "checked numerically" in r.message


def test_heat_kernel_1d() -> None:
    data = PdeInput(action="green", **HEAT1)
    prop = propose(data, require_green(data, HEAT1["assumptions"], L))
    (d,) = prop.aux.free_symbols - {R, SS}
    expected = sp.exp(-(R**2) / (4 * d * SS)) / sp.sqrt(4 * sp.pi * d * SS)
    assert sp.simplify(prop.aux - expected) == 0
    r = run(**HEAT1)
    assert r.status is Status.OK, r.message
    assert "Heaviside" in (r.result_latex or "")


@pytest.mark.parametrize(
    "kw",
    [
        {**HEAT1, "dimension": 2},
        {**HEAT1, "dimension": 3, "diffusivity": "1", "assumptions": {}},
        {**HEAT1, "domain": "half", "boundary": "dirichlet"},
        {**HEAT1, "domain": "half", "boundary": "neumann"},
        {**HEAT1, "domain": "interval", "boundary": "dirichlet", "length": "1", "terms": 20},
        {**HEAT1, "domain": "interval", "boundary": "neumann", "length": "2", "terms": 20},
        {
            **LAP3,
            "dimension": 1,
            "domain": "interval",
            "boundary": "dirichlet",
            "length": "1",
            "terms": 30,
        },
        {
            **LAP2,
            "domain": "rectangle",
            "boundary": "dirichlet",
            "length": "1",
            "height": "2",
            "terms": 20,
        },
        {
            **LAP2,
            "domain": "ball",
            "boundary": "dirichlet",
            "radius": "a",
            "assumptions": {"a": ["positive"]},
        },
        {**LAP3, "domain": "ball", "boundary": "dirichlet", "radius": "2"},
        {**WAVE, "dimension": 1},
        {**WAVE, "dimension": 2},
        {**WAVE, "dimension": 3},
        {**WAVE, "dimension": 3, "wave_operator": "c2inv_d_tt_minus_laplacian"},
        {**WAVE, "dimension": 2, "sign": "minus_delta"},
    ],
)
def test_catalogue_passes(kw):  # type: ignore[no-untyped-def]
    r = run(**kw)
    assert r.status is Status.OK, r.message
    assert r.checks and all(c.passed for c in r.checks)
    assert r.convention and r.result_latex


def test_series_reports_measured_truncation_error() -> None:
    r = run(**{**HEAT1, "domain": "interval", "boundary": "dirichlet", "length": "1", "terms": 5})
    assert r.status is Status.OK
    assert any("max |error|" in m for m in r.measured)


def test_wave_3d_is_a_shell_and_2d_has_a_tail() -> None:
    r3 = run(**{**WAVE, "dimension": 3})
    r2 = run(**{**WAVE, "dimension": 2})
    assert "DiracDelta" in (r3.result_latex or "")
    assert "Heaviside" in (r2.result_latex or "") and "sqrt" in (r2.result_latex or "")


# --- wrong twins -------------------------------------------------------------------------------------------------
def _scale(f):  # type: ignore[no-untyped-def]
    return lambda prop: replace(prop, aux=prop.aux * f)


@pytest.mark.parametrize(
    ("kw", "change"),
    [
        (LAP3, _scale(-1)),  # sign
        (LAP3, _scale(4 * sp.pi)),  # missing 1/(4 pi)
        (LAP3, _scale(1 + sp.Rational(1, 10**6))),
        (LAP2, _scale(2 * sp.pi)),  # missing 1/(2 pi)
        (LAP2, _scale(-1)),
        ({**LAP3, "dimension": 1}, _scale(2)),
        (HEAT1, _scale(-1)),
        (HEAT1, _scale(sp.sqrt(4 * sp.pi))),
        (HEAT1, _scale(1 + sp.Rational(1, 10**6))),
        ({**HEAT1, "dimension": 3, "diffusivity": "1", "assumptions": {}}, _scale(4 * sp.pi)),
    ],
)
def test_scaled_twins_are_rejected(kw, change):  # type: ignore[no-untyped-def]
    r = twin(change, **kw)
    assert r.status is Status.NOT_VERIFIED
    assert r.reason == "check_failed" and r.result_latex is None and not r.rows


def _flip_image(prop):  # type: ignore[no-untyped-def]
    own = prop.aux.subs(R1, sp.oo) if prop.equation == "laplace" and prop.n == 3 else None
    if own is not None:
        image = prop.aux - own
        return replace(prop, aux=own - image)
    terms = sp.Add.make_args(sp.expand(prop.aux))
    image = sum(t for t in terms if t.has(R1))
    return replace(prop, aux=prop.aux - 2 * image)


@pytest.mark.parametrize(
    "kw",
    [
        {**LAP3, "domain": "half", "boundary": "dirichlet"},
        {**LAP3, "domain": "half", "boundary": "neumann"},
        {**LAP2, "domain": "half", "boundary": "dirichlet"},
        {**LAP2, "domain": "half", "boundary": "neumann"},
        {**HEAT1, "domain": "half", "boundary": "dirichlet"},
        {**HEAT1, "domain": "half", "boundary": "neumann"},
        {**HEAT1, "dimension": 2, "domain": "half", "boundary": "dirichlet"},
    ],
)
def test_wrong_image_sign_is_rejected(kw):  # type: ignore[no-untyped-def]
    assert run(**kw).status is Status.OK
    r = twin(_flip_image, **kw)
    assert r.status is Status.NOT_VERIFIED, r.message


def test_wrong_image_strength_in_the_ball_is_rejected() -> None:
    kw = {**LAP3, "domain": "ball", "boundary": "dirichlet", "radius": "2"}
    # the Kelvin image has strength R/rho; drop it
    r = twin(lambda p: replace(p, aux=p.aux.subs(RHO, 2)), **kw)
    assert r.status is Status.NOT_VERIFIED


@pytest.mark.parametrize(
    ("dim", "factor"),
    [
        (1, -1),
        (2, -1),
        (3, -1),
        (1, 2),
        (2, 2 * sp.pi),
        (3, 4 * sp.pi),
        (3, 1 + sp.Rational(1, 10**6)),
        (2, 1 + sp.Rational(1, 10**6)),
    ],
)
def test_wave_twins_are_rejected(dim, factor):  # type: ignore[no-untyped-def]
    r = twin(lambda p: replace(p, amplitude=p.amplitude * factor), **{**WAVE, "dimension": dim})
    assert r.status is Status.NOT_VERIFIED


def test_wave_with_the_other_operator_scaling_is_rejected() -> None:
    kw = {**WAVE, "dimension": 3, "wave_operator": "c2inv_d_tt_minus_laplacian"}
    r = twin(lambda p: replace(p, amplitude=p.amplitude / p.kappa, kappa=sp.Integer(1)), **kw)
    assert r.status is Status.NOT_VERIFIED


def test_a_proposal_with_the_other_sign_cannot_redefine_the_target() -> None:
    r = twin(lambda p: replace(p, aux=-p.aux, sigma=-p.sigma), **LAP3)
    assert r.status is Status.NOT_VERIFIED


def test_wave_with_a_wrong_cone_is_rejected() -> None:
    # a cone moving at 2c instead of c
    r = twin(lambda p: replace(p, arg=p.arg.subs(SS, 2 * SS)), **{**WAVE, "dimension": 1})
    assert r.status is Status.NOT_VERIFIED


@pytest.mark.parametrize(
    ("kw", "factor"),
    [
        (
            {
                **LAP3,
                "dimension": 1,
                "domain": "interval",
                "boundary": "dirichlet",
                "length": "1",
                "terms": 30,
            },
            -1,
        ),
        (
            {
                **LAP3,
                "dimension": 1,
                "domain": "interval",
                "boundary": "dirichlet",
                "length": "1",
                "terms": 30,
            },
            1 + sp.Rational(1, 10**6),
        ),
        (
            {**HEAT1, "domain": "interval", "boundary": "dirichlet", "length": "1", "terms": 20},
            1 + sp.Rational(1, 10**6),
        ),
        ({**HEAT1, "domain": "interval", "boundary": "neumann", "length": "1", "terms": 20}, -1),
        (
            {
                **LAP2,
                "domain": "rectangle",
                "boundary": "dirichlet",
                "length": "1",
                "height": "1",
                "terms": 20,
            },
            4,
        ),
        (
            {
                **LAP2,
                "domain": "rectangle",
                "boundary": "dirichlet",
                "length": "1",
                "height": "1",
                "terms": 20,
            },
            -1,
        ),
    ],
)
def test_series_twins_are_rejected(kw, factor):  # type: ignore[no-untyped-def]
    r = twin(lambda p: replace(p, term=p.term * factor), **kw)
    assert r.status is Status.NOT_VERIFIED


def test_heat_interval_neumann_without_the_constant_mode_is_rejected() -> None:
    kw = {**HEAT1, "domain": "interval", "boundary": "neumann", "length": "1", "terms": 20}
    r = twin(lambda p: replace(p, constant=sp.Integer(0)), **kw)
    assert r.status is Status.NOT_VERIFIED


# --- refusals ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"dimension": 3, "domain": "free", "sign": "delta"}, "equation_missing"),
        ({"equation": "laplace", "domain": "free", "sign": "delta"}, "dimension_missing"),
        ({"equation": "laplace", "dimension": 3, "sign": "delta"}, "domain_missing"),
        ({"equation": "laplace", "dimension": 3, "domain": "free"}, "convention_missing"),
        ({**WAVE, "dimension": 3, "wave_operator": None}, "convention_missing"),
        ({**LAP3, "domain": "half"}, "boundary_missing"),
        ({**HEAT1, "diffusivity": None}, "coefficient_missing"),
        ({**HEAT1, "diffusivity": "D", "assumptions": {}}, "coefficient_not_positive"),
        ({**WAVE, "dimension": 2, "wave_speed": None}, "coefficient_missing"),
        ({**LAP2, "domain": "ball", "boundary": "dirichlet"}, "size_missing"),
        ({**HEAT1, "domain": "interval", "boundary": "dirichlet", "length": "1"}, "terms_missing"),
        ({**LAP2, "domain": "ball", "boundary": "neumann", "radius": "1"}, "zero_mode"),
        (
            {
                **LAP3,
                "dimension": 1,
                "domain": "interval",
                "boundary": "neumann",
                "length": "1",
                "terms": 5,
            },
            "zero_mode",
        ),
        ({**WAVE, "dimension": 3, "domain": "half", "boundary": "dirichlet"}, "unsupported_domain"),
        ({**HEAT1, "domain": "ball", "boundary": "dirichlet", "radius": "1"}, "unsupported_domain"),
        ({**HEAT1, "diffusivity": "t", "assumptions": {"t": ["positive"]}}, "name_clash"),
    ],
)
def test_refusals(kw, reason):  # type: ignore[no-untyped-def]
    r = run(**kw)
    assert r.status is not Status.OK
    assert r.reason == reason, (r.reason, r.message)
    assert not r.rows and r.result_latex is None


def test_engine_runs_it_in_the_sandbox() -> None:
    r = Engine(L).pde(PdeInput(action="green", **LAP3))
    assert r.status is Status.OK
    assert r.action == "green"


def test_sphere_flux_retains_working_precision() -> None:
    import mpmath as mp
    from minerva_engine.pde.green import _flux

    # For -1/(4 pi r), the outward derivative is 1/(4 pi r^2).
    with mp.workdps(40):

        def kernel(x, y, z):
            return -1 / (4 * mp.pi * mp.sqrt(x * x + y * y + z * z))

        flux = _flux(kernel, (0, 0, 0), mp.mpf("0.3"))
        assert abs(flux - 1) < mp.mpf("1e-32")
