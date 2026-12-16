"""Induction entries: the stated formulas are checked with SymPy, wrong twins must fail."""

import pytest
import sympy as sp
from minerva_knowledge import KnowledgeBase, SearchQuery

B, ell, v, R, m, t, v0, omega, N, A, r, rad = sp.symbols(
    "B l v R m t v0 omega N A r R_d", positive=True
)


def test_rotating_coil_emf_from_flux() -> None:
    flux = N * B * A * sp.cos(omega * t)
    assert sp.simplify(-sp.diff(flux, t) - N * B * A * omega * sp.sin(omega * t)) == 0
    # wrong twin: dropped factor omega
    assert sp.simplify(-sp.diff(flux, t) - N * B * A * sp.sin(omega * t)) != 0


def test_faraday_disk_emf_from_lorentz_force() -> None:
    emf = sp.integrate(omega * r * B, (r, 0, rad))
    assert sp.simplify(emf - B * omega * rad**2 / 2) == 0
    assert sp.simplify(emf - B * omega * rad**2) != 0  # wrong twin: missing 1/2


def test_velocity_decay_solves_the_equation_of_motion() -> None:
    f = sp.Function("f")
    sol = sp.dsolve(sp.Eq(m * f(t).diff(t), -(B**2) * ell**2 / R * f(t)), f(t), ics={f(0): v0})
    stated = v0 * sp.exp(-(B**2) * ell**2 * t / (m * R))
    assert sp.simplify(sol.rhs - stated) == 0
    ode = m * sp.diff(stated, t) + B**2 * ell**2 / R * stated
    assert sp.simplify(ode) == 0
    wrong = v0 * sp.exp(-B * ell * t / (m * R))  # wrong twin: exponent not squared
    assert sp.simplify(m * sp.diff(wrong, t) + B**2 * ell**2 / R * wrong) != 0


def test_power_balance() -> None:
    emf = B * ell * v
    current = emf / R
    force = B * current * ell
    assert sp.simplify(force * v - emf**2 / R) == 0
    assert sp.simplify(force * v - current**2 * R) == 0
    assert sp.simplify(force * v - emf**2 / (2 * R)) != 0  # wrong twin


def test_motional_emf_matches_cross_product_and_flux_rule() -> None:
    x = sp.symbols("x", positive=True)
    # rod along y moving along x with B along z: (v x B) . dl integrated over length l
    vel = sp.Matrix([v, 0, 0])
    field = sp.Matrix([0, 0, B])
    along = sp.Matrix([0, 1, 0])
    line = sp.integrate(vel.cross(field).dot(along) * 1, (sp.Symbol("s"), 0, ell))
    assert sp.simplify(abs(line) - B * ell * v) == 0
    # flux rule: Phi = B l x(t), x' = v
    phi = B * ell * x
    assert sp.simplify(sp.diff(phi, x) * v - B * ell * v) == 0


@pytest.mark.parametrize(
    ("query", "entry_id"),
    [
        ("motional emf", "em.induction.motional_emf_general"),
        ("rotating coil emf", "em.induction.rotating_coil"),
        ("flux rule", "em.induction.flux_rule"),
        ("Lenz's law", "em.induction.lenz_law"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, entry_id: str) -> None:
    assert entry_id in [e.id for e in kb.search(SearchQuery(text=query))]
