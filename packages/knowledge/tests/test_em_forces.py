"""Signed charges and field geometry cannot be checked by dimensions alone."""

import pytest
import sympy as sp
from minerva_engine import parse_text
from minerva_knowledge import KnowledgeBase


@pytest.mark.parametrize("q1,q2", [(2, 3), (-2, 3), (2, -3), (-2, -3), (0, 3)])
def test_coulomb_magnitude(kb: KnowledgeBase, q1: int, q2: int) -> None:
    entry = kb.get("em.coulomb")
    assert entry and entry.check and entry.check.kind == "equation"
    assert entry.statement_latex == r"F = \frac{|q_1 q_2|}{4\pi\varepsilon_0 r^2}"
    force = parse_text(entry.check.rhs)
    assert force.subs({"q1": q1, "q2": q2, "epsilon0": 1, "r": 2}) == abs(q1 * q2) / (16 * sp.pi)


@pytest.mark.parametrize("q", [-2, 0, 2])
def test_lorentz_magnitude_in_aligned_geometry(kb: KnowledgeBase, q: int) -> None:
    entry = kb.get("em.lorentz_force")
    assert entry and entry.check and entry.check.kind == "equation"
    assert entry.statement_latex == r"F = |q|\,(E + v B)"
    assert "perpendicular" in entry.validity and "same direction" in entry.validity
    speed = sp.Matrix([3, 0, 0])
    magnetic = sp.Matrix([0, 4, 0])
    electric = sp.Matrix([0, 0, 5])
    force = parse_text(entry.check.rhs).subs({"q": q, "Ef": 5, "v": 3, "B": 4})
    assert force == (q * (electric + speed.cross(magnetic))).norm()
    if q:
        assert force != (q * (electric - speed.cross(magnetic))).norm()
        assert force != (q * (electric + speed.cross(sp.Matrix([4, 0, 0])))).norm()
