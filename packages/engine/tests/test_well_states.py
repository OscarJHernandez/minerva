"""Finite projected wavefunctions and independent wrong-twin checks."""

import numpy as np
from minerva_engine.quantum.well_states import projected_states


def test_projected_states_check_each_order_and_normalization():
    e = np.array([0.0, 2.0, 5.0])
    v = np.array([[1.0, 1.0, 2.0], [1.0, 3.0, 1.0], [2.0, 1.0, 4.0]])
    rows, checks = projected_states(e, v, v.copy(), 0)
    assert rows and all(c.passed for c in checks)
    assert any(r.label == "c^{(1)}_{1:3}" for r in rows)
    # The target coefficient in order two is -1/2 ||u1||^2.
    assert "1: -0.205" in next(r.latex for r in rows if r.label == "c^{(2)}_{1:3}")
    wrong = v.copy()
    wrong[1, 0] += 0.1
    rows, checks = projected_states(e, v, wrong, 0)
    assert not rows and not all(c.passed for c in checks)


def test_projected_states_reject_unresolved_gap():
    v = np.ones((2, 2))
    rows, checks = projected_states(np.array([1.0, 1.0]), v, v, 0)
    assert not rows and not all(c.passed for c in checks)


def test_third_order_projected_energy_and_normalized_state():
    e = np.array([0.0, 2.0, 5.0])
    v = np.array([[1.0, 1.0, 2.0], [1.0, 3.0, 1.0], [2.0, 1.0, 4.0]])
    rows, checks = projected_states(e, v, v.copy(), 0, order=3)
    assert rows and all(c.passed for c in checks)
    assert any(r.label == "c^{(3)}_{1:3}" for r in rows)
    # Independent intermediate-normalization formula for E3.
    expected = 1**2 * (3 - 1) / 4 + 2 * 1 * 2 / 10 + 2**2 * (4 - 1) / 25
    energy = next(r for r in rows if r.label == "Projected third-order energy coefficient")
    assert abs(float(energy.latex) - expected) < 1e-10
    wrong = v.copy()
    wrong[1, 2] += 0.1
    bad_rows, bad_checks = projected_states(e, v, wrong, 0, order=3)
    assert not bad_rows and not all(c.passed for c in bad_checks)


def test_projection_rejects_unsupported_order():
    v = np.eye(2)
    rows, checks = projected_states(np.array([0.0, 1.0]), v, v, 0, order=5)
    assert not rows and not checks[0].passed
