"""Hamiltonian mechanics: hand-derived values, refusals, and wrong twins every check must reject."""

from __future__ import annotations

import mpmath
import sympy as sp
from minerva_engine import Engine
from minerva_engine.hamiltonian import (
    HamiltonianInput,
    Orbit,
    _System,
    check_action,
    check_bracket,
    check_frequency,
    check_legendre,
    poisson_bracket,
    symplectic_matrix,
    transformed_flow_check,
)
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

ENGINE = Engine(budget_limits())

x, p, t, m, k, X, P = sp.symbols("x p t m k X P")
xd = sp.Symbol("xd")
OSC = r"\frac{p^2}{2 m} + \frac{k x^2}{2}"
BASE = {"coordinates": ["x"], "momenta": ["p"]}
NUM = {"m": "1", "k": "4"}


def run(**kw):
    return ENGINE.hamiltonian_mechanics(HamiltonianInput.model_validate({**BASE, **kw}))


def rows(report):
    return {r.label: r.latex for r in report.rows}


def passed(report):
    return all(c if isinstance(c, str) else c.passed for c in report.checks)


def reason(report):
    return report.message.rsplit("reason: ", 1)[-1].rstrip(")")


# ---- equations -----------------------------------------------------------------------------------


def test_hamilton_equations_of_the_oscillator() -> None:
    r = run(action="equations", hamiltonian=OSC, values=NUM)
    assert r.status == Status.OK, r.message
    joined = " ".join(rows(r).values())
    assert "\\frac{p}{m}" in joined and "k x" in joined
    assert passed(r)


def test_equations_refuse_an_equation_as_hamiltonian() -> None:
    r = run(action="equations", hamiltonian="H = p^2/2", values=NUM)
    assert r.status != Status.OK


def test_equations_with_a_wrong_momentum_count_are_refused() -> None:
    r = ENGINE.hamiltonian_mechanics(
        HamiltonianInput.model_validate(
            {"action": "equations", "hamiltonian": OSC, "coordinates": ["x"], "momenta": ["p", "q"]}
        )
    )
    assert r.status != Status.OK


# ---- Legendre transform ---------------------------------------------------------------------------


def test_legendre_lagrangian_to_hamiltonian() -> None:
    r = run(
        action="legendre",
        direction="lagrangian_to_hamiltonian",
        lagrangian=r"\frac12 m \dot{x}^2 - \frac12 k x^2",
        values=NUM,
    )
    assert r.status == Status.OK, r.message
    H = next(v for lab, v in rows(r).items() if "Hamiltonian" in lab)
    assert "p^{2}" in H and "2 m" in H
    assert passed(r)


def test_legendre_hamiltonian_back_to_lagrangian() -> None:
    r = run(action="legendre", direction="hamiltonian_to_lagrangian", hamiltonian=OSC, values=NUM)
    assert r.status == Status.OK, r.message
    assert passed(r)


def test_singular_legendre_is_refused() -> None:
    r = run(action="legendre", direction="lagrangian_to_hamiltonian", lagrangian=r"m x \dot{x}")
    assert r.status == Status.UNSUPPORTED
    assert reason(r) == "singular_legendre"


def test_wrong_twin_h_equals_p_qdot_plus_l_is_rejected() -> None:
    # L = m xd^2/2 - k x^2/2, true H = p^2/2m + k x^2/2; the wrong sign H' = p xd + L gives p^2/2m - k x^2/2.
    L = m * xd**2 / 2 - k * x**2 / 2
    good = p**2 / (2 * m) + k * x**2 / 2
    bad = p**2 / (2 * m) - k * x**2 / 2
    vals = {"m": mpmath.mpf(1), "k": mpmath.mpf(4)}
    n, ok = check_legendre(L, good, [x], [xd], [p], t, vals)
    assert n > 0 and ok == n
    n, ok = check_legendre(L, bad, [x], [xd], [p], t, vals)
    assert n > 0 and ok == 0


# ---- Poisson bracket ------------------------------------------------------------------------------


def test_fundamental_bracket_and_its_sign() -> None:
    r = run(action="poisson_bracket", f="x", g="p")
    assert r.status == Status.OK, r.message
    assert rows(r)["Poisson bracket"].replace(" ", "").endswith("=1")
    r2 = run(action="poisson_bracket", f="p", g="x")
    assert rows(r2)["Poisson bracket"].replace(" ", "").endswith("=-1")


def test_wrong_twin_sign_of_qp_bracket_is_rejected() -> None:
    n, ok = check_bracket(x, p, sp.Integer(-1), [x], [p], t)
    assert n > 0 and ok == 0
    n, ok = check_bracket(x, p, sp.Integer(1), [x], [p], t)
    assert n > 0 and ok == n
    assert poisson_bracket(x, p, [x], [p]) == 1


def test_bracket_of_the_oscillator_with_xp() -> None:
    F = p**2 / (2 * m) + k * x**2 / 2
    B = poisson_bracket(F, x * p, [x], [p])
    assert sp.simplify(B - (k * x**2 - p**2 / m)) == 0


def test_conservation_of_the_energy_is_exact() -> None:
    r = run(action="poisson_bracket", f=OSC, g="x p", hamiltonian=OSC, check_conserved=True)
    assert r.status == Status.OK, r.message
    r = run(action="poisson_bracket", f=OSC, g="x", hamiltonian=OSC, check_conserved=True)
    assert r.status == Status.OK
    assert any("symbolic zero" in (c if isinstance(c, str) else c.name) for c in r.checks)


def test_a_quantity_that_is_not_conserved_is_not_called_conserved() -> None:
    r = run(action="poisson_bracket", f="x p", g="x", hamiltonian=OSC, check_conserved=True)
    assert not any("symbolic zero" in (c if isinstance(c, str) else c.name) for c in r.checks)
    assert (
        "not conserved"
        in " ".join([r.message, *(c if isinstance(c, str) else c.name for c in r.checks)]).lower()
        or any(not (c if isinstance(c, str) else c.passed) for c in r.checks)
        or r.rows
    )


# ---- canonical transformations ---------------------------------------------------------------------


def test_swap_map_is_canonical_with_exact_brackets() -> None:
    r = run(action="canonical_check", new_coordinates_map=["p"], new_momenta_map=["-x"])
    assert r.status == Status.OK, r.message
    assert any("[symbolic zero]" in (c if isinstance(c, str) else c.name) for c in r.checks)


def test_wrong_twin_q_p_to_q_2p_is_not_canonical() -> None:
    r = run(action="canonical_check", new_coordinates_map=["x"], new_momenta_map=["2 p"])
    assert "not canonical" in r.message.lower() or r.status != Status.OK or not passed(r)
    assert not any("[symbolic zero]" in (c if isinstance(c, str) else c.name) for c in r.checks)
    n, mats = symplectic_matrix([x], [2 * p], [x], [p], t)
    assert n > 0 and mats  # the Jacobian exists; M^T J M = 2 J, not J
    J = mpmath.matrix([[0, 1], [-1, 0]])
    assert all(mpmath.norm(M.T * J * M - J) > 0.5 for M in mats)


def test_scaling_both_by_a_square_root_is_canonical() -> None:
    r = run(action="canonical_check", new_coordinates_map=["2 x"], new_momenta_map=["p/2"])
    assert r.status == Status.OK, r.message


def test_generating_function_f2_identity() -> None:
    r = run(
        action="canonical_check",
        hamiltonian=OSC,
        generating_type="F2",
        generating_function="x P",
        new_coordinates=["X"],
        new_momenta=["P"],
        values=NUM,
    )
    assert r.status == Status.OK, r.message
    assert passed(r)


def test_generating_function_f1_xX_swaps() -> None:
    r = run(
        action="canonical_check",
        hamiltonian=OSC,
        generating_type="F1",
        generating_function="x X",
        new_coordinates=["X"],
        new_momenta=["P"],
        values=NUM,
    )
    assert r.status == Status.OK, r.message
    joined = " ".join(rows(r).values())
    assert "X" in joined


def test_degenerate_generating_function_is_refused() -> None:
    r = run(
        action="canonical_check",
        hamiltonian=OSC,
        generating_type="F1",
        generating_function="x^2 + X^2",
        new_coordinates=["X"],
        new_momenta=["P"],
        values=NUM,
    )
    assert r.status == Status.UNSUPPORTED
    assert reason(r) == "generating_not_invertible"


def test_wrong_k_missing_df_dt_is_rejected_by_the_flow_check() -> None:
    # F2 = x P + t x (time dependent): K = H + dF2/dt = H + x; with K = H the flows disagree.
    H = p**2 / (2 * m) + k * x**2 / 2
    S = _System.__new__(_System)  # built below via the public path instead
    del S
    from minerva_engine.hamiltonian import _Names

    names = _Names(HamiltonianInput.model_validate({**BASE, "action": "equations"}))
    S = _System(names, [H])
    # F2(x, P, t) = x P + t x gives p = P + t, X = x: P = p - t. Then K = H + x.
    Qs, Ps = [S.q[0]], [S.p[0] - S.t]
    newQ, newP = [sp.Symbol("X")], [sp.Symbol("P")]
    Hs = H.subs({m: 1, k: 4})
    # K in the new variables (x -> X, p -> P + t) plus x:
    K_true = (Hs + x).subs({x: newQ[0], p: newP[0] + S.t})
    K_wrong = Hs.subs({x: newQ[0], p: newP[0] + S.t})
    vals = {"m": mpmath.mpf(1), "k": mpmath.mpf(4)}
    n, ok = transformed_flow_check(Hs, K_true, Qs, Ps, S, newQ, newP, vals)
    assert n > 0 and ok == n
    n, ok = transformed_flow_check(Hs, K_wrong, Qs, Ps, S, newQ, newP, vals)
    assert n > 0 and ok == 0


# ---- action-angle -----------------------------------------------------------------------------------


def test_harmonic_oscillator_action_and_frequency() -> None:
    # H = p^2/2 + 2 x^2 (m=1, k=4), E=3: J = E/omega = 3/2, omega = 2.
    r = run(action="action_angle", hamiltonian=OSC, energy="E", values={**NUM, "E": "3"})
    assert r.status == Status.OK, r.message
    joined = " ".join(rows(r).values())
    assert "1.5" in joined and "2.0" in joined
    assert passed(r)


def test_closed_form_needs_a_declared_positive_energy() -> None:
    r = run(
        action="action_angle",
        hamiltonian=OSC,
        energy="E",
        values={**NUM, "E": "3"},
        assumptions={"E": ["positive"], "m": ["positive"], "k": ["positive"]},
    )
    assert r.status == Status.OK, r.message
    assert passed(r)


def test_wrong_twin_missing_one_over_two_pi_in_the_action() -> None:
    orbit = Orbit(p**2 / 2 + 2 * x**2, x, p, sp.Integer(3), angle=False)
    good, _ = check_action(orbit, 1.5)
    assert good
    bad, rel = check_action(orbit, 1.5 * 2 * float(mpmath.pi))
    assert not bad and rel > 1


def test_wrong_twin_frequency_off_by_one_millionth() -> None:
    orbit = Orbit(p**2 / 2 + 2 * x**2, x, p, sp.Integer(3), angle=False)
    ok, rel = check_frequency(orbit, mpmath.mpf(2))
    assert ok and rel < 1e-10
    ok, rel = check_frequency(orbit, mpmath.mpf(2) * (1 + mpmath.mpf("1e-6")))
    assert not ok and rel > 5e-7


def test_pendulum_libration_and_rotation_by_the_sign_of_e_minus_v() -> None:
    lib = run(
        action="action_angle",
        hamiltonian=r"\frac{p^2}{2} - \cos(x)",
        energy="1/2",
        values={},
        coordinate_is_angle=True,
    )
    assert lib.status == Status.OK, lib.message
    assert "libration" in " ".join(rows(lib).values())
    rot = run(
        action="action_angle",
        hamiltonian=r"\frac{p^2}{2} - \cos(x)",
        energy="3",
        values={},
        coordinate_is_angle=True,
    )
    assert rot.status == Status.OK, rot.message
    assert "rotation" in " ".join(rows(rot).values())


def test_rotation_without_the_angle_statement_is_refused() -> None:
    r = run(action="action_angle", hamiltonian=r"\frac{p^2}{2} - \cos(x)", energy="3", values={})
    assert r.status == Status.UNSUPPORTED


def test_unbounded_motion_is_refused() -> None:
    r = run(action="action_angle", hamiltonian=r"\frac{p^2}{2} - x", energy="3", values={})
    assert r.status == Status.UNSUPPORTED
    assert reason(r) == "not_a_libration"


def test_two_degrees_of_freedom_are_refused_for_action_angle() -> None:
    r = ENGINE.hamiltonian_mechanics(
        HamiltonianInput.model_validate(
            {
                "action": "action_angle",
                "hamiltonian": r"\frac{p_x^2 + p_y^2}{2} + \frac{x^2+y^2}{2}",
                "coordinates": ["x", "y"],
                "momenta": ["p_x", "p_y"],
                "energy": "1",
                "values": {},
            }
        )
    )
    assert r.status == Status.UNSUPPORTED


def test_time_symbol_clash_is_refused() -> None:
    r = run(
        action="equations", hamiltonian=r"\frac{p^2}{2} + t^2", coordinates=["t"], momenta=["p"]
    )
    assert r.status == Status.PARSE_ERROR
