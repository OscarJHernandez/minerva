"""four_vectors: 3-D special relativity. Hand-computed values, refusals, wrong twins."""

from __future__ import annotations

import sympy as sp
from minerva_engine import Engine
from minerva_engine.four_vectors import (
    FourVectorsInput,
    boost_matrix,
    lorentz_residual,
)
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

ENGINE = Engine(budget_limits())
R = sp.Rational


def run(**kw):
    return ENGINE.four_vectors(FourVectorsInput.model_validate(kw))


def rows(report):
    return {r.label: r.latex for r in report.rows}


def all_passed(report):
    return report.checks and all(c.passed for c in report.checks)


# ----------------------------------------------------------------------------------------------- boost


def test_boost_along_x_brings_a_moving_particle_to_rest():
    # beta = 3/5, gamma = 5/4: the four-vector (5, 3, 0, 0) is at rest in that frame with energy 4
    r = run(
        action="boost", signature="+---", velocity=["3/5", "0", "0"], vector=["5", "3", "0", "0"]
    )
    assert r.status == Status.OK and all_passed(r)
    assert (
        rows(r)["Transformed vector"].replace(" ", "")
        == r"x'=\begin{pmatrix}4\\0\\0\\0\end{pmatrix}"
    )
    assert rows(r)["Invariant"].startswith(r"x \cdot x = 16")


def test_general_boost_is_a_lorentz_transformation_in_both_signatures():
    for beta in ([R(1, 3), R(1, 3), R(1, 3)], [R(1, 2), R(-1, 5), 0], [0, 0, 0]):
        lam = boost_matrix(sp.Matrix(beta))
        for eta in (sp.diag(1, -1, -1, -1), sp.diag(-1, 1, 1, 1)):
            assert lorentz_residual(lam, eta) == sp.zeros(4, 4)


def test_signature_has_no_default_and_changes_the_sign_of_the_product():
    assert run(action="boost", velocity=["1/2", "0", "0"]).status == Status.PARSE_ERROR
    plus = run(
        action="product", signature="+---", first=["5", "3", "0", "0"], second=["5", "3", "0", "0"]
    )
    minus = run(
        action="product", signature="-+++", first=["5", "3", "0", "0"], second=["5", "3", "0", "0"]
    )
    assert rows(plus)["Minkowski product"].endswith("16") and rows(minus)[
        "Minkowski product"
    ].endswith("-16")


def test_speed_at_or_above_c_is_refused():
    for v in (["1", "0", "0"], ["3/5", "4/5", "1/10"]):
        r = run(action="boost", signature="+---", velocity=v)
        assert r.status == Status.CONDITIONS_NOT_SATISFIED


def test_wrong_twin_inverse_gamma_is_not_lorentz():
    beta = sp.Matrix([R(3, 5), 0, 0])
    gamma = R(5, 4)
    wrong = sp.eye(4)
    wrong[0, 0] = wrong[1, 1] = 1 / gamma  # gamma replaced by 1/gamma
    wrong[0, 1] = wrong[1, 0] = -beta[0] / gamma
    assert lorentz_residual(wrong, sp.diag(1, -1, -1, -1)) != sp.zeros(4, 4)


# ---------------------------------------------------------------------------------------------- compose


def test_perpendicular_boosts_leave_the_thomas_wigner_rotation():
    # v1 = (3/5, 0, 0), v2 = (0, 4/5, 0): w = (3/5, 16/25, 0), gamma_w = gamma1 gamma2 = 25/12,
    # cos(theta) = (gamma1 + gamma2) / (1 + gamma1 gamma2) = (5/4 + 5/3) / (1 + 25/12) = 35/37
    r = run(
        action="compose",
        signature="+---",
        velocity=["3/5", "0", "0"],
        second_velocity=["0", "4/5", "0"],
    )
    assert r.status == Status.OK and all_passed(r)
    out = rows(r)
    assert out["Lorentz factor"].endswith(r"\frac{25}{12}")
    assert r"\frac{16}{25}" in out["Velocity of the third frame relative to the first"]
    assert out["Wigner-Thomas rotation"].endswith(r"\frac{35}{37}")


def test_collinear_boosts_add_without_rotation():
    r = run(
        action="compose",
        signature="-+++",
        velocity=["1/2", "0", "0"],
        second_velocity=["1/4", "0", "0"],
    )
    assert r.status == Status.OK
    assert (
        r"\frac{2}{3}" in rows(r)["Velocity of the third frame relative to the first"]
    )  # (1/2+1/4)/(1+1/8)
    assert rows(r)["Wigner rotation"] == r"\theta = 0"


def test_wrong_twin_collinear_addition_is_not_the_composed_velocity():
    # adding (3/5, 0, 0) and (0, 4/5, 0) componentwise or by the collinear rule gives other velocities
    r = run(
        action="compose",
        signature="+---",
        velocity=["3/5", "0", "0"],
        second_velocity=["0", "4/5", "0"],
    )
    w = rows(r)["Velocity of the third frame relative to the first"]
    assert r"\frac{3}{5}" in w and r"\frac{16}{25}" in w
    naive = (R(3, 5) + 0, 0 + R(4, 5))
    assert naive != (R(3, 5), R(16, 25))
    # collinear formula speed: (3/5 + 4/5) / (1 + 12/25) = 35/37 along a line, speed 0.9459, not |w| = 0.8764
    assert (R(3, 5) + R(4, 5)) / (1 + R(12, 25)) != sp.sqrt(R(9, 25) + R(256, 625))


# ------------------------------------------------------------------------------------ invariant mass etc


def test_invariant_mass_of_two_back_to_back_particles():
    r = run(
        action="invariant_mass",
        signature="+---",
        momenta=[["5", "3", "0", "4"], ["5", "-3", "0", "-4"]],
    )
    assert r.status == Status.OK and all_passed(r)
    assert rows(r)["Invariant mass"] == "M = 10"


def test_invariant_mass_is_the_same_in_the_other_signature():
    a = run(
        action="invariant_mass",
        signature="+---",
        momenta=[["5", "3", "0", "4"], ["4", "0", "3", "0"]],
    )
    b = run(
        action="invariant_mass",
        signature="-+++",
        momenta=[["5", "3", "0", "4"], ["4", "0", "3", "0"]],
    )
    assert rows(a)["Invariant mass squared"] == rows(b)["Invariant mass squared"]


def test_mandelstam_sum_rule():
    ps = [["5", "0", "0", "3"], ["5", "0", "0", "-3"], ["5", "3", "0", "0"], ["5", "-3", "0", "0"]]
    r = run(action="mandelstam", signature="+---", momenta=ps)
    assert r.status == Status.OK and all_passed(r)
    out = rows(r)
    # s = (10)^2 = 100; t = (p1 - p3)^2 = 2 m^2 - 2(E^2 - p1.p3) = 32 - 2*25 = -18; s + t + u = 4 m^2 = 64
    assert out["s"].endswith("100") and out["t"].endswith("-18") and out["u"].endswith("-18")


def test_mandelstam_refuses_when_momentum_is_not_conserved():
    ps = [["5", "0", "0", "3"], ["5", "0", "0", "-3"], ["5", "3", "0", "0"], ["5", "-2", "0", "0"]]
    r = run(action="mandelstam", signature="+---", momenta=ps)
    assert r.status == Status.CONDITIONS_NOT_SATISFIED and "not conserved" in r.message


# ---------------------------------------------------------------------------------- decay and threshold


def test_two_body_decay_numbers():
    # M = 3, m1 = 1, m2 = 1/2: p* = sqrt((9 - 9/4)(9 - 1/4)) / 6 = sqrt(105)/8, E1 = 13/8, E2 = 11/8
    r = run(action="decay", parent_mass="3", daughter_masses=["1", "1/2"])
    assert r.status == Status.OK and all_passed(r)
    out = rows(r)
    assert out["Momentum of each daughter"].endswith(r"\frac{\sqrt{105}}{8}")
    assert r"\frac{13}{8}" in out["Energies"] and r"\frac{11}{8}" in out["Energies"]
    assert any("findroot" in c.name for c in r.checks)


def test_symbolic_masses_are_declared_positive_and_a_premise_is_stated():
    r = run(
        action="decay", parent_mass="M", daughter_masses=["m1", "m2"], scalars=["M", "m1", "m2"]
    )
    assert r.status == Status.OK and all_passed(r)
    assert any("M >= m1 + m2" in c for c in r.conditions)
    undeclared = run(action="decay", parent_mass="M", daughter_masses=["m1", "m2"])
    assert undeclared.status != Status.OK


def test_decay_below_threshold_is_refused():
    r = run(action="decay", parent_mass="3/2", daughter_masses=["1", "1/2 + 1/10"])
    assert r.status == Status.CONDITIONS_NOT_SATISFIED


def test_antiproton_threshold_is_seven_masses():
    # p + p -> p + p + p + pbar in the fixed-target frame: E_th = 7 m (T_th = 6 m)
    r = run(action="threshold", beam_mass="1", target_mass="1", final_masses=["1", "1", "1", "1"])
    assert r.status == Status.OK and all_passed(r)
    out = rows(r)
    assert out["Threshold total energy of the beam"].endswith("7")
    assert out["Threshold kinetic energy"].endswith("6")


def test_threshold_with_symbolic_masses():
    r = run(
        action="threshold",
        beam_mass="m",
        target_mass="m",
        final_masses=["m", "m", "m", "m"],
        scalars=["m"],
    )
    assert r.status == Status.OK and rows(r)["Threshold total energy of the beam"].endswith("7 m")


def test_reaction_that_is_open_at_any_energy_has_no_threshold():
    r = run(action="threshold", beam_mass="1", target_mass="1", final_masses=["1/2", "1/2"])
    assert r.status == Status.CONDITIONS_NOT_SATISFIED


def test_inputs_with_free_symbols_are_refused_outside_masses():
    r = run(action="boost", signature="+---", velocity=["b", "0", "0"])
    assert r.status != Status.OK
