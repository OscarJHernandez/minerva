"""Quantum operators: textbook values written by hand, refusals, and wrong twins every check must reject."""

from __future__ import annotations

import sympy as sp
from minerva_engine import Engine
from minerva_engine.models import Status
from minerva_engine.quantum import angular, cg, commutators, ladder
from minerva_engine.quantum.common import (
    HBAR,
    I,
    normal_order,
    poly_equal,
    read_operator,
    scalar_symbols,
)
from minerva_engine.quantum.operators import QuantumOperatorsInput
from minerva_engine.testing import budget_limits

ENGINE = Engine(budget_limits())


def run(**kw):
    return ENGINE.quantum_operators(QuantumOperatorsInput.model_validate(kw))


def rows(report):
    return {r.label: r.latex for r in report.rows}


def poly(text, relation, scalars=()):
    return read_operator(text, relation, scalar_symbols(list(scalars))).poly


# ------------------------------------------------------------------------------------------ commutators


def test_canonical_commutator_x_p():
    r = run(action="commutator", relation="canonical", first="x", second="p")
    assert r.status == Status.OK and all(not isinstance(c, str) and c.passed for c in r.checks)
    assert rows(r)["Commutator [A, B]"] == r"\mathrm{i} \hbar"


def test_canonical_x_squared_p_is_two_i_hbar_x():
    r = run(action="commutator", relation="canonical", first="x^2", second="p")
    assert rows(r)["Commutator [A, B]"] == r"2 \mathrm{i} \hbar\, x"


def test_several_dimensions_and_angular_momentum_operator_l_z():
    # [L_z, x] with L_z = x_1 p_2 - x_2 p_1 is i hbar (-x_2)... computed by hand: [x1 p2 - x2 p1, x_1] = i hbar x_2
    r = run(action="commutator", relation="canonical", first="x_1 p_2 - x_2 p_1", second="x_1")
    assert r.status == Status.OK
    assert rows(r)["Commutator [A, B]"] == r"\mathrm{i} \hbar\, x_{2}"


def test_oscillator_hamiltonian_with_xp():
    r = run(
        action="commutator",
        relation="canonical",
        first="p^2/(2*m) + m omega^2 x^2/2",
        second="x p",
        scalars=["m", "omega"],
    )
    assert r.status == Status.OK
    assert rows(r)["Commutator [A, B]"] == (
        r"-\frac{\mathrm{i} \hbar}{m}\, p^{2} + \mathrm{i} \hbar m \omega^{2}\, x^{2}"
    )


def test_bosonic_number_operator_and_anticommutator():
    r = run(action="commutator", relation="boson", first="a^\\dagger a", second="a^\\dagger")
    assert rows(r)["Commutator [A, B]"] == r"a^{\dagger}"
    r = run(
        action="commutator",
        relation="boson",
        first="a",
        second="a^\\dagger",
        bracket="anticommutator",
    )
    assert rows(r)["Anticommutator {A, B}"] == r"2\, a^{\dagger} a + 1"


def test_two_mode_boson_commutator_uses_deltas():
    r = run(action="commutator", relation="boson", first="a_1", second="a_2^\\dagger")
    assert r.status == Status.OK and r.rows[0].latex == "0"


def test_angular_momentum_commutators():
    assert (
        rows(run(action="commutator", relation="angular_momentum", first="J_x", second="J_y"))[
            "Commutator [A, B]"
        ]
        == r"\mathrm{i} \hbar\, J_{z}"
    )
    r = run(action="commutator", relation="angular_momentum", first="J_z", second="J_+")
    assert r.status == Status.OK
    ladder_form = rows(r)["In ladder form"]
    assert ladder_form == r"\hbar\, J_{+}"
    assert (
        rows(run(action="commutator", relation="angular_momentum", first="J_+", second="J_-"))[
            "Commutator [A, B]"
        ]
        == r"2 \hbar\, J_{z}"
    )
    # the Casimir commutes with every component
    assert (
        run(action="commutator", relation="angular_momentum", first="J^2", second="J_x")
        .rows[0]
        .latex
        == "0"
    )


def test_pauli_product_identity_and_anticommutator():
    r = run(action="commutator", relation="pauli", first="sigma_x", second="sigma_y")
    assert rows(r)["Commutator [A, B]"] == r"2 \mathrm{i}\, \sigma_{z}"
    r = run(
        action="commutator",
        relation="pauli",
        first="sigma_x",
        second="sigma_y",
        bracket="anticommutator",
    )
    assert r.rows[0].latex == "0"
    r = run(
        action="commutator",
        relation="pauli",
        first="sigma_x",
        second="sigma_x",
        bracket="anticommutator",
    )
    assert r.rows[0].latex == "2"


# ------------------------------------------------------------------------------------------ wrong twins


def test_wrong_sign_of_the_canonical_commutator_is_rejected():
    a, b = poly("x", "canonical"), poly("p", "canonical")
    wrong = {(): -I * HBAR}
    assert not all(c.passed for c in commutators.verify_canonical(a, b, wrong, "commutator"))


def test_missing_hbar_is_rejected():
    a, b = poly("x", "canonical"), poly("p", "canonical")
    assert not all(c.passed for c in commutators.verify_canonical(a, b, {(): I}, "commutator"))


def test_off_by_one_percent_coefficient_is_rejected_for_bosons_and_spins():
    a, b = poly("a^\\dagger a", "boson"), poly("a", "boson")
    wrong = {(("a:1",)): sp.Rational(-101, 100)}
    assert not all(c.passed for c in commutators.verify_boson(a, b, wrong, "commutator"))
    a, b = poly("J_x", "angular_momentum"), poly("J_y", "angular_momentum")
    assert not all(
        c.passed for c in commutators.verify_angular(a, b, {("J:z",): -I * HBAR}, "commutator")
    )
    assert not all(
        c.passed
        for c in commutators.verify_angular(a, b, {("J:z",): I * HBAR * 1.0001}, "commutator")
    )


def test_wrong_pauli_product_is_rejected():
    a, b = poly("sigma_x", "pauli"), poly("sigma_y", "pauli")
    assert not all(
        c.passed for c in commutators.verify_pauli(a, b, {("sig:z",): -2 * I}, "commutator")
    )


# ------------------------------------------------------------------------------------------ refusals


def test_refusals_carry_reasons():
    r = run(action="commutator", relation="canonical", first="sin(x)", second="p")
    assert r.status != Status.OK and "reason" in r.message
    r = run(action="commutator", relation="canonical", first="a", second="p")
    assert r.status == Status.UNSUPPORTED and "operator_not_in_relation" in r.message
    r = run(action="commutator", relation="canonical", first="sqrt(x)", second="p")
    assert r.status == Status.UNSUPPORTED and "non_polynomial" in r.message
    r = run(action="commutator", first="x", second="p")
    assert r.status == Status.PARSE_ERROR and "missing_argument" in r.message
    r = run(action="commutator", relation="canonical", first="x^-1", second="p")
    assert r.status == Status.UNSUPPORTED
    r = run(action="commutator", relation="angular_momentum", first="J_x", second="S_y")
    assert r.status == Status.UNSUPPORTED and "mixed_angular_momenta" in r.message
    r = run(action="commutator", relation="canonical", first="x^6 p^6", second="x^3")
    assert r.status == Status.RESOURCE_LIMIT
    r = run(action="angular_momentum", j="9/2")
    assert r.status == Status.RESOURCE_LIMIT and "j_too_large" in r.message
    r = run(action="clebsch_gordan", j1="5", j2="1")
    assert r.status == Status.RESOURCE_LIMIT


# ------------------------------------------------------------------------------------------ ladder


def test_ladder_state_action_symbolic_n():
    r = run(action="ladder", quantity="state_action", expression="a^\\dagger a a", n="n")
    assert r.status == Status.OK
    assert (
        rows(r)["f acting on the state"] == r"\sqrt{n} \left(n - 1\right)\,\left|n - 1\right\rangle"
    )


def test_ladder_matrix_elements_integers():
    # <3| a^dagger^2 |1> = sqrt(2*3) = sqrt(6)
    r = run(
        action="ladder", quantity="matrix_element", expression="a^\\dagger a^\\dagger", n="1", m="3"
    )
    assert r.status == Status.OK and r.rows[-1].latex == r"\sqrt{6}"
    assert [c for c in r.checks if not c.passed] == []
    # <2| a^dagger a |2> = 2
    r = run(action="ladder", quantity="matrix_element", expression="a^\\dagger a", n="2", m="2")
    assert r.rows[-1].latex == "2"


def _element(expression, m):
    return run(action="ladder", quantity="matrix_element", expression=expression, n="n", m=m)


def test_ladder_symbolic_fock_labels():
    # <n-1| a |n> = sqrt(n), <n+1| a^dagger |n> = sqrt(n+1)
    r = _element("a", "n-1")
    assert r.status == Status.OK and r.rows[-1].latex == r"\sqrt{n}"
    assert all(c.passed for c in r.checks)
    r = _element("a^\\dagger", "n + 1")
    assert r.status == Status.OK and r.rows[-1].latex == r"\sqrt{n + 1}"
    assert all(c.passed for c in r.checks)
    # zero off the one allowed label (wrong twins: a nonzero value there)
    for expression, m in (
        ("a", "n"),
        ("a", "n-2"),
        ("a", "n+1"),
        ("a^\\dagger", "n"),
        ("a^\\dagger", "n+2"),
    ):
        r = _element(expression, m)
        assert r.status == Status.OK and r.rows[-1].latex == "0", (expression, m)
        assert all(c.passed for c in r.checks)
    # a^dagger a is diagonal
    assert _element("a^\\dagger a", "n").rows[-1].latex == "n"


def test_ladder_unreadable_bra_labels_are_typed_refusals():
    for m in ("n*2", "n-100", "2n", "n+x", "1.5", "-3", "99"):
        r = _element("a", m)
        assert r.status == Status.PARSE_ERROR, m
        assert r.diagnostic is not None and r.diagnostic.field == "m", m


def test_ladder_wrong_symbolic_label_value_is_rejected():
    a = poly("a", "boson")
    values = ladder._values(a)
    n = ladder.N
    wrong = {-1: sp.sqrt(n + 1)}  # sqrt(n+1) where sqrt(n) belongs
    m_value = n - 1
    assert not ladder.verify_hermite(
        a, n, m_value, wrong, sp.Integer(1), sp.Integer(1), values
    ).passed
    right = ladder.apply_ladder(a, n)
    assert ladder.verify_hermite(a, n, m_value, right, sp.Integer(1), sp.Integer(1), values).passed
    # <n|a|n> = 0 claimed as sqrt(n)
    assert not ladder.verify_hermite(
        a, n, n, {0: sp.sqrt(n)}, sp.Integer(1), sp.Integer(1), values
    ).passed


def test_x_squared_matrix_element_with_mass_and_frequency():
    # <4| x^2 |2> = (hbar/(2 m w)) sqrt(3*4) = sqrt(3) hbar/(m w)
    r = run(
        action="ladder",
        quantity="matrix_element",
        expression="x^2",
        n="2",
        m="4",
        mass="m",
        omega="omega",
        scalars=["m", "omega"],
    )
    assert r.status == Status.OK
    assert r.rows[-1].latex == r"\frac{\sqrt{3} \hbar}{m \omega}"


def test_position_momentum_through_ladder_operators():
    r = run(
        action="ladder",
        quantity="position_momentum",
        mass="m",
        omega="omega",
        scalars=["m", "omega"],
    )
    assert r.status == Status.OK and len(r.checks) == 4 and all(c.passed for c in r.checks)


def test_ladder_wrong_twins():
    a = poly("a^\\dagger a", "boson")
    n = sp.Integer(3)
    wrong = {0: sp.Integer(4)}  # n + 1 instead of n
    values = ladder._values(a)
    assert not ladder.verify_fock(a, n, wrong, values).passed
    assert not ladder.verify_hermite(a, n, None, wrong, sp.Integer(1), sp.Integer(1), values).passed
    right = ladder.apply_ladder(a, n)
    assert ladder.verify_fock(a, n, right, values).passed
    assert ladder.verify_hermite(a, n, None, right, sp.Integer(1), sp.Integer(1), values).passed
    # a matrix element with m - 1 where m + 1 belongs (a^dagger raises)
    ad = poly("a^\\dagger", "boson")
    assert not ladder.verify_fock(ad, sp.Integer(2), {-1: sp.sqrt(3)}, ladder._values(ad)).passed


# ------------------------------------------------------------------------------------------ angular momentum


def test_spin_one_matrices_by_hand():
    r = run(action="angular_momentum", j="1")
    assert r.status == Status.OK and all(c.passed for c in r.checks)
    labels = rows(r)
    # J_+ for j = 1 in the descending basis: hbar sqrt(2) on the superdiagonal
    assert (
        labels["J_+"]
        == r"\hbar\, \begin{pmatrix}0 & \sqrt{2} & 0\\ 0 & 0 & \sqrt{2}\\ 0 & 0 & 0\end{pmatrix}"
    )
    assert (
        labels["J_z"] == r"\hbar\, \begin{pmatrix}1 & 0 & 0\\ 0 & 0 & 0\\ 0 & 0 & -1\end{pmatrix}"
    )
    assert (
        labels["J^2"]
        == r"\hbar^{2}\, \begin{pmatrix}2 & 0 & 0\\ 0 & 2 & 0\\ 0 & 0 & 2\end{pmatrix}"
    )


def test_jplus_element_for_three_halves():
    # <1/2| J_+ |-1/2> = hbar sqrt(15/4 + 1/4) = 2 hbar; <3/2|J_+|1/2> = sqrt(3) hbar
    r = run(action="angular_momentum", j="3/2", operator="J+", bra_m="1/2", ket_m="-1/2")
    assert r.rows[0].latex == r"2 \hbar"
    r = run(action="angular_momentum", j="3/2", operator="J+", bra_m="3/2", ket_m="1/2")
    assert r.rows[0].latex == r"\sqrt{3} \hbar"
    # a J_+ element with m - 1 (the wrong twin) is zero
    r = run(action="angular_momentum", j="3/2", operator="J+", bra_m="-1/2", ket_m="1/2")
    assert r.rows[0].latex == "0"


def test_angular_momentum_wrong_twin_matrices_fail_the_checks():
    j = sp.Integer(1)
    m = angular.spin_matrices(j)
    broken = m["Jx"].copy()
    broken[0, 1] *= sp.Rational(10001, 10000)
    assert not angular.is_zero(broken * m["Jy"] - m["Jy"] * broken - I * HBAR * m["Jz"])


# ------------------------------------------------------------------------------------------ spin


def test_pauli_matrices():
    r = run(action="spin", quantity="pauli")
    assert r.status == Status.OK and all(c.passed for c in r.checks)


def test_rotation_by_pi_about_z_is_minus_i_sigma_z():
    r = run(action="spin", quantity="rotation", axis=["0", "0", "1"], angle="pi")
    assert r.status == Status.OK
    assert rows(r)["Rotation operator"].endswith(
        r"\begin{pmatrix}- \mathrm{i} & 0\\ 0 & \mathrm{i}\end{pmatrix}"
    )


def test_rotation_by_two_pi_is_minus_identity():
    r = run(action="spin", quantity="rotation", axis=["0", "1", "0"], angle="2*pi")
    assert rows(r)["Rotation operator"].endswith(r"\begin{pmatrix}-1 & 0\\ 0 & -1\end{pmatrix}")


def test_rotation_uses_half_the_angle_wrong_twin():
    # exp(-i theta sigma_z/2) at theta = pi/2 has entries exp(-+ i pi/4); using theta instead gives exp(-+ i pi/2)
    import mpmath as mp

    good = mp.expm(-1j * (mp.pi / 4) * mp.matrix([[1, 0], [0, -1]]))
    bad = mp.expm(-1j * (mp.pi / 2) * mp.matrix([[1, 0], [0, -1]]))
    assert abs(good[0, 0] - bad[0, 0]) > 0.5
    r = run(action="spin", quantity="rotation", axis=["0", "0", "1"], angle="pi/2")
    assert r.status == Status.OK and "sqrt{2}" in rows(r)["Rotation operator"]


def test_rotation_refuses_a_non_unit_axis():
    r = run(action="spin", quantity="rotation", axis=["1", "1", "0"], angle="pi")
    assert r.status == Status.CONDITIONS_NOT_SATISFIED and "axis_not_unit" in r.message


def test_spin_expectation_along_y_for_the_y_eigenstate():
    r = run(action="spin", quantity="expectation", spinor=["1", "i"], axis=["0", "1", "0"])
    assert r.status == Status.OK
    assert rows(r)["<S_n> along the axis"] == r"\frac{\hbar}{2}"


def test_singlet_triplet_decomposition():
    r = run(action="spin", quantity="singlet_triplet", state=["0", "1", "0", "0"])  # |up down>
    assert r.status == Status.OK
    assert rows(r)["Probability of the triplet"] == r"\frac{1}{2}"
    assert rows(r)["Probability of 0,0"] == r"\frac{1}{2}"


# ------------------------------------------------------------------------------------------ Clebsch-Gordan


def test_clebsch_gordan_known_values():
    half = sp.Rational(1, 2)
    # <1/2 1/2; 1/2 -1/2 | 0 0> = 1/sqrt(2), <1/2 -1/2; 1/2 1/2 | 0 0> = -1/sqrt(2)
    r = run(
        action="clebsch_gordan", j1="1/2", j2="1/2", total_j="0", total_m="0", m1="1/2", m2="-1/2"
    )
    assert r.status == Status.OK and r.rows[0].latex.endswith(r"\frac{\sqrt{2}}{2}")
    r = run(
        action="clebsch_gordan", j1="1/2", j2="1/2", total_j="0", total_m="0", m1="-1/2", m2="1/2"
    )
    assert r.rows[0].latex.endswith(r"- \frac{\sqrt{2}}{2}")
    # <1 0; 1 0 | 0 0> = -1/sqrt(3), <1 1; 1 -1 | 0 0> = 1/sqrt(3)
    r = run(action="clebsch_gordan", j1="1", j2="1", total_j="0", total_m="0", m1="0", m2="0")
    assert r.rows[0].latex.endswith(r"- \frac{\sqrt{3}}{3}")
    # <1 1; 1/2 -1/2 | 1/2 1/2> = sqrt(2/3)
    r = run(
        action="clebsch_gordan", j1="1", j2="1/2", total_j="1/2", total_m="1/2", m1="1", m2="-1/2"
    )
    assert r.rows[0].latex.endswith(r"\frac{\sqrt{6}}{3}")
    # the stretched state is |j1 j1>|j2 j2> with coefficient 1
    r = run(
        action="clebsch_gordan", j1="3/2", j2="2", total_j="7/2", total_m="7/2", m1="3/2", m2="2"
    )
    assert r.rows[0].latex.endswith(" = 1")
    del half


def test_clebsch_gordan_triangle_rule_and_selection_rule():
    r = run(action="clebsch_gordan", j1="1", j2="1", total_j="3")
    assert r.status == Status.CONDITIONS_NOT_SATISFIED
    r = run(action="clebsch_gordan", j1="1", j2="1", total_j="1", total_m="0", m1="1", m2="1")
    assert r.status == Status.OK and r.rows[0].condition == "M must equal m1 + m2"


def test_clebsch_gordan_wrong_phase_is_rejected():
    j1 = j2 = sp.Integer(1)
    built = cg.construct(j1, j2)
    good = cg.full_table(j1, j2)
    assert all(c.passed for c in cg.verify(good, built, j1, j2))
    # a wrong phase: (-1)^(j1 + j2 - J) times the coefficient (the order of coupling swapped)
    phased = {
        (J, M): {k: (-1) ** int(j1 + j2 - J) * v for k, v in block.items()}
        for (J, M), block in good.items()
    }
    assert not cg.verify(phased, built, j1, j2)[0].passed
    # a coefficient wrong by one part in 10^4
    tweaked = {k: dict(v) for k, v in good.items()}
    key = next(iter(tweaked[(sp.Integer(2), sp.Integer(0))]))
    tweaked[(sp.Integer(2), sp.Integer(0))][key] *= sp.Rational(10001, 10000)
    assert not cg.verify(tweaked, built, j1, j2)[0].passed
    # a table that is not orthonormal
    assert not cg.verify(tweaked, built, j1, j2)[1].passed


def test_clebsch_gordan_largest_table_is_exact():
    r = run(action="clebsch_gordan", j1="4", j2="4")
    assert r.status == Status.OK and len(r.rows) == 81 and all(c.passed for c in r.checks)


def test_normal_order_helpers():
    a = poly("a a^\\dagger", "boson")
    assert poly_equal(normal_order(a, "boson"), poly("a^\\dagger a + 1", "boson"))
    assert poly_equal(
        normal_order(poly("p x", "canonical"), "canonical"), poly("x p - i hbar", "canonical")
    )
