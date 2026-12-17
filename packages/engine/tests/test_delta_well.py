"""Interior point interaction. Compare centered closed forms and independent jump conditions."""

import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.quantum.delta_well import _verify
from minerva_engine.quantum.perturbation import QuantumPerturbationInput, quantum_perturbation


def run(**changes):
    data = dict(
        action="nondegenerate",
        basis="square_well",
        mass="1",
        width="1",
        level=1,
        order=3,
        delta_position="1/2",
        delta_strength="1",
    )
    return quantum_perturbation(QuantumPerturbationInput(**(data | changes)))


def test_centered_delta_and_odd_parity_node():
    r = run()
    assert r.status == Status.OK
    rows = {row.label: row.latex for row in r.rows}
    assert rows["E_{1}^{(1)}"] == "2"
    assert rows["E_{1}^{(2)}"] == r"- \frac{2}{\pi^{2} \hbar^{2}}"
    assert rows["V_{2,1}"] == "0"
    assert rows["V_{3,1}"] == "-2"
    r = run(level=2)
    assert r.status == Status.OK
    assert all(
        row.latex == "0" for row in r.rows[3:] if row.label != "Derivative jump at the point a"
    )
    assert "vanishes" in r.checks[0].name


def test_delta_shift_reflection_and_strength_sign():
    def shifts(position, strength):
        r = run(delta_position=position, delta_strength=strength)
        assert r.status == Status.OK
        return [row.latex for row in r.rows if row.label.startswith("E_{1}^")]

    pos = shifts("1/3", "1")
    neg = shifts("2/3", "-1")
    assert pos[1] == r"\frac{3}{2}" and neg[1] == r"- \frac{3}{2}"
    assert pos[2] == neg[2]
    assert pos[3] != neg[3]
    assert (
        run(
            width="W", mass="m", scalars=["W", "m", "g"], delta_position="W/2", delta_strength="-g"
        ).status
        == Status.OK
    )


def test_delta_check_rejects_wrong_shift_and_state():
    f = sp.Rational(1, 2)
    assert _verify(1, f, [1], [[sp.S(2), sp.S.Zero]])
    assert not _verify(1, f, [1], [[sp.S(-2), sp.S.Zero]])
    assert not _verify(1, f, [1], [[sp.S(2), sp.S.One]])


@pytest.mark.parametrize(
    "changes",
    [
        dict(delta_position="0"),
        dict(delta_position="1"),
        dict(delta_position="-1/2"),
        dict(delta_position="2"),
        dict(delta_strength="I"),
        dict(delta_strength=None),
        dict(potential="x"),
        dict(basis="oscillator"),
        dict(action="degenerate"),
        dict(mass="-1"),
    ],
)
def test_delta_rejects_unsupported_inputs(changes):
    r = run(**changes)
    assert r.status in (Status.UNSUPPORTED, Status.PARSE_ERROR)
    assert not r.rows
