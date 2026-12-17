"""Finite-register Gaussian physics against independent exact moments and signed minors."""

import cmath
import math

import pytest
import sympy as sp
from minerva_engine import oscillatory_gaussian as osc
from minerva_engine.gaussian_functional import op_gaussian_functional


def calculate(action="correlator", **fields):
    return op_gaussian_functional({"input": {"action": action, "kernel": [["2"]], **fields}})


def test_gaussian_four_point_and_connected_part():
    full = calculate(indices=[0] * 4)
    assert full["status"] == "ok"
    assert full["rows"][-1]["latex"] == r"\frac{3}{4}"
    assert calculate("connected", indices=[0] * 4)["rows"][-1]["latex"] == "0"
    assert calculate("connected", indices=[0, 0])["rows"][-1]["latex"] == r"\frac{1}{2}"
    assert calculate(indices=[0] * 3)["rows"][-1]["latex"] == "0"


def test_correlated_gaussian_cross_moment():
    # Covariance [[2/5,-1/5],[-1/5,3/5]] gives C00 C11+2 C01^2.
    result = calculate(kernel=[["3", "1"], ["1", "2"]], indices=[0, 0, 1, 1])
    assert result["rows"][-1]["latex"] == r"\frac{8}{25}"


def test_source_and_vacuum_normalization():
    result = calculate("generating_functional")
    assert result["status"] == "ok"
    assert result["rows"][1]["latex"] == r"\frac{J_{0}^{2}}{4}"
    assert result["rows"][2]["latex"] == r"\sqrt{\pi}"


def test_quartic_perturbation_against_zero_dimensional_coefficients():
    # Unit Gaussian: <x²> = 1 - 12g + 384g² for exp(-g x^4).
    result = calculate("perturbation", kernel=[["1"]], indices=[0, 0], interaction=[0] * 4, order=2)
    assert result["status"] == "ok"
    assert result["rows"][-1]["latex"] == "384 g^{2} - 12 g + 1"
    assert "Formal" in result["conditions"][-1]
    vacuum = calculate("perturbation", interaction=[0] * 4, order=2)
    assert vacuum["rows"][-1]["latex"] == "1"


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        ([0, 0, 1, 1], r"\frac{1}{5}"),
        ([0, 1, 1, 0], r"- \frac{1}{5}"),
        ([0, 0, 0, 1], "0"),
        ([0, 1], r"- \frac{1}{5}"),
    ],
)
def test_fermion_exchange_and_nilpotence(indices, expected):
    result = calculate(statistics="fermion", kernel=[["2", "1"], ["3", "4"]], indices=indices)
    assert result["status"] == "ok"
    assert result["rows"][-1]["latex"] == expected


def test_fermionic_kernel_can_be_nonsymmetric_and_indefinite():
    result = calculate(
        "generating_functional", statistics="fermion", kernel=[["0", "1"], ["2", "0"]]
    )
    assert result["status"] == "ok"
    assert result["rows"][0]["latex"] == "-2"


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"kernel": [["1", "2"]]}, "parse_error"),
        ({"kernel": [["0"]]}, "unsupported"),
        ({"kernel": [["-1"]]}, "unsupported"),
        ({"kernel": [["1", "1"], ["0", "1"]]}, "unsupported"),
        ({"kernel": [["factorial(100000)"]]}, "parse_error"),
        ({"kernel": [["1/0"]]}, "parse_error"),
        ({"kernel": [["0.4"]]}, "parse_error"),
        ({"indices": [1]}, "parse_error"),
        ({"indices": [True]}, "parse_error"),
        ({"source": "bad"}, "parse_error"),
        ({"action": "perturbation"}, "unsupported"),
        ({"interaction": [0, 0]}, "unsupported"),
        ({"statistics": "fermion", "indices": [0]}, "unsupported"),
        ({"action": "connected", "indices": []}, "unsupported"),
    ],
)
def test_invalid_or_unimplemented_cases_withhold_rows(fields, status):
    result = calculate(**fields)
    assert result["status"] == status
    assert result["rows"] == []


# ---- oscillatory (Fresnel) Gaussian integrals


def oscillatory(**fields):
    request = {"action": "oscillatory", "regularisation": "gaussian_damping", **fields}
    return op_gaussian_functional({"input": request})


def test_fresnel_pins_one_dimension():
    plus = oscillatory(kernel=[["1"]])
    assert plus["status"] == "ok"
    assert plus["rows"][1]["latex"] == "1"
    minus = oscillatory(kernel=[["-2"]])
    assert minus["status"] == "ok"
    assert minus["rows"][1]["latex"] == "-1"
    # sqrt(2 pi) e^{i pi/4} and sqrt(pi) e^{-i pi/4} from the closed form object
    value, _sgn, _ = osc.closed_form(sp.Matrix([[1]]), sp.Matrix([0]))
    assert abs(complex(value) - math.sqrt(2 * math.pi) * cmath.exp(1j * math.pi / 4)) < 1e-12
    value, _sgn, _ = osc.closed_form(sp.Matrix([[-2]]), sp.Matrix([0]))
    assert abs(complex(value) - math.sqrt(math.pi) * cmath.exp(-1j * math.pi / 4)) < 1e-12


def test_indefinite_signature_and_source():
    result = oscillatory(kernel=[["2", "1"], ["1", "-3"]], source=["1", "1/2"])
    assert result["status"] == "ok"
    assert result["rows"][1]["latex"] == "0"
    assert result["rows"][2]["latex"] == "-7"
    assert osc.signature(sp.Matrix([[0, 1], [1, 0]])) == (1, 1)


def test_wrong_twins_are_rejected_by_the_independent_checks():
    matrix, source = sp.Matrix([[2, 1], [1, -3]]), sp.Matrix([1, sp.Rational(1, 2)])
    good, _, _ = osc.closed_form(matrix, source)
    assert all(osc.check(matrix, source, good).values())
    flipped = sp.conjugate(good)
    assert not all(osc.check(matrix, source, flipped).values())
    no_det = good * sp.sqrt(7)
    assert not all(osc.check(matrix, source, no_det).values())
    plus_sign = good * sp.exp(sp.I * sp.Rational(1, 2) * sp.Rational(1, 2))
    assert not all(osc.check(matrix, source, plus_sign).values())
    one = sp.Matrix([[1]])
    flipped_one = sp.sqrt(2 * sp.pi) * sp.exp(-sp.I * sp.pi / 4)
    assert not all(osc.check(one, sp.Matrix([0]), flipped_one).values())
    assert all(
        osc.check(one, sp.Matrix([0]), sp.sqrt(2 * sp.pi) * sp.exp(sp.I * sp.pi / 4)).values()
    )


def test_oscillatory_refusals():
    assert oscillatory(kernel=[["1", "1"], ["1", "1"]])["status"] == "unsupported"
    assert oscillatory(kernel=[["1", "2"], ["0", "1"]])["status"] == "unsupported"
    assert oscillatory(kernel=[["1"]], source=["1", "2"])["status"] == "parse_error"
    missing = op_gaussian_functional({"input": {"action": "oscillatory", "kernel": [["1"]]}})
    assert missing["status"] == "parse_error"
    other = op_gaussian_functional(
        {"input": {"action": "correlator", "kernel": [["1"]], "indices": [0, 0], "source": ["1"]}}
    )
    assert other["status"] == "unsupported"
