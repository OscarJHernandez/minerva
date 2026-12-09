"""Finite-register Gaussian physics against independent exact moments and signed minors."""

import pytest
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
