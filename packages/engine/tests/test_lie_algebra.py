"""Lie algebra irreps and tensor products: textbook values, refusals, and wrong twins that the checks must reject."""

from __future__ import annotations

from fractions import Fraction

import pytest
from minerva_engine.lie import (
    LieAlgebraInput,
    Weight,
    check_casimir,
    check_product,
    freudenthal,
    irreps_of_dimension,
    klimyk,
    lie_algebra,
    parse_algebra,
    parse_irrep,
)
from minerva_engine.models import Status


def run(algebra: str, action: str, irreps: list[str]):  # type: ignore[no-untyped-def]
    return lie_algebra(LieAlgebraInput(action=action, algebra=algebra, irreps=irreps))  # type: ignore[arg-type]


def decompose(alg_name: str, names: list[str]) -> dict[Weight, int]:
    alg = parse_algebra(alg_name)
    lams = [parse_irrep(alg, n) for n in names]
    cur = {lams[0]: 1}
    for lam in lams[1:]:
        nxt: dict[Weight, int] = {}
        for a, m in cur.items():
            for r, c in klimyk(alg, a, freudenthal(alg, lam)).items():
                nxt[r] = nxt.get(r, 0) + m * c
        cur = {k: v for k, v in nxt.items() if v}
    return cur


def dims(alg_name: str, d: dict[Weight, int]) -> dict[int, int]:
    alg = parse_algebra(alg_name)
    out: dict[int, int] = {}
    for lam, m in d.items():
        out[alg.dimension(lam)] = out.get(alg.dimension(lam), 0) + m
    return out


def test_su3_pins() -> None:
    r = run("su(3)", "tensor_product", ["3", "3"])
    assert r.status == Status.OK and all(getattr(c, "passed", False) for c in r.checks)
    assert "\\mathbf{6} \\oplus \\overline{\\mathbf{3}}" in r.rows[0].latex
    assert (
        "\\mathbf{8} \\oplus \\mathbf{1}"
        in run("su(3)", "tensor_product", ["3", "3bar"]).rows[0].latex
    )
    d = decompose("su(3)", ["8", "8"])
    assert dims("su(3)", d) == {27: 1, 10: 2, 8: 2, 1: 1}
    alg = parse_algebra("su(3)")
    assert d[(1, 1)] == 2 and d[(3, 0)] == 1 and d[(0, 3)] == 1 and d[(2, 2)] == 1
    assert alg.casimir((1, 0)) == Fraction(4, 3) and alg.casimir((1, 1)) == 3
    assert alg.index((1, 0)) == Fraction(1, 2) and alg.index((1, 1)) == 3


def test_su2_spin_product_has_two_spin_one_half() -> None:
    d = decompose("su(2)", ["j=1", "j=1", "j=1/2"])
    assert d == {(5,): 1, (3,): 2, (1,): 2}
    r = run("su(2)", "tensor_product", ["j=1", "j=1", "j=1/2"])
    assert r.status == Status.OK and all(getattr(c, "passed", False) for c in r.checks)


def test_su2_spins_mixed_with_bare_numbers_are_refused() -> None:
    """QA 2026-12-16: ['1', '1', '1/2'] meant spins 1, 1, 1/2 but read as two singlets (answer: 2)."""
    r = run("su(2)", "tensor_product", ["1", "1", "1/2"])
    assert r.status == Status.PARSE_ERROR and "j=1" in r.message and "2j+1" in r.message
    # one reading throughout is accepted: all spins, or all dimensions
    assert run("su(2)", "tensor_product", ["j=1", "j=1", "1/2"]).status == Status.OK
    assert run("su(2)", "tensor_product", ["3", "3", "2"]).status == Status.OK
    assert run("su(2)", "tensor_product", ["1/2", "3/2"]).status == Status.OK
    # su(3) never reads a fraction as a spin, so nothing changes there
    assert run("su(3)", "tensor_product", ["3", "3"]).status == Status.OK


@pytest.mark.parametrize(
    ("alg", "label", "dim"),
    [
        ("su(4)", (0, 1, 0), 6),
        ("su(5)", (1, 0, 0, 1), 24),
        ("su(5)", (0, 0, 1, 1), 40),
        ("so(5)", (1, 0), 5),
        ("so(5)", (0, 1), 4),
        ("so(10)", (0, 0, 0, 1, 0), 16),
        ("sp(4)", (0, 1), 5),
        ("sp(6)", (0, 0, 1), 14),
        ("so(7)", (0, 0, 1), 8),
    ],
)
def test_weyl_dimensions_and_freudenthal_agree(alg: str, label: Weight, dim: int) -> None:
    a = parse_algebra(alg)
    assert a.dimension(label) == dim
    assert sum(freudenthal(a, label).values()) == dim


def test_adjoint_index_is_dual_coxeter_number() -> None:
    assert parse_algebra("su(4)").index(parse_irrep(parse_algebra("su(4)"), "adjoint")) == 4
    assert parse_algebra("so(7)").index(parse_irrep(parse_algebra("so(7)"), "adjoint")) == 5
    assert parse_algebra("sp(6)").index(parse_irrep(parse_algebra("sp(6)"), "adjoint")) == 4


def test_so10_16_times_16bar_and_16_times_16() -> None:
    alg = parse_algebra("so(10)")
    assert dims("so(10)", decompose("so(10)", ["16", "16"])) == {126: 1, 120: 1, 10: 1}
    assert dims("so(10)", decompose("so(10)", ["16", "16bar"])) == {1: 1, 45: 1, 210: 1}
    assert alg.dimension(alg.conjugate((0, 0, 0, 1, 0))) == 16


def test_n_ality_and_conjugate_rows() -> None:
    r = run("su(3)", "irrep", ["10"])
    labels = {row.label: row for row in r.rows}
    assert labels["N-ality"].latex == "0" and r.status == Status.OK
    assert run("su(5)", "irrep", ["10"]).status == Status.OK


def test_ambiguous_and_unknown_names_are_refused() -> None:
    r = run("su(3)", "irrep", ["15"])
    assert r.status == Status.PARSE_ERROR and "[1,2]" in r.message
    assert run("su(3)", "irrep", ["4"]).status == Status.PARSE_ERROR
    assert run("su(7)", "irrep", ["7"]).status == Status.UNSUPPORTED
    assert run("so(4)", "irrep", ["vector"]).status == Status.UNSUPPORTED
    assert run("E8", "irrep", ["248"]).status == Status.UNSUPPORTED
    assert run("su(3)", "tensor_product", ["3"]).status == Status.PARSE_ERROR
    assert irreps_of_dimension(parse_algebra("su(3)"), 15)


def test_resource_limit() -> None:
    assert (
        run("su(6)", "tensor_product", ["[3,3,3,3,3]", "[3,3,3,3,3]"]).status
        == Status.RESOURCE_LIMIT
    )


# --- wrong twins: the independent checks must reject a damaged answer ---------------------------


def passed(checks) -> bool:  # type: ignore[no-untyped-def]
    return all(c.passed for c in checks)


def test_a_correct_decomposition_passes_and_a_wrong_multiplicity_fails() -> None:
    alg = parse_algebra("su(3)")
    good = decompose("su(3)", ["8", "8"])
    facs = [(1, 1), (1, 1)]
    assert passed(check_product(alg, facs, good))
    bad = dict(good)
    bad[(1, 1)] = 1  # 8 appears twice
    assert not passed(check_product(alg, facs, bad))
    swapped = dict(good)
    del swapped[(1, 1)]
    swapped[(0, 0)] = (
        3  # the right dimension 64 - 27 - 20 = 17 is not 3, but also try an equal-dimension swap
    )
    assert not passed(check_product(alg, facs, swapped))
    # the same dimension, wrong irreps: 10 + 10bar replaced by 2 x 10
    same_dim = dict(good)
    del same_dim[(0, 3)]
    same_dim[(3, 0)] = 2
    assert not passed(check_product(alg, facs, same_dim))


def test_su2_wrong_twin_with_one_spin_half() -> None:
    alg = parse_algebra("su(2)")
    good = decompose("su(2)", ["j=1", "j=1", "j=1/2"])
    f = [(2,), (2,), (1,)]
    assert passed(check_product(alg, f, good))
    bad = {(5,): 1, (3,): 2, (1,): 1}
    assert not passed(check_product(alg, f, bad))


def test_casimir_with_the_wrong_normalisation_fails() -> None:
    alg = parse_algebra("su(3)")
    wts = freudenthal(alg, (1, 1))
    assert passed(check_casimir(alg, (1, 1), alg.casimir((1, 1)), wts))
    assert not passed(check_casimir(alg, (1, 1), 2 * alg.casimir((1, 1)), wts))
    assert not passed(check_casimir(alg, (1, 1), alg.casimir((1, 1)) / 2, wts))
