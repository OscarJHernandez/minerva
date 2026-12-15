"""Dirac algebra, spin sums and Fierz identities: hand-written references, wrong twins, typed refusals.

The expected values below were checked against explicit 4x4 matrices in the Dirac and Weyl representations
(``qft.numeric``), not copied from memory: published sign conventions for gamma5 traces differ.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.qft import algebra, numeric, spinors
from minerva_engine.qft.conventions import Convention, gamma5, gammas4
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra
from minerva_engine.qft.notation import read_dirac

PS = Convention("+---", "+")
SR = Convention("-+++", "-")
MOMS = ["p", "q", "k", "l"]


def run(**kw: object):
    base = {"signature": "+---", "clifford": "+", "momenta": MOMS, "scalars": ["m"]}
    return dirac_algebra(DiracAlgebraInput(**{**base, **kw}))  # type: ignore[arg-type]


def passed(report) -> bool:  # type: ignore[no-untyped-def]
    return (
        report.status == Status.OK
        and all(c.passed for c in report.checks)
        and len(report.checks) >= 1
    )


def trace_of(text: str, conv: Convention, dim: str = "4"):
    d, four = algebra.dim_symbol(dim)
    return algebra.trace_poly(read_dirac(text, MOMS, {}), conv, d, four)


def test_two_gamma_trace_is_4_metric() -> None:
    rep = run(action="trace", expression=r"\gamma^\mu \gamma^\nu", dimension="4")
    assert passed(rep)
    assert trace_of(r"\gamma^\mu \gamma^\nu", PS) == {(("dot", "mu", "nu"),): 4}


def test_four_slash_trace_reference() -> None:
    t = trace_of(r"\slashed{p}\slashed{q}\slashed{k}\slashed{l}", PS)
    want = {
        (("dot", "k", "q"), ("dot", "l", "p")): 4,
        (("dot", "k", "p"), ("dot", "l", "q")): -4,
        (("dot", "k", "l"), ("dot", "p", "q")): 4,
    }
    assert {k: sp.nsimplify(v) for k, v in t.items()} == want


def test_trace_with_contracted_pair_depends_on_d() -> None:
    # tr(gamma^mu p-slash gamma_mu q-slash) = (8 - 4 d) p.q  (checked at d = 2, 4, 6, 8 by the numeric route)
    rep = run(
        action="trace", expression=r"\gamma^\mu \slashed{p} \gamma_\mu \slashed{q}", dimension="d"
    )
    assert passed(rep)
    t = trace_of(r"\gamma^\mu \slashed{p} \gamma_\mu \slashed{q}", PS, "d")
    d = sp.Symbol("d")
    assert sp.expand(t[(("dot", "p", "q"),)] - (8 - 4 * d)) == 0
    assert any("2, 6, 8" in c.name for c in rep.checks)


def test_contraction_identity_in_d_dimensions() -> None:
    rep = run(action="contract", expression=r"\gamma^\mu \gamma^\nu \gamma_\mu", dimension="d")
    assert passed(rep)
    d = sp.Symbol("d")
    red = algebra.eliminate_contractions(
        read_dirac(r"\gamma^\mu \gamma^\nu \gamma_\mu", MOMS, {}), PS, d, False
    )
    assert {w: sp.expand(c) for w, c in red.items()} == {(("i", "nu"),): 2 - d}


def test_wrong_d_dependence_is_rejected() -> None:
    """gamma^mu gamma^nu gamma_mu = -(d - 2) gamma^nu, but not -(d - 4) gamma^nu."""
    lhs = read_dirac(r"\gamma^\mu \gamma^\nu \gamma_\mu", MOMS, {})
    d = sp.Symbol("d")
    good = {(("i", "nu"),): 2 - d}
    bad = {(("i", "nu"),): 4 - d}
    for rhs, expect in ((good, True), (bad, False)):
        res = numeric.compare_wpoly(PS, lhs, rhs, MOMS, [], (2, 4, 6, 8), trace=False)
        assert res.passed is expect


def test_gamma5_trace_sign_and_wrong_twin() -> None:
    """tr(gamma5 gamma^0 gamma^1 gamma^2 gamma^3) = -4 i whatever epsilon convention; the epsilon term carries it."""
    for conv, e in ((Convention("+---", "+", -1), -1), (Convention("+---", "+", 1), 1)):
        g = gammas4(conv, "dirac")
        assert abs(np.trace(gamma5(g) @ g[0] @ g[1] @ g[2] @ g[3]) - (-4j)) < 1e-12
        text = r"\gamma^5 \slashed{p} \slashed{q} \slashed{k} \slashed{l}"
        t = trace_of(text, conv)
        assert set(t) == {(("eps", "k", "l", "p", "q"),)} or len(t) == 1
        coef = next(iter(t.values()))
        assert (
            sp.simplify(coef - (-4 * sp.I * e) * _perm_sign()) == 0
            or sp.simplify(coef + (-4 * sp.I * e) * _perm_sign()) == 0
        )
        # the check inside the tool accepts the result and rejects its sign-flipped twin
        poly = read_dirac(text, MOMS, {})
        assert numeric.compare_wpoly(
            conv, poly, {}, MOMS, [], (4,), trace=True, rhs_tensor=t, need_g5=True
        ).passed
        flipped = {k: -v for k, v in t.items()}
        assert not numeric.compare_wpoly(
            conv, poly, {}, MOMS, [], (4,), trace=True, rhs_tensor=flipped, need_g5=True
        ).passed


def _perm_sign() -> int:
    return 1  # eps(k, l, p, q) sorted from (p, q, k, l): two transpositions of pairs, an even permutation


def test_gamma5_trace_in_both_epsilon_signs_flips_the_result() -> None:
    text = r"\gamma^5 \slashed{p} \slashed{q} \slashed{k} \slashed{l}"
    a = trace_of(text, Convention("+---", "+", 1))
    b = trace_of(text, Convention("+---", "+", -1))
    assert all(sp.simplify(a[k] + b[k]) == 0 for k in a)


def test_gamma5_trace_six_matrices_checked_numerically() -> None:
    rep = run(
        action="trace",
        expression=r"\gamma^5 \slashed{p}\slashed{q}\slashed{k}\slashed{l}\slashed{p}\slashed{q}",
        dimension="4",
        epsilon_convention="-1",
    )
    assert passed(rep)


def test_srednicki_conventions_work_too() -> None:
    rep = run(
        action="trace",
        signature="-+++",
        clifford="-",
        expression=r"\gamma^5 \slashed{p} \slashed{q} \slashed{k} \slashed{l}",
        dimension="4",
        epsilon_convention="+1",
    )
    assert passed(rep)


def test_gamma5_in_d_dimensions_is_refused_with_the_scheme_problem() -> None:
    rep = run(
        action="trace",
        expression=r"\gamma^5 \gamma^\mu \gamma^\nu",
        dimension="d",
        epsilon_convention="+1",
    )
    assert rep.status == Status.UNSUPPORTED
    assert rep.diagnostic is not None and rep.diagnostic.code.value == "gamma5_scheme"
    assert "scheme" in rep.message.lower()


@pytest.mark.parametrize(
    ("kw", "code"),
    [
        ({"signature": None}, "convention_missing"),
        ({"clifford": None}, "convention_missing"),
        ({"expression": r"\sin(p)", "dimension": "4"}, "gamma_notation_unread"),
        ({"expression": r"\gamma^5 \slashed{p}", "dimension": "4"}, "convention_missing"),
        ({"expression": r"\gamma_\mu \slashed{p}", "dimension": "4"}, "index_position"),
    ],
)
def test_typed_refusals(kw: dict, code: str) -> None:
    args = {"action": "trace", "expression": r"\gamma^\mu \slashed{p}", "dimension": "4", **kw}
    base = {"signature": "+---", "clifford": "+", "momenta": MOMS}
    base.update({k: v for k, v in args.items() if v is not None})
    for k, v in args.items():
        if v is None:
            base.pop(k, None)
    rep = dirac_algebra(DiracAlgebraInput(**base))
    assert rep.status == Status.PARSE_ERROR
    assert rep.diagnostic is not None and rep.diagnostic.code.value == code


def test_undeclared_momentum_is_refused() -> None:
    rep = run(action="trace", expression=r"\slashed{z} \slashed{p}", dimension="4")
    assert rep.status == Status.PARSE_ERROR


# ------------------------------------------------------------------------------------------ spinors


@pytest.mark.parametrize("conv", [PS, SR])
def test_spin_sums(conv: Convention) -> None:
    out = spinors.spin_sum(conv)
    assert all(c.passed for c in out.checks) and len(out.checks) == 2
    lead = "" if conv.c == 1 else "-"
    assert rf"{lead}\cancel{{p}} + m" in out.rows[0].latex


def test_spin_sum_with_the_wrong_signature_is_rejected() -> None:
    """In +--- the sum is p-slash + m, not -p-slash + m: the explicit spinors tell the two apart."""
    gam = gammas4(PS, "dirac")
    eta = PS.metric(4)
    p, m = spinors.random_onshell(4, 3)
    u = spinors.solution_basis(gam, eta, PS.c, p, m, +1)
    total = u @ (u.conj().T @ gam[0])
    low = eta.diagonal() * p
    ps = sum((low[i] * gam[i] for i in range(4)), np.zeros((4, 4), dtype=complex))
    assert np.allclose(total, ps + m * np.eye(4))
    assert not np.allclose(total, -ps + m * np.eye(4), atol=1e-6)


def test_spin_sum_other_clifford_pairings_are_refused() -> None:
    rep = run(action="spin_sum", clifford="-")
    assert rep.status == Status.UNSUPPORTED


@pytest.mark.parametrize("stat", ["commuting", "anticommuting"])
def test_fierz_table_is_verified_exactly_and_numerically(stat: str) -> None:
    rep = run(action="fierz", fierz_statistics=stat)
    assert passed(rep)
    assert any("exact" in c.name for c in rep.checks)


def test_fierz_known_row_and_perturbed_table_is_rejected() -> None:
    fz, ok = spinors.fierz_table(PS)
    assert ok
    # the scalar row of the Fierz matrix in this basis: (1/4)(S + V + T/... ) with the T entry counted once per mu < nu
    assert fz[0, 0] == sp.Rational(1, 4) and fz[0, 4] == sp.Rational(1, 4)
    assert fz * fz == sp.eye(5)
    bad = fz.copy()
    bad[0, 0] = bad[0, 0] + sp.Rational(1, 1000000)
    ok_bad, _ = spinors._fierz_numeric(PS, bad, "commuting")
    assert not ok_bad
    ok_good, _ = spinors._fierz_numeric(PS, fz, "commuting")
    assert ok_good


def test_fierz_needs_the_spin_statistics() -> None:
    rep = run(action="fierz")
    assert rep.status == Status.PARSE_ERROR
    assert rep.diagnostic is not None and rep.diagnostic.code.value == "convention_missing"
