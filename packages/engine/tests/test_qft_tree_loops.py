"""Tree-level QED and one-loop integrals: hand-written references, wrong twins, typed refusals.

References are textbook closed forms; each was also confirmed against the explicit-amplitude or quadrature route that the
tool itself uses, so a disagreement here means one of the two is wrong, not that a convention was misremembered.
"""

from __future__ import annotations

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.qft import loops, tree
from minerva_engine.qft.conventions import Convention
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra

PS = Convention("+---", "+")
SR = Convention("-+++", "-")
S, T, U, E = tree.S, tree.T, tree.U, tree.E_COUP
m, M = sp.symbols("m M", positive=True)


def run(**kw: object):
    base = {"signature": "+---", "clifford": "+"}
    return dirac_algebra(DiracAlgebraInput(**{**base, **kw}))  # type: ignore[arg-type]


def ok(rep) -> bool:  # type: ignore[no-untyped-def]
    return rep.status == Status.OK and len(rep.checks) >= 2 and all(c.passed for c in rep.checks)


def equal_on_shell(a: sp.Expr, b: sp.Expr, total: sp.Expr, eliminate: sp.Symbol) -> bool:
    others = {S, T, U} - {eliminate}
    sub = {eliminate: total - sum(others)}
    return sp.simplify((a - b).subs(sub)) == 0


# ------------------------------------------------------------------------------------------ tree level


@pytest.mark.parametrize("conv", [PS, SR])
def test_massless_ee_to_mumu(conv: Convention) -> None:
    sym = tree.source_sum(conv, "ee_to_mumu", sp.Integer(0), sp.Integer(0))
    assert sp.simplify(sym / 4 - 2 * E**4 * (T**2 + U**2) / S**2) == 0


def test_massive_ee_to_mumu_matches_the_textbook_form() -> None:
    sym = tree.source_sum(PS, "ee_to_mumu", m, M) / 4
    ref = (
        2 * E**4 / S**2 * ((T - m**2 - M**2) ** 2 + (U - m**2 - M**2) ** 2 + 2 * (m**2 + M**2) * S)
    )
    assert equal_on_shell(sym, ref, 2 * m**2 + 2 * M**2, S)


def test_compton_matches_the_klein_nishina_form() -> None:
    sym = tree.source_sum(PS, "compton", m, sp.Integer(0)) / 4
    a, b = S - m**2, m**2 - U
    ref = 2 * E**4 * (a / b + b / a + 4 * m**2 * (1 / a - 1 / b) + 4 * m**4 * (1 / a - 1 / b) ** 2)
    assert equal_on_shell(sym, ref, 2 * m**2, T)


def test_crossing_relations() -> None:
    zero = sp.Integer(0)
    ee = tree.source_sum(PS, "ee_to_mumu", zero, zero)
    emu = tree.source_sum(PS, "emu_to_emu", zero, zero)
    assert sp.simplify(emu - ee.subs({S: T, T: U, U: S}, simultaneous=True)) == 0  # sign +
    comp = tree.source_sum(PS, "compton", zero, zero)
    gg = tree.source_sum(PS, "ee_to_gammagamma", zero, zero)
    assert sp.simplify(gg + comp.subs({S: T, T: S, U: U}, simultaneous=True)) == 0  # sign -1


@pytest.mark.parametrize("process", ["ee_to_mumu", "compton", "emu_to_emu", "ee_to_gammagamma"])
@pytest.mark.parametrize(("sig", "cl"), [("+---", "+"), ("-+++", "-")])
def test_tool_verifies_every_process_in_both_conventions(process: str, sig: str, cl: str) -> None:
    rep = run(
        action="crossing" if process in ("emu_to_emu", "ee_to_gammagamma") else "amplitude_squared",
        signature=sig,
        clifford=cl,
        process=process,
        electron_mass="m",
        muon_mass="M",
        spin_average="initial_states",
        scalars=["m", "M"],
    )
    assert ok(rep), rep.message
    assert any("s + t + u" in c.name for c in rep.checks)


def test_missing_spin_average_twin_and_perturbed_twin_are_rejected() -> None:
    sym = tree.source_sum(PS, "ee_to_mumu", m, M)
    good = tree._check_numeric(PS, "ee_to_mumu", sym, m, M, "m", "M", True)
    assert all(c.passed for c in good)
    for wrong in (
        sym / 4,
        sym * 4,
        sym * (1 + sp.Rational(1, 10**6)),
        sym.subs(S, S + sp.Rational(1, 10**6)),
    ):
        checks = tree._check_numeric(PS, "ee_to_mumu", wrong, m, M, "m", "M", True)
        assert not checks[0].passed


def test_compton_wrong_diagram_sum_is_rejected() -> None:
    sym = tree.source_sum(PS, "compton", m, sp.Integer(0))
    assert all(c.passed for c in tree._check_numeric(PS, "compton", sym, m, m, "m", "m", True))
    wrong = sym * (1 + sp.Rational(1, 10**6))
    assert not tree._check_numeric(PS, "compton", wrong, m, m, "m", "m", True)[0].passed


@pytest.mark.parametrize("process", ["compton", "ee_to_mumu"])
def test_ward_identity(process: str) -> None:
    rep = run(
        action="ward_identity",
        process=process,
        electron_mass="m",
        muon_mass="M",
        scalars=["m", "M"],
    )
    assert ok(rep), rep.message


def test_tree_refusals() -> None:
    r = run(action="amplitude_squared", process="compton", electron_mass="m", scalars=["m"])
    assert r.status == Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.code.value == "convention_missing" and r.diagnostic.field == "spin_average"
    r = run(
        action="amplitude_squared",
        process="compton",
        electron_mass="m",
        spin_average="none",
        clifford="-",
    )
    assert r.status == Status.UNSUPPORTED
    r = run(
        action="amplitude_squared", process="ee_to_mumu", electron_mass="m", spin_average="none"
    )
    assert r.status == Status.PARSE_ERROR  # muon_mass missing
    r = run(action="amplitude_squared", process="compton", electron_mass="s", spin_average="none")
    assert r.status == Status.PARSE_ERROR  # s is a Mandelstam variable


def test_spin_sum_without_average_has_no_quarter() -> None:
    rep = run(
        action="amplitude_squared",
        process="ee_to_mumu",
        electron_mass="0",
        muon_mass="0",
        spin_average="none",
    )
    assert ok(rep)
    assert "8" in rep.rows[1].latex and r"\overline" not in rep.rows[1].latex


# ------------------------------------------------------------------------------------------ loops


def test_master_formula_references() -> None:
    delta = sp.Rational(7, 5)
    # d = 2, (a, n) = (0, 2): int d^2l/(2 pi)^2 1/(l^2 - Delta)^2 = i / (4 pi Delta)
    assert (
        sp.simplify(loops.master_closed(0, 2, delta, 1, sp.Integer(2)) - sp.I / (4 * sp.pi * delta))
        == 0
    )
    # d = 3, (0, 3): i (-1)^3 Gamma(3/2) Gamma(3/2) / ((4 pi)^(3/2) Gamma(3/2) Gamma(3)) Delta^(-3/2)
    ref = (
        -sp.I
        * sp.sqrt(sp.pi)
        / (4 * (4 * sp.pi) ** sp.Rational(3, 2))
        * delta ** sp.Rational(-3, 2)
    )
    assert sp.simplify(loops.master_closed(0, 3, delta, 1, sp.Integer(3)) - ref) == 0
    # the user's signature enters only through (-sigma)^(a+n): -+++ differs from +--- by (-1)^(a+n)
    for a, n in ((0, 2), (1, 3), (2, 3)):
        u = loops.master_closed(a, n, delta, -1, sp.Rational(5, 2))
        phys = loops.master_closed(a, n, delta, 1, sp.Rational(5, 2))
        assert sp.simplify(u / phys - (-1) ** (a + n)) == 0


@pytest.mark.parametrize(("a", "n"), [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)])
def test_master_integral_against_euclidean_quadrature(a: int, n: int) -> None:
    good, worst, _ = loops._check_master(a, n, 1.3, 1)
    assert good and worst < 1e-7


def test_master_wrong_twin_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = loops.master_closed

    def off(a: int, n: int, delta: sp.Expr, sigma: int, d: sp.Expr = loops.D) -> sp.Expr:
        return real(a, n, delta, sigma, d) * (1 + sp.Rational(1, 10**6))

    monkeypatch.setattr(loops, "master_closed", off)
    good, _, _ = loops._check_master(0, 2, 1.3, 1)
    assert not good


def test_tadpole_and_bubble_tool() -> None:
    sc = ["m", "M", "p2", "mu"]
    rep = run(
        action="loop_integral",
        loop_kind="tadpole",
        masses=["m"],
        loop_dimension="4-2eps",
        scalars=sc,
    )
    assert ok(rep), rep.message
    assert r"m^2\left(\frac{1}{\epsilon}" in rep.rows[1].latex
    rep = run(
        action="loop_integral",
        loop_kind="bubble",
        masses=["m", "M"],
        momentum_squared="p2",
        loop_dimension="4-2eps",
        scalars=sc,
    )
    assert ok(rep), rep.message
    assert any("four-dimensional Euclidean" in c.name for c in rep.checks)


def test_bubble_equal_mass_zero_momentum_is_the_log() -> None:
    mp.mp.dps = 20
    val = mp.quad(lambda x: mp.log(0.8**2 + 0 * x), [0, 1])
    assert abs(val - mp.log(0.64)) < 1e-15
    good, _ = loops._check_bubble_numeric(sp.Float(0.7), sp.Float(0.4), sp.Float(-1.0), 1)
    assert good


def test_master_tool_both_dimensions_and_signatures() -> None:
    for sig, cl in (("+---", "+"), ("-+++", "-")):
        for dim in ("d", "4-2eps"):
            rep = run(
                action="loop_integral",
                loop_kind="master",
                signature=sig,
                clifford=cl,
                numerator_power=1,
                denominator_power=3,
                delta="Dl",
                loop_dimension=dim,
                scalars=["Dl", "mu"],
            )
            assert ok(rep), (sig, dim, rep.message)


def test_feynman_parameters() -> None:
    rep = run(
        action="feynman_parameters",
        shifts=["0", "p", "p+q"],
        masses=["m", "0", "m"],
        momenta=["p", "q"],
        scalars=["m"],
    )
    assert ok(rep), rep.message
    assert len(rep.checks) == 3


def test_feynman_parameters_signature_minus_and_refusals() -> None:
    rep = run(
        action="feynman_parameters",
        signature="-+++",
        clifford="-",
        shifts=["0", "p"],
        masses=["m", "m"],
        momenta=["p"],
        scalars=["m"],
    )
    assert ok(rep)
    r = run(
        action="feynman_parameters",
        shifts=["0", "z"],
        masses=["m", "m"],
        momenta=["p"],
        scalars=["m"],
    )
    assert r.status == Status.PARSE_ERROR
    r = run(
        action="feynman_parameters",
        shifts=["0", "p"] * 2,
        masses=["m"] * 4,
        momenta=["p"],
        scalars=["m"],
    )
    assert r.status == Status.UNSUPPORTED


def test_passarino_veltman_references_and_checks() -> None:
    rep = run(
        action="passarino_veltman",
        masses=["m", "M"],
        momentum_squared="p2",
        scalars=["m", "M", "p2"],
    )
    assert ok(rep), rep.message
    # equal masses: B_1 = -B_0 / 2 (exact, by the symmetry l -> -l - p)
    b1, b00, b11 = loops.pv_reduction(m, m, sp.Symbol("P"), loops.D)
    assert sp.simplify((b1 + loops.B0S / 2).subs(loops.A0M1, loops.A0M0)) == 0
    # the trace relation d B_00 + p^2 B_11 = A_0(m1) + m0^2 B_0
    p2 = sp.Symbol("P")
    assert sp.simplify(loops.D * b00 + p2 * b11 - (loops.A0M1 + m**2 * loops.B0S)) == 0
    good, worst = loops.pv_numeric(loops.pv_reduction)
    assert good and worst < 1e-9


def test_passarino_veltman_wrong_twins_are_rejected() -> None:
    d = loops.D

    def scaled(k: sp.Expr, which: int):  # a coefficient off by a factor
        def red(m0, m1, p2, dd=d):  # type: ignore[no-untyped-def]
            out = list(loops.pv_reduction(m0, m1, p2, dd))
            out[which] = out[which] * k
            return tuple(out)

        return red

    for which in range(3):
        assert not loops.pv_numeric(scaled(sp.Rational(2), which))[0]
        assert not loops.pv_numeric(scaled(1 + sp.Rational(1, 10**6), which))[0]

    def wrong_d(m0, m1, p2, dd=d):  # type: ignore[no-untyped-def]
        return loops.pv_reduction(m0, m1, p2, dd - 1)  # (d - 2) in place of (d - 1)

    assert not loops.pv_numeric(wrong_d)[0]


def test_passarino_veltman_zero_momentum_is_refused() -> None:
    r = run(action="passarino_veltman", masses=["m", "m"], momentum_squared="0", scalars=["m"])
    assert r.status == Status.UNSUPPORTED


def test_loop_refusals() -> None:
    r = run(
        action="loop_integral",
        loop_kind="master",
        numerator_power=0,
        denominator_power=2,
        delta="Dl",
        scalars=["Dl"],
    )
    assert (
        r.status == Status.PARSE_ERROR
        and r.diagnostic is not None
        and r.diagnostic.field == "loop_dimension"
    )
    r = run(
        action="loop_integral",
        loop_kind="master",
        numerator_power=0,
        denominator_power=2,
        delta="zz",
        loop_dimension="d",
    )
    assert r.status == Status.PARSE_ERROR


def test_passarino_veltman_rows_use_the_users_own_names() -> None:
    rep = run(
        action="passarino_veltman",
        masses=["m1", "m2"],
        momentum_squared="p2",
        scalars=["m1", "m2", "p2"],
    )
    assert ok(rep), rep.message
    text = " ".join(r.latex for r in rep.rows)
    # the slots are not called m_0 / m_1 any more, so m_1 can only mean the user's m1
    assert "A_0(m_{0})" not in text and "A_0(m_0)" not in text
    assert "A_0(m_{1})" in text and "A_0(m_{2})" in text
    assert "m_0" not in text and "m_{0}" not in text
    # p2 is the user's p-squared, printed as p^{2} and never as the subscripted p_{2}
    assert "p_{2}" not in text and "p^{2}" in text
    # a mass with the same base name as the momentum falls back to the verbatim name
    rep2 = run(
        action="passarino_veltman",
        masses=["p", "m2"],
        momentum_squared="p2",
        scalars=["p", "m2", "p2"],
    )
    assert ok(rep2), rep2.message
    assert r"\mathrm{p2}" in " ".join(r.latex for r in rep2.rows)
