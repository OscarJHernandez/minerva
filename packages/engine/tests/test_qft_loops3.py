"""Scalar three- and four-point functions, the Passarino-Veltman reduction of the triangle and the QED vertex.

References are written here by hand: closed forms (C_0 = -1/(2 m^2) and D_0 = 1/(6 m^4) at zero momenta and equal
masses, F_2(0) = alpha/(2 pi), the spacelike F_2 in arctanh form) and mpmath quadratures of the Feynman-parameter
integrals that share no code with the tool. Wrong twins (a missing factor 2, a wrong sign, a wrong d-dependence,
1e-6 perturbations) must be rejected.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.qft import triangle, vertex
from minerva_engine.qft.conventions import Convention
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput, dirac_algebra


def run(**kw: object):
    base = {"signature": "+---", "clifford": "+", "loop_dimension": "4-2eps"}
    return dirac_algebra(DiracAlgebraInput(**{**base, **kw}))  # type: ignore[arg-type]


def ok(rep) -> bool:  # type: ignore[no-untyped-def]
    return rep.status == Status.OK and len(rep.checks) >= 2 and all(c.passed for c in rep.checks)


def row(rep, label: str) -> str:  # type: ignore[no-untyped-def]
    return next(r.latex for r in rep.rows if r.label == label)


def value(rep) -> float:  # type: ignore[no-untyped-def]
    return float(row(rep, "Value").split("=")[1])


def c0_reference(m2: list[float], s01: float, s12: float, s02: float) -> float:
    def delta(x1: mp.mpf, x2: mp.mpf) -> mp.mpf:
        x0 = 1 - x1 - x2
        return x0 * m2[0] + x1 * m2[1] + x2 * m2[2] - x0 * x1 * s01 - x1 * x2 * s12 - x0 * x2 * s02

    return float(-mp.quad(lambda a: mp.quad(lambda b: 1 / delta(a, b), [0, 1 - a]), [0, 1]))


# ------------------------------------------------------------------------------------------ C0 and D0


def test_c0_equal_masses_zero_momenta() -> None:
    rep = run(
        action="three_point", masses=["m", "m", "m"], invariants=["0", "0", "0"], scalars=["m"]
    )
    assert ok(rep)
    assert "- \\frac{1}{2 m^{2}}" in row(rep, "Zero external momenta")
    rep = run(action="three_point", masses=["2", "2", "2"], invariants=["0", "0", "0"])
    assert ok(rep) and value(rep) == pytest.approx(-1 / 8, rel=1e-11)


def test_d0_equal_masses_zero_momenta() -> None:
    rep = run(action="four_point", masses=["m"] * 4, invariants=["0"] * 6, scalars=["m"])
    assert ok(rep)
    assert "\\frac{1}{6 m^{4}}" in row(rep, "Zero external momenta")


def test_c0_general_euclidean_point_against_mpmath() -> None:
    rep = run(action="three_point", masses=["1", "2", "3"], invariants=["-1", "-2", "1/2"])
    assert ok(rep)
    assert value(rep) == pytest.approx(c0_reference([1, 4, 9], -1, -2, 0.5), rel=1e-10)


def test_c0_signature_only_changes_the_sign_of_the_input() -> None:
    a = run(action="three_point", masses=["1", "2", "3"], invariants=["-1", "-2", "1/2"])
    b = run(
        action="three_point",
        signature="-+++",
        clifford="-",
        masses=["1", "2", "3"],
        invariants=["1", "2", "-1/2"],
    )
    assert ok(a) and ok(b) and value(a) == pytest.approx(value(b), rel=1e-12)


def test_c0_zero_momenta_distinct_masses_closed_form() -> None:
    rep = run(action="three_point", masses=["1", "2", "3"], invariants=["0", "0", "0"])
    assert ok(rep)
    closed = -(4 * math.log(4) / ((4 - 1) * (4 - 9)) + 9 * math.log(9) / ((9 - 1) * (9 - 4)))
    assert value(rep) == pytest.approx(closed, rel=1e-11)


def test_d0_general_point_and_zero_momenta_closed_form() -> None:
    rep = run(
        action="four_point",
        masses=["1", "2", "1", "2"],
        invariants=["-1", "-2", "-1", "-3", "1/2", "-1"],
    )
    assert ok(rep) and 0 < value(rep) < 1 / 6
    rep = run(action="four_point", masses=["1", "2", "3", "4"], invariants=["0"] * 6)
    assert ok(rep)
    a = [1.0, 4.0, 9.0, 16.0]
    closed = -sum(
        a[i] * math.log(a[i]) / math.prod(a[i] - a[j] for j in range(4) if j != i) for i in range(4)
    )
    assert value(rep) == pytest.approx(closed, rel=1e-10)


def test_above_threshold_is_refused() -> None:
    rep = run(action="three_point", masses=["1", "1", "1"], invariants=["5", "0", "0"])
    assert rep.status == Status.UNSUPPORTED and "threshold" in rep.message


def test_massless_propagator_finite_cases_are_evaluated() -> None:
    # C_0(0,0,0; 0,m,m) = -1/m^2 (confluent divided difference of a ln a), symbolic and numeric
    rep = run(
        action="three_point", masses=["0", "m", "m"], invariants=["0", "0", "0"], scalars=["m"]
    )
    assert ok(rep) and "- \\frac{1}{m^{2}}" in row(rep, "Zero external momenta")
    rep = run(action="three_point", masses=["0", "3", "3"], invariants=["0", "0", "0"])
    assert ok(rep) and value(rep) == pytest.approx(-1 / 9, rel=1e-10)
    # a massless line next to massive lines at spacelike momenta: against mpmath on the Feynman parameters
    for masses, inv in (
        (["0", "1", "1"], ["-1", "-1", "-1"]),
        (["1", "0", "2"], ["-1", "-3", "-2"]),
    ):
        rep = run(action="three_point", masses=masses, invariants=inv)
        assert ok(rep)
        ref = c0_reference([float(m) ** 2 for m in masses], *[float(v) for v in inv])
        assert value(rep) == pytest.approx(ref, rel=1e-8)
    # a massless corner with timelike (positive) invariants below every threshold: not sign-definite, decided exactly
    rep = run(action="three_point", masses=["0", "2", "2"], invariants=["1", "1", "1"])
    assert ok(rep)
    assert value(rep) == pytest.approx(c0_reference([0.0, 4.0, 4.0], 1.0, 1.0, 1.0), rel=1e-8)


@pytest.mark.parametrize(
    ("masses", "inv"),
    [
        # a massless photon between on-shell massive legs (m_j^2 = s_0j): soft divergence
        (["0", "1", "1"], ["1", "-1", "1"]),
        # one on-shell neighbour only: left refused (not decided here)
        (["0", "1", "1"], ["1", "-1", "-1"]),
        # two massless lines meeting at a massless leg: collinear divergence
        (["0", "0", "1"], ["0", "-1", "1"]),
        (["0", "0", "1"], ["0", "-1", "-1"]),
    ],
)
def test_massless_propagator_divergent_or_undecided_twins_stay_refused(
    masses: list[str], inv: list[str]
) -> None:
    rep = run(action="three_point", masses=masses, invariants=inv)
    assert rep.status == Status.UNSUPPORTED and not rep.rows
    assert rep.diagnostic is not None and rep.diagnostic.code.value == "convention_missing"
    assert rep.diagnostic.recoverable is False


def test_massless_propagator_symbolic_and_four_point_stay_refused() -> None:
    # symbolic kinematics with a massless line: not all spacelike and not numeric, so not decided
    rep = run(
        action="three_point", masses=["0", "m", "m"], invariants=["s", "0", "0"], scalars=["m", "s"]
    )
    assert rep.status == Status.UNSUPPORTED
    # the box keeps the blanket refusal
    rep = run(action="four_point", masses=["0", "1", "1", "1"], invariants=["-1"] * 6)
    assert rep.status == Status.UNSUPPORTED and "regulator" in rep.message
    # the PV reduction of the triangle is not extended to a massless line
    rep = run(
        action="triangle_reduction",
        tensor_rank=1,
        masses=["0", "1", "1"],
        invariants=["-1", "-1", "-1"],
    )
    assert rep.status == Status.UNSUPPORTED


def test_massless_wrong_twin_closed_form_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = triangle.zero_momentum_closed
    monkeypatch.setattr(
        triangle, "zero_momentum_closed", lambda ms: None if ms is None else -real(ms) / 2
    )
    rep = run(
        action="three_point", masses=["0", "m", "m"], invariants=["0", "0", "0"], scalars=["m"]
    )
    assert rep.status == Status.NOT_VERIFIED


def test_all_missing_and_undeclared_are_reported_at_once_and_are_recoverable() -> None:
    rep = run(action="passarino_veltman", masses=["m", "M"], momentum_squared="s")
    d = rep.diagnostic
    assert rep.status == Status.PARSE_ERROR and d is not None
    assert d.code.value == "undeclared_symbol" and d.recoverable is True
    assert d.symbols == ["m", "M", "s"]
    # data missing: recoverable and names exactly the missing fields; the alias is hinted
    rep = run(action="passarino_veltman", masses=["1", "1"], invariants=["0"])
    d = rep.diagnostic
    assert d is not None and d.code.value == "missing_argument" and d.recoverable is True
    assert d.symbols == ["momentum_squared"] and "momentum_squared" in rep.message
    rep = run(action="three_point", masses=["1", "1", "1"], momentum_squared="0")
    d = rep.diagnostic
    assert d is not None and d.symbols == ["invariants"] and "`invariants`" in rep.message
    # a convention is never defaulted and never recoverable, but is listed together with the data
    rep = run(action="loop_integral", loop_kind="bubble", loop_dimension=None, masses=["1"])
    d = rep.diagnostic
    assert d is not None and d.recoverable is False and d.code.value == "convention_missing"
    assert d.symbols == ["loop_dimension", "masses", "momentum_squared"]
    rep = dirac_algebra(
        DiracAlgebraInput(action="passarino_veltman", masses=["1", "1"], momentum_squared="1")
    )
    d = rep.diagnostic
    assert d is not None and d.field == "signature" and d.recoverable is False


def test_declared_names_run_after_the_fix() -> None:
    rep = run(action="passarino_veltman", masses=["m", "m"], momentum_squared="2", scalars=["m"])
    assert rep.status == Status.OK, rep.message


def test_dimension_does_not_take_the_loop_regulator() -> None:
    with pytest.raises(ValueError, match="loop_dimension"):
        DiracAlgebraInput(action="trace", dimension="4-2eps")  # type: ignore[arg-type]
    assert DiracAlgebraInput(action="trace", dimension="d").dimension == "d"


@pytest.mark.parametrize("action", ["ward_identity", "crossing", "amplitude_squared"])
def test_missing_process_is_a_recoverable_missing_argument(action: str) -> None:
    rep = run(action=action, electron_mass="m", scalars=["m"], spin_average="none")
    d = rep.diagnostic
    assert rep.status == Status.PARSE_ERROR and d is not None
    assert d.code.value == "missing_argument" and d.field == "process" and d.recoverable is True
    assert "compton" in d.suggestions or "emu_to_emu" in d.suggestions
    # a wrong process is still the typed unsupported refusal
    rep = run(action="ward_identity", process="emu_to_emu", electron_mass="m", scalars=["m"])
    assert rep.status == Status.UNSUPPORTED


def test_missing_conventions_and_dimension_are_typed() -> None:
    rep = dirac_algebra(
        DiracAlgebraInput(
            action="three_point",
            masses=["1", "1", "1"],
            invariants=["0", "0", "0"],
            loop_dimension="4-2eps",
        )
    )
    assert rep.status == Status.PARSE_ERROR and rep.diagnostic is not None
    assert rep.diagnostic.code.value == "convention_missing"
    rep = run(action="three_point", loop_dimension=None, masses=["1"] * 3, invariants=["0"] * 3)
    assert rep.diagnostic is not None and rep.diagnostic.field == "loop_dimension"
    rep = run(action="four_point", masses=["1"] * 4, invariants=["0"] * 3)
    assert rep.status == Status.PARSE_ERROR and rep.diagnostic is not None


def test_undeclared_symbol_is_refused() -> None:
    rep = run(action="three_point", masses=["m", "m", "m"], invariants=["0", "0", "0"])
    assert rep.status == Status.PARSE_ERROR


@pytest.mark.parametrize("factor", [-1, 2, 1 + 1e-6])
def test_c0_wrong_prefactor_twins_are_rejected(
    monkeypatch: pytest.MonkeyPatch, factor: float
) -> None:
    real = triangle.prefactor
    monkeypatch.setattr(triangle, "prefactor", lambda n: real(n) * factor)
    rep = run(action="three_point", masses=["1", "2", "3"], invariants=["-1", "-2", "1/2"])
    assert rep.status == Status.NOT_VERIFIED and not rep.rows


def test_d0_wrong_sign_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = triangle.prefactor
    monkeypatch.setattr(triangle, "prefactor", lambda n: -real(n))
    rep = run(action="four_point", masses=["1"] * 4, invariants=["0"] * 6)
    assert rep.status == Status.NOT_VERIFIED


def test_wrong_delta_is_caught_by_the_component_check(monkeypatch: pytest.MonkeyPatch) -> None:
    real = triangle.delta_expr

    def off(xs, masses, s):  # type: ignore[no-untyped-def]
        return real(xs, masses, s) + xs[0] * xs[1] * sp.Symbol("q1_1", real=True) ** 2 / 2

    monkeypatch.setattr(triangle, "delta_expr", off)
    assert not triangle.check_delta_components(3, 1)


# ------------------------------------------------------------------------------------------ PV reduction


@pytest.mark.parametrize("rank", [1, 2])
def test_triangle_reduction_numeric(rank: int) -> None:
    rep = run(
        action="triangle_reduction",
        tensor_rank=rank,
        loop_dimension="d",
        masses=["1", "2", "3"],
        invariants=["-1", "-2", "1/2"],
    )
    assert ok(rep)
    assert {"C_1", "C_2"} <= {r.label for r in rep.rows}
    if rank == 2:
        assert {"C_00", "C_11", "C_12", "C_22"} <= {r.label for r in rep.rows}


def test_triangle_reduction_symbolic() -> None:
    rep = run(
        action="triangle_reduction",
        tensor_rank=1,
        loop_dimension="d",
        masses=["m", "m", "M"],
        invariants=["s", "t", "u"],
        scalars=["m", "M", "s", "t", "u"],
    )
    assert ok(rep)


def test_triangle_reduction_refusals() -> None:
    rep = run(
        action="triangle_reduction", loop_dimension="d", masses=["1"] * 3, invariants=["-1"] * 3
    )
    assert rep.status == Status.PARSE_ERROR and rep.diagnostic is not None
    assert rep.diagnostic.field == "tensor_rank"
    # collinear: p2 = 2 p1 gives a vanishing Gram determinant
    rep = run(
        action="triangle_reduction",
        tensor_rank=1,
        loop_dimension="d",
        masses=["1"] * 3,
        invariants=["-1", "-1", "-4"],
    )
    assert rep.status == Status.UNSUPPORTED and "Gram" in rep.message


def _twin(kind: str):  # type: ignore[no-untyped-def]
    def reduction(*a):  # type: ignore[no-untyped-def]
        out = triangle.triangle_pv(*a)
        d = a[6]
        if kind == "half":
            out["C_1"] = out["C_1"] * 2
        elif kind == "d":
            out["C_00"] = out["C_00"] * (d - 2) / (d - 1)
        elif kind == "tiny":
            out["C_22"] = out["C_22"] * (1 + sp.Rational(1, 10**6))
        return out

    return reduction


@pytest.mark.parametrize(("kind", "rank"), [("half", 1), ("d", 2), ("tiny", 2)])
def test_reduction_wrong_twins_are_rejected(kind: str, rank: int) -> None:
    good, _ = triangle.triangle_pv_numeric(triangle.triangle_pv, rank)
    bad, _ = triangle.triangle_pv_numeric(_twin(kind), rank)
    assert good and not bad


# ------------------------------------------------------------------------------------------ QED vertex


def test_schwinger_term_comes_out_of_the_integral() -> None:
    rep = run(action="qed_vertex", masses=["m"], invariants=["0"], scalars=["m"])
    assert ok(rep) and len(rep.checks) == 3
    assert row(rep, "Anomalous magnetic moment") == r"F_2(0) = \frac{1}{2 \pi}\,\alpha"
    _, at_zero = vertex.f2_reduced(vertex.project(Convention("+---", "+"))["G_2"])
    assert sp.simplify(at_zero - 1 / (2 * sp.pi)) == 0


def test_g2_is_2mz1mz() -> None:
    g = vertex.project(Convention("+---", "+"))
    assert (
        sp.simplify(
            g["G_2"].subs(vertex.X, 1 - vertex.Y - vertex.Z)
            - 2 * vertex.M * vertex.Z * (1 - vertex.Z)
        )
        == 0
    )


def test_spacelike_f2_against_the_arctanh_form() -> None:
    rep = run(action="qed_vertex", masses=["1"], invariants=["-2"])
    assert ok(rep)
    a = 2.0
    ref = 4 / math.sqrt(a * (a + 4)) * math.atanh(math.sqrt(a / (a + 4)))
    got = float(row(rep, "Value at your q^2").split("=")[1].split("\\")[0])
    assert got == pytest.approx(ref, rel=1e-10)


def test_vertex_refusals() -> None:
    assert run(action="qed_vertex", masses=["1"], invariants=["4"]).status == Status.UNSUPPORTED
    rep = run(action="qed_vertex", signature="-+++", clifford="-", masses=["1"], invariants=["0"])
    assert rep.status == Status.UNSUPPORTED and "Peskin" in rep.message
    rep = run(action="qed_vertex", masses=["0"], invariants=["0"])
    assert rep.status == Status.UNSUPPORTED
    rep = run(action="qed_vertex", masses=["1"], invariants=[])
    assert rep.status == Status.PARSE_ERROR


@pytest.mark.parametrize("factor", [2, -1])
def test_vertex_prefactor_twins_are_rejected(monkeypatch: pytest.MonkeyPatch, factor: int) -> None:
    real = vertex.prefactor
    monkeypatch.setattr(vertex, "prefactor", lambda: real() * factor)
    rep = run(action="qed_vertex", masses=["1"], invariants=["0"])
    assert rep.status == Status.NOT_VERIFIED and not rep.rows


def test_vertex_wrong_g2_sign_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = vertex.project

    def off(conv):  # type: ignore[no-untyped-def]
        g = real(conv)
        return {**g, "G_2": -g["G_2"]}

    monkeypatch.setattr(vertex, "project", off)
    rep = run(action="qed_vertex", masses=["1"], invariants=["0"])
    assert rep.status == Status.NOT_VERIFIED


def test_vertex_perturbed_integral_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = vertex.f2_reduced

    def off(g2):  # type: ignore[no-untyped-def]
        in_t, at_zero = real(g2)
        return in_t * (1 + sp.Rational(1, 10**6)), at_zero * (1 + sp.Rational(1, 10**6))

    monkeypatch.setattr(vertex, "f2_reduced", off)
    rep = run(action="qed_vertex", masses=["1"], invariants=["-2"])
    assert rep.status == Status.NOT_VERIFIED


def test_numeric_algebra_sees_a_wrong_numerator() -> None:
    conv = Convention("+---", "+")
    g = vertex.project(conv)
    assert vertex.check_algebra(conv, g, 1.0)[0]
    assert not vertex.check_algebra(conv, {**g, "G_2": g["G_2"] * 2}, 1.0)[0]
    assert np.isfinite(vertex.numeric_g(conv, 1.0, -1.0, 0.2, 0.3, 1)).all()
