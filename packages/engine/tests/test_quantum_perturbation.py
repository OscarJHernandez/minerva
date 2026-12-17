"""Perturbation theory: closed forms written by hand, refusals, and wrong twins every check must reject."""

from __future__ import annotations

import numpy as np
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.quantum.perturbation import (
    QuantumPerturbationInput,
    check_degenerate,
    check_nondegenerate,
    check_transition,
    first_order_amplitude,
    quantum_perturbation,
)

HBAR = sp.Symbol("hbar", positive=True)
G, W, T = (sp.Symbol(n, positive=True) for n in ("g", "w", "T"))


def run(**kw):  # type: ignore[no-untyped-def]
    return quantum_perturbation(QuantumPerturbationInput(**kw))


def rows(report):  # type: ignore[no-untyped-def]
    return {r.label: r.latex for r in report.rows}


def test_anharmonic_oscillator_ground_state_second_order() -> None:
    r = run(
        action="nondegenerate",
        basis="oscillator",
        scalars=["m", "omega", "g"],
        level=0,
        mass="m",
        omega="omega",
        potential="g*x^4",
    )
    assert r.status == Status.OK
    out = rows(r)
    # <x^4> = 3 hbar^2/(4 m^2 omega^2) and E2 = -21 g^2 hbar^3/(8 m^4 omega^5): Landau-Lifshitz style textbook values.
    assert out["E_{0}^{(1)}"] == r"\frac{3 g \hbar^{2}}{4 m^{2} \omega^{2}}"
    assert out["E_{0}^{(2)}"] == r"- \frac{21 g^{2} \hbar^{3}}{8 m^{4} \omega^{5}}"
    assert all(c.passed for c in r.checks if not isinstance(c, str))


def test_linear_stark_like_shift_of_oscillator() -> None:
    r = run(
        action="nondegenerate",
        basis="oscillator",
        scalars=["m", "omega", "g"],
        level=3,
        mass="m",
        omega="omega",
        potential="g*x",
    )
    assert r.status == Status.OK
    out = rows(r)
    assert out["E_{3}^{(1)}"] == "0"
    assert (
        out["E_{3}^{(2)}"] == r"- \frac{g^{2}}{2 m \omega^{2}}"
    )  # exact: the shifted oscillator, any n


def test_two_level_second_order_and_refusals() -> None:
    kw = dict(
        basis="matrix", scalars=["g", "d"], h0=[["0", "0"], ["0", "d"]], v=[["0", "g"], ["g", "0"]]
    )
    r = run(action="nondegenerate", level=1, **kw)
    assert r.status == Status.OK
    assert rows(r)["E_{1}^{(2)}"] == r"- \frac{g^{2}}{d}"
    r2 = run(action="nondegenerate", level=2, **kw)
    assert rows(r2)["E_{2}^{(2)}"] == r"\frac{g^{2}}{d}"
    # a degenerate level is refused here and points to the next action
    deg = run(
        action="nondegenerate",
        basis="matrix",
        scalars=["g"],
        level=1,
        h0=[["1", "0"], ["0", "1"]],
        v=[["0", "g"], ["g", "0"]],
    )
    assert deg.status == Status.CONDITIONS_NOT_SATISFIED and "degenerate" in deg.message
    # not Hermitian, not diagonal, missing level
    assert (
        run(
            action="nondegenerate",
            basis="matrix",
            scalars=["g"],
            level=1,
            h0=[["0", "0"], ["0", "1"]],
            v=[["0", "g"], ["0", "0"]],
        ).status
        == Status.PARSE_ERROR
    )
    assert run(
        action="nondegenerate",
        basis="matrix",
        level=1,
        h0=[["0", "1"], ["1", "1"]],
        v=[["0", "0"], ["0", "0"]],
    ).message.endswith("(reason: h0_not_diagonal)")
    assert (
        run(action="nondegenerate", basis="matrix", h0=[["0"]], v=[["1"]]).status
        == Status.PARSE_ERROR
    )


def test_degenerate_splitting() -> None:
    r = run(
        action="degenerate",
        basis="matrix",
        scalars=["g"],
        level=1,
        h0=[["1", "0", "0"], ["0", "1", "0"], ["0", "0", "3"]],
        v=[["0", "g", "1"], ["g", "0", "0"], ["1", "0", "0"]],
    )
    assert r.status == Status.OK
    out = rows(r)
    assert out["E^{(1)}_{1}"] == "- g" and out["E^{(1)}_{2}"] == "g"
    nd = run(
        action="degenerate",
        basis="matrix",
        level=3,
        h0=[["1", "0", "0"], ["0", "1", "0"], ["0", "0", "3"]],
        v=[["0", "1", "1"], ["1", "0", "0"], ["1", "0", "0"]],
    )
    assert nd.status == Status.CONDITIONS_NOT_SATISFIED
    assert (
        run(
            action="degenerate", basis="oscillator", level=0, mass="1", omega="1", potential="x"
        ).status
        == Status.UNSUPPORTED
    )


def test_square_well_second_order_is_a_number_with_a_truncation() -> None:
    kw = dict(
        action="nondegenerate",
        basis="square_well",
        scalars=["m", "W", "g"],
        level=1,
        mass="m",
        width="W",
        potential="g*x",
    )
    assert run(**kw).status == Status.PARSE_ERROR  # the sum needs numbers
    r = run(values={"m": "1", "W": "1", "g": "1"}, **kw)
    assert r.status == Status.OK
    assert rows(r)["E_{1}^{(1)}"] == r"\frac{W g}{2}"  # <x> = L/2
    e2 = next(x for x in r.rows if x.label == "E_{1}^{(2)}")
    assert "truncated at m = 4000" in (e2.condition or "")
    # textbook value for V = g x, n = 1, hbar = m = L = 1: -(2/pi^2)^2... compared with the exact series sum
    series = sum(
        (8 * m / (np.pi**2 * (m * m - 1) ** 2)) ** 2 / (np.pi**2 / 2 * (1 - m * m))
        for m in range(2, 4001, 2)
    )
    assert abs(float(sp.N(e2.latex)) - series) < 1e-9


def test_time_dependent_constant_coupling_matches_closed_form() -> None:
    r = run(
        action="time_dependent",
        basis="matrix",
        scalars=["g", "w", "T"],
        values={"hbar": "1", "g": "1/20", "w": "2", "T": "3"},
        initial=1,
        final=2,
        duration="T",
        h0=[["0", "0"], ["0", "w"]],
        v=[["0", "g"], ["g", "0"]],
    )
    assert r.status == Status.OK
    p = next(x for x in r.rows if x.label.startswith("P_"))
    expected = (
        4 * (1 / 20) ** 2 * np.sin(2 * 3 / 2) ** 2 / (1 * 2) ** 2
    )  # 4 g^2 sin^2(w T/2)/(hbar w)^2
    assert abs(float(p.condition.split("numerical value ")[1].split(" ")[0]) - expected) < 1e-6
    # needs the numbers for the numerical check
    assert (
        run(
            action="time_dependent",
            basis="matrix",
            scalars=["g"],
            initial=1,
            final=2,
            duration="1",
            h0=[["0", "0"], ["0", "1"]],
            v=[["0", "g"], ["g", "0"]],
        ).status
        == Status.PARSE_ERROR
    )


def test_time_dependent_oscillator_drive_off_resonance() -> None:
    r = run(
        action="time_dependent",
        basis="oscillator",
        scalars=["m", "omega", "e", "wd", "T"],
        values={"hbar": "1", "m": "1", "omega": "1", "e": "1/10", "wd": "3/2", "T": "2"},
        mass="m",
        omega="omega",
        potential="e*x",
        envelope="cos(wd*t)",
        initial=0,
        final=1,
        duration="T",
    )
    assert r.status == Status.OK


# --------------------------------------------------------------------------------------------- wrong twins


def _two_level(gap: float = 1.0, g: float = 0.7):  # type: ignore[no-untyped-def]
    return np.array([0.0, gap]), np.array([[0.1, g], [g, 0.0]], dtype=complex)


def test_nondegenerate_check_accepts_the_truth_and_rejects_wrong_twins() -> None:
    e, v = _two_level()
    e1, e2 = 0.1, -(0.7**2) / 1.0
    good = check_nondegenerate(e, v, 0, (0.0, e1, e2), "t")
    assert all(c.passed for c in good)
    # second-order sign error: E_m - E_n instead of E_n - E_m
    assert not all(c.passed for c in check_nondegenerate(e, v, 0, (0.0, e1, -e2), "t"))
    # a missing |.|^2 (the amplitude itself, here with a sign) and a dropped denominator
    assert not all(c.passed for c in check_nondegenerate(e, v, 0, (0.0, e1, -0.7), "t"))
    assert not all(c.passed for c in check_nondegenerate(e, v, 0, (0.0, e1, e2 * 1.001), "t"))
    assert not all(c.passed for c in check_nondegenerate(e, v, 0, (0.0, 0.0, e2), "t"))


def test_degenerate_check_rejects_the_nondegenerate_formula() -> None:
    e = np.array([1.0, 1.0, 3.0])
    v = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=complex)
    group = np.array([0, 1])
    assert all(c.passed for c in check_degenerate(e, v, group, [-0.5, 0.5], "t"))
    # first-order formula for a nondegenerate level: <n|V|n> = 0 for both states
    assert not all(c.passed for c in check_degenerate(e, v, group, [0.0, 0.0], "t"))
    assert not all(c.passed for c in check_degenerate(e, v, group, [-0.5, 0.5000001 * 1.01], "t"))


def test_transition_check_rejects_wrong_amplitudes() -> None:
    h0 = np.diag([0.0, 2.0]).astype(complex)
    g, w, tmax = 0.05, 2.0, 3.0

    def vfun(t: float) -> np.ndarray:
        z = g * np.exp(-t / 2 + 1j * t)
        return np.array([[0, np.conj(z)], [z, 0]], dtype=complex)

    sym_t = sp.Symbol("t", real=True)
    pulse = sp.Rational(1, 20) * sp.exp(
        -sym_t / 2 + sp.I * sym_t
    )  # a real or constant coupling hides the sign of omega (|c|^2 is even in it)
    amp = complex(sp.N(first_order_amplitude(pulse, sp.Integer(2), sp.Integer(3), sp.Integer(1))))
    assert all(c.passed for c in check_transition(h0, vfun, 0, 1, tmax, 1.0, amp, "t"))
    # wrong frequency sign in the exponent
    wrong_sign = complex(
        sp.N(first_order_amplitude(pulse, sp.Integer(-2), sp.Integer(3), sp.Integer(1)))
    )
    assert not all(c.passed for c in check_transition(h0, vfun, 0, 1, tmax, 1.0, wrong_sign, "t"))
    # forgetting 1/hbar (hbar = 2), and a missing square
    amp2 = complex(sp.N(first_order_amplitude(pulse, sp.Integer(2), sp.Integer(3), sp.Integer(2))))
    assert not all(c.passed for c in check_transition(h0, vfun, 0, 1, tmax, 2.0, 2 * amp2, "t"))
    assert not all(
        c.passed for c in check_transition(h0, vfun, 0, 1, tmax, 1.0, abs(amp) ** 0.5, "t")
    )
    del w


def test_amplitude_closed_form() -> None:
    amp = first_order_amplitude(G, W, T, HBAR)
    expected = G * (sp.exp(sp.I * W * T) - 1) / (sp.I * HBAR * sp.I * W)
    assert (
        sp.simplify(amp - expected.rewrite(sp.exp)) == 0
        or abs(complex(sp.N((amp - expected).subs({G: 0.3, W: 1.3, T: 2.1, HBAR: 0.9})))) < 1e-12
    )


def _oscillator_series_exact(power: int) -> tuple[sp.Rational, sp.Rational]:
    """E1, E2 of the ground state for V = x^power at m = omega = hbar = 1, by an exact sum over states."""
    size = 40
    a = sp.zeros(size, size)
    for k in range(1, size):
        a[k - 1, k] = sp.sqrt(k)
    x = (a + a.T) / sp.sqrt(2)
    v = x**power
    e1 = v[0, 0]
    e2 = sum(
        (
            v[m, 0] ** 2 / (sp.Rational(1, 2) - (m + sp.Rational(1, 2)))
            for m in range(1, size - power)
        ),
        sp.S.Zero,
    )
    return sp.nsimplify(e1), sp.nsimplify(e2)


def test_user_named_lambda_is_not_the_bookkeeping_parameter() -> None:
    r = run(
        action="nondegenerate",
        basis="oscillator",
        scalars=["m", "omega", "lambda"],
        level=0,
        mass="m",
        omega="omega",
        potential="lambda*x^4",
    )
    assert r.status == Status.OK
    out = rows(r)
    e1, e2 = _oscillator_series_exact(4)
    assert (e1, e2) == (sp.Rational(3, 4), sp.Rational(-21, 8))
    assert out["E_{0}^{(1)}"] == r"\frac{3 \hbar^{2} \lambda}{4 m^{2} \omega^{2}}"
    assert out["E_{0}^{(2)}"] == r"- \frac{21 \hbar^{3} \lambda^{2}}{8 m^{4} \omega^{5}}"
    total = out["E_{0}"]
    # the bookkeeping parameter is its own symbol: lambda appears to the true power (2 in E2), never 4
    assert r"\varepsilon" in total and r"\lambda^{4}" not in total
    assert (
        r"\varepsilon^{2}\left(- \frac{21 \hbar^{3} \lambda^{2}}{8 m^{4} \omega^{5}}\right)"
        in total
    )
    assert any("varepsilon" in c for c in r.conditions)
    # a user symbol called varepsilon never collides either
    r2 = run(
        action="nondegenerate",
        basis="oscillator",
        scalars=["m", "omega", "varepsilon"],
        level=0,
        mass="m",
        omega="omega",
        potential="varepsilon*x^4",
    )
    assert r"\eta" in rows(r2)["E_{0}"]


def test_second_order_rows_show_signed_terms_even_when_they_cancel():
    report = run(
        action="nondegenerate",
        basis="matrix",
        level=2,
        h0=[["-1", "0", "0"], ["0", "0", "0"], ["0", "0", "1"]],
        v=[["0", "1", "0"], ["1", "0", "1"], ["0", "1", "0"]],
    )
    assert report.status == Status.OK
    data = rows(report)
    assert data["E_{2}^{(2)}"] == "0"
    assert data["E_{2}^{(0)}-E_{1}^{(0)}"] == "1"
    assert data["E_{2}^{(0)}-E_{3}^{(0)}"] == "-1"
    assert data["E_{2,1}^{(2)}"] == "1"
    assert data["E_{2,3}^{(2)}"] == "-1"
    assert any("state 1: matrix element" in c.name and c.passed for c in report.checks)
    assert any("state 3: matrix element" in c.name and c.passed for c in report.checks)


def test_individual_checks_reject_wrong_sign_element_and_zero_gap():
    import sympy as sp
    from minerva_engine.quantum.perturbation import _term_checks

    e = np.array([0.0, 2.0])
    v = np.array([[0, -1j], [1j, 0]], dtype=complex)
    index = {1: 0, 2: 1}
    good = (sp.I, sp.Integer(-2), sp.Rational(-1, 2))
    assert _term_checks({2: good}, e, v, index, 0, {}, "test")[0].passed
    for wrong in (
        (-sp.I, good[1], good[2]),
        (good[0], -good[1], good[2]),
        (good[0], good[1], -good[2]),
    ):
        assert not _term_checks({2: wrong}, e, v, index, 0, {}, "test")[0].passed
    assert not _term_checks({2: good}, np.zeros(2), v, index, 0, {}, "test")[0].passed


def test_well_individual_terms_and_rejects_bad_levels():
    common = dict(
        action="nondegenerate",
        basis="square_well",
        level=2,
        mass="1",
        width="1",
        potential="x",
        values={"hbar": "1"},
    )
    result = run(**common, intermediate_levels=[1, 3, 4000])
    assert result.status == Status.OK
    data = rows(result)
    assert "V_{1,2}" in data and "V_{4000,2}" in data
    assert "E_{2,1}^{(2)}" in data and "E_{2,3}^{(2)}" in data
    assert sum("exact integral, signed gap" in c.name and c.passed for c in result.checks) == 3
    for levels in ([2], [0], [4001], [1, 1], []):
        assert run(**common, intermediate_levels=levels).status == Status.PARSE_ERROR
    assert (
        run(action="nondegenerate", basis="matrix", intermediate_levels=[1]).status
        == Status.UNSUPPORTED
    )


def test_unresolved_gap_returns_no_candidate():
    result = run(
        action="nondegenerate",
        basis="matrix",
        level=1,
        h0=[["0", "0"], ["0", "0.00000001"]],
        v=[["0", "1"], ["1", "0"]],
    )
    assert result.status == Status.NOT_VERIFIED
    assert not result.rows


def test_third_order_complex_two_level_exact_eigenvector() -> None:
    # V21=i, gap -1. Expanding the normalized lower eigenvector gives
    # (1 - l^2/2, -i*l + 3*i*l^3/2), with positive overlap.
    r = run(
        action="nondegenerate",
        basis="matrix",
        level=1,
        order=3,
        h0=[["0", "0"], ["0", "1"]],
        v=[["0", "-I"], ["I", "0"]],
    )
    assert r.status == Status.OK
    assert rows(r)["E_{1}^{(3)}"] == "0"
    assert rows(r)["c_{1}^{(2)}"] == r"- \frac{1}{2}"
    assert rows(r)[r"\left|1^{(3)}\right\rangle"] == r"\frac{3 \mathrm{i}}{2}\,\left|2\right\rangle"


def test_multihop_and_third_order_energy() -> None:
    r = run(
        action="nondegenerate",
        basis="matrix",
        level=1,
        order=3,
        h0=[["0", "0", "0"], ["0", "1", "0"], ["0", "0", "2"]],
        v=[["1", "1", "0"], ["1", "3", "1"], ["0", "1", "0"]],
    )
    assert r.status == Status.OK
    assert rows(r)["E_{1}^{(3)}"] == "2"
    assert rows(r)[r"c_{3\leftarrow 2\leftarrow 1}^{(2)}"] == r"\frac{1}{2}"
    assert rows(r)["c_{1}^{(3)}"] == "2"
    osc = run(
        action="nondegenerate",
        basis="oscillator",
        level=0,
        mass="1",
        omega="1",
        potential="x^4",
        order=3,
    )
    assert osc.status == Status.OK
    assert r"\left|8\right\rangle" in rows(osc)[r"\left|0^{(2)}\right\rangle"]
    assert r"\left|12\right\rangle" in rows(osc)[r"\left|0^{(3)}\right\rangle"]
    assert rows(osc)["E_{0}^{(3)}"] == r"\frac{333 \hbar^{4}}{16}"


def test_wavefunction_check_rejects_wrong_sign_phase_and_missing_normalisation() -> None:
    from minerva_engine.quantum.perturbation import _state_checks

    states = [{1: sp.S.One}, {2: -sp.I}, {1: -sp.S.Half}, {2: 3 * sp.I / 2}]

    def check() -> list[bool]:
        return [
            c.passed
            for c in _state_checks(
                [sp.S.Zero, sp.S.Zero, -sp.S.One, sp.S.Zero],
                states,
                np.array([0.0, 1.0]),
                np.array([[0, -1j], [1j, 0]]),
                {1: 0, 2: 1},
                0,
                {},
                "test",
            )
        ]

    assert check() == [True] * 3
    states[3][2] *= -1
    assert not check()[2]
    states[3][2] *= -1
    states[3][1] = sp.I
    assert not check()[2]
    states[2].clear()
    assert not check()[1]


def test_lowering_operator_is_not_hermitian_even_on_vacuum() -> None:
    for op in ("a", "a^2", "I*a^dagger*a", "a_2"):
        r = run(
            action="nondegenerate", basis="oscillator", level=0, mass="1", omega="1", potential=op
        )
        assert r.status in (Status.PARSE_ERROR, Status.UNSUPPORTED) and not r.rows


def test_roundoff_does_not_establish_a_cubic_residual() -> None:
    checks = check_nondegenerate(
        np.array([0.0, 1.0, 2.0]),
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        1,
        (1.0, 0.0, 0.0),
        "test",
    )
    assert checks[-1].passed and "no scaling exponent" in checks[-1].name
