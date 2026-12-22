"""Worked perturbation problems through fourth order against answers from outside the module.

References: exact solutions expanded by SymPy, the characteristic polynomial solved as a power series, the Schroedinger
equation in x solved with polynomials (no matrix elements, no sum over states), Airy functions, the derivative-jump
equation of a delta, and the Mathieu series of DLMF 28.6. The wrong twins at the end must stay `not_verified`.
"""

from __future__ import annotations

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.quantum import degenerate, delta_well, order_terms, perturbation, well_states
from minerva_engine.quantum.finite_coupling import rayleigh_agrees
from minerva_engine.quantum.perturbation import QuantumPerturbationInput, quantum_perturbation
from pydantic import ValidationError

R = sp.Rational
G = sp.Symbol("g", positive=True)
D = sp.Symbol("D", positive=True)


def run(**kwargs):
    return quantum_perturbation(QuantumPerturbationInput(**kwargs))


def outcome(**kwargs):
    """The internal result (exact expressions), after the public call accepted the same input."""
    report = run(**kwargs)
    assert report.status == Status.OK, [c.name for c in report.checks if not c.passed]
    args = QuantumPerturbationInput(**kwargs)
    return perturbation.ACTIONS[args.action](args)


def energies(out, order):
    return [out.reference.energies[r][0].subs(perturbation.HBAR, 1) for r in range(1, order + 1)]


def oscillator(potential, level=0, **more):
    return dict(
        action="nondegenerate",
        basis="oscillator",
        mass="1",
        omega="1",
        potential=potential,
        level=level,
        values={"hbar": "1"},
        order=4,
        **more,
    )


def matrix(h0, v, level=1, action="nondegenerate", **more):
    size = len(h0)
    return dict(
        action=action,
        basis="matrix",
        level=level,
        h0=[[str(h0[i]) if i == j else "0" for j in range(size)] for i in range(size)],
        v=[[str(x) for x in row] for row in v],
        **more,
    )


# ---------------------------------------------------------------------------------------------- matrices


def characteristic_series(h0, v, level, order):
    """E(lambda) with det(H0 + lambda V - E) = 0, one power at a time. No perturbation formula."""
    lam, e = sp.symbols("lam e")
    poly = (sp.diag(*h0) + lam * sp.Matrix(v) - e * sp.eye(len(h0))).det(method="berkowitz")
    series = sp.sympify(h0[level - 1])
    for r in range(1, order + 1):
        c = sp.Symbol("c")
        coefficient = sp.expand(poly.subs(e, series + c * lam**r)).coeff(lam, r)
        series += sp.solve(coefficient, c)[0] * lam**r
    return [sp.expand(series).coeff(lam, r) for r in range(1, order + 1)]


def test_two_levels_energy_and_state():
    out = outcome(**matrix(["0", "D"], [["0", "g"], ["g", "0"]], scalars=["g", "D"], order=4))
    x = sp.Symbol("x", positive=True)
    exact = sp.series((D - sp.sqrt(D**2 + 4 * G**2 * x**2)) / 2, x, 0, 5).removeO()
    d, g = (next(s for s in out.detail["model"].symbols if s.name == n) for n in "Dg")
    # The exact ground state is (cos t, -sin t) with tan 2t = 2 g x / D.
    angle = sp.atan(2 * G * x / D) / 2
    states = [sp.series(f, x, 0, 5).removeO() for f in (sp.cos(angle), -sp.sin(angle))]
    for r, found in enumerate(energies(out, 4), 1):
        assert sp.simplify(found.subs({d: D, g: G}) - exact.coeff(x, r)) == 0
        for k in (1, 2):
            value = sp.sympify(out.reference.state(r, k, True)).subs({d: D, g: G})
            assert sp.simplify(value - states[k - 1].coeff(x, r)) == 0
            ratio = sp.series(states[k - 1] / states[0], x, 0, 5).removeO()
            other = sp.sympify(out.reference.state(r, k, False)).subs({d: D, g: G})
            assert sp.simplify(other - ratio.coeff(x, r)) == 0


@pytest.mark.parametrize(
    ("h0", "v"),
    [
        ([0, 1, 3], [[1, 1, 2], [1, -1, 1], [2, 1, R(1, 2)]]),
        # two pairs of nearly degenerate levels
        ([0, R(1, 10), 2, R(21, 10)], [[0, 1, 1, 0], [1, 1, 0, 1], [1, 0, 0, 2], [0, 1, 2, -1]]),
    ],
)
def test_matrices_match_the_characteristic_polynomial(h0, v):
    for level in range(1, len(h0) + 1):
        out = outcome(**matrix(h0, v, level, order=4))
        assert energies(out, 4) == characteristic_series(h0, v, level, 4)


def test_complex_hermitian_matrix():
    v = [["0", "I", "1"], ["-I", "1", "2*I"], ["1", "-2*I", "0"]]
    out = outcome(**matrix([0, 2, 5], v, order=4))
    exact = characteristic_series([0, 2, 5], [[sp.sympify(x) for x in row] for row in v], 1, 4)
    assert [sp.simplify(a - b) for a, b in zip(energies(out, 4), exact, strict=True)] == [0] * 4


# ---------------------------------------------------------------------------------------------- oscillator


def position_space(potential, n, order):
    """psi = exp(-x^2/2) (P_0 + lambda P_1 + ...): -P_r''/2 + x P_r' - n P_r = sum E_s P_(r-s) - V P_(r-1)."""
    x = sp.Symbol("x")
    polys, shifts = [sp.hermite(n, x)], []
    for r in range(1, order + 1):
        e = sp.Symbol("e")
        source = (
            sum((shifts[s - 1] * polys[r - s] for s in range(1, r)), e * polys[0])
            - potential(x) * polys[r - 1]
        )
        degree = sp.Poly(sp.expand(source), x).degree()
        cs = sp.symbols(f"c0:{degree + 1}")
        trial = sum((c * x**i for i, c in enumerate(cs) if i != n), sp.S.Zero)
        left = -sp.diff(trial, x, 2) / 2 + x * sp.diff(trial, x) - n * trial
        equations = sp.Poly(sp.expand(left - source), x).coeffs()
        unknowns = [c for i, c in enumerate(cs) if i != n]
        solution = sp.solve(equations, [e, *unknowns], dict=True)[0]
        shifts.append(solution[e])
        polys.append(sp.expand(trial.subs(solution)))
    return shifts


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("power", [3, 4])
def test_cubic_and_quartic_oscillator(power, n):
    out = outcome(**oscillator(f"x^{power}", n))
    found = energies(out, 4)
    assert found == position_space(lambda x: x**power, n, 4)
    if power == 3:
        assert found[1] == -R(30 * n**2 + 30 * n + 11, 8)
    if (power, n) == (3, 0):
        assert found[3] == -R(465, 32)
    if (power, n) == (4, 0):
        assert found == [R(3, 4), -R(21, 8), R(333, 16), -R(30885, 128)]


def test_displaced_oscillator_state_is_coherent():
    out = outcome(**oscillator("c*x", scalars=["c"]))
    c = next(s for s in out.detail["model"].symbols if s.name == "c")
    assert energies(out, 4) == [0, -(c**2) / 2, 0, 0]
    x = sp.Symbol("x")
    alpha = -x / sp.sqrt(2)
    for k in range(5):
        exact = sp.series(sp.exp(-(alpha**2) / 2) * alpha**k / sp.sqrt(sp.factorial(k)), x, 0, 5)
        for r in range(1, 5):
            value = sp.sympify(out.reference.state(r, k, True)).subs(perturbation.HBAR, 1)
            assert sp.simplify(value - exact.removeO().coeff(x, r) * c**r) == 0


def test_stiffened_oscillator_state_is_squeezed():
    x = sp.Symbol("x", positive=True)
    root = sp.sqrt(1 + x)
    for n in (0, 1):
        found = energies(outcome(**oscillator("x^2/2", n)), 4)
        assert found == [sp.binomial(R(1, 2), r) * (n + R(1, 2)) for r in range(1, 5)]
    out = outcome(**oscillator("x^2/2"))
    t = (1 - root) / (1 + root)
    for j in range(4):
        exact = (
            (1 - t**2) ** R(1, 4) * t**j * sp.sqrt(sp.factorial(2 * j)) / (2**j * sp.factorial(j))
        )
        series = sp.series(exact, x, 0, 5).removeO()
        for r in range(1, 5):
            assert sp.simplify(out.reference.state(r, 2 * j, True) - series.coeff(x, r)) == 0


# ---------------------------------------------------------------------------------------------- square well


def fitted(energy, order=4):
    """Coefficients of an energy known at any coupling, from nine couplings in 120 digits."""
    with mp.workdps(120):
        h = mp.mpf("1e-7")
        points = range(-4, 5)
        inverse = mp.matrix([[mp.mpf(i) ** j for j in range(9)] for i in points]) ** -1
        fit = inverse * mp.matrix([energy(i * h) for i in points])
        return [float(fit[r] / h**r) for r in range(1, order + 1)]


@pytest.mark.parametrize("n", [1, 2])
def test_linear_potential_in_a_box_matches_airy_functions(n):
    def energy(lam):
        if lam == 0:
            return mp.mpf(n) ** 2 * mp.pi**2 / 2
        scale = mp.cbrt(2 * abs(lam))
        sign = 1 if lam > 0 else -1

        def wall(e):
            # psi'' = 2 (lam x - e) psi: Airy functions of s = scale (sign x - e/|lam|)
            a, b = -scale * e / abs(lam), scale * (sign - e / abs(lam))
            return mp.airyai(a) * mp.airybi(b) - mp.airyai(b) * mp.airybi(a)

        start = mp.mpf(n) ** 2 * mp.pi**2 / 2 + lam / 2
        return mp.findroot(wall, (start, start + lam**2), tol=1e-100, maxsteps=60)

    # Larger couplings than `fitted` uses keep the Airy arguments moderate.
    with mp.workdps(60):
        h = mp.mpf("0.01")
        points = range(-5, 6)
        inverse = mp.matrix([[mp.mpf(i) ** j for j in range(11)] for i in points]) ** -1
        fit = inverse * mp.matrix([energy(i * h) for i in points])
        exact = [float(fit[r] / h**r) for r in range(1, 5)]
    out = outcome(
        action="nondegenerate",
        basis="square_well",
        mass="1",
        width="1",
        level=n,
        potential="x",
        order=4,
    )
    found = [float(x) for x in energies(out, 4)]
    assert found[0] == 0.5 and found[2] == 0 and abs(exact[2]) < 1e-15
    assert found[1] == pytest.approx(exact[1], rel=1e-10)
    assert found[3] == pytest.approx(exact[3], rel=1e-9)
    assert found[1] == pytest.approx(
        float((n**2 * sp.pi**2 - 15) / (24 * n**4 * sp.pi**4)), rel=1e-10
    )


def test_centred_delta_in_a_box():
    # Even states: tan(k/2) = -k/g, E = k^2/2.
    def energy(g):
        k = mp.findroot(lambda k: k * mp.cos(k / 2) + g * mp.sin(k / 2), mp.pi)
        return k**2 / 2

    out = outcome(
        action="nondegenerate",
        basis="square_well",
        mass="1",
        width="1",
        level=1,
        delta_position="1/2",
        delta_strength="1",
        order=4,
    )
    assert [float(x) for x in energies(out, 4)] == pytest.approx(fitted(energy), rel=1e-12)


# ---------------------------------------------------------------------------------------------- degenerate levels


def branches(out, order):
    return [out.reference.energies[r] for r in range(1, order + 1)]


ROTOR = [1, -1, 0, 2, -2, 3, -3]
ROTOR_INPUT = matrix(
    [m * m for m in ROTOR],
    [[R(1, 2) if abs(a - b) == 1 else 0 for b in ROTOR] for a in ROTOR],
    action="degenerate",
)


def test_rotor_is_split_at_second_order():
    """-d^2/dphi^2 + lambda cos(phi): 4E = a_0, a_2, b_2 of the Mathieu equation with q = 2 lambda (DLMF 28.6)."""
    first = run(**ROTOR_INPUT)
    assert first.status == Status.OK and any("Order 2" in c for c in first.conditions)
    out = outcome(**ROTOR_INPUT, order=4)
    odd, even = zip(*branches(out, 4), strict=True)
    assert odd == (0, -R(1, 12), 0, R(5, 13824) * 16 / 4)
    assert even == (0, R(5, 12), 0, -R(763, 13824) * 16 / 4)
    ground = outcome(**(ROTOR_INPUT | {"action": "nondegenerate", "level": 3}), order=4)
    assert energies(ground, 4) == [0, -R(1, 2), 0, R(7, 128) * 16 / 4]
    ket = next(r.latex for r in out.rows if r.label == r"\left|\psi_{2}^{(0)}\right\rangle")
    assert ket.count(r"\frac{\sqrt{2}}{2}") == 2 and "-" not in ket


def test_two_dimensional_oscillator_with_xy():
    states = [(1, 0), (0, 1), (2, 1), (1, 2), (3, 0), (0, 3), (3, 2), (2, 3)]

    def x(a, b):
        return sp.sqrt(R(max(a, b), 2)) if abs(a - b) == 1 else sp.S.Zero

    v = [[x(a[0], b[0]) * x(a[1], b[1]) for b in states] for a in states]
    out = outcome(**matrix([a + b + 1 for a, b in states], v, action="degenerate", order=4))
    k = sp.Symbol("k")
    plus, minus = sp.sqrt(1 + k), sp.sqrt(1 - k)
    lower = sp.series(plus / 2 + 3 * minus / 2, k, 0, 5).removeO()
    upper = sp.series(3 * plus / 2 + minus / 2, k, 0, 5).removeO()
    assert branches(out, 4) == [[lower.coeff(k, r), upper.coeff(k, r)] for r in range(1, 5)]


def test_linear_stark_effect_in_the_n2_level():
    # States 2s, 2p0, 2p+1, 2p-1 with <2s|z|2p0> = -3 b.
    s = "-3*q*F*b"
    v = [["0", s, "0", "0"], [s, "0", "0", "0"], ["0"] * 4, ["0"] * 4]
    out = outcome(**matrix([0] * 4, v, action="degenerate", scalars=["q", "F", "b"], order=3))
    shift = 3 * sp.prod(out.reference.energies[1][3].free_symbols)
    assert branches(out, 3) == [[-shift, 0, 0, shift], [0] * 4, [0] * 4]
    assert any("not determined" in c for c in out.conditions)


def test_partly_lifted_level_with_state_corrections():
    # First order separates one state of three, second order the other two.
    h0 = [0, 0, 0, 2, 3]
    v = [[1, 0, 0, 1, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0]]
    report = run(**matrix(h0, v, action="degenerate", order=4))
    assert report.status == Status.OK
    assert any("state coefficient" in c.name for c in report.checks)
    assert any(r.label == "W^{(2)}" for r in report.rows)
    wide = run(**matrix(h0, v, action="degenerate", order=4, normalization="intermediate"))
    assert wide.status == Status.OK


# ---------------------------------------------------------------------------------------------- one order laid out


def test_terms_of_the_quartic_fourth_order():
    request = oscillator("x^4") | {"action": "terms"}
    out = outcome(**request)
    assert out.rows[-1].latex == r"- \frac{30885 \hbar^{5}}{128}"
    label = r"\text{path }0 \to 2 \to 4 \to 2 \to 0"
    # V_02 V_24 V_42 V_20 / (D_2 D_4 D_2) = (9/2)(147)/(-16)
    assert "- \\frac{1323 \\hbar^{5}}{32}" in next(r.latex for r in out.rows if r.label == label)
    assert sum("normalization term" in (r.condition or "") for r in out.rows) == 2


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_terms_add_up(order):
    v = [[1, 1, 2], [1, -1, 1], [2, 1, R(1, 2)]]
    base = matrix([0, 1, 3], v, action="terms", order=order)
    want = characteristic_series([0, 1, 3], v, 1, order)[-1]
    assert run(**base).rows[-1].latex == sp.latex(want)
    for component in (1, 2, 3):
        assert run(**base, component=component).status == Status.OK
    well = run(
        action="terms",
        basis="square_well",
        mass="1",
        width="1",
        level=1,
        potential="x^2",
        order=order,
    )
    assert well.status == Status.OK


# ---------------------------------------------------------------------------------------------- the user's own numbers


def verdicts(claims, **request):
    report = run(**(request | {"claims": claims}))
    assert report.status == Status.OK, report.message
    return [(r.condition or "").split(":")[0] for r in report.rows], report


def test_claims_give_a_verdict_and_withhold_the_value():
    quartic = oscillator("x^4")
    assert (
        verdicts({"E2": "-21/8", "E4": "-241.29", "c2_0": "-39/64"}, **quartic)[0] == ["agrees"] * 3
    )
    found, report = verdicts({"E2": "21/8", "E3": "20.82"}, **quartic)
    assert found == ["differs", "differs"]
    text = report.model_dump_json()
    assert "20.81" not in text and "333" not in text and "2.625" not in text
    # A relative error of 1e-6 in an exact claim, and zero claimed as a decimal.
    assert verdicts({"E4": "-30885/128*(1+1/10^6)"}, **quartic)[0] == ["differs"]
    assert verdicts({"E2": "0.00"}, **oscillator("x/100"))[0] == ["differs"]


def test_claim_in_the_other_normalization_is_named():
    base = matrix(["0", "D"], [["0", "g"], ["g", "0"]], scalars=["g", "D"])
    found, report = verdicts({"c3_2": "g^3/D^3"}, **base)
    assert found == ["differs"] and "intermediate normalization" in (report.rows[0].condition or "")
    assert verdicts({"c3_2": "g^3/D^3"}, **base, normalization="intermediate")[0] == ["agrees"]


def test_claims_for_degenerate_branches_and_units():
    assert verdicts({"E2": "5/12, -1/12"}, **ROTOR_INPUT)[0] == ["agrees"]
    assert verdicts({"E2": "5/12, 5/12"}, **ROTOR_INPUT)[0] == ["differs"]
    free = {k: v for k, v in oscillator("x^4").items() if k != "values"}
    # Without a value for hbar an hbar-free number is compared at hbar = 1, which the verdict says.
    found, report = verdicts({"E2": "-21/8"}, **free)
    assert found == ["agrees"] and "hbar = 1" in (report.rows[0].condition or "")
    found, report = verdicts({"E2": "-21/8*(1+1/10^6)", "E1": "1"}, **free)
    assert found == ["differs"] * 2 and "`values`" in (report.rows[0].condition or "")
    assert "21 \\hbar" not in report.model_dump_json()
    assert verdicts({"E2": "-21/8*hbar^3"}, **free)[0] == ["agrees"]
    assert verdicts({"E2": "-21/8*hbar^2"}, **free)[0] == ["differs"]
    assert run(**ROTOR_INPUT, claims={"c2_1": "1"}).status == Status.UNSUPPORTED


@pytest.mark.parametrize(
    "changes",
    [
        {"action": "time_dependent", "order": 2},
        {"component": 2},
        {"action": "terms", "claims": {"E2": "1"}},
        {"action": "terms", "order": 2, "normalization": "unit"},
        {"action": "terms", "order": 2, "component": 9},
        {"claims": {"c1_9": "1"}},
    ],
)
def test_refusals(changes):
    report = run(**(matrix([0, 1], [[0, 1], [1, 0]]) | changes))
    assert report.status in (Status.UNSUPPORTED, Status.PARSE_ERROR) and not report.rows


# ---------------------------------------------------------------------------------------------- how it is written


@pytest.mark.parametrize(
    "potential",
    [
        "(a + a^dagger)^4",
        r"(a + a^\dagger)^4",
        r"(a + a^{\dagger})^{4}",
        r"(a + a^(\dagger))^4",
        "(a + a^†)^4",
        "(a + a^{†})^4",
        r"(\hat{a} + \hat{a}^\dagger)^4",
        "(a_1 + a_1^dagger)^4",
        r"4\hat{x}^4",
        r"\frac{8 x^{4}}{2}",
    ],
)
def test_spellings_of_the_ladder_operators(potential):
    # x = (a + a^dagger)/sqrt(2) here, so every one of these is 4 x^4.
    assert energies(outcome(**oscillator(potential) | {"order": 2}), 2) == [3, -42]


def test_an_oscillator_has_one_mode():
    report = run(**oscillator("a_2 + a_2^dagger"))
    assert report.status == Status.UNSUPPORTED and "one mode" in report.message


def test_a_command_stays_apart_from_the_next_letter():
    found = energies(outcome(**oscillator(r"\hbar\omega x^4", scalars=["omega"])), 2)
    want = energies(outcome(**oscillator("w*x^4", scalars=["w"])), 2)
    assert [str(e).replace("omega", "w") for e in found] == [str(e) for e in want]


@pytest.mark.parametrize(
    ("potential", "words"),
    [
        ("N^2", "a^dagger a"),
        ("a + adag", "a^dagger"),
        (r"\lambda x^4", "send V alone"),
        ("lambda*x^4", "send V alone"),
    ],
)
def test_a_refused_spelling_names_the_readable_one(potential, words):
    report = run(**oscillator(potential))
    assert report.status in (Status.UNSUPPORTED, Status.PARSE_ERROR) and not report.rows
    assert words in report.message


def test_a_level_outside_the_matrix_names_its_size():
    for level in (3, 40):
        report = run(**matrix([0, 1], [[0, 1], [1, 0]], level=level))
        assert report.status == Status.PARSE_ERROR and "from 1 to 2" in report.message


def test_names_and_orders_of_the_call():
    base = matrix(["0", "ω"], [["0", "g"], ["g", "0"]], scalars=["g", r"\omega"])
    assert verdicts({"E2": "-g^2/omega"}, **base)[0] == ["agrees"]
    with pytest.raises(ValidationError, match="orders 1 to 4"):
        QuantumPerturbationInput(**base, claims={"E5": "1"})
    report = run(**matrix(["0", r"\frac{1}{2}"], [["0", "1"], ["1", "0"]]))
    assert report.status == Status.PARSE_ERROR and "format" not in report.message


# ---------------------------------------------------------------------------------------------- wrong twins


def banded(size, spacing, coupling):
    h0 = [f"{i}*({spacing})" for i in range(size)]
    v = [[coupling if 0 < abs(i - j) <= 2 else "0" for j in range(size)] for i in range(size)]
    return matrix(h0, v, level=3, order=4)


@pytest.mark.parametrize("size", [6, 8])
@pytest.mark.parametrize("numbers", [("D", "g"), ("3/2", "7/5")])
def test_components_that_cancel_exactly_are_not_round_off_failures(size, numbers):
    names = [n for n in numbers if n.isalpha()]
    report = run(**banded(size, *numbers), scalars=names)
    assert report.status == Status.OK, [c.name for c in report.checks if not c.passed]


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_the_same_components_with_a_small_error_are_rejected(monkeypatch, order):
    monkeypatch.setattr(perturbation, "level_series", _twin(_scale_state(order, 2, NEAR)))
    report = run(**banded(6, "3/2", "7/5"))
    assert report.status == Status.NOT_VERIFIED and not report.rows
    failed = [c.name for c in report.checks if not c.passed]
    assert any(f"order {order} Schroedinger equation, unit norm" in name for name in failed)


def _twin(change):
    original = perturbation.level_series

    def patched(model, n, order):
        energies_, states, paths, subtractions = original(model, n, order)
        change(energies_, states)
        return energies_, states, paths, subtractions

    return patched


def _scale_energy(r, factor):
    return lambda energies_, _: energies_.__setitem__(r, energies_[r] * factor)


def _scale_state(r, k, factor):
    return lambda _, states: states[r].__setitem__(k, states[r][k] * factor)


NEAR = 1 + R(1, 10**6)


@pytest.mark.parametrize(
    "change",
    [
        *(_scale_energy(r, NEAR) for r in (1, 2, 3, 4)),
        _scale_energy(3, -1),  # the sign of one denominator
        # E4 without the normalization term -E2 sum |V|^2/D^2
        lambda e, _: e.__setitem__(4, e[4] + e[2] * (R(9, 8) + R(3, 32)) * perturbation.HBAR**2),
        *(_scale_state(r, 2, NEAR) for r in (1, 2, 3, 4)),
        _scale_state(4, 0, NEAR),
        lambda _, states: states[3].__setitem__(5, R(1, 10**6)),  # a component that is zero
    ],
)
def test_wrong_coefficients_are_not_shown(monkeypatch, change):
    monkeypatch.setattr(perturbation, "level_series", _twin(change))
    report = run(**oscillator("x^4"))
    assert report.status == Status.NOT_VERIFIED and not report.rows


@pytest.mark.parametrize("factor", [-1, NEAR])
@pytest.mark.parametrize("order", [2, 4])
def test_wrong_degenerate_coefficients_are_not_shown(monkeypatch, order, factor):
    original = degenerate.reduce_level

    def patched(*args):
        found, effective = original(*args)
        if len(found[0].energies) == 4:  # the outermost call, not a deeper stage of the reduction
            found[0].energies[order - 1] *= factor
        return found, effective

    monkeypatch.setattr(degenerate, "reduce_level", patched)
    assert run(**ROTOR_INPUT, order=4).status == Status.NOT_VERIFIED


def test_wrong_degenerate_state_is_not_shown(monkeypatch):
    original = degenerate.unit_states

    def patched(states, fast):
        out = original(states, fast)
        out[2][0] *= NEAR
        return out

    monkeypatch.setattr(degenerate, "unit_states", patched)
    assert run(**ROTOR_INPUT, order=4).status == Status.NOT_VERIFIED


def test_wrong_path_is_not_shown(monkeypatch):
    original = order_terms.energy_paths

    def patched(*args):
        paths = original(*args)
        paths[0].value *= NEAR
        return paths

    monkeypatch.setattr(order_terms, "energy_paths", patched)
    assert run(**(oscillator("x^4") | {"action": "terms"})).status == Status.NOT_VERIFIED


def test_rayleigh_quotient_rejects_a_small_error():
    e, v = [0, 1], [[0, 1], [1, 0]]
    states = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(-1)]]
    assert rayleigh_agrees(e, v, 0, [0, 0, -1, 0], states, 1, 1)
    assert not rayleigh_agrees(e, v, 0, [0, 0, -1, mp.mpf("1e-6")], states, 1, 1)
    assert not rayleigh_agrees(e, v, 0, [0, 0, mp.mpf("-1.000001"), 0], states, 1, 1)


WELL = dict(
    action="nondegenerate",
    basis="square_well",
    mass="1",
    width="1",
    level=1,
    potential="x",
    order=4,
)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("part", ["energy", "state"])
def test_wrong_well_coefficients_are_not_shown(monkeypatch, order, part):
    original = well_states.project

    def patched(*args):
        found = original(*args)
        if part == "energy":
            # The cubic coefficient is zero here, so a factor would change nothing.
            found.energies[order] = found.energies[order] * (1 + 1e-6) + 1e-8 * (order == 3)
        else:
            # Parity about the centre: even levels at odd orders, odd levels at even ones.
            found.states[order][1 if order % 2 else 2] *= 1 + 1e-6
        return found

    assert run(**WELL).status == Status.OK
    monkeypatch.setattr(well_states, "project", patched)
    if part == "energy" and order == 1:
        return  # E1 is the exact integral, not the projected one
    assert run(**WELL).status == Status.NOT_VERIFIED


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_wrong_delta_coefficients_are_not_shown(monkeypatch, index):
    original = delta_well._regular

    def patched(*args):
        found = list(original(*args))
        found[index] *= NEAR
        return tuple(found)

    request = {k: v for k, v in WELL.items() if k != "potential"} | {
        "delta_position": "1/3",
        "delta_strength": "1",
    }
    assert run(**request).status == Status.OK
    monkeypatch.setattr(delta_well, "_regular", patched)
    assert run(**request).status == Status.NOT_VERIFIED


def test_unit_states_are_not_accepted_as_intermediate(monkeypatch):
    h0, v = [0, 0, 2], [[1, 0, 1], [0, 0, 1], [1, 1, 0]]
    request = matrix(h0, v, action="degenerate", order=4, normalization="intermediate")
    assert run(**request).status == Status.OK
    original = degenerate.reduce_level

    def patched(*args):
        found, effective = original(*args)
        for branch in found:
            if branch.states is not None and len(branch.energies) == 4:
                branch.states = degenerate.unit_states(branch.states, sp.nsimplify)
        return found, effective

    monkeypatch.setattr(degenerate, "reduce_level", patched)
    assert run(**request).status == Status.NOT_VERIFIED
