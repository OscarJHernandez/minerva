"""nuclear_forces: spin-isospin algebra, chiral vertices, one- and two-pion exchange, with wrong twins.

The literature targets (closed forms and r-space forms) are written here by hand from Kaiser, Brockmann and Weise,
Nucl. Phys. A 625 (1997) 758, and Epelbaum, Prog. Part. Nucl. Phys. 57 (2006) 654 (section 3); every one is also
re-derived by the tool from the Lagrangian, and every wrong twin must be rejected by the derivation.
"""

from __future__ import annotations

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.qft.nuclear import NuclearForcesInput, chiral, nuclear_forces, ope, pauli, tpe


def run(**kw: object) -> dict[str, object]:
    return nuclear_forces(NuclearForcesInput.model_validate(kw)).model_dump(mode="json")


# ----------------------------------------------------------------------------------------------- spin and isospin
@pytest.mark.parametrize(
    "identity",
    [
        r"(\sigma_1\cdot q)(\sigma_2\cdot q) = \frac{q^2}{3}(\sigma_1\cdot\sigma_2 + S_{12}(\hat q))",
        r"(\sigma_1\times q)\cdot(\sigma_2\times q) = q^2\,\sigma_1\cdot\sigma_2 - (\sigma_1\cdot q)(\sigma_2\cdot q)",
        r"(\sigma_1\cdot q)(\sigma_1\cdot k) = q\cdot k + \mathrm{i}\,\sigma_1\cdot(q\times k)",
        r"(\tau_1\cdot\tau_2)^2 = 3 - 2\,\tau_1\cdot\tau_2",
        r"(\sigma_1\cdot\sigma_2)(\tau_1\cdot\tau_2)(\sigma_1\cdot\sigma_2) = 3\,\tau_1\cdot\tau_2 - 2\,\sigma_1\cdot\sigma_2\,\tau_1\cdot\tau_2",
    ],
)
def test_true_identities_are_proved(identity: str) -> None:
    out = run(action="spin_isospin", identity=identity, vectors=["q", "k"])
    assert out["status"] == "ok"
    assert out["rows"][0]["label"].startswith("holds")


@pytest.mark.parametrize(
    "identity",
    [
        # sign of the cross-product term
        r"(\sigma_1\cdot q)(\sigma_1\cdot k) = q\cdot k - \mathrm{i}\,\sigma_1\cdot(q\times k)",
        # S_12 with a wrong weight
        r"(\sigma_1\cdot q)(\sigma_2\cdot q) = \frac{q^2}{3}(\sigma_1\cdot\sigma_2 + 2 S_{12}(\hat q))",
        r"(\tau_1\cdot\tau_2)^2 = 3 + 2\,\tau_1\cdot\tau_2",
        # sigma matrices of one nucleon do not commute
        r"(\sigma_1\cdot q)(\sigma_1\cdot k) = (\sigma_1\cdot k)(\sigma_1\cdot q)",
    ],
)
def test_false_identities_are_answered_false(identity: str) -> None:
    out = run(action="spin_isospin", identity=identity, vectors=["q", "k"])
    assert out["status"] == "ok"
    assert out["rows"][0]["label"].startswith("does NOT hold")
    assert out["checks"][1]["passed"] is True  # the numerical leg confirms the difference


def test_undeclared_and_mixed_spaces_are_refused() -> None:
    out = run(action="spin_isospin", identity=r"\sigma_1\cdot p = 0", vectors=["q"])
    assert out["status"] == "parse_error"
    assert out["diagnostic"]["code"] == "undeclared_symbol"
    out = run(action="spin_isospin", identity=r"\sigma_1\cdot\tau_1 = 0", vectors=[])
    assert out["status"] == "parse_error"
    out = run(action="spin_isospin", vectors=["q"])
    assert out["diagnostic"]["code"] == "missing_argument"


def test_channel_values() -> None:
    w = pauli.read_wave("3P0")[0]
    assert pauli.closed_s12(w, w) == -4
    assert pauli.closed_values(w) == {"sigma": 1, "tau": 1, "ls": -2}
    s, d = pauli.read_wave("3S1-3D1")
    assert pauli.closed_s12(s, d) == 2 * sp.sqrt(2)
    assert pauli.closed_s12(d, d) == -2
    assert abs(pauli.numeric_s12(s, d) - float(2 * sp.sqrt(2))) < 1e-9
    out = run(action="channel", wave="1S0")
    assert out["status"] == "ok"
    assert any("-3" in r["latex"] and "sigma" in r["latex"] for r in out["rows"])


def test_channel_refuses_impossible_waves() -> None:
    assert run(action="channel", wave="3S2")["status"] == "parse_error"  # J = 2 from L = 0, S = 1
    assert (
        run(action="channel", wave="3S1-3P1")["status"] == "parse_error"
    )  # not a tensor-coupled pair
    assert run(action="channel", wave="xyz")["diagnostic"]["code"] == "syntax"


def test_s12_quadrature_rejects_a_wrong_closed_value() -> None:
    p2, f2 = pauli.read_wave("3P2-3F2")
    num = pauli.numeric_s12(p2, f2)
    assert abs(num - float(pauli.closed_s12(p2, f2))) < 1e-9
    assert abs(num - float(6 * sp.sqrt(6) / 7)) > 1e-3  # a wrong denominator


# ------------------------------------------------------------------------------------------------------ vertices
def test_vertices_match_the_standard_rules() -> None:
    k = (sp.Symbol("k0"), sp.Matrix(sp.symbols("kx ky kz")))
    for a in range(3):
        v = chiral.pinn(a, k)
        sig_k = sum((k[1][i] * chiral._P2[i] for i in range(3)), sp.zeros(2))
        expected = chiral.GA / (2 * chiral.F) * chiral.spin_iso(sig_k, chiral._P2[a])
        assert sp.simplify(v - expected) == sp.zeros(4)
    # Weinberg-Tomozawa, both pions incoming: eps^{abc} tau^c (k1^0 - k2^0)/(4F^2)
    k1 = (sp.Symbol("a0"), sp.Matrix(sp.symbols("a1:4")))
    k2 = (sp.Symbol("b0"), sp.Matrix(sp.symbols("b1:4")))
    wt = chiral.pipinn("LO", 0, k1, 1, k2)
    assert sp.simplify(
        wt - chiral.spin_iso(chiral.E2, chiral._P2[2]) * (k1[0] - k2[0]) / (4 * chiral.F**2)
    ) == sp.zeros(4)


def test_vertices_action_checks_pass() -> None:
    out = run(action="vertices", order="NLO")
    assert out["status"] == "ok"
    assert all(c["passed"] for c in out["checks"])
    assert run(action="vertices")["diagnostic"]["code"] == "missing_argument"


def test_the_two_parametrisations_differ_at_three_pions() -> None:
    """The check is not vacuous: the parametrisations really differ at order pi^3."""
    e = chiral.densities("exponential", 3)
    s = chiral.densities("sigma", 3)
    third = lambda m: m.applyfunc(lambda x: sp.expand(x).coeff(chiral.LAM, 3))  # noqa: E731
    assert sp.simplify(third(e.lo) - third(s.lo)) != sp.zeros(4)


# -------------------------------------------------------------------------------------------- one-pion exchange
def test_one_pion_exchange() -> None:
    out = run(action="one_pion_exchange", coordinate_space=True)
    assert out["status"] == "ok"
    assert all(c["passed"] for c in out["checks"])
    latex = " ".join(r["latex"] for r in out["rows"])
    assert r"\frac{g_A^2}{4F^2}" in latex and r"\delta^{3}" in latex


def test_ope_tensor_function_wrong_twin() -> None:
    """The Hankel route distinguishes the tensor function from one without the 3/(m r)^2 term."""
    mp.mp.dps = 20
    rv = mp.mpf("1.5")
    pref = mp.mpf(1)
    f_t = lambda q: q * q * ope._j2(q * rv) / (q * q + 1)  # noqa: E731
    num = (
        (pref / 3)
        * (3 * mp.pi / (2 * rv**3) - mp.quadosc(f_t, [0, mp.inf], omega=rv))
        / (2 * mp.pi**2)
    )
    y = mp.exp(-rv) / (4 * mp.pi * rv)
    right = (pref / 3) * y * (1 + 3 / rv + 3 / rv**2)
    wrong = (pref / 3) * y * (1 + 3 / rv)
    assert abs(num - right) < 1e-12 * abs(right)
    assert abs(num - wrong) > 1e-2 * abs(right)


# -------------------------------------------------------------------------------------------- two-pion exchange
@pytest.mark.parametrize("order", ["NLO", "NNLO"])
def test_two_pion_exchange_derivation_agrees(order: str) -> None:
    out = run(action="two_pion_exchange", order=order, coordinate_space=True)
    assert out["status"] == "ok", [c for c in out["checks"] if not c["passed"]]
    assert len(out["checks"]) >= 8


@pytest.mark.parametrize(
    ("order", "structure", "wrong"),
    [
        # 23 g^4 -> 22 g^4 in W_C
        ("NLO", "W_C", lambda c, b: (c, b - tpe.Q**2 * tpe.GA**4)),
        # a relative error of 1e-6 in V_T
        ("NLO", "V_T", lambda c, b: (c * (1 + sp.Rational(1, 10**6)), b)),
        # sign of V_T
        ("NLO", "V_T", lambda c, b: (-c, b)),
        # the 48 g^4 m^4 / w^2 term dropped
        ("NLO", "W_C", lambda c, b: (c, b - 48 * tpe.GA**4 * tpe.MPI**4 / tpe.W**2)),
        # c_4 with the [S,S][u,u]/4 normalisation (half the BKM value)
        ("NNLO", "W_T", lambda c, b: (c / 2, b)),
        # c_1 coefficient 2 -> 1
        ("NNLO", "V_C", lambda c, b: (c, b.subs(tpe.C1, tpe.C1 / 2))),
    ],
)
def test_wrong_closed_forms_are_rejected(
    monkeypatch: pytest.MonkeyPatch, order: str, structure: str, wrong: object
) -> None:
    closed = {o: {s: list(v) for s, v in d.items()} for o, d in tpe.CLOSED.items()}
    coef, bracket, fn = closed[order][structure][0]
    new_coef, new_bracket = wrong(coef, bracket)  # type: ignore[operator]
    closed[order][structure] = [(new_coef, new_bracket, fn)]
    monkeypatch.setattr(tpe, "CLOSED", closed)
    checks = [c for c in tpe.compare(order) if c.name.startswith(structure)]
    assert checks and not all(c.passed for c in checks)


def test_spectral_wrong_sign_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    good = tpe.spectral
    monkeypatch.setattr(tpe, "spectral", lambda o, s: -good(o, s))
    assert not any(c.passed for c in tpe.check_spectral("NNLO"))


def test_coordinate_space_matches_the_literature() -> None:
    """Kaiser-Brockmann-Weise r-space NNLO central potential, x = m r."""
    _, _, forms = tpe.coordinate_space("NNLO")
    x = tpe.MPI * tpe.R
    kbw = (
        3
        * tpe.GA**2
        / (32 * sp.pi**2 * tpe.F**4)
        * sp.exp(-2 * x)
        / tpe.R**6
        * (2 * tpe.C1 * x**2 * (1 + x) ** 2 + tpe.C3 * (6 + 12 * x + 10 * x**2 + 4 * x**3 + x**4))
    )
    assert sp.simplify(forms["V_C"] - kbw) == 0


def test_coordinate_space_agrees_with_a_regulated_fourier_transform() -> None:
    """Independent of the spectral route: Gaussian-regulated sine transform of V(q), Richardson in 1/Lambda^2."""
    mp.mp.dps = 20
    _, _, forms = tpe.coordinate_space("NLO")
    vq = sp.lambdify(tpe.Q, tpe.closed_expr("NLO", "W_C").subs(tpe.SAMPLE), "mpmath")
    vr = sp.lambdify(tpe.R, forms["W_C"].subs(tpe.SAMPLE), "mpmath")
    r = mp.mpf("1.2")
    est = []
    for lam in (20, 40, 80):
        pts = [mp.mpf(0)] + [mp.pi * k / r for k in range(1, int(9 * lam * r / mp.pi) + 1)]
        est.append(
            mp.quad(lambda q, lam=lam: q * mp.sin(q * r) * vq(q) * mp.exp(-((q / lam) ** 2)), pts)
            / (2 * mp.pi**2 * r)
        )
    r1, r2 = (4 * est[1] - est[0]) / 3, (4 * est[2] - est[1]) / 3
    rich = (16 * r2 - r1) / 15
    assert abs(rich - vr(r)) < 1e-4 * abs(vr(r))


def test_order_is_required_and_lo_is_not_two_pion() -> None:
    assert run(action="two_pion_exchange")["diagnostic"]["code"] == "missing_argument"
    assert run(action="two_pion_exchange", order="LO")["status"] == Status.UNSUPPORTED.value


def test_force_retains_angular_derivative_and_rejects_reversed_tensor():
    spin, tensor = ope.radial_coefficients()
    assert ope._check_force(spin, tensor)
    assert not ope._check_force(spin, -tensor)
    assert not ope._check_force(spin, 0 * tensor)
    assert run(action="one_pion_exchange", order="NNLO")["status"] == "unsupported"


def test_fixed_radius_angular_shifts_and_refusals():
    assert run(action="ope_fixed_radius_shifts")["status"] == "parse_error"
    assert run(action="ope_fixed_radius_shifts", wave="1S0")["status"] == "unsupported"
    result = run(action="ope_fixed_radius_shifts", wave="3S1-3D1")
    assert result["status"] == "ok"
    rows = {r["label"]: r["latex"] for r in result["rows"]}
    assert rows["S via D only"] == r"E_S^{(2)} = - \frac{72 W^{2}}{\Delta}"
    assert rows["D via S only"] == r"E_D^{(2)} = \frac{72 W^{2}}{\Delta}"
    assert rows["S diagonal matrix element"] == "E_S^{(1)} = - 3 U"
    assert rows["D diagonal matrix element"] == "E_D^{(1)} = - 3 U + 6 W"
    assert any("binding energy" in c for c in result["conditions"])


@pytest.mark.parametrize("order", ["NLO", "NNLO"])
def test_cut_direction_and_nonlocal_transform_are_visible(order):
    result = run(action="two_pion_exchange", order=order, coordinate_space=True)
    spec = [r for r in result["rows"] if r["label"].startswith("spectral function")]
    weights = [r for r in result["rows"] if r["label"].startswith("Spectral transform")]
    assert len(spec) == len(weights) == 3
    assert all(r"(0^+-i\mu)" in r["latex"] for r in spec)
    assert all(r"\int_{2m_\pi}^\infty" in r["latex"] and "r > 0" in r["condition"] for r in weights)
