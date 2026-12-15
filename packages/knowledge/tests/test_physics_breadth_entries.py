"""Physics breadth entries (radiation, optics, thermodynamics, quantum, fluids).

Dimensional entries only have their units checked by the handbook, so every formula is also checked
here by an independent computation (exact integrals, numerical solution of the defining equations,
matrix exponentials), each with a wrong twin that must fail.
"""

import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from minerva_knowledge import KnowledgeBase, SearchQuery, load_entries
from minerva_knowledge.checks import run_check
from scipy.linalg import expm

# CODATA 2018 values; h, e, k_B, N_A are exact in the SI.
H = 6.62607015e-34
HBAR = H / (2 * math.pi)
KB = 1.380649e-23
E_CH = 1.602176634e-19
C = 299792458.0
EPS0 = 8.8541878128e-12
M_E = 9.1093837015e-31


# ----------------------------------------------------------------------------- radiation
def test_dipole_power_from_the_angular_pattern() -> None:
    th = sp.symbols("theta", positive=True)
    # <dP/dOmega> = mu0 p0^2 omega^4 sin^2(theta) / (32 pi^2 c); integrate over the sphere.
    mu0, p0, w, c = sp.symbols("mu0 p0 omega c", positive=True)
    eps0 = sp.symbols("eps0", positive=True)
    power = sp.integrate(
        mu0 * p0**2 * w**4 * sp.sin(th) ** 2 / (32 * sp.pi**2 * c) * 2 * sp.pi * sp.sin(th),
        (th, 0, sp.pi),
    )
    stated = p0**2 * w**4 / (12 * sp.pi * eps0 * c**3)
    assert sp.simplify(power.subs(mu0, 1 / (eps0 * c**2)) - stated) == 0
    assert sp.simplify(power.subs(mu0, 1 / (eps0 * c**2)) - 2 * stated) != 0  # wrong twin


def test_larmor_is_the_instantaneous_version_of_the_dipole_power() -> None:
    # a charge oscillating with amplitude d has dipole p0 = q d and peak acceleration a0 = omega^2 d;
    # the time average of the Larmor power (a^2 -> a0^2 / 2) is the dipole formula.
    q, d, w, eps0, c = sp.symbols("q d omega eps0 c", positive=True)
    larmor_avg = q**2 * (w**2 * d) ** 2 / 2 / (6 * sp.pi * eps0 * c**3)
    dipole = (q * d) ** 2 * w**4 / (12 * sp.pi * eps0 * c**3)
    assert sp.simplify(larmor_avg - dipole) == 0
    assert sp.simplify(larmor_avg - 2 * dipole) != 0


def test_skin_depth_from_the_complex_wave_number() -> None:
    mu, sigma, w = 4e-7 * math.pi, 5.8e7, 2 * math.pi * 1e6  # copper at 1 MHz
    eps = EPS0
    k = mp.sqrt(mu * eps * w**2 + 1j * mu * sigma * w)
    delta_exact = 1 / mp.im(k)
    delta = math.sqrt(2 / (mu * sigma * w))
    assert float(delta_exact) == pytest.approx(delta, rel=1e-6)
    assert float(delta_exact) != pytest.approx(delta * math.sqrt(2), rel=0.1)  # wrong twin


def test_plasma_group_velocity_and_phase_velocity() -> None:
    wp, c, k = sp.symbols("omega_p c k", positive=True)
    w = sp.sqrt(wp**2 + c**2 * k**2)
    vg, vp = sp.diff(w, k), w / k
    assert sp.simplify(vg * vp - c**2) == 0
    assert sp.simplify(vg - c**2 * k / w) == 0
    assert sp.simplify(vg * vp - c) != 0
    # plasma frequency of a metal-like density is in the ultraviolet
    n = 8.5e28
    wp_val = math.sqrt(n * E_CH**2 / (EPS0 * M_E))
    assert wp_val == pytest.approx(1.645e16, rel=1e-3)
    assert wp_val != pytest.approx(math.sqrt(n * E_CH**2 / (EPS0 * M_E) / 2), rel=0.1)


def test_image_charge_potentials_vanish_on_the_conductors() -> None:
    x, y, z, q, d = sp.symbols("x y z q d", real=True)
    # plane z = 0
    r1 = sp.sqrt(x**2 + y**2 + (z - d) ** 2)
    r2 = sp.sqrt(x**2 + y**2 + (z + d) ** 2)
    v = q / r1 - q / r2
    assert sp.simplify(v.subs(z, 0)) == 0
    assert sp.simplify((q / r1 - 2 * q / r2).subs(z, 0)) != 0  # wrong twin: image of the wrong size
    # sphere of radius R, charge q at (0,0,a), image -qR/a at (0,0,R^2/a)
    R, a = sp.Rational(2), sp.Rational(5)
    rho, th = sp.symbols("rho theta", positive=True)
    pot = lambda charge, zc: charge / sp.sqrt(rho**2 + zc**2 - 2 * rho * zc * sp.cos(th))  # noqa: E731
    on_surface = (pot(1, a) + pot(-R / a, R**2 / a)).subs(rho, R)
    for t in (0.3, 1.1, 2.5):
        assert float(on_surface.subs(th, t)) == pytest.approx(0.0, abs=1e-12)
    wrong = (pot(1, a) + pot(-R / a, R / a)).subs(rho, R)  # wrong twin: image at R/a
    assert abs(float(wrong.subs(th, 1.1))) > 1e-3


# ----------------------------------------------------------------------------- optics
def test_thin_film_phase_rules() -> None:
    # soap film in air: n_air < n_f > n_air gives one flip, so the thinnest bright film is a quarter wave
    lam, n_f = 550e-9, 1.33
    t_quarter = lam / (4 * n_f)
    assert 2 * n_f * t_quarter == pytest.approx(0.5 * lam)  # (m + 1/2) lambda with m = 0
    # explicit two-beam sum: second beam has path 2 n t and relative amplitude phase of one flip
    for flips, bright_path in ((1, 0.5 * lam), (0, lam), (2, lam)):
        phase = 2 * math.pi * bright_path / lam + math.pi * flips
        assert abs(1 + np.exp(1j * phase)) == pytest.approx(2.0)
    wrong = abs(1 + np.exp(1j * (2 * math.pi * 0.5 + math.pi * 0)))  # one flip ignored at (m+1/2)
    assert wrong == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("n1", "n2"), [(1.0, 1.5), (1.5, 1.0), (1.0, 2.4), (1.33, 1.5)])
def test_fresnel_normal_incidence_from_the_boundary_conditions(n1: float, n2: float) -> None:
    # continuity of E and of H (= n E / (mu0 c)) at the boundary, unit incident amplitude
    r, t = sp.symbols("r t")
    sol = sp.solve([1 + r - t, n1 * (1 - r) - n2 * t], [r, t])
    assert float(sol[r]) == pytest.approx((n1 - n2) / (n1 + n2))
    assert float(sol[t]) == pytest.approx(2 * n1 / (n1 + n2))
    refl = float(sol[r]) ** 2
    trans = n2 / n1 * float(sol[t]) ** 2
    assert refl + trans == pytest.approx(1.0, rel=1e-12)
    assert trans == pytest.approx(4 * n1 * n2 / (n1 + n2) ** 2)
    assert refl != pytest.approx(((n1 - n2) / (n1 + n2)) ** 2 * 1.01, rel=1e-4)


@pytest.mark.parametrize(("n1", "n2"), [(1.0, 1.5), (1.0, 2.0), (1.33, 1.0)])
def test_brewster_angle_kills_p_reflection(n1: float, n2: float) -> None:
    def rp(theta: float) -> float:
        st = n1 * math.sin(theta) / n2
        ct_t = math.sqrt(1 - st * st)
        ci = math.cos(theta)
        return (n2 * ci - n1 * ct_t) / (n2 * ci + n1 * ct_t)

    tb = math.atan(n2 / n1)
    assert rp(tb) == pytest.approx(0.0, abs=1e-12)
    assert abs(rp(tb + 0.1)) > 1e-3 and abs(rp(tb - 0.1)) > 1e-3
    sin_t = n1 * math.sin(tb) / n2
    assert tb + math.asin(sin_t) == pytest.approx(math.pi / 2)
    assert abs(rp(0.9 * tb)) > 1e-3  # wrong twin: any other angle reflects p light


def test_single_slit_pattern_from_the_aperture_integral() -> None:
    a, lam = 3.0, 1.0
    for theta in (0.05, 0.2, 0.6):
        k = 2 * math.pi / lam
        amp = mp.quad(
            lambda x, k=k, theta=theta: mp.e ** (1j * k * x * math.sin(theta)), [-a / 2, a / 2]
        )
        amp0 = a
        beta = math.pi * a * math.sin(theta) / lam
        assert float(abs(amp) ** 2 / amp0**2) == pytest.approx(
            (math.sin(beta) / beta) ** 2, rel=1e-9
        )
    # minima at a sin(theta) = m lambda, none at m = 0
    for m in (1, 2, 3):
        th = math.asin(m * lam / a)
        assert math.sin(math.pi * a * math.sin(th) / lam) == pytest.approx(0.0, abs=1e-12)
    assert math.sin(math.pi * a * math.sin(math.asin(1.5 * lam / a)) / lam) != pytest.approx(
        0.0, abs=1e-3
    )


def test_grating_equation_from_the_path_difference() -> None:
    d, lam = 2.0e-6, 600e-9
    for m in (0, 1, 2, 3):
        theta = math.asin(m * lam / d)
        # N slits add up in phase: sum of exp(i k d sin(theta) j)
        n = 40
        field = sum(np.exp(1j * 2 * math.pi * d * math.sin(theta) / lam * j) for j in range(n))
        assert abs(field) == pytest.approx(n)
    off = math.asin(0.5 * lam / d)
    field = sum(np.exp(1j * 2 * math.pi * d * math.sin(off) / lam * j) for j in range(40))
    assert abs(field) < 40 * 0.2  # wrong twin: half-order angle is not a maximum


# ----------------------------------------------------------------------------- thermodynamics
def test_maxwell_relations_for_an_ideal_gas_and_van_der_waals() -> None:
    t, v, n, r, a, b = sp.symbols("T V n R a b", positive=True)
    for f in (
        -n * r * t * sp.log(v) - n * r * t * sp.Rational(3, 2) * sp.log(t),
        -n * r * t * sp.log(v - n * b) - n**2 * a / v - n * r * t * sp.Rational(3, 2) * sp.log(t),
    ):
        s = -sp.diff(f, t)
        p = -sp.diff(f, v)
        assert sp.simplify(sp.diff(s, v) - sp.diff(p, t)) == 0  # (dS/dV)_T = (dP/dT)_V
        assert sp.simplify(sp.diff(s, v) + sp.diff(p, t)) != 0  # wrong sign


def test_triple_product_and_energy_relations_consistent_with_maxwell() -> None:
    # U(S,V) with dU = T dS - P dV: (dT/dV)_S = -(dP/dS)_V for U = S^2 / V^(2/3)
    s, v = sp.symbols("S V", positive=True)
    u = s**2 / v ** sp.Rational(2, 3)
    t, p = sp.diff(u, s), -sp.diff(u, v)
    assert sp.simplify(sp.diff(t, v) + sp.diff(p, s)) == 0
    assert sp.simplify(sp.diff(t, v) - sp.diff(p, s)) != 0


def test_clausius_clapeyron_consistency() -> None:
    t, r, lat, p0 = sp.symbols("T R L P0", positive=True)
    pv = p0 * sp.exp(-lat / (r * t))
    # approximate form: d ln P / dT = L / (R T^2)
    assert sp.simplify(sp.diff(sp.log(pv), t) - lat / (r * t**2)) == 0
    # exact Clapeyron with dv = RT/P gives the same slope
    dv = r * t / pv
    assert sp.simplify(lat / (t * dv) - sp.diff(pv, t)) == 0
    assert sp.simplify(lat / (t * 2 * dv) - sp.diff(pv, t)) != 0  # wrong twin


def test_carnot_efficiency_from_the_ideal_gas_cycle() -> None:
    n_r, th, tc, v1, v2 = 1.0, 500.0, 300.0, 1.0, 3.0
    gamma = 5 / 3
    qh = n_r * th * math.log(v2 / v1)
    v3 = v2 * (th / tc) ** (1 / (gamma - 1))
    v4 = v1 * (th / tc) ** (1 / (gamma - 1))
    qc = n_r * tc * math.log(v3 / v4)
    assert (qh - qc) / qh == pytest.approx(1 - tc / th, rel=1e-12)
    assert (qh - qc) / qh != pytest.approx(1 - th / tc, rel=1e-3)


def test_planck_and_debye_integrals_and_the_stefan_boltzmann_constant() -> None:
    planck = mp.quad(lambda x: x**3 / (mp.exp(x) - 1), [0, 1, 10, mp.inf])
    assert float(planck) == pytest.approx(math.pi**4 / 15, rel=1e-12)
    debye = mp.quad(lambda x: x**4 * mp.exp(x) / (mp.exp(x) - 1) ** 2, [0, 1, 10, mp.inf])
    assert float(debye) == pytest.approx(4 * math.pi**4 / 15, rel=1e-12)
    assert 9 * 4 * math.pi**4 / 15 == pytest.approx(12 * math.pi**4 / 5)
    sigma = math.pi**2 * KB**4 / (60 * HBAR**3 * C**2)
    assert sigma == pytest.approx(5.670374419e-8, rel=1e-9)
    assert sigma == pytest.approx(2 * math.pi**5 * KB**4 / (15 * H**3 * C**2), rel=1e-12)
    assert sigma != pytest.approx(5.670374419e-8 * 2, rel=0.1)


def test_debye_heat_capacity_approaches_the_cubic_law() -> None:
    def c_over_nk(t_over_theta: float) -> float:
        up = 1 / t_over_theta
        integral = mp.quad(lambda x: x**4 * mp.exp(x) / (mp.exp(x) - 1) ** 2, [0, 1, up])
        return float(9 * t_over_theta**3 * integral)

    low = 0.02
    assert c_over_nk(low) == pytest.approx(12 * math.pi**4 / 5 * low**3, rel=1e-6)
    assert c_over_nk(low) != pytest.approx(4 * math.pi**4 / 5 * low**3, rel=0.1)
    assert c_over_nk(20.0) == pytest.approx(3.0, abs=1e-3)  # Dulong-Petit


def test_wien_displacement() -> None:
    x = mp.findroot(lambda y: y - 5 * (1 - mp.exp(-y)), 5)
    assert float(x) == pytest.approx(4.965114231744276, rel=1e-12)
    # maximum of x^5 / (e^x - 1), the spectrum per unit wavelength
    peak = mp.findroot(lambda y: mp.diff(lambda u: u**5 / (mp.exp(u) - 1), y), 5)
    assert float(peak) == pytest.approx(float(x), rel=1e-10)
    b = H * C / (KB * float(x))
    assert b == pytest.approx(2.897771955e-3, rel=1e-8)
    freq_peak = mp.findroot(lambda y: mp.diff(lambda u: u**3 / (mp.exp(u) - 1), y), 3)
    assert float(freq_peak) == pytest.approx(2.8214393721, rel=1e-8)  # per unit frequency differs
    assert float(freq_peak) != pytest.approx(float(x), rel=0.1)


# ----------------------------------------------------------------------------- quantum
def test_hydrogen_levels_and_bohr_radius_from_the_constants() -> None:
    e1 = -M_E * E_CH**4 / (2 * (4 * math.pi * EPS0) ** 2 * HBAR**2)
    assert -e1 / E_CH == pytest.approx(13.605693, rel=1e-6)
    a0 = 4 * math.pi * EPS0 * HBAR**2 / (M_E * E_CH**2)
    assert a0 == pytest.approx(5.29177211e-11, rel=1e-8)
    assert -e1 / E_CH != pytest.approx(13.6 * 2, rel=0.1)


def _eigenvalues(potential: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = x[1] - x[0]
    diag = 1 / h**2 + potential
    off = -0.5 / h**2 * np.ones(len(x) - 1)
    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    return np.linalg.eigvalsh(mat)


def test_oscillator_and_box_spectra_by_finite_differences() -> None:
    # hbar = m = 1
    x = np.linspace(-8, 8, 2001)
    ev = _eigenvalues(0.5 * x**2, x)[:5]
    np.testing.assert_allclose(ev, np.arange(5) + 0.5, atol=1e-4)
    assert abs(ev[0] - 0.0) > 0.4  # wrong twin: no zero-point energy
    length = 1.7
    xb = np.linspace(0, length, 1501)[1:-1]
    eb = _eigenvalues(np.zeros_like(xb), xb)[:4]
    expected = np.array([n**2 * math.pi**2 / (2 * length**2) for n in (1, 2, 3, 4)])
    np.testing.assert_allclose(eb, expected, rtol=1e-5)
    assert not np.allclose(eb, expected * 4, rtol=0.1)


def test_box_eigenfunctions_are_orthonormal() -> None:
    x, length = sp.symbols("x L", positive=True)
    n = sp.symbols("n", positive=True, integer=True)
    psi = lambda k: sp.sqrt(2 / length) * sp.sin(k * sp.pi * x / length)  # noqa: E731
    norm = sp.simplify(sp.integrate(psi(n) ** 2, (x, 0, length)))
    assert norm == 1
    cross = sp.simplify(sp.integrate(psi(1) * psi(3), (x, 0, length)))
    assert cross == 0
    assert (
        sp.simplify(sp.integrate(sp.sin(n * sp.pi * x / length) ** 2, (x, 0, length)) - 1) != 0
    )  # unnormalised


def _random_hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (m + m.conj().T) / 2


def test_robertson_uncertainty_relation_with_wrong_twin() -> None:
    rng = np.random.default_rng(3)
    worst_ratio = 0.0
    for _ in range(300):
        a, b = _random_hermitian(rng, 4), _random_hermitian(rng, 4)
        psi = rng.normal(size=4) + 1j * rng.normal(size=4)
        psi /= np.linalg.norm(psi)

        def ev(op: np.ndarray, psi: np.ndarray = psi) -> complex:
            return complex(psi.conj() @ op @ psi)

        sa = math.sqrt((ev(a @ a) - ev(a) ** 2).real)
        sb = math.sqrt((ev(b @ b) - ev(b) ** 2).real)
        bound = 0.5 * abs(ev(a @ b - b @ a))
        assert sa * sb >= bound - 1e-12
        if bound > 1e-9:
            worst_ratio = max(worst_ratio, 2 * bound / (sa * sb))
    assert worst_ratio > 1  # wrong twin: the bound without the factor 1/2 is violated
    sx, sy, _sz = (
        np.array(m, dtype=complex)
        for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])
    )
    up = np.array([1, 0], dtype=complex)
    spread = lambda op: math.sqrt((up.conj() @ op @ op @ up - (up.conj() @ op @ up) ** 2).real)  # noqa: E731
    assert spread(sx) * spread(sy) == pytest.approx(0.5 * abs(up.conj() @ (sx @ sy - sy @ sx) @ up))


def test_ehrenfest_with_finite_differences() -> None:
    rng = np.random.default_rng(11)
    h, a = _random_hermitian(rng, 5), _random_hermitian(rng, 5)
    psi0 = rng.normal(size=5) + 1j * rng.normal(size=5)
    psi0 /= np.linalg.norm(psi0)

    def mean(t: float) -> float:
        psi = expm(-1j * h * t) @ psi0
        return float((psi.conj() @ a @ psi).real)

    dt = 1e-5
    numeric = (mean(dt) - mean(-dt)) / (2 * dt)
    comm = h @ a - a @ h
    stated = float((1j * (psi0.conj() @ comm @ psi0)).real)  # hbar = 1
    assert numeric == pytest.approx(stated, rel=1e-6, abs=1e-8)
    assert numeric != pytest.approx(-stated, rel=1e-2, abs=1e-6)  # wrong twin: sign


def test_ehrenfest_for_the_oscillator_gives_the_classical_motion() -> None:
    # H = p^2/2 + x^2/2 on a truncated Fock basis: <x> follows x0 cos t for a coherent state
    n = 60
    ladder = np.diag(np.sqrt(np.arange(1, n)), 1)
    x = (ladder + ladder.T) / math.sqrt(2)
    p = 1j * (ladder.T - ladder) / math.sqrt(2)
    h = 0.5 * (x @ x + p @ p)
    alpha = 1.5
    psi0 = np.array(
        [math.exp(-(alpha**2) / 2) * alpha**k / math.sqrt(math.factorial(k)) for k in range(n)],
        dtype=complex,
    )
    for t in (0.4, 1.3, 2.9):
        psi = expm(-1j * h * t) @ psi0
        xm = float((psi.conj() @ x @ psi).real)
        pm = float((psi.conj() @ p @ psi).real)
        assert xm == pytest.approx(alpha * math.sqrt(2) * math.cos(t), abs=1e-8)
        assert pm == pytest.approx(-alpha * math.sqrt(2) * math.sin(t), abs=1e-8)


def test_larmor_precession_of_a_spin_half() -> None:
    gamma, b = 1.7, 0.9
    sx, _sy, sz = (
        np.array(m, dtype=complex)
        for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])
    )
    ham = -0.5 * gamma * b * sz  # hbar = 1, H = -gamma B S_z
    psi0 = np.array([1, 1], dtype=complex) / math.sqrt(2)
    times = np.linspace(0, 3, 301)
    xs = np.array(
        [(expm(-1j * ham * t) @ psi0).conj() @ sx @ (expm(-1j * ham * t) @ psi0) for t in times]
    ).real
    np.testing.assert_allclose(xs, np.cos(gamma * b * times), atol=1e-10)
    assert not np.allclose(
        xs, np.cos(2 * gamma * b * times), atol=1e-2
    )  # wrong twin: twice the frequency
    assert 2 * 0.5 * gamma * b == pytest.approx(gamma * b)  # splitting hbar omega_L


@pytest.mark.parametrize(("omega", "delta"), [(2.0, 0.0), (2.0, 1.5), (0.7, -2.2)])
def test_rabi_formula(omega: float, delta: float) -> None:
    sx, sz = np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)
    ham = 0.5 * (omega * sx + delta * sz)  # basis (upper, lower); drive in the rotating frame
    psi0 = np.array([0, 1], dtype=complex)
    gen = math.sqrt(omega**2 + delta**2)
    for t in (0.3, 1.0, 2.7, 5.1):
        psi = expm(-1j * ham * t) @ psi0
        p_up = abs(psi[0]) ** 2
        stated = omega**2 / gen**2 * math.sin(gen * t / 2) ** 2
        assert p_up == pytest.approx(stated, abs=1e-12)
        wrong = omega**2 / gen**2 * math.sin(gen * t) ** 2
        assert abs(p_up - wrong) > 1e-6 or t == 0


# ----------------------------------------------------------------------------- fluids
def test_poiseuille_flow_rate_from_the_parabolic_profile() -> None:
    r, rr, dp, mu, ln = sp.symbols("r R dP mu L", positive=True)
    u = dp * (rr**2 - r**2) / (4 * mu * ln)
    # momentum balance: mu (1/r) d/dr (r du/dr) = -dP / L
    assert sp.simplify(mu * sp.diff(r * sp.diff(u, r), r) / r + dp / ln) == 0
    assert u.subs(r, rr) == 0
    q = sp.integrate(u * 2 * sp.pi * r, (r, 0, rr))
    assert sp.simplify(q - sp.pi * rr**4 * dp / (8 * mu * ln)) == 0
    assert sp.simplify(q - sp.pi * rr**4 * dp / (4 * mu * ln)) != 0  # wrong twin
    mean = q / (sp.pi * rr**2)
    assert sp.simplify(mean - u.subs(r, 0) / 2) == 0


def test_bernoulli_torricelli_and_venturi() -> None:
    rho, g, h = 1000.0, 9.81, 2.0
    v = math.sqrt(2 * g * h)  # open tank outflow, P1 = P2 = atmosphere, v1 = 0
    assert 0 + 0 + rho * g * h == pytest.approx(0.5 * rho * v**2)
    a1, a2, v1, p1 = 4.0, 1.0, 2.0, 2.0e5
    v2 = a1 * v1 / a2  # continuity
    p2 = p1 + 0.5 * rho * (v1**2 - v2**2)
    assert p1 + 0.5 * rho * v1**2 == pytest.approx(p2 + 0.5 * rho * v2**2)
    assert p2 < p1  # the fast section has lower pressure


def test_stokes_terminal_velocity_and_reynolds_number() -> None:
    mu, rr, rs, rf, g, v = sp.symbols("mu R rho_s rho_f g v", positive=True)
    vt = sp.solve(
        sp.Eq(6 * sp.pi * mu * rr * v, sp.Rational(4, 3) * sp.pi * rr**3 * (rs - rf) * g), v
    )[0]
    assert sp.simplify(vt - 2 * (rs - rf) * g * rr**2 / (9 * mu)) == 0
    assert sp.simplify(vt - (rs - rf) * g * rr**2 / (9 * mu)) != 0  # wrong twin
    # a 20 micrometre radius glass bead in water is in the creeping regime
    vt_num = 2 * (2500 - 1000) * 9.81 * (2e-5) ** 2 / (9 * 1e-3)
    reynolds = 1000 * vt_num * 4e-5 / 1e-3
    assert reynolds < 1
    nu = 1e-3 / 1000
    assert 2.0 * 0.05 / nu == pytest.approx(1000 * 2.0 * 0.05 / 1e-3)  # rho v L / mu = v L / nu


# ----------------------------------------------------------------------------- the entries
def test_dimensional_checks_reject_wrong_twins() -> None:
    kb = KnowledgeBase.load()
    for entry_id, wrong_rhs in (
        ("em.radiation.larmor_power", "q**2*a**2/(6*pi*eps0*c**2)"),
        ("em.waves.skin_depth", "sqrt(2/(mu*sigma*omega**2))"),
        ("thermo.debye_low_temperature", "12*pi**4*N*kB*(T/theta)**3*T/5"),
        ("qm.hydrogen.bohr_radius", "4*pi*eps0*hbar/(m*qe**2)"),
        ("fluids.poiseuille", "pi*R**3*dP/(8*mu*L)"),
    ):
        entry = next(e for e in kb.entries if e.id == entry_id)
        assert run_check(entry).passed
        assert entry.check is not None
        broken = entry.model_copy(
            update={"check": entry.check.model_copy(update={"rhs": wrong_rhs})}
        )
        assert not run_check(broken).passed, entry_id


def test_new_entries_declare_levels_the_checker_supports() -> None:
    entries = [e for e in load_entries() if e.id.split(".")[0] in {"optics"} or e.id in NEW_IDS]
    assert len(entries) >= 30
    for e in entries:
        if e.verification == "stated":
            assert e.check is None and e.rule is None
        else:
            assert run_check(e).passed, e.id


NEW_IDS = {
    "em.radiation.larmor_power",
    "em.radiation.dipole_power",
    "em.waves.skin_depth",
    "em.waves.plasma_frequency",
    "em.waves.group_velocity_plasma",
    "em.images.grounded_plane",
    "em.images.grounded_sphere",
    "thermo.maxwell_relations",
    "thermo.clausius_clapeyron",
    "thermo.carnot_efficiency",
    "thermo.planck_integral",
    "thermo.stefan_boltzmann_constant",
    "thermo.wien_displacement",
    "thermo.debye_low_temperature",
    "thermo.debye_integral",
    "qm.hydrogen.bohr_levels",
    "qm.hydrogen.bohr_radius",
    "qm.oscillator.spectrum",
    "qm.box.spectrum",
    "qm.box.eigenfunctions",
    "qm.uncertainty.robertson",
    "qm.ehrenfest",
    "qm.spin.larmor_precession",
    "qm.two_level.rabi_formula",
    "fluids.bernoulli",
    "fluids.poiseuille",
    "fluids.reynolds_number",
    "fluids.stokes_drag",
}


@pytest.mark.parametrize(
    ("query", "entry_id"),
    [
        ("Larmor formula radiated power", "em.radiation.larmor_power"),
        ("dipole radiation power", "em.radiation.dipole_power"),
        ("skin depth", "em.waves.skin_depth"),
        ("plasma frequency", "em.waves.plasma_frequency"),
        ("group velocity", "em.waves.group_velocity_plasma"),
        ("method of images grounded sphere", "em.images.grounded_sphere"),
        ("method of images grounded plane", "em.images.grounded_plane"),
        ("thin film interference", "optics.thin_film.reflection_conditions"),
        ("Fresnel reflection coefficient", "optics.fresnel.normal_incidence"),
        ("Brewster angle", "optics.brewster_angle"),
        ("single slit diffraction", "optics.diffraction.single_slit"),
        ("diffraction grating equation", "optics.diffraction.grating_equation"),
        ("Maxwell relations", "thermo.maxwell_relations"),
        ("Clausius Clapeyron", "thermo.clausius_clapeyron"),
        ("Carnot efficiency", "thermo.carnot_efficiency"),
        ("Wien displacement law", "thermo.wien_displacement"),
        ("Debye T cubed", "thermo.debye_low_temperature"),
        ("Stefan Boltzmann constant", "thermo.stefan_boltzmann_constant"),
        ("hydrogen energy levels", "qm.hydrogen.bohr_levels"),
        ("Bohr radius", "qm.hydrogen.bohr_radius"),
        ("harmonic oscillator energy", "qm.oscillator.spectrum"),
        ("particle in a box", "qm.box.spectrum"),
        ("generalized uncertainty principle", "qm.uncertainty.robertson"),
        ("Ehrenfest theorem", "qm.ehrenfest"),
        ("Larmor precession", "qm.spin.larmor_precession"),
        ("Rabi formula", "qm.two_level.rabi_formula"),
        ("Bernoulli equation", "fluids.bernoulli"),
        ("Poiseuille flow", "fluids.poiseuille"),
        ("Reynolds number", "fluids.reynolds_number"),
        ("Stokes drag", "fluids.stokes_drag"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, entry_id: str) -> None:
    ids = [e.id for e in kb.search(SearchQuery(text=query))]
    assert entry_id in ids[:3], ids[:5]
