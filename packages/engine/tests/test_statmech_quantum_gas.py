"""Quantum-gas expansions (Sommerfeld, fugacity series, condensation) against textbook closed forms.

References are the textbook formulas written out here (E_F, the pi^2/12 and pi^2/2 coefficients, the second
virial coefficient, the T_c prefactor) and plain mpmath quadrature, never the code under test.
"""

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.statmech import quantum_gas as qg
from minerva_engine.statmech.models import StatMechInput, StatMechResult
from minerva_engine.statmech.operation import statmech
from minerva_engine.testing import budget_limits

LIMITS = budget_limits()
DOS3 = {
    "kind": "density_of_states",
    "variable": "En",
    "density": "(1/(4*pi**2))*(2*m/hbar**2)**(3/2)*En**(1/2)",
    "lower": "0",
    "upper": "oo",
}
ASSUME3 = {"m": ["positive"], "hbar": ["positive"], "n": ["positive"]}
GENERIC = {
    "kind": "density_of_states",
    "variable": "En",
    "density": "A*En**(1/2)",
    "lower": "0",
    "upper": "oo",
}
ASSUME_A = {"A": ["positive"], "n": ["positive"]}


def run(**kwargs: object) -> StatMechResult:
    return statmech(StatMechInput(action="approximate", **kwargs), LIMITS)  # type: ignore[arg-type]


def text(result: StatMechResult, name: str) -> sp.Expr:
    q = next(q for q in result.quantities if q.name == name)
    rhs = q.text.split("=", 1)[1] if "=" in q.text else q.text.split("~", 1)[1]
    names = {
        n: sp.Symbol(n, positive=True) for n in ("m", "hbar", "n", "A", "T", "k_B", "T_c", "E_F")
    }
    return sp.sympify(rhs.replace("~", "").strip(), locals={"zeta": sp.zeta, **names})


def check(result: StatMechResult, name: str, subject: str) -> bool | None:
    return next(
        c.passed
        for q in result.quantities
        if q.name == name
        for c in q.checks
        if c.subject == subject
    )


# -- Sommerfeld ------------------------------------------------------------------------------
def test_three_dimensional_spin_half_fermi_gas_reproduces_the_textbook_expansion() -> None:
    r = run(
        system=DOS3,
        assumptions=ASSUME3,
        method="sommerfeld",
        degeneracy="2",
        number_density="n",
        order=2,
    )
    assert r.status is Status.OK, r.message
    m, hbar, n = sp.symbols("m hbar n", positive=True)
    ef = hbar**2 * (3 * sp.pi**2 * n) ** sp.Rational(2, 3) / (2 * m)
    assert sp.simplify(text(r, "E_F") - ef) == 0
    kt = sp.Symbol("T", positive=True) * sp.Symbol("k_B", positive=True)
    mu = text(r, "mu_series").subs(sp.Symbol("E_F", positive=True), ef)
    assert sp.simplify(mu - ef * (1 - sp.pi**2 / 12 * (kt / ef) ** 2)) == 0
    # C_V / N = (pi^2/2) k (kT/E_F), with N = n V
    cv = text(r, "CV_series").subs(sp.Symbol("E_F", positive=True), ef)
    assert sp.simplify(cv / n - sp.pi**2 / 2 * sp.Symbol("k_B", positive=True) * kt / ef) == 0


def test_fourth_order_sommerfeld_has_the_known_x4_coefficients() -> None:
    r = run(
        system=GENERIC,
        assumptions=ASSUME_A,
        method="sommerfeld",
        degeneracy="2",
        number_density="n",
        order=4,
    )
    assert r.status is Status.OK, r.message
    a, x = sp.Rational(1, 2), sp.Symbol("x")
    mu, u, _cv = qg._sommerfeld_candidate(a, 4, x)
    assert sp.simplify(mu.coeff(x, 2) + sp.pi**2 / 12) == 0
    assert sp.simplify(mu.coeff(x, 4) + sp.pi**4 / 80) == 0  # 3-D: -(pi^4/80)
    assert sp.simplify(u.coeff(x, 4) + 3 * sp.pi**4 / 80) == 0


def _damaged(order: int, edit: object) -> list[bool | None]:
    a, x = sp.Rational(1, 2), sp.Symbol("x")
    mu, u, cv = qg._sommerfeld_candidate(a, order, x)
    mu, u, cv = edit(mu, u, cv)  # type: ignore[operator]
    _, checks = qg.measure_sommerfeld(a, order, x, mu, u, cv)
    return [c.passed for c in checks]


def test_the_true_series_passes_every_sommerfeld_check() -> None:
    assert _damaged(2, lambda mu, u, cv: (mu, u, cv)) == [True, True, True]


@pytest.mark.parametrize(
    "factor",
    [sp.Rational(2), sp.Integer(-1), 1 + sp.Rational(1, 10**6)],
    ids=["pi2/6 not pi2/12", "wrong sign", "1e-6 off"],
)
def test_a_wrong_mu_coefficient_is_rejected(factor: sp.Expr) -> None:
    x = sp.Symbol("x")
    passed = _damaged(2, lambda mu, u, cv: (1 + (mu - 1) * factor, u, cv))
    assert passed[0] is False
    assert x  # (the other two series are the true ones)
    assert passed[1:] == [True, True]


def test_a_wrong_heat_capacity_is_rejected() -> None:
    passed = _damaged(2, lambda mu, u, cv: (mu, u, cv * 2))
    assert passed == [True, True, False]


def test_a_missing_fourth_order_term_does_not_pass_as_fourth_order() -> None:
    a, x = sp.Rational(1, 2), sp.Symbol("x")
    mu2, u2, cv2 = qg._sommerfeld_candidate(a, 2, x)
    _, checks = qg.measure_sommerfeld(a, 4, x, mu2, u2, cv2)
    assert [c.passed for c in checks] == [False, False, False]


# -- fugacity series -------------------------------------------------------------------------
def test_second_virial_coefficient_is_minus_or_plus_two_to_the_minus_five_halves() -> None:
    for stat, sign in (("bose", -1), ("fermi", 1)):
        r = run(
            system=DOS3,
            assumptions=ASSUME3,
            method="fugacity",
            gas_statistics=stat,
            degeneracy="2",
            order=2,
        )
        assert r.status is Status.OK, r.message
        virial = text(r, "virial")
        nu = next(s for s in virial.free_symbols)
        assert sp.simplify(virial.coeff(nu, 1) - sign * 2 ** sp.Rational(-5, 2)) == 0
        assert virial.coeff(nu, 0) == 1


def test_inverse_series_is_checked_and_third_order_density_series_is_exact() -> None:
    r = run(
        system=DOS3,
        assumptions=ASSUME3,
        method="fugacity",
        gas_statistics="fermi",
        degeneracy="2",
        order=3,
    )
    assert r.status is Status.OK, r.message
    nu_z = text(r, "nu_series")
    z = next(iter(nu_z.free_symbols))
    # sum (-1)^(k-1) z^k / k^(3/2)
    assert (
        sp.simplify(nu_z - (z - z**2 / 2 ** sp.Rational(3, 2) + z**3 / 3 ** sp.Rational(3, 2))) == 0
    )


def _fugacity_checks(edit: object) -> list[bool | None]:
    a, eta, order = sp.Rational(1, 2), -1, 3
    z, nu = sp.symbols("z nu")
    nu_z = sum(eta ** (k - 1) * z**k / sp.Integer(k) ** (a + 1) for k in range(1, order + 1))
    p_z = sum(eta ** (k - 1) * z**k / sp.Integer(k) ** (a + 2) for k in range(1, order + 1))
    inv = sp.series(sp.Symbol("w"), sp.Symbol("w"), 0, 1)  # placeholder, replaced below
    del inv
    zs = sp.Symbol("zs")
    guess = nu
    for _ in range(order):  # series reversion by fixed-point iteration
        guess = sp.series(nu - (nu_z.subs(z, guess) - guess), nu, 0, order + 1).removeO()
    z_nu = sp.expand(guess)
    pnu = sp.expand(sp.series(p_z.subs(z, z_nu) / nu, nu, 0, order).removeO())
    del zs
    nu_z, p_z, z_nu, pnu = edit(nu_z, p_z, z_nu, pnu)  # type: ignore[operator]
    _, checks = qg.measure_fugacity(a, eta, order, z, nu, nu_z, p_z, z_nu, pnu)
    return [c.passed for c in checks]


def test_true_fugacity_series_passes_and_damaged_ones_fail() -> None:
    assert all(_fugacity_checks(lambda *s: s))
    z = sp.Symbol("z")
    assert not all(_fugacity_checks(lambda nu_z, p, zn, v: (nu_z + z**2 / 10**6, p, zn, v)))
    assert not all(_fugacity_checks(lambda nu_z, p, zn, v: (nu_z, p, zn, v * 2 - 1)))


# -- Bose-Einstein condensation --------------------------------------------------------------
def test_three_dimensional_condensation_temperature_and_fraction() -> None:
    r = run(
        system=DOS3,
        assumptions=ASSUME3,
        method="bec",
        gas_statistics="bose",
        degeneracy="1",
        number_density="n",
    )
    assert r.status is Status.OK, r.message
    m, hbar, n, kb = sp.symbols("m hbar n k_B", positive=True)
    tc = 2 * sp.pi * hbar**2 / (m * kb) * (n / sp.zeta(sp.Rational(3, 2))) ** sp.Rational(2, 3)
    assert sp.simplify(text(r, "T_c") - tc) == 0
    frac = text(r, "condensate_fraction")
    t_sym, tc_sym = sp.Symbol("T", positive=True), sp.Symbol("T_c", positive=True)
    assert sp.simplify(frac - (1 - (t_sym / tc_sym) ** sp.Rational(3, 2))) == 0
    assert check(r, "T_c", "T_c") is True


def test_the_condensation_prefactor_is_two_pi_hbar_squared_over_m_not_the_two_pi_power_three_halves() -> (
    None
):
    """The prefactor error found in QA: (2 pi)^(3/2) hbar^3 against 2 pi^2 hbar^3 in the density of states."""
    m, hbar, n = mp.mpf(1), mp.mpf(1), mp.mpf(1)
    d = (1 / (4 * mp.pi**2)) * (2 * m / hbar**2) ** mp.mpf("1.5")  # per internal state, g = 1
    tc_formula = (n / (d * mp.gamma(mp.mpf("1.5")) * mp.zeta(mp.mpf("1.5")))) ** (mp.mpf(2) / 3)
    assert tc_formula == pytest.approx(2 * mp.pi * (n / mp.zeta(mp.mpf("1.5"))) ** (mp.mpf(2) / 3))
    # the wrong 3-D density amplitude (2 pi)^(-3/2) gives a different T_c
    wrong = (1 / (2 * mp.pi) ** mp.mpf("1.5")) * (2 * m) ** mp.mpf("1.5")
    assert abs(wrong - d) > mp.mpf("0.01")


def _bec(fraction_exponent: mp.mpf, d_scale: float = 1.0) -> list[bool | None]:
    a = sp.Rational(1, 2)
    d = mp.mpf(2)
    n = d * mp.gamma(mp.mpf("1.5")) * mp.zeta(mp.mpf("1.5")) * d_scale
    _, checks = qg.measure_bec(a, mp.mpf(1), d, n, lambda r: 1 - r**fraction_exponent)
    return [c.passed for c in checks]


def test_true_condensation_formulas_pass_and_wrong_twins_fail() -> None:
    assert _bec(mp.mpf("1.5")) == [True, True, True]
    assert _bec(mp.mpf(3)) == [
        True,
        False,
        True,
    ]  # 1 - t^3 is the 2-D-style exponent, wrong for a = 1/2
    assert _bec(mp.mpf("1.5"), 1 + 1e-6)[0] is False  # a T_c off by 1e-6 in n


# -- refusals --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        (dict(method="sommerfeld", number_density="n", order=2), "invalid_degeneracy"),
        (dict(method="sommerfeld", degeneracy="2", order=2), "assumptions_insufficient"),
        (
            dict(method="sommerfeld", degeneracy="2", number_density="n", order=3),
            "assumptions_insufficient",
        ),
        (
            dict(
                method="sommerfeld",
                degeneracy="2",
                number_density="n",
                gas_statistics="bose",
                order=2,
            ),
            "ensemble_mismatch",
        ),
        (dict(method="fugacity", degeneracy="2", order=2), "assumptions_insufficient"),
        (
            dict(method="bec", gas_statistics="fermi", degeneracy="1", number_density="n"),
            "ensemble_mismatch",
        ),
        (dict(method="bec", gas_statistics="bose", number_density="n"), "invalid_degeneracy"),
        (dict(method="bec", gas_statistics="bose", degeneracy="1"), "assumptions_insufficient"),
        (
            dict(method="bec", gas_statistics="bose", degeneracy="1.5", number_density="n"),
            "invalid_degeneracy",
        ),
    ],
)
def test_a_missing_or_unusable_input_is_a_typed_refusal(
    kwargs: dict[str, object], reason: str
) -> None:
    r = run(system=GENERIC, assumptions=ASSUME_A, **kwargs)
    assert r.status is not Status.OK and not r.quantities
    assert r.reason == reason, r.message


def test_no_condensation_in_two_dimensions_is_a_statement_not_a_number() -> None:
    flat = {**GENERIC, "density": "A"}
    r = run(
        system=flat,
        assumptions=ASSUME_A,
        method="bec",
        gas_statistics="bose",
        degeneracy="1",
        number_density="n",
    )
    assert r.reason == "divergent" and not r.quantities
    assert "no condensation" in r.message


def test_a_density_exponent_at_or_below_minus_one_is_refused() -> None:
    bad = {**GENERIC, "density": "A*En**(-1)"}
    r = run(
        system=bad,
        assumptions=ASSUME_A,
        method="fugacity",
        gas_statistics="fermi",
        degeneracy="1",
        order=2,
    )
    assert r.reason == "divergent"


def test_a_symbolic_exponent_is_refused() -> None:
    bad = {**GENERIC, "density": "A*En**p"}
    r = run(
        system=bad,
        assumptions={**ASSUME_A, "p": ["positive"]},
        method="bec",
        gas_statistics="bose",
        degeneracy="1",
        number_density="n",
    )
    assert r.status is not Status.OK and not r.quantities


# -- Stirling's message ----------------------------------------------------------------------
def test_stirling_says_what_input_it_needs() -> None:
    two = {"kind": "levels", "levels": [{"energy": "0"}, {"energy": "eps"}]}
    none = run(system=two, assumptions={"eps": ["positive"]}, method="stirling")
    assert none.reason == "nothing_to_approximate" and "copies_count" in none.message
    dist = run(
        system=two,
        copies={"count": "N", "identical": False},
        assumptions={"eps": ["positive"], "N": ["integer", "positive"]},
        method="stirling",
    )
    assert dist.reason == "nothing_to_approximate" and "distinguishable" in dist.message
