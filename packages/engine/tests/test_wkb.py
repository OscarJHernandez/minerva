"""WKB tool: textbook values written by hand, refusals, and wrong twins every check must reject."""

from __future__ import annotations

import math

import pytest
import sympy as sp
from minerva_engine import Engine
from minerva_engine.models import Status
from minerva_engine.quantum import wkb as W
from minerva_engine.quantum.common import Refusal
from minerva_engine.quantum.wkb import WkbInput
from minerva_engine.testing import budget_limits

ENGINE = Engine(budget_limits(max_concurrency=2))


def run(**kw):
    return ENGINE.wkb(WkbInput.model_validate(kw))


def passed(report) -> bool:
    return all(c.passed for c in report.checks if not isinstance(c, str))


def rows(report):
    return {r.label: r.latex for r in report.rows}


def context(potential, *, hard=0, domain=None, energy=None):
    kw: dict = {
        "action": "quantization",
        "potential": potential,
        "mass": "1",
        "hbar": "1",
        "hard_walls": hard,
    }
    if domain:
        kw["domain"] = domain
    if energy:
        kw["energy"] = energy
    problem = W.read_problem(WkbInput(**kw))
    return W.build_ctx(problem, {}, True)


# ----------------------------------------------------------------------------- quantization


def test_oscillator_levels_closed_form_is_n_plus_half():
    r = run(
        action="quantization",
        potential="m*omega^2*x^2/2",
        symbols=["m", "omega"],
        mass="m",
        hbar="hbar",
        hard_walls=0,
        levels=[0, 1, 2],
    )
    assert r.status == Status.OK and passed(r)
    text = " ".join(rows(r).values())
    assert "\\omega" in text and "\\hbar" in text


def test_oscillator_numbers_are_exact_half_integers():
    r = run(
        action="quantization",
        potential="x^2/2",
        mass="1",
        hbar="1",
        hard_walls=0,
        levels=[0, 3],
    )
    assert r.status == Status.OK and passed(r)
    flat = " ".join(rows(r).values())
    assert "0.5" in flat or "\\frac{1}{2}" in flat
    assert "3.5" in flat or "\\frac{7}{2}" in flat


def test_infinite_well_is_exact_with_two_walls():
    r = run(
        action="quantization",
        potential="0",
        mass="1",
        hbar="1",
        hard_walls=2,
        domain=["0", "1"],
        levels=[0, 1, 2],
    )
    assert r.status == Status.OK and passed(r)
    flat = " ".join(rows(r).values())
    assert "4.9348022" in flat  # pi^2 / 2 = (0+1)^2 pi^2 hbar^2 / (2 m L^2)


def test_bouncing_ball_uses_three_quarters():
    r = run(
        action="quantization",
        potential="F*x",
        symbols=["F", "m"],
        mass="m",
        hbar="hbar",
        hard_walls=1,
        domain=["0", "oo"],
        levels=[0, 1],
    )
    assert r.status == Status.OK and passed(r)


def test_absolute_value_potential_wkb_against_finite_differences():
    r = run(
        action="quantization",
        potential="Abs(x)",
        mass="1",
        hbar="1",
        hard_walls=0,
        levels=[0, 1, 2, 3],
    )
    assert r.status == Status.OK and passed(r)
    flat = " ".join(rows(r).values())
    assert "0.8853" in flat  # (3 pi / 4)^(2/3) hand value of E_0 with m = hbar = F = 1


def test_numeric_levels_without_closed_form():
    r = run(
        action="quantization",
        potential="x^4 + x^2/2",
        mass="1",
        hbar="1",
        hard_walls=0,
        levels=[0, 2, 5],
    )
    assert r.status == Status.OK and passed(r)


def test_levels_error_shrinks_with_n():
    ctx = context("Abs(x)")
    region = W.find_region(ctx, 4.5, allowed=True, single="multi_well")
    assert region.wall1 is False
    fd, _ = W.fd_levels(ctx, 8, region)
    errs = []
    for n in (0, 4, 8):
        # the closed form for |x|, m = hbar = F = 1, is [3 pi (n + 1/2) / (4 sqrt 2)]^(2/3)
        wkb_e = (3 * math.pi * (n + 0.5) / (4 * math.sqrt(2))) ** (2 / 3)
        errs.append(abs(wkb_e - fd[n]) / fd[n])
    assert errs[0] > errs[1] > errs[2]


def test_hard_walls_is_required():
    r = run(action="quantization", potential="x^2/2", mass="1", hbar="1", levels=[0])
    assert r.status == Status.PARSE_ERROR and "hard_walls" in r.message


def test_multi_well_is_refused():
    r = run(
        action="quantization",
        potential="(x^2-1)^2",
        mass="1",
        hbar="1",
        hard_walls=0,
        levels=[3],
    )
    assert r.status == Status.UNSUPPORTED and "multi_well" in r.message


def test_wall_count_must_match_the_domain():
    r = run(
        action="quantization",
        potential="0",
        mass="1",
        hbar="1",
        hard_walls=1,
        domain=["0", "1"],
        levels=[0],
    )
    assert r.status != Status.OK


def test_missing_mass_is_refused():
    r = run(action="quantization", potential="x^2/2", hbar="1", hard_walls=0, levels=[0])
    assert r.status == Status.PARSE_ERROR


# wrong twins: each check rejects a wrong quantization rule


def test_twin_n_instead_of_n_plus_half():
    ctx = context("x^2/2")
    energies = [0.5, 1.5, 2.5]
    good, _ = W.verify_levels(
        ctx, sp.Rational(1, 2), [0, 1, 2], energies, tol=1e-9, walls=(False, False)
    )
    bad, _ = W.verify_levels(
        ctx, sp.Integer(0), [0, 1, 2], energies, tol=1e-9, walls=(False, False)
    )
    assert good[0].passed and not bad[0].passed


def test_twin_wrong_maslov_index_for_hard_walls():
    ctx = context("0", hard=2, domain=["0", "1"])
    energies = [(n + 1) ** 2 * math.pi**2 / 2 for n in range(3)]
    walls = (True, True)
    right, _ = W.verify_levels(ctx, sp.Integer(1), [0, 1, 2], energies, tol=1e-9, walls=walls)
    assert right[0].passed
    for wrong in (sp.Rational(1, 2), sp.Rational(3, 4)):
        bad, _ = W.verify_levels(ctx, wrong, [0, 1, 2], energies, tol=1e-9, walls=walls)
        assert not bad[0].passed


def test_twin_level_off_by_a_millionth():
    ctx = context("x^2/2")
    energies = [0.5 * (1 + 1e-6), 1.5, 2.5]
    bad, _ = W.verify_levels(
        ctx, sp.Rational(1, 2), [0, 1, 2], energies, tol=1e-9, walls=(False, False)
    )
    assert not bad[0].passed


# ----------------------------------------------------------------------------- tunneling


def test_square_barrier_exponent_and_exact_transmission():
    r = run(
        action="tunneling",
        potential="V0",
        symbols=["V0", "m", "En"],
        mass="m",
        hbar="hbar",
        energy="En",
        domain=["0", "4"],
        values={"V0": "2", "m": "1", "En": "1", "hbar": "1"},
    )
    assert r.status == Status.OK and passed(r)
    # exponent = 2 a sqrt(2 m (V0 - E)) / hbar = 8 sqrt 2 = 11.3137
    assert "11.3137" in " ".join(rows(r).values())


def test_gamow_factor_for_a_coulomb_barrier():
    r = run(
        action="tunneling",
        potential="k/x",
        symbols=["k", "m", "En"],
        mass="1",
        hbar="1",
        energy="En",
        domain=["0", "oo"],
        values={"k": "3", "En": "1/10"},
    )
    assert r.status == Status.OK and passed(r)
    # theta = pi k sqrt(2 m) / (hbar sqrt E) = 3 pi sqrt(20) = 42.1489
    assert "42.1488" in " ".join(rows(r).values())


def test_gaussian_barrier_is_checked_numerically():
    r = run(
        action="tunneling",
        potential="5*exp(-x^2/4)",
        mass="1",
        hbar="1",
        energy="1",
    )
    assert r.status == Status.OK and passed(r)


def test_energy_above_the_barrier_is_refused():
    r = run(
        action="tunneling",
        potential="V0",
        symbols=["V0"],
        mass="1",
        hbar="1",
        energy="3",
        domain=["0", "4"],
        values={"V0": "2"},
    )
    assert r.status != Status.OK


def test_thin_barrier_is_refused():
    r = run(
        action="tunneling",
        potential="V0",
        symbols=["V0"],
        mass="1",
        hbar="1",
        energy="1",
        domain=["0", "0.1"],
        values={"V0": "2"},
    )
    assert r.status != Status.OK


def test_missing_energy_is_refused():
    r = run(action="tunneling", potential="5*exp(-x^2/4)", mass="1", hbar="1")
    assert r.status == Status.PARSE_ERROR


def _barrier():
    ctx = context("2", domain=["0", "4"], energy="1")
    region = W.find_region(ctx, 1.0, allowed=False, single="multiple_barriers")
    theta = 2 * float(W.action_mp(ctx, 1.0, region, sign=-1))
    return ctx, region, theta


def test_twin_missing_factor_two_in_the_exponent():
    ctx, region, theta = _barrier()
    assert theta == pytest.approx(8 * math.sqrt(2))
    good, _, _ = W.verify_tunneling(ctx, 1.0, region, theta, tol=1e-9)
    assert all(c.passed for c in good)
    bad, _, _ = W.verify_tunneling(ctx, 1.0, region, theta / 2, tol=1e-9)
    assert not bad[0].passed


def test_twin_exponent_off_by_a_millionth():
    ctx, region, theta = _barrier()
    bad, _, _ = W.verify_tunneling(ctx, 1.0, region, theta * (1 + 1e-6), tol=1e-9)
    assert not bad[0].passed


def test_twin_allowed_region_momentum_in_the_forbidden_region():
    # sqrt(2 m (E - V)) integrated over a barrier is not real: the action is zero, never the exponent
    ctx, region, _theta = _barrier()
    wrong = float(W.action_mp(ctx, 1.0, region, sign=1))
    assert wrong == 0.0
    bad, _, _ = W.verify_tunneling(ctx, 1.0, region, 2 * wrong, tol=1e-9)
    assert not bad[0].passed


# ----------------------------------------------------------------------------- wavefunction


@pytest.mark.parametrize("region", ["allowed", "forbidden"])
def test_oscillator_wavefunction_residual_is_order_hbar_squared(region):
    r = run(
        action="wavefunction",
        potential="m*omega^2*x^2/2",
        symbols=["m", "omega", "En"],
        mass="m",
        hbar="hbar",
        energy="En",
        region=region,
    )
    assert r.status == Status.OK and passed(r)
    flat = " ".join(rows(r).values())
    assert "connection" in " ".join(rows(r).keys()).lower()
    assert "\\hbar^{2}" in flat


def test_wavefunction_needs_a_region_and_an_energy():
    r = run(action="wavefunction", potential="x^2/2", mass="1", hbar="1", energy="1")
    assert r.status == Status.PARSE_ERROR
    r = run(action="wavefunction", potential="x^2/2", mass="1", hbar="1", region="allowed")
    assert r.status == Status.PARSE_ERROR


def test_twin_forbidden_region_requested_where_there_is_none():
    ctx = context("x^2/2", energy="1")
    with pytest.raises(Refusal):
        W.verify_wavefunction(ctx, False, 1e40)


def test_twin_wrong_wavefunction_residual_is_not_zero():
    V = sp.Symbol("x", real=True) ** 2 / 2
    m, E, hb = sp.Integer(1), sp.Rational(3, 2), sp.Integer(1)
    res, claim = W.residual_symbolic(V, m, E, hb, True)
    assert sp.simplify(res - claim) == 0
    assert sp.simplify(res - 2 * claim) != 0


@pytest.mark.parametrize(
    ("domain", "hard"),
    [
        (["-oo", "oo"], 0),
        (["-\\infty", "\\infty"], 0),
        (["-\\infty", "+\\infty"], 0),
        (["-inf", "inf"], 0),
        (["-∞", "∞"], 0),
    ],
)
def test_infinite_domain_ends_in_every_spelling_read_the_same(domain, hard) -> None:
    r = run(
        action="quantization",
        potential="x^2/2",
        mass="1",
        hbar="1",
        hard_walls=hard,
        domain=domain,
        levels=[0, 1, 2],
    )
    assert r.status == Status.OK and passed(r)
    flat = " ".join(rows(r).values())
    assert "1}{2}" in flat or "0.5" in flat  # E_0 = hbar omega / 2 for the unit oscillator


def test_latex_infinity_with_a_hard_wall_bouncing_ball() -> None:
    r = run(
        action="quantization",
        potential="F*x",
        symbols=["F", "m"],
        mass="m",
        hbar="hbar",
        hard_walls=1,
        domain=["0", "\\infty"],
        levels=[0, 1],
    )
    assert r.status == Status.OK and passed(r)


def test_infinite_end_that_does_not_confine_stays_a_typed_refusal() -> None:
    r = run(
        action="quantization",
        potential="0",
        mass="1",
        hbar="1",
        hard_walls=0,
        domain=["-\\infty", "\\infty"],
        levels=[0],
    )
    assert r.status != Status.OK
    # a symbol or a word is still not an end
    with pytest.raises(Refusal):
        W.read_problem(
            WkbInput(
                action="quantization",
                potential="x^2",
                mass="1",
                hbar="1",
                hard_walls=0,
                domain=["0", "banana"],
            )
        )


# ------------------------------------------------------------------ symbolic domain end, diagnostics (QA seed 1216)


def _box(**kw):
    args = {
        "action": "quantization",
        "potential": "0",
        "domain": ["0", "L"],
        "hard_walls": 2,
        "mass": "m",
        "hbar": "hbar",
        "symbols": ["L", "m"],
        "levels": [0, 1, 2, 3],
    }
    return run(**(args | kw))


def test_box_with_a_symbolic_wall_gives_the_hand_derived_levels():
    r = _box()
    assert r.status == Status.OK
    row = next(x for x in r.rows if x.label == "E_n")
    # E_n = pi^2 hbar^2 (n + 1)^2 / (2 m L^2) for two hard walls (Maslov index 1)
    assert row.latex == r"E_{n} = \frac{\pi^{2} \hbar^{2} \left(n + 1\right)^{2}}{2 L^{2} m}"
    assert r.checks and all(c.passed for c in r.checks)
    # with the user's numbers the levels are numerical and checked as well: n = 0 gives pi^2/2 at L = m = hbar = 1
    r = _box(values={"L": "1", "m": "1", "hbar": "1"})
    assert r.status == Status.OK and all(c.passed for c in r.checks)
    e0 = next(x for x in r.rows if x.label.startswith("E_0"))
    assert e0.latex == "E_{0} = 4.9348022"


def test_symbolic_wall_wrong_twin_is_rejected_by_the_numeric_route():
    # the same closed form with n instead of n + 1 (Maslov index 1/2 written for two hard walls) must fail the check
    problem = W.read_problem(
        WkbInput(
            **{
                "action": "quantization",
                "potential": "0",
                "domain": ["0", "L"],
                "hard_walls": 2,
                "mass": "m",
                "hbar": "hbar",
                "symbols": ["L", "m"],
            }
        )
    )
    n = sp.Symbol("n", nonnegative=True, integer=True)
    subs = W.sample_sets(problem, 1)[0]
    ctx = W.build_ctx(problem, subs, False)
    right = W.closed_form_levels(problem, 2, n, W.MU[2], subs)
    wrong = right.subs(n, n - 1) if right is not None else None
    assert right is not None and wrong is not None
    ns = [1, 2, 3]
    good = [float(right.xreplace({**subs, n: k})) for k in ns]
    bad = [float(wrong.xreplace({**subs, n: k})) for k in ns]
    assert all(
        c.passed for c in W.verify_levels(ctx, W.MU[2], ns, good, tol=1e-12, walls=(True, True))[0]
    )
    assert not all(
        c.passed for c in W.verify_levels(ctx, W.MU[2], ns, bad, tol=1e-12, walls=(True, True))[0]
    )


def test_undeclared_names_are_reported_together_with_their_field():
    r = _box(symbols=["L"], energy="En")
    assert r.status == Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.code.value == "undeclared_symbol"
    assert r.diagnostic.field == "mass" and r.diagnostic.symbols == ["m", "En"]
    r = _box(symbols=["L", "m"], energy="En")
    assert r.diagnostic is not None
    assert r.diagnostic.field == "energy" and r.diagnostic.symbols == ["En"]
    r = _box(symbols=["m"])  # the wall `L` is not declared
    assert r.diagnostic is not None
    assert r.diagnostic.field == "domain" and r.diagnostic.symbols == ["L"]


def test_a_symbolic_wall_elsewhere_than_quantization_is_a_clean_refusal():
    r = run(
        action="tunneling",
        potential="V0",
        domain=["0", "L"],
        mass="m",
        hbar="hbar",
        energy="En",
        symbols=["V0", "L", "m", "En"],
    )
    assert r.status == Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.field == "domain" and r.diagnostic.symbols == ["L"]


def test_value_diagnostics_name_only_the_users_names():
    r = _box(values={"L": "1", "m": "1", "hbar": "1", "q": "2"})
    assert r.diagnostic is not None
    assert r.diagnostic.field == "values" and r.diagnostic.symbols == ["q"]
    r = _box(values={"L": "abc", "m": "1", "hbar": "1"})
    assert r.status == Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.field == "values"
    assert "number_expected" not in r.diagnostic.symbols


def test_an_unordered_or_unsigned_symbolic_wall_is_refused():
    # [L, 0] with L positive is not an interval lo < hi
    r = _box(domain=["L", "0"])
    assert r.status == Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.field == "domain"
