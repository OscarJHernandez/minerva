"""First integrals and Lagrange-multiplier constraints of the `variation` operation.

Expected expressions are written by hand in the package's convention
EL_i = ∂L/∂x_i - D ∂L/∂x_i', so that D H = -Σ x_i' EL_i for H = Σ x_i' p_i - L.
"""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits
from minerva_engine.variational import VariationInput, variation
from minerva_engine.variational.constraints import augment
from minerva_engine.variational.firstvar import first_variation
from minerva_engine.variational.integrals import _candidates, check_first_integral
from minerva_engine.variational.setup import Problem, read_problem


def run(**kw: Any):  # type: ignore[no-untyped-def]
    kw.setdefault("lower", "0")
    kw.setdefault("upper", "1")
    return variation(VariationInput(**kw), budget_limits())


def prob(integrand: str, **kw: Any) -> Problem:
    kw.setdefault("lower", "0")
    kw.setdefault("upper", "1")
    kw.setdefault("functions", ["y"])
    return read_problem(VariationInput(integrand=integrand, **kw), budget_limits())


def same(a: sp.Expr, b: sp.Expr) -> bool:
    return bool(sp.simplify(a - b) == 0)


def sym(p: Problem, name: str) -> sp.Symbol:
    return next(s for s in p.parameters if s.name == name)


BRACH = r"\frac{\sqrt{1+\dot{y}^2}}{\sqrt{y}}"
CATENARY = r"y\sqrt{1+\dot{y}^2}"
KEPLER = r"\frac{m}{2}\cdot\left(\dot{r}^2 + r^2\dot{\theta}^2\right) + \frac{k}{r}"


# -- candidates: closed forms ---------------------------------------------------------------------
def test_brachistochrone_energy_integral() -> None:
    p = prob(BRACH)
    ((kind, _, h),) = _candidates(p)
    y, yd = p.jets.u[0][0], p.jets.u[0][1]
    assert kind == "beltrami"
    assert same(h, -1 / (sp.sqrt(y) * sp.sqrt(1 + yd**2)))


def test_catenary_energy_integral() -> None:
    p = prob(CATENARY)
    ((_, _, h),) = _candidates(p)
    y, yd = p.jets.u[0][0], p.jets.u[0][1]
    assert same(h, -y / sp.sqrt(1 + yd**2))


def test_central_force_energy_and_angular_momentum() -> None:
    p = prob(KEPLER, functions=["r", "theta"])
    found = _candidates(p)
    m, k = sym(p, "m"), sym(p, "k")
    r, rd = p.jets.u[0][0], p.jets.u[0][1]
    thd = p.jets.u[1][1]
    by_kind = {kind: (fn, expr) for kind, fn, expr in found}
    assert same(by_kind["beltrami"][1], m / 2 * (rd**2 + r**2 * thd**2) - k / r)
    fn, momentum = by_kind["cyclic_momentum"]
    assert fn == 1 and same(momentum, m * r**2 * thd)


def test_true_candidates_pass_the_numerical_check() -> None:
    for text, functions in ((BRACH, ["y"]), (CATENARY, ["y"]), (KEPLER, ["r", "theta"])):
        p = prob(text, functions=functions)
        for kind, fn, expr in _candidates(p):
            leg = check_first_integral(p, expr, kind, fn, offset=3.0 if text == BRACH else 0.0)
            assert leg.passed, (text, kind, leg.worst_rel_error)


# -- wrong twins ------------------------------------------------------------------------------------
def test_wrong_energy_candidates_are_rejected() -> None:
    p = prob(CATENARY)
    y, yd = p.jets.u[0][0], p.jets.u[0][1]
    h = -y / sp.sqrt(1 + yd**2)
    assert check_first_integral(p, h, "beltrami").passed
    assert not check_first_integral(p, -h, "beltrami").passed  # sign flipped
    assert not check_first_integral(p, h * (1 + sp.Rational(1, 10**6)), "beltrami").passed
    dropped = yd * (y * yd / sp.sqrt(1 + yd**2))  # y' p without the - L
    assert not check_first_integral(p, dropped, "beltrami").passed
    assert not check_first_integral(p, h + y * sp.Rational(1, 10**6), "beltrami").passed


def test_wrong_momentum_candidates_are_rejected() -> None:
    p = prob(KEPLER, functions=["r", "theta"])
    m, r, thd = sym(p, "m"), p.jets.u[0][0], p.jets.u[1][1]
    good = m * r**2 * thd
    assert check_first_integral(p, good, "cyclic_momentum", 1).passed
    assert not check_first_integral(p, -good, "cyclic_momentum", 1).passed
    assert not check_first_integral(
        p, good * (1 + sp.Rational(1, 10**6)), "cyclic_momentum", 1
    ).passed
    assert not check_first_integral(p, m * r * thd, "cyclic_momentum", 1).passed  # dropped factor
    # r is not cyclic: its "momentum" is not conserved
    assert not check_first_integral(p, m * p.jets.u[0][1], "cyclic_momentum", 0).passed


def test_energy_is_not_conserved_when_the_variable_is_explicit() -> None:
    p = prob(r"\frac{1}{2}\dot{y}^2 + t y")
    y, yd = p.jets.u[0][0], p.jets.u[0][1]
    assert not check_first_integral(p, yd**2 / 2 - p.variable * y, "beltrami").passed


# -- the action -------------------------------------------------------------------------------------
def test_action_reports_verified_integrals_with_both_legs() -> None:
    r = run(integrand=KEPLER, functions=["r", "theta"], action="first_integrals")
    assert r.status == Status.OK
    assert r.first_integrals is not None
    assert {f.kind for f in r.first_integrals} == {"beltrami", "cyclic_momentum"}
    for f in r.first_integrals:
        assert f.numeric.passed and f.numeric.worst_rel_error < f.numeric.tolerance
        assert f.symbolic_zero is True
        assert "every solution" in f.statement and "not along arbitrary paths" in f.statement


def test_brachistochrone_through_the_operation() -> None:
    r = run(integrand=BRACH, functions=["y"], action="first_integrals")
    assert r.status == Status.OK and r.first_integrals is not None
    assert [f.kind for f in r.first_integrals] == ["beltrami"]


def test_higher_order_is_refused_with_a_reason() -> None:
    r = run(integrand=r"\ddot{y}^2", functions=["y"], action="first_integrals")
    assert r.status == Status.UNSUPPORTED and r.reason == "first_integrals_higher_order"
    assert r.first_integrals is None


def test_no_integral_of_the_two_kinds_is_an_answer_not_a_claim() -> None:
    r = run(integrand=r"\frac{1}{2}\dot{y}^2 + t y", functions=["y"], action="first_integrals")
    assert r.status == Status.OK and r.first_integrals == []
    assert "none of the two kinds searched" in r.message
    assert "does not say that no first integral exists" in r.message


# -- integral constraints -------------------------------------------------------------------------
def augmented(data: VariationInput) -> tuple[Problem, Any]:
    new, report, _ = augment(data, budget_limits())
    return read_problem(new, budget_limits()), report


def test_isoperimetric_augmented_equation() -> None:
    data = VariationInput(
        integrand="y",
        functions=["y"],
        lower="0",
        upper="1",
        action="first",
        integral_constraints=[
            {"integrand": r"\sqrt{1+\dot{y}^2}", "multiplier": "lambda", "value": "2"}
        ],
    )
    p, report = augmented(data)
    lam = sym(p, "lambda")
    yd, ydd = p.jets.u[0][1], p.jets.u[0][2]
    el = first_variation(p).euler[0]
    expected = 1 - lam * ydd / (1 + yd**2) ** sp.Rational(3, 2)
    assert same(el, expected)
    assert not same(el, 1 + lam * ydd / (1 + yd**2) ** sp.Rational(3, 2))  # sign error on lambda
    assert not report.normality_checked
    text = " ".join(report.statements)
    assert "necessary" in text and "normality" in text.lower() and "not solved for" in text
    assert "not used in any computation" in text  # the prescribed value 2 is only recorded
    assert report.constraints[0].value == "2"


def test_isoperimetric_through_the_operation_is_verified_on_the_augmented_action() -> None:
    r = run(
        integrand="y",
        functions=["y"],
        action="first",
        integral_constraints=[{"integrand": r"\sqrt{1+\dot{y}^2}", "multiplier": "lambda"}],
    )
    assert r.status == Status.OK and r.first is not None and r.constraints is not None
    assert r.first.checks.deciding == "passed"
    assert r"\lambda" in r.constraints.augmented_latex
    assert r.constraints.constraints[0].kind == "integral"


def test_catenary_with_length_constraint() -> None:
    data = VariationInput(
        integrand=CATENARY,
        functions=["y"],
        lower="0",
        upper="1",
        integral_constraints=[{"integrand": r"\sqrt{1+\dot{y}^2}", "multiplier": "mu"}],
    )
    p, _ = augmented(data)
    mu, y = sym(p, "mu"), p.jets.u[0][0]
    yd, ydd = p.jets.u[0][1], p.jets.u[0][2]
    el = first_variation(p).euler[0]
    expected = 1 / sp.sqrt(1 + yd**2) - (y + mu) * ydd / (1 + yd**2) ** sp.Rational(3, 2)
    assert same(el, expected)
    assert not same(el, 1 / sp.sqrt(1 + yd**2) - (y - mu) * ydd / (1 + yd**2) ** sp.Rational(3, 2))


def test_first_integral_of_the_augmented_catenary() -> None:
    r = run(
        integrand=CATENARY,
        functions=["y"],
        action="first_integrals",
        integral_constraints=[{"integrand": r"\sqrt{1+\dot{y}^2}", "multiplier": "mu"}],
    )
    assert r.status == Status.OK and r.first_integrals
    assert r.first_integrals[0].kind == "beltrami"
    assert r.constraints is not None and "mu" in r.constraints.augmented_latex


# -- pointwise constraints ----------------------------------------------------------------------
PENDULUM = dict(
    integrand=r"\frac{1}{2}\cdot\left(\dot{x}^2 + \dot{y}^2\right) - g y",
    functions=["x", "y"],
    pointwise_constraints=[{"expression": "x^2 + y^2 - l^2", "multiplier": "mu"}],
)


def test_pendulum_in_cartesian_coordinates() -> None:
    p, report = augmented(VariationInput(lower="0", upper="1", **PENDULUM))
    x, y, mu = p.jets.u[0][0], p.jets.u[1][0], p.jets.u[2][0]
    g, ell = sym(p, "g"), sym(p, "l")
    xdd, ydd = p.jets.u[0][2], p.jets.u[1][2]
    el = first_variation(p).euler
    assert same(el[0], 2 * mu * x - xdd)
    assert same(el[1], 2 * mu * y - g - ydd)
    assert same(el[2], x**2 + y**2 - ell**2)  # the constraint itself
    assert not same(el[0], -2 * mu * x - xdd)  # sign error on the multiplier
    assert report.constraints[0].kind == "pointwise"
    assert len(report.constraint_equations_latex) == 1


def test_pendulum_first_variation_is_verified_numerically() -> None:
    r = run(action="first", **PENDULUM)
    assert r.status == Status.OK and r.first is not None
    assert r.first.checks.deciding == "passed"
    assert len(r.first.equations) == 3


def test_pendulum_energy_integral_with_the_multiplier_function() -> None:
    r = run(action="first_integrals", **PENDULUM)
    assert r.status == Status.OK and r.first_integrals
    h = r.first_integrals[0]
    assert h.kind == "beltrami" and h.numeric.passed and h.symbolic_zero is True


def test_nonholonomic_constraint_is_refused() -> None:
    r = run(
        integrand=r"\frac{1}{2}\cdot\left(\dot{x}^2 + \dot{y}^2\right)",
        functions=["x", "y"],
        action="first",
        pointwise_constraints=[{"expression": r"\dot{x} - y", "multiplier": "mu"}],
    )
    assert r.status == Status.UNSUPPORTED and r.reason == "nonholonomic_constraint_unsupported"


@pytest.mark.parametrize("name", ["y", "t", "g", "m"])
def test_multiplier_names_may_not_clash(name: str) -> None:
    r = run(
        integrand=r"\frac{m}{2}\dot{y}^2 - g y",
        functions=["y"],
        action="first",
        integral_constraints=[{"integrand": "y", "multiplier": name}],
    )
    assert r.status == Status.PARSE_ERROR and r.reason == "multiplier_name_clash"


def test_multiplier_clash_with_a_symbol_of_the_constraint() -> None:
    r = run(
        integrand=r"\frac{1}{2}\dot{y}^2",
        functions=["y"],
        action="first",
        integral_constraints=[{"integrand": "c y", "multiplier": "c"}],
    )
    assert r.reason == "multiplier_name_clash"


def test_numerical_actions_are_not_offered_with_constraints() -> None:
    r = run(
        integrand=r"\frac{1}{2}\dot{y}^2",
        functions=["y"],
        action="solve",
        integral_constraints=[{"integrand": "y", "multiplier": "lambda"}],
    )
    assert r.status == Status.UNSUPPORTED and r.reason == "constraints_unsupported_for_action"


def test_analyze_reports_the_constraints() -> None:
    r = run(
        integrand="y",
        functions=["y"],
        action="analyze",
        integral_constraints=[{"integrand": r"\sqrt{1+\dot{y}^2}", "multiplier": "lambda"}],
    )
    assert r.status == Status.OK and r.constraints is not None
    assert r.analysis is not None and r.analysis.highest_order == 1


def test_without_constraints_nothing_changes() -> None:
    r = run(integrand=r"\frac{1}{2}\dot{y}^2", functions=["y"], action="first")
    assert r.status == Status.OK and r.constraints is None and r.first_integrals is None
