"""Independent exact references and refusal cases for scalar diffusion workflows."""

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Engine, Limits
from minerva_engine.stochastic_process import (
    StochasticProcessInput,
    _Coefficients,
    _construct,
    _moment_checks,
    _s,
    _source_functional,
    _t,
    op_stochastic_process,
)
from sympy.core.expr import Expr


def _report(**kwargs: Any) -> dict[str, Any]:
    return op_stochastic_process({"input": kwargs})


def _rows(report: dict[str, Any]) -> dict[str, str]:
    assert report["status"] == "ok", report
    assert all(check["passed"] for check in report["checks"])
    return {row["label"]: row["latex"] for row in report["rows"]}


def _exact(expression: Expr) -> None:
    assert sp.simplify(expression) == 0


def test_drifted_brownian_through_engine_sandbox() -> None:
    report = Engine(Limits(timeout_seconds=8)).stochastic_process(
        StochasticProcessInput(diffusion="2", drift_offset="3", initial_value="1")
    )
    assert report.status == "ok", report
    rows = {row.label: row.latex for row in report.rows}
    assert rows["mean"] == "3 t + 1"
    assert rows["variance"] == "4 t"
    assert rows["covariance"] == r"4 \min\left(s, t\right)"
    conditions = {row.label: row.condition for row in report.rows}
    assert conditions["transition_density"] == "V(s,t) > 0"
    assert conditions["transition_point_mass"] == "V(s,t) = 0"


def test_ou_two_time_covariance_against_independent_reference() -> None:
    k = sp.Symbol("k", positive=True)
    ref_initial = sp.Integer(3)
    law = _construct(_Coefficients(-k, 2 * k, sp.Integer(2), ref_initial))
    _exact(law.mean(_t) - (2 + sp.exp(-k * _t)))
    _exact(law.variance(_t) - 2 * (1 - sp.exp(-2 * k * _t)) / k)
    gap = sp.Symbol("h", nonnegative=True)
    reference = 2 * (sp.exp(-k * sp.Abs(_s - _t)) - sp.exp(-k * (_t + _s))) / k
    _exact((law.covariance(_s, _t) - reference).subs(_t, _s + gap))
    _exact((law.covariance(_s, _t) - reference).subs(_s, _t + gap))
    _exact(law.covariance(_s, _t).subs(_s, 0))
    assert (
        _rows(
            _report(
                diffusion="2", drift_linear="-k", initial_value="0", parameters={"k": "positive"}
            )
        )["mean"]
        == "0"
    )


def test_unknown_sign_of_linear_coefficient_keeps_the_exact_integral() -> None:
    rows = _rows(_report(diffusion="1", drift_linear="-k", parameters={"k": "real"}))
    assert r"\int" in rows["variance"]  # valid at k = 0 without choosing a Piecewise branch


def test_variance_and_source_are_correct_for_nonconstant_noise() -> None:
    law = _construct(_Coefficients(sp.S.Zero, sp.S.Zero, _t, sp.S.Zero))
    _exact(law.variance(_t) - _t**3 / 3)
    _exact(law.covariance(_t, _s) - sp.Min(_s, _t) ** 3 / 3)
    source, checks = _source_functional(law)
    assert all(checks.values())
    horizon = sp.Symbol("T", nonnegative=True)
    strength = sp.Symbol("j", real=True)
    constant_source = source.replace(
        lambda node: node.is_Function and node.func.__name__ == "J",
        lambda _: strength,
    ).doit()
    # For sigma(u)=u and constant J, the effective noise kernel is j*u*(T-u).
    _exact(constant_source - sp.exp(-(strength**2) * horizon**5 / 60))


def test_declared_forcing_keeps_a_definite_integral_and_validates_regular_kernel() -> None:
    result = _report(
        drift_linear="-k",
        drift_offset="f(clock)",
        diffusion="2",
        time="clock",
        time_functions=["f"],
        parameters={"k": "positive"},
    )
    rows = _rows(result)
    assert r"\int\limits_{0}^{t}" in rows["mean"]
    assert r"f\left(r\right)" in rows["mean"]
    checks = {item["name"]: item["passed"] for item in result["checks"]}
    assert checks["transition_mean_ode"]
    assert checks["fokker_planck_residual"]
    assert checks["gaussian_normalization"]
    assert checks["source_response_adjoint_ode"]
    assert rows["transition_density"]


def test_zero_noise_has_a_point_mass_instead_of_dividing_by_zero() -> None:
    rows = _rows(_report(diffusion="0", drift_linear="t", initial_value="2"))
    assert rows["variance"] == "0"
    assert "marginal_density" not in rows
    assert "transition_density" not in rows
    assert r"\operatorname{DiracDelta}" in rows["transition_point_mass"]


def test_joint_characteristic_supports_singular_time_zero_and_repeated_times() -> None:
    rows = _rows(
        _report(
            diffusion="2",
            drift_offset="3",
            initial_value="1",
            action="characteristic",
            sample_times=["0", "1", "1"],
            source_weights=["2", "1", "2"],
        )
    )
    assert rows["projected_mean"] == "14"
    assert rows["projected_variance"] == "36"
    assert rows["joint_characteristic"] == r"\mathrm{e}^{-18 + 14 \mathrm{i}}"


def test_verifier_rejects_wrong_drift_and_variance_with_correct_initial_values() -> None:
    coefficients = _Coefficients(sp.S.Zero, sp.S.One, sp.S.One, sp.S.Zero)
    checks = _moment_checks(coefficients, 2 * _t, 3 * _t, sp.S.Zero, sp.S.Zero)
    assert checks == {
        "mean_ode": False,
        "variance_ode": False,
        "initial_mean": True,
        "initial_variance": True,
    }


@pytest.mark.parametrize(
    ("arguments", "status"),
    [
        ({"diffusion": "X"}, "unsupported"),
        ({"diffusion": "X", "calculus": "stratonovich"}, "unsupported"),
        ({"diffusion": "1", "noise": "levy"}, "unsupported"),
        ({"diffusion": "1", "noise": "multivariate_brownian"}, "unsupported"),
        ({"diffusion": "1", "initial_law": "normal(0,1)"}, "unsupported"),
        ({"diffusion": "1", "drift_offset": "f(t)"}, "parse_error"),
        ({"diffusion": "f(t)", "time_functions": ["f"]}, "parse_error"),
        ({"diffusion": "1", "drift_offset": "f(t+1)", "time_functions": ["f"]}, "parse_error"),
        ({"diffusion": "1/(1-t)"}, "conditions_not_satisfied"),
        ({"diffusion": "t/t"}, "conditions_not_satisfied"),
        ({"diffusion": "1", "initial_value": "t"}, "unsupported"),
        (
            {
                "diffusion": "1",
                "action": "characteristic",
                "sample_times": ["-1"],
                "source_weights": ["1"],
            },
            "conditions_not_satisfied",
        ),
        (
            {
                "diffusion": "1",
                "action": "characteristic",
                "sample_times": ["1"],
                "source_weights": [],
            },
            "parse_error",
        ),
        ({"diffusion": "__import__('os').system('x')"}, "parse_error"),
    ],
)
def test_refusals_do_not_return_unverified_rows(arguments: dict[str, Any], status: str) -> None:
    outcome = _report(**arguments)
    assert outcome["status"] == status
    assert outcome["rows"] == []


@pytest.mark.parametrize("convention", ["ito", "stratonovich"])
def test_geometric_brownian_generator_respects_stochastic_convention(convention: str) -> None:
    result = _report(
        action="generator",
        drift="mu*y",
        diffusion="sigma*y",
        state="y",
        state_domain="positive",
        calculus=convention,
        parameters={"mu": "real", "sigma": "positive"},
    )
    rows = _rows(result)
    assert rows["ito_drift"] == (
        r"\mu x" if convention == "ito" else r"\mu x + \frac{\sigma^{2} x}{2}"
    )
    checks = {item["name"]: item["passed"] for item in result["checks"]}
    assert checks["adjoint_green_identity"]
    assert checks["forward_continuity_identity"]
    if convention == "stratonovich":
        assert checks["stratonovich_forward_equivalence"]
    assert "transition_density" not in rows


def test_ou_generator_has_identical_drift_in_both_conventions() -> None:
    common = {
        "action": "generator",
        "drift": "-k*x",
        "diffusion": "s0",
        "parameters": {"k": "positive", "s0": "positive"},
    }
    ito = _rows(_report(**common, calculus="ito"))
    stratonovich = _rows(_report(**common, calculus="stratonovich"))
    assert ito == stratonovich
    assert ito["ito_drift"] == "- k x"


def test_generator_does_not_infer_a_convention_or_discard_path_inputs() -> None:
    common = {"action": "generator", "drift": "0", "diffusion": "x"}
    assert _report(**common)["status"] == "parse_error"
    assert _report(**common, calculus="ito", initial_value="2")["status"] == "parse_error"


def test_unspecified_initial_condition_is_a_symbolic_conditional_law() -> None:
    result = _report(diffusion="2", drift_offset="3")
    rows = _rows(result)
    assert rows["mean"] == "3 t + x_{0}"
    assert any("X(0) = x_0" in condition for condition in result["conditions"])


def test_named_initial_value_survives_arbitrary_forcing_without_fake_zero():
    result = _report(
        diffusion="eps",
        parameters={"eps": "positive"},
        initial_value="x0",
        drift_offset="f(t)",
        time_functions=["f"],
    )
    assert result["status"] == "ok"
    assert "x_{0}" in _rows(result)["mean"]
    assert _report(diffusion="1", initial_value="t")["status"] != "ok"


def test_real_source_full_moment_and_markov_path_density():
    result = _report(diffusion="2", initial_value="3", source_convention="moment")
    assert result["status"] == "ok"
    rows = _rows(result)
    assert rows["full_two_time_moment"] == r"4 \min\left(s, t\right) + 9"
    assert r"\prod" in rows["conditional_joint_density_on_a_time_grid"]
    assert "i " not in rows["gaussian_source_functional"]
    assert any("E[exp(integral" in c for c in result["conditions"])
