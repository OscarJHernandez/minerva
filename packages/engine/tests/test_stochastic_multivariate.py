"""Finite correlated diffusion references from elementary exact matrix arithmetic."""

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Engine, Limits
from minerva_engine.latexprint import to_latex
from minerva_engine.stochastic_multivariate import (
    LinearStochasticSystemInput,
    _derive,
    _read,
    _t,
    _zero_matrix,
)
from minerva_engine.stochastic_process import StochasticProcessInput, op_stochastic_process

_ZERO = [["0", "0"], ["0", "0"]]


def _run(**overrides: Any) -> dict[str, Any]:
    system = {
        "drift_matrix": _ZERO,
        "noise_covariance": [["2", "1"], ["1", "2"]],
        **overrides,
    }
    return op_stochastic_process({"input": {"action": "multivariate", "linear_system": system}})


def _rows(result: dict[str, Any]) -> dict[str, str]:
    assert result["status"] == "ok", result
    assert all(check["passed"] for check in result["checks"])
    return {row["label"]: row["latex"] for row in result["rows"]}


def test_correlated_brownian_and_gaussian_initial_covariance_through_engine() -> None:
    report = Engine(Limits(timeout_seconds=8)).stochastic_process(
        StochasticProcessInput(
            action="multivariate",
            linear_system=LinearStochasticSystemInput(
                drift_matrix=_ZERO,
                noise_covariance=[["2", "1"], ["1", "2"]],
                initial_covariance=[["1", "-1/2"], ["-1/2", "1"]],
                initial_mean=["1", "-2"],
                drift_offset=["2", "3"],
                evaluation_time="2",
            ),
        )
    )
    assert report.status == "ok", report
    rows = {row.label: row.latex for row in report.rows}
    assert rows["multivariate_transition_covariance"] == to_latex(sp.Matrix([[4, 2], [2, 4]]))
    assert rows["multivariate_marginal_covariance"] == to_latex(
        sp.Matrix([[5, sp.Rational(3, 2)], [sp.Rational(3, 2), 5]])
    )
    assert rows["multivariate_marginal_mean"] == to_latex(sp.Matrix([5, 4]))
    assert "multivariate_marginal_density" in rows
    assert "multivariate_transition_density" in rows
    s_time = sp.Symbol("s", nonnegative=True)
    assert rows["multivariate_two_time_covariance"] == to_latex(
        sp.Matrix(
            [
                [1 + 2 * s_time, s_time - sp.Rational(1, 2)],
                [s_time - sp.Rational(1, 2), 1 + 2 * s_time],
            ]
        )
    )


def test_coupled_ou_gramian_against_explicit_integrals_and_initial_mode() -> None:
    system = _read(
        LinearStochasticSystemInput(
            drift_matrix=[["-1", "1"], ["0", "-1"]],
            noise_covariance=[["2", "1"], ["1", "2"]],
            initial_mean=["1", "2"],
            initial_covariance=[["0", "0"], ["0", "3"]],
        ),
        Limits(),
    )
    law, checks = _derive(system)
    assert all(checks.values())
    t = _t
    f = sp.exp(-t) * sp.Matrix([[1, t], [0, 1]])
    assert _zero_matrix(law.fundamental - f)
    assert _zero_matrix(law.mean - sp.exp(-t) * sp.Matrix([1 + 2 * t, 2]))
    # Explicit primitive of F(u) Q F(u)^T from the nilpotent factor I+uN.
    g = sp.Matrix(
        [
            [2 - (t**2 + 2 * t + 2) * sp.exp(-2 * t), 1 - (t + 1) * sp.exp(-2 * t)],
            [1 - (t + 1) * sp.exp(-2 * t), 1 - sp.exp(-2 * t)],
        ]
    )
    assert _zero_matrix(law.transition_covariance - g)
    assert _zero_matrix(law.covariance - g - 3 * sp.exp(-2 * t) * sp.Matrix([[t**2, t], [t, 1]]))
    # Spurious diagonal-only noise gives a measurably different short-time cross covariance.
    assert law.transition_covariance[0, 1].diff(t).subs(t, 0) == 1


def test_singular_joint_law_keeps_characteristic_and_withholds_density() -> None:
    rows = _rows(_run(noise_covariance=[["1", "-1"], ["-1", "1"]], evaluation_time="1"))
    assert "multivariate_transition_density" not in rows
    assert "multivariate_marginal_density" not in rows
    assert "multivariate_transition_characteristic" in rows
    assert "multivariate_marginal_characteristic" in rows


def test_rank_one_noise_can_produce_a_full_rank_transition_through_drift() -> None:
    rows = _rows(
        _run(
            drift_matrix=[["0", "1"], ["0", "0"]],
            noise_covariance=[["0", "0"], ["0", "1"]],
            initial_mean=["0", "0"],
            evaluation_time="1",
        )
    )
    assert rows["multivariate_transition_covariance"] == to_latex(
        sp.Matrix([[sp.Rational(1, 3), sp.Rational(1, 2)], [sp.Rational(1, 2), 1]])
    )
    assert "multivariate_transition_density" in rows


def test_time_zero_keeps_only_the_full_rank_initial_gaussian_density() -> None:
    rows = _rows(
        _run(
            initial_mean=["1", "2"],
            initial_covariance=[["1", "0"], ["0", "1"]],
            evaluation_time="0",
        )
    )
    assert "multivariate_transition_density" not in rows
    assert "multivariate_marginal_density" in rows
    assert rows["multivariate_transition_covariance"] == to_latex(sp.zeros(2))


@pytest.mark.parametrize(
    ("arguments", "status"),
    [
        ({"noise_covariance": [["1", "2"], ["2", "1"]]}, "conditions_not_satisfied"),
        ({"noise_covariance": [["1", "1"], ["0", "1"]]}, "conditions_not_satisfied"),
        ({"initial_covariance": [["0", "1"], ["1", "0"]]}, "conditions_not_satisfied"),
        ({"evaluation_time": "-1"}, "conditions_not_satisfied"),
        ({"noise_covariance": [["1", "0"]]}, "parse_error"),
        ({"drift_matrix": [["0", "symbol"], ["1", "0"]]}, "unsupported"),
    ],
)
def test_invalid_or_uncontrolled_inputs_return_no_candidates(
    arguments: dict[str, Any], status: str
) -> None:
    result = _run(**arguments)
    assert result["status"] == status
    assert not result["rows"]


def test_multivariate_action_refuses_an_unused_scalar_noise_model() -> None:
    result = op_stochastic_process(
        {
            "input": {
                "action": "multivariate",
                "diffusion": "1",
                "linear_system": {"drift_matrix": _ZERO, "noise_covariance": _ZERO},
            }
        }
    )
    assert result["status"] == "parse_error"
    assert not result["rows"]
