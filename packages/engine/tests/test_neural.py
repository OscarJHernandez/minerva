"""Neural-network arithmetic on explicit numbers: hand-computed answers, refusals, wrong twins."""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import neural as nn


def run(**kwargs: Any) -> nn.NeuralNetworkResult:
    return nn.neural_network(nn.NeuralNetworkInput(**kwargs))


def rows(result: nn.NeuralNetworkResult) -> dict[str, str]:
    return {row.label: row.latex for row in result.rows}


def find(result: nn.NeuralNetworkResult, start: str) -> str:
    for label, value in rows(result).items():
        if label.startswith(start):
            return value
    raise AssertionError(f"no row starting with {start!r}: {list(rows(result))}")


def ok(result: nn.NeuralNetworkResult) -> nn.NeuralNetworkResult:
    assert result.status is Status.OK, (result.reason, result.message)
    assert result.checks and all(c.passed for c in result.checks)
    return result


def not_verified(result: nn.NeuralNetworkResult) -> None:
    assert result.status is Status.NOT_VERIFIED
    assert result.reason == "verification_failed"
    assert not result.rows


def matrix_latex(entries: list[list[str]]) -> str:
    return sp.latex(sp.Matrix([[sp.Rational(v) for v in r] for r in entries]))


L1 = {"weights": [["1", "-1"], ["2", "1"]], "biases": ["0", "1/2"], "activation": "relu"}
L2 = {"weights": [["1", "2"]], "biases": ["-1"], "activation": "identity"}
FB = {
    "action": "forward_backward",
    "layers": [L1, L2],
    "x": ["1", "2"],
    "y": ["1"],
    "loss": "mse",
    "mse_scale": "half_sum",
}


def test_forward_backward_hand_example() -> None:
    result = ok(run(**FB))
    # z1 = (1 - 2 + 0, 2 + 2 + 1/2) = (-1, 9/2), a1 = (0, 9/2), z2 = 9 - 1 = 8, loss = 49/2.
    # dz2 = 7, dW2 = 7 (0, 9/2) = (0, 63/2), da1 = 7 (1, 2), dz1 = (0, 14), dW1 = (0, 14) x^T.
    assert find(result, "Loss") == "\\frac{49}{2}"
    assert find(result, "dL/dW1") == matrix_latex([["0", "0"], ["14", "28"]])
    assert find(result, "dL/dW2") == matrix_latex([["0", "63/2"]])
    assert find(result, "dL/db2") == "\\left[\\begin{matrix}7\\end{matrix}\\right]"


def test_mse_scaling_is_the_users_choice() -> None:
    result = run(**{k: v for k, v in FB.items() if k != "mse_scale"})
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"


def test_relu_at_zero_needs_a_convention() -> None:
    kink = dict(FB, x=["1", "1"])
    # z1 = (0, 7/2): the first pre-activation is exactly 0
    refused = run(**kink)
    assert refused.status is Status.CONDITIONS_NOT_SATISFIED
    assert refused.reason == "convention_missing"
    result = ok(run(**kink, relu_at_zero="0"))
    assert find(result, "Loss") == "\\frac{25}{2}"


def test_cross_entropy_needs_a_softmax_or_sigmoid_output() -> None:
    result = run(**dict(FB, loss="cross_entropy"))
    assert result.status is not Status.OK
    assert not result.rows


def test_softmax_output_gradient_is_p_minus_y() -> None:
    result = ok(
        run(
            action="forward_backward",
            layers=[
                {"weights": [["1", "1"], ["1", "-1"]], "biases": ["0", "0"], "activation": "tanh"},
                {
                    "weights": [["1", "0"], ["0", "1"]],
                    "biases": ["0", "0"],
                    "activation": "softmax",
                },
            ],
            x=["1/2", "1"],
            y=["1", "0"],
            loss="cross_entropy",
        )
    )
    # With an identity second layer the gradient at its biases is p - y, and p sums to 1.
    assert find(result, "dL/db2").startswith("\\left[\\begin{matrix}-0.2030620197")


def test_forward_backward_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    real = nn._mp_forward_loss

    def wrong(*args: Any, **kwargs: Any) -> Any:
        return real(*args, **kwargs) * (1 + 1e-6)

    monkeypatch.setattr(nn, "_mp_forward_loss", wrong)
    not_verified(run(**FB))


# --- optimisers ---------------------------------------------------------------------------------

QUAD = {
    "theta0": ["1", "1"],
    "quad_matrix": [["2", "0"], ["0", "1"]],
    "quad_vector": ["0", "0"],
    "steps": 3,
    "learning_rate": "1/10",
}


def test_momentum_steps_are_exact_rationals() -> None:
    result = ok(run(action="optimiser_steps", optimiser="momentum", momentum="1/2", **QUAD))
    # v1 = g = (2, 1), theta1 = (1 - 1/5, 1 - 1/10) = (4/5, 9/10)
    # g2 = (8/5, 9/10), v2 = g2 + v1/2 = (13/5, 7/5)... theta2 = theta1 - v2/10 = (27/50, 19/25)
    assert any("\\frac{27}{50}" in r.latex and "\\frac{19}{25}" in r.latex for r in result.rows)


def test_nesterov_differs_from_momentum() -> None:
    plain = run(action="optimiser_steps", optimiser="momentum", momentum="1/2", **QUAD)
    look = ok(run(action="optimiser_steps", optimiser="nesterov", momentum="1/2", **QUAD))
    assert [r.latex for r in plain.rows] != [r.latex for r in look.rows]
    assert any("\\frac{14}{25}" in r.latex for r in look.rows)


def test_plain_sgd_step() -> None:
    result = ok(run(action="optimiser_steps", optimiser="sgd", **QUAD))
    # theta1 = (1 - 2/10, 1 - 1/10) = (4/5, 9/10)
    assert any("\\frac{4}{5}" in r.latex and "\\frac{9}{10}" in r.latex for r in result.rows)


def test_adam_first_step_moves_by_the_learning_rate() -> None:
    result = ok(
        run(
            action="optimiser_steps",
            optimiser="adam",
            theta0=["1"],
            gradients=[["1"], ["1"], ["1"]],
            learning_rate="1/10",
            beta1="9/10",
            beta2="999/1000",
            epsilon="1/100000000",
        )
    )
    # m_hat = v_hat^(1/2) = 1, so step 1 moves theta by lr / (1 + eps) = 0.0999999990...
    assert any("0.90000000099999999" in r.latex for r in result.rows)


def test_optimiser_needs_a_learning_rate_and_hyperparameters() -> None:
    no_rate = {k: v for k, v in QUAD.items() if k != "learning_rate"}
    assert run(action="optimiser_steps", optimiser="sgd", **no_rate).reason == "convention_missing"
    assert run(action="optimiser_steps", optimiser="adam", **QUAD).reason == "convention_missing"


def test_optimiser_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = nn._trajectory

    def wrong(*args: Any, **kwargs: Any) -> Any:
        run_ = original(*args, **kwargs)
        theta, extra = run_[-1]
        theta = list(theta)
        theta[0] = theta[0] + type(theta[0])(1) / 1_000_000
        return [*run_[:-1], (theta, extra)]

    monkeypatch.setattr(nn, "_trajectory", wrong)
    not_verified(run(action="optimiser_steps", optimiser="momentum", momentum="1/2", **QUAD))


# --- initialisation -----------------------------------------------------------------------------


def test_xavier_and_he_variances() -> None:
    result = ok(run(action="init_variance", fan_in=100, fan_out=50, depth=10))
    assert find(result, "Xavier / Glorot variance") == "\\frac{1}{75}"
    assert find(result, "He variance") == "\\frac{1}{50}"
    assert find(result, "Xavier uniform limit") == "\\frac{1}{5}"
    assert find(result, "Forward factor per layer n Var(w) for Xavier") == "\\frac{4}{3}"


def test_init_variance_needs_fans() -> None:
    result = run(action="init_variance", fan_in=100)
    assert result.status is not Status.OK


# --- softmax cross-entropy ----------------------------------------------------------------------


def test_softmax_cross_entropy_gradient() -> None:
    result = ok(run(action="softmax_ce", logits=["1", "2", "3"], target=["0", "0", "1"]))
    # lse = 3 + ln(1 + e^-1 + e^-2) = 3.4076..., CE = lse - 3 = 0.4076059644
    assert find(result, "Cross-entropy").startswith("0.40760596444")
    assert "-0.33475904422" in find(result, "Gradient dCE/dz")


def test_softmax_cross_entropy_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = nn._zero_exp

    def wrong(name: str, expr: sp.Basic) -> Any:
        return original(name, expr + sp.Rational(1, 1_000_000))

    monkeypatch.setattr(nn, "_zero_exp", wrong)
    not_verified(run(action="softmax_ce", logits=["1", "2", "3"], target=["0", "0", "1"]))


# --- normalisation ------------------------------------------------------------------------------

BATCH = [["1", "2"], ["3", "6"], ["5", "1"]]


def test_batchnorm_output_and_gradients() -> None:
    result = ok(
        run(
            action="batchnorm",
            batch=BATCH,
            epsilon="1/10",
            upstream=[["1", "0"], ["0", "1"], ["2", "1"]],
            gamma=["2", "1"],
            beta=["0", "1"],
        )
    )
    # column 1: mean 3, variance 8/3, x_hat = (x - 3) / sqrt(8/3 + 1/10); beta gradient sums upstream.
    assert find(result, "dL/dbeta") == "\\left[\\begin{matrix}3\\\\2\\end{matrix}\\right]"
    assert find(result, "Normalised x_hat").count("1.2024072240843") >= 1


def test_layernorm_groups_are_rows() -> None:
    result = ok(
        run(
            action="layernorm",
            batch=[["1", "2", "3"], ["3", "6", "1"]],
            epsilon="1/10",
            upstream=[["1", "0", "2"], ["0", "1", "1"]],
        )
    )
    assert "Layer normalisation" in result.message


def test_normalisation_needs_epsilon() -> None:
    result = run(action="batchnorm", batch=BATCH, upstream=[["1", "0"], ["0", "1"], ["2", "1"]])
    assert result.status is Status.CONDITIONS_NOT_SATISFIED
    assert result.reason == "convention_missing"


def test_normalisation_wrong_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    original = nn._norm_backward

    def wrong(xhat: Any, stds: Any, dxhat: Any) -> Any:
        out = original(xhat, stds, dxhat)
        out[0][0] = out[0][0] + sp.Rational(1, 1_000_000)
        return out

    monkeypatch.setattr(nn, "_norm_backward", wrong)
    not_verified(
        run(
            action="batchnorm",
            batch=BATCH,
            epsilon="1/10",
            upstream=[["1", "0"], ["0", "1"], ["2", "1"]],
        )
    )
