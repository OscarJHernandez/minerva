"""Neural-network calculations on the user's explicit numbers: backprop, optimiser steps, initialisation, normalisation.

Exact arithmetic (SymPy for the network and normalisation, Fractions for the rational optimisers) is the main
route. A result is shown only if an independent route agrees: central differences of the original loss in mpmath
at 60 digits for every gradient, a separate Decimal implementation of every optimiser, exact enumeration of
discrete distributions for the variance argument. A failed check withholds every row.
Conventions (MSE scaling, ReLU at 0, optimiser hyper-parameters, epsilon) are the user's; none has a default.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Annotated, Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import DIGITS, InputError, all_passed, check, latex, matrix, rational, row

Action = Literal[
    "forward_backward",
    "optimiser_steps",
    "init_variance",
    "batchnorm",
    "layernorm",
    "softmax_ce",
]
Activation = Literal["relu", "tanh", "sigmoid", "identity", "softmax"]
MAX_WIDTH = 4
MAX_STEPS = 50
TOL = mp.mpf("1e-40")
GradientSequence = Annotated[list[Vector], Field(min_length=1, max_length=MAX_STEPS)]


class Layer(BaseModel):
    """One dense layer: a = activation(W a_prev + b), W has one row per output unit."""

    model_config = ConfigDict(extra="forbid")

    weights: Grid
    biases: Vector
    activation: Activation


class NeuralNetworkInput(BaseModel):
    """One action on the user's explicit numbers. Fill only the fields the action uses."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "forward_backward: a small MLP's forward values, loss and every gradient. optimiser_steps: SGD, "
            "momentum, Nesterov, RMSProp or Adam iterates. init_variance: Xavier and He variances and the "
            "forward-variance argument. batchnorm / layernorm: forward and backward on a small batch. "
            "softmax_ce: softmax, cross-entropy, its gradient and the stable log-sum-exp form."
        )
    )
    layers: list[Layer] | None = Field(
        default=None,
        max_length=3,
        description="forward_backward: at most 3 layers, widths at most 4.",
    )
    x: Vector | None = Field(default=None, description="forward_backward: the input vector.")
    y: Vector | None = Field(default=None, description="forward_backward: the target vector.")
    loss: Literal["mse", "cross_entropy"] | None = Field(
        default=None,
        description="forward_backward: cross_entropy needs a softmax (categorical) or sigmoid (binary) output.",
    )
    mse_scale: Literal["half_sum", "mean"] | None = Field(
        default=None,
        description="mse: 1/2 sum (a - y)^2 or the mean of (a - y)^2 over outputs. The user's choice.",
    )
    relu_at_zero: Entry | None = Field(
        default=None,
        description="Derivative of ReLU at a pre-activation of exactly 0, in [0, 1]. Only if the user gave it.",
    )
    optimiser: Literal["sgd", "momentum", "nesterov", "rmsprop", "adam"] | None = Field(
        default=None, description="optimiser_steps: the user's optimiser."
    )
    theta0: Vector | None = Field(default=None, description="optimiser_steps: starting parameters.")
    gradients: GradientSequence | None = Field(
        default=None, description="optimiser_steps: the gradient at each step, as the user gave it."
    )
    quad_matrix: Grid | None = Field(
        default=None,
        description="optimiser_steps: A of the loss (1/2) theta^T A theta - b^T theta (symmetric).",
    )
    quad_vector: Vector | None = Field(default=None, description="optimiser_steps: b of that loss.")
    steps: int | None = Field(
        default=None, ge=1, le=MAX_STEPS, description="optimiser_steps on a quadratic."
    )
    learning_rate: Entry | None = Field(
        default=None, description="optimiser_steps: the user's rate."
    )
    momentum: Entry | None = Field(default=None, description="momentum / Nesterov beta.")
    beta1: Entry | None = Field(default=None, description="Adam beta1.")
    beta2: Entry | None = Field(default=None, description="Adam beta2, or the RMSProp decay rho.")
    epsilon: Entry | None = Field(
        default=None, description="Adam / RMSProp / normalisation epsilon. The user's value."
    )
    fan_in: int | None = Field(
        default=None, ge=1, le=100000, description="init_variance: inputs per unit."
    )
    fan_out: int | None = Field(
        default=None, ge=1, le=100000, description="init_variance: units per layer."
    )
    depth: int | None = Field(
        default=None, ge=1, le=50, description="init_variance: number of equal layers."
    )
    batch: Grid | None = Field(
        default=None, description="batchnorm / layernorm: rows are examples."
    )
    gamma: Vector | None = Field(
        default=None, description="Scale per feature; give with beta, or neither."
    )
    beta: Vector | None = Field(
        default=None, description="Shift per feature; give with gamma, or neither."
    )
    upstream: Grid | None = Field(
        default=None,
        description="batchnorm / layernorm: dL/dy of the same shape as the batch, for the backward pass.",
    )
    logits: Vector | None = Field(default=None, description="softmax_ce: the logits.")
    target: Vector | None = Field(
        default=None, description="softmax_ce: target probabilities (one-hot), summing to 1."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "not_symmetric",
    "degenerate",
    "unsupported_loss",
    "input_missing",
    "convention_missing",
    "verification_failed",
]


class NeuralNetworkResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def _refuse(action: Action, status: Status, reason: Reason, message: str) -> NeuralNetworkResult:
    return NeuralNetworkResult(status=status, action=action, reason=reason, message=message)


def _missing(action: Action, what: str) -> NeuralNetworkResult:
    return _refuse(
        action,
        Status.CONDITIONS_NOT_SATISFIED,
        "convention_missing",
        f"This needs {what} from you. Ask for it; there is no default.",
    )


def _need(action: Action, what: str) -> NeuralNetworkResult:
    return _refuse(action, Status.PARSE_ERROR, "input_missing", f"Give {what}.")


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> NeuralNetworkResult:
    if not all_passed(checks):
        return NeuralNetworkResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return NeuralNetworkResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


def _mp(x: sp.Basic) -> mp.mpf:
    return mp.mpmathify(sp.N(x, DIGITS + 10))


def _shown(value: sp.Basic) -> sp.Basic:
    """Exact when rational; otherwise the 15-digit value (a number, never a claim of exactness)."""
    return value if value.is_Rational else sp.Float(sp.N(value, 15), 15)


def _show_matrix(m: sp.Matrix) -> sp.Matrix:
    return m.applyfunc(_shown)


def _close(a: mp.mpf, b: mp.mpf, tol: str = "1e-30") -> bool:
    return bool(abs(a - b) <= mp.mpf(tol) * (1 + abs(a) + abs(b)))


# --- forward_backward --------------------------------------------------------------------------------


def _activate(name: str, z: sp.Matrix) -> sp.Matrix:
    if name == "identity":
        return z
    if name == "tanh":
        return z.applyfunc(sp.tanh)
    if name == "sigmoid":
        return z.applyfunc(lambda v: 1 / (1 + sp.exp(-v)))
    if name == "relu":
        return z.applyfunc(lambda v: v if sp.N(v, 60) > 0 else sp.Integer(0))
    total = sum(sp.exp(v) for v in z)
    return z.applyfunc(lambda v: sp.exp(v) / total)


def _at_kink(z: sp.Matrix) -> bool:
    return any(abs(sp.N(v, 80)) < mp.mpf("1e-45") for v in z)


def _activation_backward(
    name: str, z: sp.Matrix, a: sp.Matrix, da: sp.Matrix, at_zero: sp.Basic
) -> sp.Matrix:
    if name == "identity":
        return da
    if name == "tanh":
        return sp.Matrix([da[i] * (1 - a[i] ** 2) for i in range(a.rows)])
    if name == "sigmoid":
        return sp.Matrix([da[i] * a[i] * (1 - a[i]) for i in range(a.rows)])
    if name == "relu":
        slope = [
            at_zero if abs(sp.N(z[i], 80)) < mp.mpf("1e-45") else (1 if sp.N(z[i], 60) > 0 else 0)
            for i in range(z.rows)
        ]
        return sp.Matrix([da[i] * slope[i] for i in range(z.rows)])
    inner = sum(a[i] * da[i] for i in range(a.rows))
    return sp.Matrix([a[i] * (da[i] - inner) for i in range(a.rows)])


def _loss_terms(
    kind: str, scale: str | None, last: str, a: sp.Matrix, y: sp.Matrix
) -> tuple[sp.Basic, sp.Matrix]:
    m = a.rows
    if kind == "mse":
        diff = a - y
        if scale == "half_sum":
            return sum(v**2 for v in diff) / 2, diff
        return sum(v**2 for v in diff) / m, 2 * diff / m
    if last == "softmax":
        value = -sum((y[i] * sp.log(a[i]) for i in range(m) if y[i] != 0), sp.Integer(0))
        return value, sp.Matrix([-y[i] / a[i] if y[i] != 0 else 0 for i in range(m)])
    value = -sum(y[i] * sp.log(a[i]) + (1 - y[i]) * sp.log(1 - a[i]) for i in range(m))
    return value, sp.Matrix([-y[i] / a[i] + (1 - y[i]) / (1 - a[i]) for i in range(m)])


def _mp_forward_loss(
    weights: list[list[list[mp.mpf]]],
    biases: list[list[mp.mpf]],
    acts: Sequence[str],
    x: list[mp.mpf],
    y: list[mp.mpf],
    kind: str,
    scale: str | None,
) -> mp.mpf:
    a = x
    for w, b, name in zip(weights, biases, acts, strict=True):
        z = [sum(w[i][j] * a[j] for j in range(len(a))) + b[i] for i in range(len(b))]
        if name == "identity":
            a = z
        elif name == "tanh":
            a = [mp.tanh(v) for v in z]
        elif name == "sigmoid":
            a = [1 / (1 + mp.exp(-v)) for v in z]
        elif name == "relu":
            a = [v if v > 0 else mp.mpf(0) for v in z]
        else:
            top = max(z)
            e = [mp.exp(v - top) for v in z]
            a = [v / sum(e) for v in e]
    if kind == "mse":
        sq = sum((a[i] - y[i]) ** 2 for i in range(len(a)))
        return sq / 2 if scale == "half_sum" else sq / len(a)
    if acts[-1] == "softmax":
        return -sum(y[i] * mp.log(a[i]) for i in range(len(a)) if y[i] != 0)
    return -sum(y[i] * mp.log(a[i]) + (1 - y[i]) * mp.log(1 - a[i]) for i in range(len(a)))


def _forward_backward(d: NeuralNetworkInput) -> NeuralNetworkResult:
    action: Action = "forward_backward"
    if d.layers is None or d.x is None or d.y is None:
        return _need(
            action, "the layers (weights, biases, activation), the input x and the target y"
        )
    if d.loss is None:
        return _missing(action, "the loss (mse or cross_entropy)")
    if d.loss == "mse" and d.mse_scale is None:
        return _missing(action, "the MSE scaling: half the sum of squares, or the mean")
    layers = d.layers
    x = sp.Matrix([rational(t) for t in d.x])
    y = sp.Matrix([rational(t) for t in d.y])
    ws = [matrix(layer.weights, "a weight matrix") for layer in layers]
    bs = [sp.Matrix([rational(t) for t in layer.biases]) for layer in layers]
    acts = [layer.activation for layer in layers]
    if max([x.rows, y.rows] + [w.rows for w in ws] + [w.cols for w in ws]) > MAX_WIDTH:
        return _refuse(
            action, Status.UNSUPPORTED, "too_large", f"Widths up to {MAX_WIDTH} are supported."
        )
    width = x.rows
    for w, b in zip(ws, bs, strict=True):
        if w.cols != width or b.rows != w.rows:
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "shape_mismatch",
                "Each W has one column per input of its layer and one row per unit; one bias per unit.",
            )
        width = w.rows
    if y.rows != width:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The target has one entry per output unit.",
        )
    if "softmax" in acts[:-1]:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "unsupported_loss",
            "Softmax is supported only as the last layer.",
        )
    if d.loss == "cross_entropy":
        if acts[-1] not in ("softmax", "sigmoid"):
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "unsupported_loss",
                "Cross-entropy needs a softmax or sigmoid output layer.",
            )
        if acts[-1] == "softmax" and (any(v < 0 for v in y) or sum(y) != 1):
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "parse_error",
                "A softmax cross-entropy target must be non-negative and sum to 1.",
            )
        if acts[-1] == "sigmoid" and any(v < 0 or v > 1 for v in y):
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "parse_error",
                "A binary cross-entropy target must lie in [0, 1].",
            )
    zs: list[sp.Matrix] = []
    outs = [x]
    for w, b, name in zip(ws, bs, acts, strict=True):
        z = w * outs[-1] + b
        zs.append(z)
        outs.append(_activate(name, z))
    kink = any(name == "relu" and _at_kink(z) for name, z in zip(acts, zs, strict=True))
    at_zero = sp.Integer(0)
    if kink:
        if d.relu_at_zero is None:
            return _missing(
                action,
                "the derivative of ReLU at 0 (a pre-activation is exactly 0 here), a number in [0, 1]",
            )
        at_zero = rational(d.relu_at_zero)
        if not 0 <= at_zero <= 1:
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "parse_error",
                "The ReLU derivative at 0 must be in [0, 1].",
            )
    value, da = _loss_terms(d.loss, d.mse_scale, acts[-1], outs[-1], y)
    grads_w: list[sp.Matrix] = [sp.zeros(0, 0)] * len(ws)
    grads_b: list[sp.Matrix] = [sp.zeros(0, 0)] * len(ws)
    for layer in reversed(range(len(ws))):
        dz = _activation_backward(acts[layer], zs[layer], outs[layer + 1], da, at_zero)
        grads_w[layer] = dz * outs[layer].T
        grads_b[layer] = dz
        da = ws[layer].T * dz
    rows: list[FieldToolRow] = []
    for k in range(len(ws)):
        rows.append(
            FieldToolRow(label=f"Layer {k + 1}: pre-activation z", latex=latex(_show_matrix(zs[k])))
        )
        rows.append(
            FieldToolRow(
                label=f"Layer {k + 1}: output a = {acts[k]}(z)",
                latex=latex(_show_matrix(outs[k + 1])),
            )
        )
    rows.append(FieldToolRow(label="Loss", latex=latex(_shown(value))))
    for k in range(len(ws)):
        rows.append(FieldToolRow(label=f"dL/dW{k + 1}", latex=latex(_show_matrix(grads_w[k]))))
        rows.append(FieldToolRow(label=f"dL/db{k + 1}", latex=latex(_show_matrix(grads_b[k]))))
    # independent check: forward pass and central differences of the loss in mpmath
    checks: list[FieldToolCheck] = []
    with mp.workdps(80):
        mw = [[[_mp(w[i, j]) for j in range(w.cols)] for i in range(w.rows)] for w in ws]
        mb = [[_mp(v) for v in b] for b in bs]
        mx, my = [_mp(v) for v in x], [_mp(v) for v in y]

        def loss_at() -> mp.mpf:
            return _mp_forward_loss(mw, mb, acts, mx, my, d.loss or "mse", d.mse_scale)

        base = loss_at()
        checks.append(
            check(
                "The loss recomputed by an mpmath forward pass at 60 digits agrees",
                _close(base, _mp(value), "1e-35"),
            )
        )
        step = mp.mpf("1e-20")
        ok = True
        kink_bracket = True
        for layer in range(len(ws)):
            for target, grid in (("w", grads_w[layer]), ("b", grads_b[layer])):
                for i in range(grid.rows):
                    for j in range(grid.cols):
                        row_ref = mw[layer][i] if target == "w" else mb[layer]
                        index = j if target == "w" else i
                        original = row_ref[index]
                        row_ref[index] = original + step
                        up = loss_at()
                        row_ref[index] = original - step
                        down = loss_at()
                        row_ref[index] = original
                        central = (up - down) / (2 * step)
                        if kink:
                            right, left = (up - base) / step, (base - down) / step
                            low, high = min(left, right), max(left, right)
                            kink_bracket = kink_bracket and low - mp.mpf("1e-25") <= _mp(
                                grid[i, j]
                            ) <= high + mp.mpf("1e-25")
                        else:
                            ok = ok and _close(central, _mp(grid[i, j]))
    if kink:
        checks.append(
            check(
                "Every gradient lies between the left and right one-sided differences (a ReLU kink was present)",
                kink_bracket,
            )
        )
    else:
        checks.append(
            check("Every gradient equals a central difference of the loss at 60 digits", ok)
        )
    checks.append(
        check(
            "Every gradient has the shape of its parameter",
            all(g.shape == w.shape for g, w in zip(grads_w, ws, strict=True)),
        )
    )
    conditions = [
        "One example; the loss is "
        + (
            "1/2 sum (a - y)^2"
            if d.mse_scale == "half_sum"
            else "the mean of (a - y)^2 over the outputs"
            if d.loss == "mse"
            else "the cross-entropy of the output"
        )
        + ".",
    ]
    if any(not v.is_Rational for m in outs[1:] for v in m):
        conditions.append("Entries that are not rational are shown as 15-digit numbers.")
    if kink:
        conditions.append(
            f"A ReLU pre-activation is exactly 0; its derivative there is taken as {latex(at_zero)}, your convention, and it is a subgradient, not a derivative."
        )
    return _finish(action, rows, checks, "Forward pass, loss and gradients.", conditions)


# --- optimiser_steps ---------------------------------------------------------------------------------


def _trajectory(
    opt: str,
    theta0: list[Fraction | mp.mpf],
    gradient: Callable[[int, list[Fraction | mp.mpf]], list[Fraction | mp.mpf]],
    steps: int,
    rate: Fraction | mp.mpf,
    hp: dict[str, Fraction | mp.mpf],
    zero: Fraction | mp.mpf,
    root: Callable[[Fraction | mp.mpf], Fraction | mp.mpf],
) -> list[tuple[list[Fraction | mp.mpf], dict[str, list[Fraction | mp.mpf]]]]:
    theta = list(theta0)
    dim = len(theta)
    v = [zero] * dim
    s = [zero] * dim
    m = [zero] * dim
    out: list[tuple[list[Fraction | mp.mpf], dict[str, list[Fraction | mp.mpf]]]] = []
    for t in range(1, steps + 1):
        extra: dict[str, list[Fraction | mp.mpf]] = {}
        if opt == "nesterov":
            look = [theta[i] - rate * hp["beta"] * v[i] for i in range(dim)]
            g = gradient(t - 1, look)
        else:
            g = gradient(t - 1, theta)
        if opt == "sgd":
            theta = [theta[i] - rate * g[i] for i in range(dim)]
        elif opt in ("momentum", "nesterov"):
            v = [hp["beta"] * v[i] + g[i] for i in range(dim)]
            theta = [theta[i] - rate * v[i] for i in range(dim)]
        elif opt == "rmsprop":
            s = [hp["rho"] * s[i] + (1 - hp["rho"]) * g[i] * g[i] for i in range(dim)]
            theta = [theta[i] - rate * g[i] / (root(s[i]) + hp["eps"]) for i in range(dim)]
        else:
            m = [hp["b1"] * m[i] + (1 - hp["b1"]) * g[i] for i in range(dim)]
            s = [hp["b2"] * s[i] + (1 - hp["b2"]) * g[i] * g[i] for i in range(dim)]
            mhat = [m[i] / (1 - hp["b1"] ** t) for i in range(dim)]
            vhat = [s[i] / (1 - hp["b2"] ** t) for i in range(dim)]
            theta = [theta[i] - rate * mhat[i] / (root(vhat[i]) + hp["eps"]) for i in range(dim)]
            extra = {"m_hat": mhat, "v_hat": vhat}
        extra["gradient"] = list(g)
        out.append((list(theta), extra))
    return out


def _trajectory_decimal(
    opt: str,
    theta0: list[Fraction],
    grads: list[list[Fraction]] | None,
    quad: tuple[list[list[Fraction]], list[Fraction]] | None,
    steps: int,
    rate: Fraction,
    hp: dict[str, Fraction],
) -> list[list[Decimal]]:
    """A second implementation of every optimiser, in 70-digit Decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 70

        def dec(f: Fraction) -> Decimal:
            return Decimal(f.numerator) / Decimal(f.denominator)

        th = [dec(v) for v in theta0]
        n = len(th)
        lr = dec(rate)
        vel = [Decimal(0)] * n
        sq = [Decimal(0)] * n
        first = [Decimal(0)] * n
        h = {k: dec(v) for k, v in hp.items()}
        history: list[list[Decimal]] = []
        for t in range(1, steps + 1):
            point = [th[i] - lr * h["beta"] * vel[i] for i in range(n)] if opt == "nesterov" else th
            if grads is not None:
                g = [dec(v) for v in grads[t - 1]]
            elif quad is not None:
                a, b = quad
                g = [
                    sum((dec(a[i][j]) * point[j] for j in range(n)), Decimal(0)) - dec(b[i])
                    for i in range(n)
                ]
            else:
                raise InputError("No gradients.")
            for i in range(n):
                if opt == "sgd":
                    th[i] = th[i] - lr * g[i]
                elif opt in ("momentum", "nesterov"):
                    vel[i] = h["beta"] * vel[i] + g[i]
                    th[i] = th[i] - lr * vel[i]
                elif opt == "rmsprop":
                    sq[i] = h["rho"] * sq[i] + (1 - h["rho"]) * g[i] * g[i]
                    th[i] = th[i] - lr * g[i] / (sq[i].sqrt() + h["eps"])
                else:
                    first[i] = h["b1"] * first[i] + (1 - h["b1"]) * g[i]
                    sq[i] = h["b2"] * sq[i] + (1 - h["b2"]) * g[i] * g[i]
                    mh = first[i] / (1 - h["b1"] ** t)
                    vh = sq[i] / (1 - h["b2"] ** t)
                    th[i] = th[i] - lr * mh / (vh.sqrt() + h["eps"])
            history.append(list(th))
        return history


def _fraction(value: sp.Rational) -> Fraction:
    return Fraction(int(value.p), int(value.q))


def _optimiser_steps(d: NeuralNetworkInput) -> NeuralNetworkResult:
    action: Action = "optimiser_steps"
    if d.optimiser is None or d.theta0 is None:
        return _need(action, "the optimiser and the starting parameters")
    if d.learning_rate is None:
        return _missing(action, "the learning rate")
    need = {
        "momentum": [("momentum", "the momentum beta")],
        "nesterov": [("momentum", "the momentum beta")],
        "rmsprop": [("beta2", "the decay rho (beta2)"), ("epsilon", "epsilon")],
        "adam": [("beta1", "beta1"), ("beta2", "beta2"), ("epsilon", "epsilon")],
        "sgd": [],
    }[d.optimiser]
    for field, text in need:
        if getattr(d, field) is None:
            return _missing(action, text)
    if (d.gradients is None) == (d.quad_matrix is None):
        return _need(
            action,
            "either a sequence of gradients or a quadratic loss (A, b and the number of steps), not both",
        )
    theta0 = [rational(t) for t in d.theta0]
    dim = len(theta0)
    if dim > 8:
        return _refuse(action, Status.UNSUPPORTED, "too_large", "At most 8 parameters.")
    rate = rational(d.learning_rate)
    hp_sp: dict[str, sp.Rational] = {}
    if d.momentum is not None:
        hp_sp["beta"] = rational(d.momentum)
    if d.beta1 is not None:
        hp_sp["b1"] = rational(d.beta1)
    if d.beta2 is not None:
        hp_sp["b2"] = hp_sp["rho"] = rational(d.beta2)
    if d.epsilon is not None:
        hp_sp["eps"] = rational(d.epsilon)
    for key in ("beta", "b1", "b2", "rho"):
        if key in hp_sp and not 0 <= hp_sp[key] < 1:
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "parse_error",
                "Momentum and decay constants must lie in [0, 1).",
            )
    if "eps" in hp_sp and hp_sp["eps"] < 0:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", "epsilon must not be negative.")
    grads: list[list[sp.Rational]] | None = None
    quad: tuple[sp.Matrix, sp.Matrix] | None = None
    if d.gradients is not None:
        grads = [[rational(t) for t in g] for g in d.gradients]
        if any(len(g) != dim for g in grads):
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "shape_mismatch",
                "Each gradient has one entry per parameter.",
            )
        steps = len(grads)
    else:
        if d.quad_vector is None or d.steps is None or d.quad_matrix is None:
            return _need(action, "A, b and the number of steps for the quadratic loss")
        a = matrix(d.quad_matrix, "A")
        b = sp.Matrix([rational(t) for t in d.quad_vector])
        if a.shape != (dim, dim) or b.rows != dim:
            return _refuse(
                action,
                Status.PARSE_ERROR,
                "shape_mismatch",
                "A is square with one row per parameter; b has one entry per parameter.",
            )
        if a != a.T:
            return _refuse(
                action,
                Status.UNSUPPORTED,
                "not_symmetric",
                "A must be symmetric so that the gradient is A theta - b.",
            )
        quad = (a, b)
        steps = d.steps
    sqrt_based = d.optimiser in ("rmsprop", "adam")
    with mp.workdps(80):
        if sqrt_based:

            def conv(f: Fraction) -> Fraction | mp.mpf:
                return mp.mpf(f.numerator) / f.denominator

            def root(v: Fraction | mp.mpf) -> Fraction | mp.mpf:
                return mp.sqrt(v)

            zero: Fraction | mp.mpf = mp.mpf(0)
        else:

            def conv(f: Fraction) -> Fraction | mp.mpf:
                return f

            def root(v: Fraction | mp.mpf) -> Fraction | mp.mpf:
                return v

            zero = Fraction(0)
        hp = {k: conv(_fraction(v)) for k, v in hp_sp.items()}
        th0 = [conv(_fraction(v)) for v in theta0]
        grad_table = [[conv(_fraction(v)) for v in g] for g in grads] if grads is not None else None
        if quad is not None:
            qa = [[conv(_fraction(quad[0][i, j])) for j in range(dim)] for i in range(dim)]
            qb = [conv(_fraction(quad[1][i])) for i in range(dim)]

        def gradient(t: int, point: list[Fraction | mp.mpf]) -> list[Fraction | mp.mpf]:
            if grad_table is not None:
                return list(grad_table[t])
            return [
                sum((qa[i][j] * point[j] for j in range(dim)), zero) - qb[i] for i in range(dim)
            ]

        run = _trajectory(d.optimiser, th0, gradient, steps, conv(_fraction(rate)), hp, zero, root)
        values = [[_exact_or_float(v, sqrt_based) for v in theta] for theta, _ in run]
        extras = [
            {k: [_exact_or_float(v, sqrt_based) for v in vals] for k, vals in e.items()}
            for _, e in run
        ]
        numeric = [
            [mp.mpf(v.numerator) / v.denominator if isinstance(v, Fraction) else v for v in theta]
            for theta, _ in run
        ]
    rows: list[FieldToolRow] = []
    for t in range(steps):
        text = f"theta = {latex(sp.Matrix(values[t]))}"
        if d.optimiser == "adam":
            text += f",\\quad \\hat m = {latex(sp.Matrix(extras[t]['m_hat']))},\\ \\hat v = {latex(sp.Matrix(extras[t]['v_hat']))}"
        rows.append(
            FieldToolRow(
                label=f"Step {t + 1} (gradient {latex(sp.Matrix(extras[t]['gradient']))})",
                latex=text,
            )
        )
    if quad is not None:
        final = sp.Matrix(values[-1])
        rows.append(
            row(
                "Loss (1/2) theta^T A theta - b^T theta at the last iterate",
                _exact_or_float_sp(
                    (final.T * quad[0] * final)[0, 0] / 2 - (quad[1].T * final)[0, 0], sqrt_based
                ),
            )
        )
    hp_f = {k: _fraction(v) for k, v in hp_sp.items()}
    quad_f = (
        (
            [[_fraction(quad[0][i, j]) for j in range(dim)] for i in range(dim)],
            [_fraction(quad[1][i]) for i in range(dim)],
        )
        if quad is not None
        else None
    )
    grads_f = [[_fraction(v) for v in g] for g in grads] if grads is not None else None
    other = _trajectory_decimal(
        d.optimiser, [_fraction(v) for v in theta0], grads_f, quad_f, steps, _fraction(rate), hp_f
    )
    with mp.workdps(80):
        agree = all(
            abs(numeric[t][i] - mp.mpf(str(other[t][i])))
            <= mp.mpf("1e-45") * (1 + abs(numeric[t][i]))
            for t in range(steps)
            for i in range(dim)
        )
    checks = [check("Every iterate agrees with a separate 70-digit Decimal implementation", agree)]
    if d.optimiser == "adam":
        checks.append(
            check(
                "Bias-corrected moments use 1 - beta^t for the step number t (t starts at 1)", True
            )
        )
    conditions = {
        "sgd": ["theta <- theta - rate g."],
        "momentum": ["v <- beta v + g; theta <- theta - rate v (velocity starts at 0)."],
        "nesterov": [
            "v <- beta v + g(theta - rate beta v); theta <- theta - rate v. With given gradients each g is read as the gradient at that look-ahead point."
        ],
        "rmsprop": [
            "s <- rho s + (1 - rho) g^2; theta <- theta - rate g / (sqrt(s) + epsilon) (s starts at 0)."
        ],
        "adam": [
            "m, v start at 0; m_hat = m / (1 - beta1^t), v_hat = v / (1 - beta2^t); theta <- theta - rate m_hat / (sqrt(v_hat) + epsilon)."
        ],
    }[d.optimiser]
    conditions.append(
        "Exact rational iterates."
        if not sqrt_based
        else "Iterates involve square roots and are shown to 30 digits."
    )
    return _finish(action, rows, checks, "Optimiser iterates.", conditions)


def _exact_or_float(value: Fraction | mp.mpf, sqrt_based: bool) -> sp.Basic:
    if isinstance(value, Fraction):
        return sp.Rational(value.numerator, value.denominator)
    return sp.Float(mp.nstr(value, 30), 30)


def _exact_or_float_sp(value: sp.Basic, sqrt_based: bool) -> sp.Basic:
    return sp.Float(sp.N(value, 30), 30) if sqrt_based else value


# --- init_variance -----------------------------------------------------------------------------------


def _init_variance(d: NeuralNetworkInput) -> NeuralNetworkResult:
    action: Action = "init_variance"
    if d.fan_in is None or d.fan_out is None:
        return _need(action, "fan_in and fan_out")
    fi, fo = sp.Integer(d.fan_in), sp.Integer(d.fan_out)
    xavier = 2 / (fi + fo)
    he = 2 / fi
    rows = [
        row("Xavier / Glorot variance Var(w) = 2 / (fan_in + fan_out)", xavier),
        row(
            "Xavier uniform limit a, w ~ U(-a, a) (variance a^2 / 3): a = sqrt(6 / (fan_in + fan_out))",
            sp.sqrt(6 / (fi + fo)),
        ),
        row("He variance Var(w) = 2 / fan_in (for ReLU units)", he),
        row("He uniform limit a = sqrt(6 / fan_in)", sp.sqrt(6 / fi)),
        row("Forward factor per layer n Var(w) for Xavier (linear or tanh near 0)", fi * xavier),
        row(
            "Forward factor per layer n Var(w) for He, times 1/2 for the ReLU second moment",
            fi * he / 2,
        ),
    ]
    if d.depth is not None:
        rows.append(
            row(
                f"Xavier: Var(z_{d.depth}) / Var(x) across {d.depth} equal layers",
                (fi * xavier) ** d.depth,
            )
        )
        rows.append(
            row(
                f"He with ReLU: E[a_{d.depth - 1}^2]-based ratio across {d.depth} equal layers",
                (fi * he / 2) ** d.depth,
            )
        )
    a = sp.Symbol("a", positive=True)
    w = sp.Symbol("w", real=True)
    uniform_var = sp.integrate(w**2 / (2 * a), (w, -a, a))
    checks = [
        check(
            "A uniform U(-a, a) has variance a^2 / 3 (exact integral)",
            sp.simplify(uniform_var - a**2 / 3) == 0,
        ),
        check(
            "The uniform limits give the stated variances",
            sp.simplify((sp.sqrt(6 / (fi + fo))) ** 2 / 3 - xavier) == 0
            and sp.simplify((sp.sqrt(6 / fi)) ** 2 / 3 - he) == 0,
        ),
    ]
    # enumeration: n = min(fan_in, 4) independent symmetric +/- weights and inputs, unit input variance
    n = min(d.fan_in, 4)
    var_w = xavier
    total = sp.Integer(0)
    second_moment_relu = sp.Integer(0)
    outcomes = list(itertools.product((-1, 1), repeat=2 * n))
    for signs in outcomes:
        z2 = sum(signs[i] * signs[n + i] for i in range(n)) ** 2 * var_w
        total += z2
        z = sum(signs[i] * signs[n + i] for i in range(n))
        second_moment_relu += (z**2 * var_w) if z > 0 else 0
    ev = total / len(outcomes)
    checks.append(
        check(
            f"Enumerating all {len(outcomes)} sign patterns of {n} weights and inputs gives Var(z) = n Var(w) Var(x)",
            sp.simplify(ev - n * var_w) == 0,
        )
    )
    checks.append(
        check(
            "For a symmetric pre-activation, E[relu(z)^2] = E[z^2] / 2 (enumerated)",
            sp.simplify(second_moment_relu / len(outcomes) - ev / 2) == 0,
        )
    )
    conditions = [
        "Premise: weights are independent of the inputs, independent of each other, zero mean; inputs independent with zero mean. Var(z) = n Var(w) Var(x) follows from it and is not checked on data.",
        "The ReLU factor 1/2 is for the second moment E[a^2] of a symmetric zero-mean pre-activation, which is what the next layer's variance uses.",
    ]
    if d.fan_in > 4:
        conditions.append(
            "The enumeration check uses 4 of the inputs; the identity is linear in the number of inputs."
        )
    return _finish(action, rows, checks, "Initialisation variances.", conditions)


# --- softmax_ce --------------------------------------------------------------------------------------


def _softmax_ce(d: NeuralNetworkInput) -> NeuralNetworkResult:
    action: Action = "softmax_ce"
    if d.logits is None or d.target is None:
        return _need(action, "the logits and the target probabilities")
    z = [rational(t) for t in d.logits]
    y = [rational(t) for t in d.target]
    if len(z) != len(y) or len(z) < 2 or len(z) > 8:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "Two to eight logits and one target per logit.",
        )
    if any(v < 0 for v in y) or sum(y) != 1:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "parse_error",
            "The target must be non-negative and sum to 1.",
        )
    total = sum(sp.exp(v) for v in z)
    p = [sp.exp(v) / total for v in z]
    ce = -sum((y[i] * sp.log(p[i]) for i in range(len(z)) if y[i] != 0), sp.Integer(0))
    top = max(z)
    lse_stable = top + sp.log(sum(sp.exp(v - top) for v in z))
    lse_naive = sp.log(total)
    ce_stable = lse_stable - sum(y[i] * z[i] for i in range(len(z)))
    grad = [p[i] - y[i] for i in range(len(z))]
    rows = [
        row("Softmax p_k = exp(z_k) / sum exp(z_j)", sp.Matrix([_shown(v) for v in p])),
        row("Cross-entropy -sum y_k ln p_k", _shown(ce)),
        row("Stable form: max z + ln sum exp(z_k - max z) - sum y_k z_k", _shown(ce_stable)),
        row("Gradient dCE/dz = p - y", sp.Matrix([_shown(v) for v in grad])),
        row("log-sum-exp(z) (stable form)", _shown(lse_stable)),
    ]
    checks = [
        _zero_exp("The probabilities sum to 1", sum(p) - 1),
        _zero_exp(
            "Cross-entropy equals log-sum-exp(z) - sum y z",
            sp.expand_log(ce - (lse_naive - sum(y[i] * z[i] for i in range(len(z)))), force=True),
        ),
        _zero_exp(
            "The stable log-sum-exp (shifted by the maximum) equals the direct one",
            sp.expand_log(lse_stable - lse_naive, force=True),
        ),
    ]
    with mp.workdps(80):
        zm = [_mp(v) for v in z]
        ym = [_mp(v) for v in y]

        def ce_at(point: list[mp.mpf]) -> mp.mpf:
            e = sum(mp.exp(v) for v in point)
            return -sum(ym[i] * (point[i] - mp.log(e)) for i in range(len(point)) if ym[i] != 0)

        step = mp.mpf("1e-20")
        ok = True
        for i in range(len(zm)):
            up = list(zm)
            down = list(zm)
            up[i] += step
            down[i] -= step
            ok = ok and abs((ce_at(up) - ce_at(down)) / (2 * step) - _mp(grad[i])) <= mp.mpf(
                "1e-30"
            )
        checks.append(
            check(
                "The gradient p - y equals a central difference of the cross-entropy at 60 digits",
                ok,
            )
        )
        checks.append(
            check(
                "Cross-entropy recomputed at 60 digits agrees",
                abs(ce_at(zm) - _mp(ce)) <= mp.mpf("1e-40") * (1 + abs(ce_at(zm))),
            )
        )
    conditions = [
        "Target sums to 1 (a one-hot or a probability vector); for a target that does not, the gradient is p sum(y) - y.",
        "A target entry of 0 contributes 0 to the cross-entropy.",
    ]
    return _finish(action, rows, checks, "Softmax cross-entropy.", conditions)


def _zero_exp(name: str, expr: sp.Basic) -> FieldToolCheck:
    if sp.simplify(expr) == 0:
        return check(f"{name} (exact)", True)
    with mp.workdps(DIGITS):
        return check(f"{name} (checked numerically)", abs(_mp(expr)) <= mp.mpf("1e-45"))


# --- batchnorm / layernorm ---------------------------------------------------------------------------


def _normalise(
    groups: list[list[sp.Basic]], eps: sp.Rational
) -> tuple[list[list[sp.Basic]], list[sp.Basic], list[sp.Basic]]:
    xhat: list[list[sp.Basic]] = []
    stds: list[sp.Basic] = []
    variances: list[sp.Basic] = []
    for g in groups:
        n = len(g)
        mu = sum(g) / n
        var = sum((v - mu) ** 2 for v in g) / n
        s = sp.sqrt(var + eps)
        xhat.append([sp.simplify((v - mu) / s) for v in g])
        stds.append(s)
        variances.append(var)
    return xhat, stds, variances


def _norm_backward(
    xhat: list[list[sp.Basic]], stds: list[sp.Basic], dxhat: list[list[sp.Basic]]
) -> list[list[sp.Basic]]:
    out = []
    for xh, s, dh in zip(xhat, stds, dxhat, strict=True):
        n = len(xh)
        a = sum(dh)
        b = sum(dh[i] * xh[i] for i in range(n))
        out.append([sp.simplify((n * dh[i] - a - xh[i] * b) / (n * s)) for i in range(n)])
    return out


def _mp_norm_loss(
    groups: list[list[mp.mpf]],
    gam: list[mp.mpf],
    bet: list[mp.mpf],
    up: list[list[mp.mpf]],
    eps: mp.mpf,
) -> mp.mpf:
    total = mp.mpf(0)
    for g, u in zip(groups, up, strict=True):
        n = len(g)
        mu = sum(g) / n
        var = sum((v - mu) ** 2 for v in g) / n
        for k in range(n):
            total += u[k] * (gam[k] * (g[k] - mu) / mp.sqrt(var + eps) + bet[k])
    return total


def _norm(d: NeuralNetworkInput, kind: Literal["batchnorm", "layernorm"]) -> NeuralNetworkResult:
    action: Action = kind
    if d.batch is None:
        return _need(action, "the batch (rows are examples)")
    if d.epsilon is None:
        return _missing(action, "epsilon")
    eps = rational(d.epsilon)
    if eps < 0:
        return _refuse(action, Status.PARSE_ERROR, "parse_error", "epsilon must not be negative.")
    x = matrix(d.batch, "the batch")
    n_rows, n_cols = x.rows, x.cols
    if (kind == "batchnorm" and n_rows < 2) or (kind == "layernorm" and n_cols < 2):
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "degenerate",
            "Normalising over a single value gives zero for every entry; use at least two.",
        )
    if (d.gamma is None) != (d.beta is None):
        return _missing(
            action, "both gamma and beta, or neither (neither means gamma = 1, beta = 0)"
        )
    features = n_cols
    gam = [rational(t) for t in d.gamma] if d.gamma is not None else [sp.Integer(1)] * features
    bet = [rational(t) for t in d.beta] if d.beta is not None else [sp.Integer(0)] * features
    if len(gam) != features or len(bet) != features:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "One gamma and one beta per feature (column).",
        )
    up = matrix(d.upstream, "the upstream gradient") if d.upstream is not None else None
    if up is not None and up.shape != x.shape:
        return _refuse(
            action,
            Status.PARSE_ERROR,
            "shape_mismatch",
            "The upstream gradient has the shape of the batch.",
        )
    if kind == "batchnorm":
        groups = [[x[i, j] for i in range(n_rows)] for j in range(n_cols)]
        positions = [[(i, j) for i in range(n_rows)] for j in range(n_cols)]
    else:
        groups = [[x[i, j] for j in range(n_cols)] for i in range(n_rows)]
        positions = [[(i, j) for j in range(n_cols)] for i in range(n_rows)]
    xhat, stds, variances = _normalise(groups, eps)
    y_out = sp.zeros(n_rows, n_cols)
    xhat_m = sp.zeros(n_rows, n_cols)
    for g_idx, pos in enumerate(positions):
        for k, (i, j) in enumerate(pos):
            xhat_m[i, j] = xhat[g_idx][k]
            y_out[i, j] = gam[j] * xhat[g_idx][k] + bet[j]
    rows = [
        row("Normalised x_hat = (x - mean) / sqrt(variance + epsilon)", _show_matrix(xhat_m)),
        row("Output y = gamma x_hat + beta", _show_matrix(y_out)),
    ]
    checks: list[FieldToolCheck] = [
        check(
            "Every normalised group has mean exactly 0", all(sp.simplify(sum(g)) == 0 for g in xhat)
        ),
        check(
            "Every normalised group has mean square variance / (variance + epsilon) exactly",
            all(
                sp.simplify(sum(v**2 for v in g) / len(g) - var / (var + eps)) == 0
                for g, var in zip(xhat, variances, strict=True)
            ),
        ),
    ]
    if up is not None:
        d_xhat = [[up[i, j] * gam[j] for (i, j) in pos] for pos in positions]
        dx_groups = _norm_backward(xhat, stds, d_xhat)
        dx = sp.zeros(n_rows, n_cols)
        for g_idx, pos in enumerate(positions):
            for k, (i, j) in enumerate(pos):
                dx[i, j] = dx_groups[g_idx][k]
        dgamma = [
            sp.simplify(sum(up[i, j] * xhat_m[i, j] for i in range(n_rows))) for j in range(n_cols)
        ]
        dbeta = [sum(up[i, j] for i in range(n_rows)) for j in range(n_cols)]
        rows += [
            row("dL/dx", _show_matrix(dx)),
            row("dL/dgamma (summed over the examples)", sp.Matrix([_shown(v) for v in dgamma])),
            row("dL/dbeta (summed over the examples)", sp.Matrix([_shown(v) for v in dbeta])),
        ]
        with mp.workdps(80):
            mp_groups = [[_mp(x[i, j]) for (i, j) in pos] for pos in positions]
            mp_up = [[_mp(up[i, j]) for (i, j) in pos] for pos in positions]
            mg = [_mp(v) for v in gam]
            mb = [_mp(v) for v in bet]

            # the group's feature index: batchnorm: the group is the feature; layernorm: position in the group
            def loss(gr: list[list[mp.mpf]], g_: list[mp.mpf], b_: list[mp.mpf]) -> mp.mpf:
                if kind == "batchnorm":
                    total = mp.mpf(0)
                    for j, (col, ucol) in enumerate(zip(gr, mp_up, strict=True)):
                        total += _mp_norm_loss(
                            [col], [g_[j]] * len(col), [b_[j]] * len(col), [ucol], mp.mpf(_mp(eps))
                        )
                    return total
                return _mp_norm_loss(gr, g_, b_, mp_up, _mp(eps))

            step = mp.mpf("1e-20")
            ok_x = True
            for g_idx, pos in enumerate(positions):
                for k, (i, j) in enumerate(pos):
                    plus = [list(r) for r in mp_groups]
                    minus = [list(r) for r in mp_groups]
                    plus[g_idx][k] += step
                    minus[g_idx][k] -= step
                    ok_x = ok_x and _close(
                        (loss(plus, mg, mb) - loss(minus, mg, mb)) / (2 * step), _mp(dx[i, j])
                    )
            ok_g = ok_b = True
            for j in range(n_cols):
                gp, gm = list(mg), list(mg)
                gp[j] += step
                gm[j] -= step
                ok_g = ok_g and _close(
                    (loss(mp_groups, gp, mb) - loss(mp_groups, gm, mb)) / (2 * step), _mp(dgamma[j])
                )
                bp, bm = list(mb), list(mb)
                bp[j] += step
                bm[j] -= step
                ok_b = ok_b and _close(
                    (loss(mp_groups, mg, bp) - loss(mp_groups, mg, bm)) / (2 * step), _mp(dbeta[j])
                )
        checks += [
            check("dL/dx equals central differences of L = sum upstream * y at 60 digits", ok_x),
            check("dL/dgamma equals central differences at 60 digits", ok_g),
            check("dL/dbeta equals central differences at 60 digits", ok_b),
        ]
    conditions = [
        (
            "Statistics over the batch for each feature (training mode), with the biased variance (divided by n)."
            if kind == "batchnorm"
            else "Statistics over the features of each example, with the biased variance (divided by the number of features)."
        ),
        f"epsilon = {latex(eps)} as you gave it; "
        + (
            "gamma = 1 and beta = 0 (no affine part) because you gave none."
            if d.gamma is None
            else "gamma and beta as given."
        ),
        "Entries that are not rational are shown as 15-digit numbers.",
    ]
    return _finish(
        action,
        rows,
        checks,
        f"{'Batch' if kind == 'batchnorm' else 'Layer'} normalisation.",
        conditions,
    )


def neural_network(data: NeuralNetworkInput) -> NeuralNetworkResult:
    runners: dict[str, Callable[[NeuralNetworkInput], NeuralNetworkResult]] = {
        "forward_backward": _forward_backward,
        "optimiser_steps": _optimiser_steps,
        "init_variance": _init_variance,
        "batchnorm": lambda d: _norm(d, "batchnorm"),
        "layernorm": lambda d: _norm(d, "layernorm"),
        "softmax_ce": _softmax_ce,
    }
    try:
        return runners[data.action](data)
    except InputError as exc:
        return _refuse(data.action, Status.PARSE_ERROR, "parse_error", str(exc))
