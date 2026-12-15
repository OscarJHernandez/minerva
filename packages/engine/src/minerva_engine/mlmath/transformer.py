"""Transformers on tiny explicit numbers: attention, positions, counts, sampling, post-training losses.

Every action takes the user's exact numbers (sequence length at most 4, model width at most 4 unless
said otherwise, at most 2 heads), computes with exact rational arithmetic (SymPy; `exp` and trigonometric
functions stay symbolic) and shows a result only if at least two checks pass, one of them by a route
that shares no code with the main one (mpmath at 60 digits, central differences of the original
objective, an itemised sum, a brute-force enumeration or a defining identity). Conventions (the scale of
the scores, the base of a positional encoding, the temperature, a KL estimator, ...) are never chosen
for the user: a missing one is a refusal that names it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import (
    DIGITS,
    NUMERIC_TOL,
    InputError,
    all_passed,
    check,
    column,
    matrix,
    rational,
    row,
    to_mp,
)

Action = Literal[
    "attention",
    "positional",
    "rope",
    "counts",
    "layer_norm_residual",
    "sampling",
    "sft_loss",
    "dpo",
    "ppo_clip",
    "lora",
    "kv_cache_decode",
    "ablation",
]

MAX_LEN = 4
MAX_WIDTH = 4
MAX_HEADS = 2
FD_STEP = mp.mpf("1e-20")
FD_TOL = mp.mpf("1e-30")


class TransformerInput(BaseModel):
    """One action on the user's explicit numbers (integers, decimals or fractions)."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "attention: scaled dot-product attention (one or two heads), weights, output and the gradient of "
            "sum(c * output). positional: sinusoidal encodings and the PE(p+k) = M(k) PE(p) relation. "
            "rope: rotary embedding and the m - n property. counts: parameters, forward FLOPs per token, KV-cache "
            "bytes and training compute of a decoder-only model. layer_norm_residual: pre-LN against post-LN. "
            "sampling: temperature, top-k, top-p. sft_loss: masked cross-entropy and perplexity. dpo: DPO loss and "
            "gradient. ppo_clip: clipped surrogate with a KL penalty, and GAE. lora: W + (alpha/r) B A. "
            "kv_cache_decode: cached decoding against full causal attention. ablation: component, mean and "
            "directional ablation, weight orthogonalisation, difference-of-means direction."
        )
    )
    # attention, kv_cache_decode
    q: Grid | None = Field(
        default=None, description="attention: queries Q (n x d_k), one row per position."
    )
    k: Grid | None = Field(default=None, description="attention: keys K (n x d_k).")
    v: Grid | None = Field(default=None, description="attention: values V (n x d_v).")
    x: Grid | None = Field(
        default=None,
        description="attention, kv_cache_decode, layer_norm_residual: inputs X, one row per position (at most 4 x 4).",
    )
    w_q: Grid | None = Field(default=None, description="W_Q (d_model x heads*d_k).")
    w_k: Grid | None = Field(default=None, description="W_K (d_model x heads*d_k).")
    w_v: Grid | None = Field(default=None, description="W_V (d_model x heads*d_v).")
    w_o: Grid | None = Field(default=None, description="W_O (heads*d_v x d_out), optional.")
    heads: int | None = Field(
        default=None, ge=1, le=MAX_HEADS, description="Number of heads (with X and W matrices)."
    )
    scale_rule: Literal["inverse_sqrt_dk", "none"] | None = Field(
        default=None,
        description="The scaling of the scores. The user's convention: ask, never pick. Use scale for another number.",
    )
    scale: Entry | None = Field(default=None, description="An explicit score scale the user gave.")
    causal: bool | None = Field(
        default=None, description="Causal mask on (true) or off (false or left out)."
    )
    loss_weights: Grid | None = Field(
        default=None,
        description="attention: c (n x d_v) for the gradient of sum(c * output); layer_norm_residual: c (n x d).",
    )
    # positional, rope
    positions: Vector | None = Field(default=None, description="positional: integer positions p.")
    d_model: int | None = Field(
        default=None, ge=1, le=100000, description="positional/rope/counts: model width."
    )
    base: Entry | None = Field(
        default=None,
        description="positional, rope: the frequency base. The user's convention: ask, never pick.",
    )
    shift: Entry | None = Field(
        default=None,
        description="positional: k in PE(p+k); rope: the common shift of both positions.",
    )
    rope_q: Vector | None = Field(
        default=None, description="rope: the query vector (even length, at most 8)."
    )
    rope_k: Vector | None = Field(default=None, description="rope: the key vector.")
    pos_m: Entry | None = Field(default=None, description="rope: the query position m.")
    pos_n: Entry | None = Field(default=None, description="rope: the key position n.")
    pairing: Literal["adjacent", "half_split"] | None = Field(
        default=None,
        description="rope: which coordinates are rotated together. The user's convention.",
    )
    # counts
    n_layers: int | None = Field(default=None, ge=1, le=1000)
    n_heads: int | None = Field(default=None, ge=1, le=1024)
    n_kv_heads: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description="Grouped-query attention; leave out for full multi-head.",
    )
    d_head: int | None = Field(
        default=None, ge=1, le=100000, description="Leave out for d_model / n_heads."
    )
    d_ff: int | None = Field(default=None, ge=1, le=10_000_000)
    vocab: int | None = Field(default=None, ge=1, le=10_000_000)
    n_ctx: int | None = Field(default=None, ge=1, le=100_000_000)
    tied_embeddings: bool | None = None
    biases: bool | None = None
    norm: Literal["layernorm", "rmsnorm"] | None = None
    ffn: Literal["mlp", "swiglu"] | None = None
    position_encoding: Literal["none", "learned"] | None = Field(
        default=None, description="none covers rotary and sinusoidal: they have no parameters."
    )
    bytes_per_element: int | None = Field(
        default=None, ge=1, le=16, description="KV-cache element size in bytes."
    )
    tokens: Entry | None = Field(default=None, description="Training tokens D, for C = 6 N D.")
    param_basis: Literal["total", "non_embedding"] | None = Field(
        default=None, description="Which N goes into 6 N D and D = 20 N. The user's convention."
    )
    # layer_norm_residual
    w: Grid | None = Field(
        default=None, description="layer_norm_residual: the linear sublayer F(z) = z W (d x d)."
    )
    ln_gain: Vector | None = Field(default=None, description="LayerNorm gain; left out means 1.")
    ln_bias: Vector | None = Field(default=None, description="LayerNorm bias; left out means 0.")
    epsilon: Entry | None = Field(
        default=None, description="layer_norm_residual: the epsilon in sqrt(var + epsilon)."
    )
    # sampling, sft_loss
    logits: Vector | Grid | None = Field(
        default=None,
        description="sampling: a vector of logits. sft_loss: one row of logits per position.",
    )
    temperature: Entry | None = Field(
        default=None, description="sampling: T > 0. The user's convention."
    )
    top_k: int | None = Field(default=None, ge=1, le=8)
    top_p: Entry | None = Field(default=None, description="Nucleus mass p in (0, 1].")
    tie_rule: Literal["lower_index_first", "keep_all_ties"] | None = Field(
        default=None, description="Only needed when logits tie at a cut-off. The user's convention."
    )
    filter_order: Literal["top_k_first", "top_p_first"] | None = Field(
        default=None, description="Only needed with both filters. The user's convention."
    )
    targets: Vector | None = Field(
        default=None, description="sft_loss: target token index per position."
    )
    loss_mask: Vector | None = Field(
        default=None,
        description="sft_loss: 1 to count a position, 0 to mask it; left out counts all.",
    )
    # dpo
    beta: Entry | None = Field(default=None, description="dpo: beta > 0.")
    logp_w: Entry | None = Field(
        default=None, description="dpo: policy log-probability of the preferred answer."
    )
    logp_l: Entry | None = Field(
        default=None, description="dpo: policy log-probability of the rejected answer."
    )
    ref_logp_w: Entry | None = None
    ref_logp_l: Entry | None = None
    # ppo_clip
    ratios: Vector | None = Field(
        default=None, description="ppo_clip: probability ratios pi/pi_old per token."
    )
    advantages: Vector | None = None
    clip_epsilon: Entry | None = None
    logp: Vector | None = Field(
        default=None, description="ppo_clip: policy log-probs of the sampled tokens (for the KL)."
    )
    ref_logp: Vector | None = None
    kl_coef: Entry | None = None
    kl_estimator: Literal["k1", "k2", "k3"] | None = Field(
        default=None,
        description="k1 = logp - ref, k2 = (logp - ref)^2 / 2, k3 = e^d - 1 - d with d = ref - logp.",
    )
    rewards: Vector | None = Field(
        default=None, description="ppo_clip: GAE rewards r_0 .. r_{T-1}."
    )
    values: Vector | None = Field(
        default=None, description="ppo_clip: GAE values V_0 .. V_T (one more than rewards)."
    )
    discount: Entry | None = Field(default=None, description="GAE gamma.")
    lam: Entry | None = Field(default=None, description="GAE lambda.")
    # lora
    weight: Grid | None = Field(default=None, description="lora, ablation: W (d_out x d_in).")
    lora_a: Grid | None = Field(default=None, description="lora: A (r x d_in).")
    lora_b: Grid | None = Field(default=None, description="lora: B (d_out x r).")
    alpha: Entry | None = Field(
        default=None, description="lora: the scaling alpha, applied as alpha / r."
    )
    activation: Vector | None = Field(
        default=None, description="lora input vector; ablation: the residual activation."
    )
    # ablation
    ablation_kind: (
        Literal["zero", "mean", "directional", "weight_orthogonalise", "difference_of_means"] | None
    ) = None
    components: Grid | None = Field(
        default=None, description="ablation zero/mean: one row per component contribution."
    )
    component_index: int | None = Field(
        default=None, ge=1, le=8, description="Which component (1-based) to ablate."
    )
    mean_reference: Grid | None = Field(
        default=None, description="ablation mean: that component's values over a reference set."
    )
    readout: Vector | None = Field(
        default=None, description="ablation: the linear readout w, y = w . x."
    )
    direction: Vector | None = Field(
        default=None, description="ablation: the direction v (not necessarily unit)."
    )
    set_a: Grid | None = Field(
        default=None, description="difference_of_means: activations of the first set."
    )
    set_b: Grid | None = Field(
        default=None, description="difference_of_means: activations of the second set."
    )
    inputs: Grid | None = Field(
        default=None, description="weight_orthogonalise: input vectors u, one per row."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "input_missing",
    "convention_missing",
    "invalid_value",
    "undecidable",
    "verification_failed",
    "resource_limit",
]


class TransformerResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


class _Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


def _convention(message: str) -> _Refusal:
    return _Refusal(Status.CONDITIONS_NOT_SATISFIED, "convention_missing", message)


def _invalid(message: str) -> _Refusal:
    return _Refusal(Status.PARSE_ERROR, "invalid_value", message)


def _missing(what: str) -> _Refusal:
    return _Refusal(Status.PARSE_ERROR, "input_missing", f"Give {what}.")


def _shape(message: str) -> _Refusal:
    return _Refusal(Status.PARSE_ERROR, "shape_mismatch", message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> TransformerResult:
    if not all_passed(checks):
        return TransformerResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return TransformerResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


# --- reading ------------------------------------------------------------------------------------------


def _grid(
    g: list[list[str]] | None, what: str, rows: int = MAX_LEN, cols: int = MAX_WIDTH
) -> sp.Matrix:
    if g is None:
        raise _missing(what)
    m = matrix(g, what)
    if m.rows > rows or m.cols > cols:
        raise _Refusal(
            Status.UNSUPPORTED,
            "too_large",
            f"{what} may have at most {rows} rows and {cols} columns.",
        )
    return m


def _vec(v: list[str] | None, what: str, maxlen: int = 8) -> sp.Matrix:
    if v is None:
        raise _missing(what)
    c = column(v, what)
    if c.rows > maxlen:
        raise _Refusal(
            Status.UNSUPPORTED, "too_large", f"{what} may have at most {maxlen} entries."
        )
    return c


def _num(text: str | None, what: str) -> sp.Rational:
    if text is None:
        raise _missing(what)
    return rational(text)


def _integer(text: str | None, what: str) -> int:
    value = _num(text, what)
    if not value.is_integer:
        raise _invalid(f"{what} must be an integer.")
    return int(value)


def _mp(x: sp.Basic) -> mp.mpf:
    return mp.mpmathify(sp.N(x, DIGITS + 10))


def _close_matrix(exact: sp.Matrix, approx: mp.matrix) -> bool:
    with mp.workdps(DIGITS):
        if exact.shape != (approx.rows, approx.cols):
            return False
        return all(
            abs(_mp(exact[i, j]) - approx[i, j]) <= NUMERIC_TOL * max(1, abs(approx[i, j]))
            for i in range(exact.rows)
            for j in range(exact.cols)
        )


def _close(a: sp.Basic, b: mp.mpf) -> bool:
    with mp.workdps(DIGITS):
        return bool(abs(_mp(a) - b) <= NUMERIC_TOL * max(1, abs(b)))


def _is_zero(expr: sp.Basic) -> bool:
    return bool(sp.simplify(expr) == 0)


def _zero_matrix(m: sp.Matrix) -> bool:
    return all(_is_zero(e) for e in m)


def _digits(m: sp.Basic | sp.MatrixBase, n: int = 30) -> sp.Basic | sp.MatrixBase:
    return sp.N(m, n)


def _softmax_exact(values: list[sp.Expr]) -> list[sp.Expr]:
    exps = [sp.exp(v) for v in values]
    total = sp.Add(*exps)
    return [e / total for e in exps]


# --- attention ----------------------------------------------------------------------------------------


def _scale_of(data: TransformerInput, dk: int) -> sp.Expr:
    if data.scale is not None and data.scale_rule is not None:
        raise _invalid("Give either scale_rule or scale, not both.")
    if data.scale is not None:
        return rational(data.scale)
    if data.scale_rule == "inverse_sqrt_dk":
        return sp.Integer(1) / sp.sqrt(dk)
    if data.scale_rule == "none":
        return sp.Integer(1)
    raise _convention(
        "Say how the scores are scaled: 1/sqrt(d_k), no scaling, or an explicit number. "
        "The weights depend on it."
    )


def _attend(
    q: sp.Matrix, k: sp.Matrix, v: sp.Matrix, scale: sp.Expr, causal: bool
) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """Scores (masked entries -oo), softmax weights (masked entries exactly 0) and output."""
    n = q.rows
    raw = (q * k.T) * scale
    scores = sp.Matrix(n, n, lambda i, j: sp.S.NegativeInfinity if causal and j > i else raw[i, j])
    weights = sp.zeros(n, n)
    for i in range(n):
        allowed = [j for j in range(n) if not (causal and j > i)]
        for j, w in zip(allowed, _softmax_exact([raw[i, j] for j in allowed]), strict=True):
            weights[i, j] = w
    return scores, weights, weights * v


def _mp_attend(
    q: sp.Matrix, k: sp.Matrix, v: sp.Matrix, scale: sp.Expr, causal: bool
) -> tuple[mp.matrix, mp.matrix]:
    """Independent recomputation in mpmath: -inf scores for masked positions, exp(-inf) = 0."""
    with mp.workdps(DIGITS):
        qm, km, vm = to_mp(q), to_mp(k), to_mp(v)
        s = _mp(scale)
        n = q.rows
        weights = mp.zeros(n, n)
        for i in range(n):
            scores = []
            for j in range(n):
                if causal and j > i:
                    scores.append(mp.ninf)
                else:
                    scores.append(s * sum(qm[i, t] * km[j, t] for t in range(q.cols)))
            shift = max(sc for sc in scores if sc != mp.ninf)
            exps = [mp.exp(sc - shift) if sc != mp.ninf else mp.mpf(0) for sc in scores]
            z = sum(exps)
            for j in range(n):
                weights[i, j] = exps[j] / z
        return weights, weights * vm


def _attention_gradients(
    q: sp.Matrix, k: sp.Matrix, v: sp.Matrix, scale: sp.Expr, weights: sp.Matrix, c: sp.Matrix
) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """Backprop of L = sum(c * O): dV = W^T C, dW = C V^T, dS = W * (dW - rowsum(dW * W)), dQ, dK."""
    dv = weights.T * c
    dw = c * v.T
    ds = sp.zeros(weights.rows, weights.cols)
    for i in range(weights.rows):
        inner = sum(dw[i, j] * weights[i, j] for j in range(weights.cols))
        for j in range(weights.cols):
            ds[i, j] = weights[i, j] * (dw[i, j] - inner)
    return scale * ds * k, scale * ds.T * q, dv


def _gradient_fd_ok(
    q: sp.Matrix,
    k: sp.Matrix,
    v: sp.Matrix,
    scale: sp.Expr,
    causal: bool,
    c: sp.Matrix,
    grads: tuple[sp.Matrix, sp.Matrix, sp.Matrix],
) -> bool:
    """Central differences of the original objective, entry by entry, at 60 digits."""
    with mp.workdps(DIGITS):
        cm = to_mp(c)
        parts = [q, k, v]

        def loss(shifted: list[sp.Matrix]) -> mp.mpf:
            _, out = _mp_attend(shifted[0], shifted[1], shifted[2], scale, causal)
            return sum(cm[i, j] * out[i, j] for i in range(out.rows) for j in range(out.cols))

        for which, grad in enumerate(grads):
            base = parts[which]
            for i in range(base.rows):
                for j in range(base.cols):
                    up, down = base.copy(), base.copy()
                    up[i, j] = base[i, j] + sp.Float(str(FD_STEP), DIGITS + 10)
                    down[i, j] = base[i, j] - sp.Float(str(FD_STEP), DIGITS + 10)
                    args_up = [*parts[:which], up, *parts[which + 1 :]]
                    args_down = [*parts[:which], down, *parts[which + 1 :]]
                    approx = (loss(args_up) - loss(args_down)) / (2 * FD_STEP)
                    exact = _mp(grad[i, j])
                    if abs(approx - exact) > FD_TOL * max(1, abs(exact)):
                        return False
        return True


def _head_rows(
    tag: str, scores: sp.Matrix, weights: sp.Matrix, out: sp.Matrix, causal: bool
) -> list[FieldToolRow]:
    return [
        row(
            f"{tag}Scaled scores (masked entries are -infinity)"
            if causal
            else f"{tag}Scaled scores",
            scores,
        ),
        row(f"{tag}Softmax weights (exact)", weights),
        row(f"{tag}Softmax weights (30 digits)", _digits(weights)),
        row(f"{tag}Output = weights V (exact)", out),
        row(f"{tag}Output (30 digits)", _digits(out)),
    ]


def _attention(data: TransformerInput) -> TransformerResult:
    causal = bool(data.causal)
    direct = data.q is not None or data.k is not None or data.v is not None
    heads_q: list[tuple[sp.Matrix, sp.Matrix, sp.Matrix]]
    w_o: sp.Matrix | None = None
    if direct:
        if data.x is not None:
            raise _invalid("Give either Q, K, V or X with W_Q, W_K, W_V, not both.")
        if data.heads not in (None, 1):
            raise _invalid("With Q, K, V given directly there is one head.")
        heads_q = [(_grid(data.q, "Q"), _grid(data.k, "K"), _grid(data.v, "V"))]
    else:
        x = _grid(data.x, "X (or Q, K and V)")
        if data.heads is None:
            raise _convention(
                "Say how many heads (1 or 2); the columns of W_Q, W_K, W_V are split among them."
            )
        h = data.heads
        wq, wk, wv = (
            _grid(g, nm, MAX_WIDTH, MAX_WIDTH * MAX_HEADS)
            for g, nm in ((data.w_q, "W_Q"), (data.w_k, "W_K"), (data.w_v, "W_V"))
        )
        for nm, wm in (("W_Q", wq), ("W_K", wk), ("W_V", wv)):
            if wm.rows != x.cols:
                raise _shape(f"{nm} must have {x.cols} rows (the width of X).")
            if wm.cols % h:
                raise _shape(f"{nm} has {wm.cols} columns, not a multiple of {h} heads.")
        if wq.cols != wk.cols:
            raise _shape("W_Q and W_K need the same number of columns.")
        qa, ka, va = x * wq, x * wk, x * wv
        dk, dv = wq.cols // h, wv.cols // h
        heads_q = [
            (
                qa[:, i * dk : (i + 1) * dk],
                ka[:, i * dk : (i + 1) * dk],
                va[:, i * dv : (i + 1) * dv],
            )
            for i in range(h)
        ]
        if data.w_o is not None:
            w_o = _grid(data.w_o, "W_O", h * dv, MAX_WIDTH)
            if w_o.rows != h * dv:
                raise _shape(f"W_O must have {h * dv} rows (heads x d_v).")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    outputs: list[sp.Matrix] = []
    mp_outputs: list[mp.matrix] = []
    for idx, (q, k, v) in enumerate(heads_q):
        if q.shape != k.shape or k.rows != v.rows or q.rows != k.rows:
            raise _shape("Q and K must have the same shape, and V the same number of rows.")
        dk = q.cols
        scale = _scale_of(data, dk)
        tag = f"Head {idx + 1}: " if len(heads_q) > 1 else ""
        scores, weights, out = _attend(q, k, v, scale, causal)
        outputs.append(out)
        rows.append(row(f"{tag}Scale applied to q . k", scale))
        rows += _head_rows(tag, scores, weights, out, causal)
        n = q.rows
        checks.append(
            check(
                f"{tag}Every weight row sums to 1 exactly",
                all(_is_zero(sum(weights[i, j] for j in range(n)) - 1) for i in range(n)),
            )
        )
        checks.append(
            check(
                f"{tag}Masked entries are exactly 0"
                if causal
                else f"{tag}Every weight is strictly positive",
                all(weights[i, j] == 0 for i in range(n) for j in range(n) if causal and j > i)
                if causal
                else all(weights[i, j].is_positive for i in range(n) for j in range(n)),
            )
        )
        mp_w, mp_out = _mp_attend(q, k, v, scale, causal)
        mp_outputs.append(mp_out)
        checks.append(
            check(
                f"{tag}Weights and output agree with an independent mpmath recomputation at 60 digits",
                _close_matrix(weights, mp_w) and _close_matrix(out, mp_out),
            )
        )
        if data.loss_weights is not None and not direct:
            raise _invalid("The gradient is available with Q, K, V given directly (one head).")
        if data.loss_weights is not None:
            c = _grid(data.loss_weights, "the loss weights c")
            if c.shape != out.shape:
                raise _shape(f"c must be {out.rows} x {out.cols}, the shape of the output.")
            dq, dk_, dv_ = _attention_gradients(q, k, v, scale, weights, c)
            rows += [
                row(
                    "Loss L = sum(c * output) (exact)",
                    sp.simplify(
                        sum(c[i, j] * out[i, j] for i in range(out.rows) for j in range(out.cols))
                    ),
                ),
                row("dL/dQ (backpropagation, exact)", dq),
                row("dL/dK (backpropagation, exact)", dk_),
                row("dL/dV (backpropagation, exact)", dv_),
                row("dL/dV (30 digits)", _digits(dv_)),
            ]
            checks.append(
                check(
                    "dL/dQ, dL/dK, dL/dV agree with central differences of the original objective (h = 1e-20, 60 digits)",
                    _gradient_fd_ok(q, k, v, scale, causal, c, (dq, dk_, dv_)),
                )
            )
    final = sp.Matrix.hstack(*outputs)
    mp_final = mp.matrix(final.rows, final.cols)
    with mp.workdps(DIGITS):
        cursor = 0
        for m_out in mp_outputs:
            for i in range(m_out.rows):
                for j in range(m_out.cols):
                    mp_final[i, cursor + j] = m_out[i, j]
            cursor += m_out.cols
    if len(heads_q) > 1 or w_o is not None:
        rows.append(row("Concatenated heads", final))
    if w_o is not None:
        projected = final * w_o
        rows += [
            row("Multi-head output = concat W_O (exact)", projected),
            row("Multi-head output (30 digits)", _digits(projected)),
        ]
        with mp.workdps(DIGITS):
            checks.append(
                check(
                    "The projected output agrees with an independent mpmath product at 60 digits",
                    _close_matrix(projected, mp_final * to_mp(w_o)),
                )
            )
    conditions = [
        "Rows are positions (queries), columns are the positions attended to; softmax is taken along each row.",
        "A causal mask is applied."
        if causal
        else "No mask is applied (the causal field was left out or false).",
    ]
    return _finish(
        "attention", rows, checks, "Scaled dot-product attention on the given numbers.", conditions
    )


# --- positional encodings -----------------------------------------------------------------------------


def _rot(theta: sp.Expr) -> sp.Matrix:
    return sp.Matrix([[sp.cos(theta), sp.sin(theta)], [-sp.sin(theta), sp.cos(theta)]])


def _positional(data: TransformerInput) -> TransformerResult:
    d = data.d_model
    if d is None:
        raise _missing("d_model (the width of the encoding)")
    if d % 2 or d > 8:
        raise _invalid("d_model must be even and at most 8 here.")
    if data.base is None:
        raise _convention("Give the base of the frequencies (there is no default here).")
    base = rational(data.base)
    if base <= 0:
        raise _invalid("The base must be positive.")
    ps = [_integer(t, "a position") for t in (data.positions or [])]
    if not ps:
        raise _missing("the positions")
    if len(ps) > 8 or min(ps) < 0:
        raise _invalid("Give at most 8 non-negative integer positions.")
    kk = _integer(data.shift, "the shift k")
    omegas = [base ** sp.Rational(-2 * i, d) for i in range(d // 2)]

    def pe(p: int) -> sp.Matrix:
        out = sp.zeros(1, d)
        for i, w in enumerate(omegas):
            out[0, 2 * i], out[0, 2 * i + 1] = sp.sin(p * w), sp.cos(p * w)
        return out

    rows: list[FieldToolRow] = [row("Frequencies omega_i = base^(-2i/d)", sp.Matrix([omegas]))]
    table = sp.Matrix.vstack(*[pe(p) for p in ps])
    rows += [
        row("PE for the positions (rows, exact)", table),
        row("PE (30 digits)", _digits(table)),
    ]
    mp_ok = True
    for i, w in enumerate(omegas):
        m_k = _rot(kk * w)
        rows.append(row(f"M({kk}) for the pair (2i, 2i+1), i = {i} (rotation by k omega_i)", m_k))
        for p in ps:
            lhs = pe(p + kk)[0, 2 * i : 2 * i + 2].T
            rhs = m_k * pe(p)[0, 2 * i : 2 * i + 2].T
            with mp.workdps(DIGITS):
                mp_ok &= all(_close(lhs[j] - rhs[j], mp.mpf(0)) for j in range(2))
    pp, kk_s, om = sp.symbols("p k omega", real=True)
    sym_lhs = sp.Matrix([sp.sin((pp + kk_s) * om), sp.cos((pp + kk_s) * om)])
    sym_rhs = _rot(kk_s * om) * sp.Matrix([sp.sin(pp * om), sp.cos(pp * om)])
    symbolic = _zero_matrix((sym_lhs - sym_rhs).applyfunc(sp.expand_trig))
    orthogonal = _zero_matrix(
        (_rot(kk_s * om).T * _rot(kk_s * om) - sp.eye(2)).applyfunc(sp.trigsimp)
    )
    checks = [
        check(
            "PE(p + k) = M(k) PE(p) proved with symbolic p, k and omega, then specialised", symbolic
        ),
        check(
            "PE(p + k) and M(k) PE(p) agree at 60 digits (mpmath) for every given position and frequency",
            mp_ok,
        ),
        check("M(k) is a rotation: M^T M = I (symbolic)", orthogonal),
    ]
    return _finish(
        "positional",
        rows,
        checks,
        "Sinusoidal positional encodings and their relative-position relation.",
        [
            "PE(p, 2i) = sin(p omega_i), PE(p, 2i+1) = cos(p omega_i), with the base you gave.",
            "The relation holds for each pair of coordinates (2i, 2i+1) with its own rotation M(k).",
        ],
    )


def _pairs(vec: sp.Matrix, pairing: str) -> list[tuple[int, int]]:
    half = vec.rows // 2
    return (
        [(2 * i, 2 * i + 1) for i in range(half)]
        if pairing == "adjacent"
        else [(i, i + half) for i in range(half)]
    )


def _rope_apply(
    vec: sp.Matrix, pos: int, thetas: list[sp.Expr], pairs: list[tuple[int, int]]
) -> sp.Matrix:
    out = vec.copy()
    for (a, b), th in zip(pairs, thetas, strict=True):
        c, s = sp.cos(pos * th), sp.sin(pos * th)
        out[a], out[b] = vec[a] * c - vec[b] * s, vec[a] * s + vec[b] * c
    return out


def _rope(data: TransformerInput) -> TransformerResult:
    q = _vec(data.rope_q, "the query vector")
    kv = _vec(data.rope_k, "the key vector")
    if q.rows != kv.rows or q.rows % 2:
        raise _shape("The query and key need the same even length.")
    if data.base is None:
        raise _convention("Give the base of the rotation frequencies (there is no default here).")
    if data.pairing is None:
        raise _convention(
            "Say which coordinates rotate together: adjacent (2i, 2i+1) or half_split (i, i + d/2)."
        )
    base = rational(data.base)
    if base <= 0:
        raise _invalid("The base must be positive.")
    m, n = _integer(data.pos_m, "the query position m"), _integer(data.pos_n, "the key position n")
    s = _integer(data.shift, "the common shift s of the two positions")
    dim = q.rows
    thetas = [base ** sp.Rational(-2 * i, dim) for i in range(dim // 2)]
    pairs = _pairs(q, data.pairing)
    rq, rk = _rope_apply(q, m, thetas, pairs), _rope_apply(kv, n, thetas, pairs)
    inner = sp.simplify((rq.T * rk)[0])
    rel = _rope_apply(kv, n - m, thetas, pairs)
    relative = sp.simplify((q.T * rel)[0])
    inner_shift = sp.simplify(
        (_rope_apply(q, m + s, thetas, pairs).T * _rope_apply(kv, n + s, thetas, pairs))[0]
    )
    rows = [
        row("Angles theta_i = base^(-2i/d)", sp.Matrix([thetas])),
        row(f"R_{m} q", rq),
        row(f"R_{n} k", rk),
        row(f"<R_{m} q, R_{n} k>", inner),
        row(f"q . R_{n - m} k (depends on n - m only)", relative),
        row(f"<R_{m + s} q, R_{n + s} k> (both positions shifted by {s})", inner_shift),
        row("Inner product (30 digits)", _digits(inner)),
    ]
    a_s, b_s, q0, q1, k0, k1 = sp.symbols("A B q0 q1 k0 k1", real=True)
    direct = (
        sp.Matrix([[sp.cos(a_s), -sp.sin(a_s)], [sp.sin(a_s), sp.cos(a_s)]]) * sp.Matrix([q0, q1])
    ).dot(
        sp.Matrix([[sp.cos(b_s), -sp.sin(b_s)], [sp.sin(b_s), sp.cos(b_s)]]) * sp.Matrix([k0, k1])
    )
    relative_form = sp.Matrix([q0, q1]).dot(
        sp.Matrix([[sp.cos(b_s - a_s), -sp.sin(b_s - a_s)], [sp.sin(b_s - a_s), sp.cos(b_s - a_s)]])
        * sp.Matrix([k0, k1])
    )
    symbolic = _is_zero(sp.expand_trig(direct - relative_form))
    with mp.workdps(DIGITS):

        def mp_inner(a: int, b: int) -> mp.mpf:
            total = mp.mpf(0)
            for (i, j), th in zip(pairs, thetas, strict=True):
                ta, tb = a * _mp(th), b * _mp(th)
                qa, qb, ka, kb = _mp(q[i]), _mp(q[j]), _mp(kv[i]), _mp(kv[j])
                rqa, rqb = qa * mp.cos(ta) - qb * mp.sin(ta), qa * mp.sin(ta) + qb * mp.cos(ta)
                rka, rkb = ka * mp.cos(tb) - kb * mp.sin(tb), ka * mp.sin(tb) + kb * mp.cos(tb)
                total += rqa * rka + rqb * rkb
            return total

        base_value = mp_inner(m, n)
        numeric_ok = (
            _close(inner, base_value)
            and _close(inner_shift, base_value)
            and _close(relative, base_value)
        )
    checks = [
        check(
            "<R_a q, R_b k> = q . R_(b-a) k proved with symbolic angles A, B and entries q, k",
            symbolic,
        ),
        check(
            "The inner products at (m, n), at (m + s, n + s) and the relative form agree at 60 digits (mpmath, own rotation code)",
            numeric_ok,
        ),
        check(
            "Rotations preserve length: |R_m q|^2 = |q|^2 exactly",
            _is_zero(sp.expand_trig((rq.T * rq)[0] - (q.T * q)[0]))
            or _close((rq.T * rq)[0], _mp((q.T * q)[0])),
        ),
    ]
    return _finish(
        "rope",
        rows,
        checks,
        "Rotary position embedding of one query and one key.",
        [
            f"Pairing: {data.pairing}. Position {m} for the query, {n} for the key; the product depends only on n - m."
        ],
    )


# --- counts -------------------------------------------------------------------------------------------


def _shapes(data: TransformerInput) -> tuple[list[tuple[str, tuple[int, ...]]], dict[str, int]]:
    """The itemised tensor list (name, shape) and the derived sizes."""
    need = {
        "d_model": data.d_model,
        "n_layers": data.n_layers,
        "n_heads": data.n_heads,
        "d_ff": data.d_ff,
        "vocab": data.vocab,
    }
    for name, value in need.items():
        if value is None:
            raise _missing(name)
    assert data.d_model and data.n_layers and data.n_heads and data.d_ff and data.vocab  # noqa: S101
    if data.tied_embeddings is None:
        raise _convention(
            "Say whether the output matrix is tied to the input embedding (yes or no)."
        )
    if data.biases is None:
        raise _convention("Say whether linear layers and norms have biases (yes or no).")
    if data.norm is None:
        raise _convention("Say which normalisation: layernorm or rmsnorm.")
    if data.ffn is None:
        raise _convention(
            "Say which feed-forward block: mlp (two matrices) or swiglu (three matrices)."
        )
    if data.position_encoding is None:
        raise _convention(
            "Say whether positions are learned (a table) or parameter-free (rotary, sinusoidal)."
        )
    d, nl, nh = data.d_model, data.n_layers, data.n_heads
    dh = data.d_head if data.d_head is not None else (d // nh if d % nh == 0 else 0)
    if dh == 0:
        raise _invalid("d_model is not divisible by n_heads; give d_head.")
    nkv = data.n_kv_heads if data.n_kv_heads is not None else nh
    if nh % nkv:
        raise _invalid("n_heads must be a multiple of n_kv_heads.")
    bias = bool(data.biases)
    tensors: list[tuple[str, tuple[int, ...]]] = [("token embedding", (data.vocab, d))]
    if data.position_encoding == "learned":
        if data.n_ctx is None:
            raise _missing("n_ctx (the table has one row per position)")
        tensors.append(("learned position table", (data.n_ctx, d)))
    for layer in range(nl):
        t = f"layer {layer + 1} "
        tensors += [
            (t + "W_Q", (d, nh * dh)),
            (t + "W_K", (d, nkv * dh)),
            (t + "W_V", (d, nkv * dh)),
            (t + "W_O", (nh * dh, d)),
        ]
        if bias:
            tensors += [
                (t + "b_Q", (nh * dh,)),
                (t + "b_K", (nkv * dh,)),
                (t + "b_V", (nkv * dh,)),
                (t + "b_O", (d,)),
            ]
        if data.ffn == "mlp":
            tensors += [(t + "W_1", (d, data.d_ff)), (t + "W_2", (data.d_ff, d))]
            if bias:
                tensors += [(t + "b_1", (data.d_ff,)), (t + "b_2", (d,))]
        else:
            tensors += [
                (t + "W_gate", (d, data.d_ff)),
                (t + "W_up", (d, data.d_ff)),
                (t + "W_down", (data.d_ff, d)),
            ]
            if bias:
                tensors += [
                    (t + "b_gate", (data.d_ff,)),
                    (t + "b_up", (data.d_ff,)),
                    (t + "b_down", (d,)),
                ]
        for which in ("norm 1", "norm 2"):
            tensors.append((t + which + " gain", (d,)))
            if data.norm == "layernorm" and bias:
                tensors.append((t + which + " bias", (d,)))
    tensors.append(("final norm gain", (d,)))
    if data.norm == "layernorm" and bias:
        tensors.append(("final norm bias", (d,)))
    if not data.tied_embeddings:
        tensors.append(("output (unembedding) matrix", (data.vocab, d)))
    return tensors, {"d": d, "nl": nl, "nh": nh, "nkv": nkv, "dh": dh}


def _numel(shape: tuple[int, ...]) -> int:
    total = 1
    for s in shape:
        total *= s
    return total


def _closed_form_params(data: TransformerInput, sizes: dict[str, int]) -> tuple[int, int]:
    """(total, non-embedding) parameter counts from the formulas, without listing tensors."""
    assert data.d_model and data.d_ff and data.vocab  # noqa: S101
    d, dff, v = data.d_model, data.d_ff, data.vocab
    nh, nkv, dh, nl = sizes["nh"], sizes["nkv"], sizes["dh"], sizes["nl"]
    b = 1 if data.biases else 0
    attn = d * nh * dh + 2 * d * nkv * dh + nh * dh * d + b * (nh * dh + 2 * nkv * dh + d)
    ffn = (2 if data.ffn == "mlp" else 3) * d * dff + b * (
        (dff + d) if data.ffn == "mlp" else (2 * dff + d)
    )
    norm = d * (2 if (data.norm == "layernorm" and b) else 1)
    non_emb = nl * (attn + ffn + 2 * norm) + norm
    emb = (
        v * d
        + (0 if data.tied_embeddings else v * d)
        + (data.n_ctx * d if data.position_encoding == "learned" and data.n_ctx else 0)
    )
    return non_emb + emb, non_emb


def _counts(data: TransformerInput) -> TransformerResult:
    tensors, sz = _shapes(data)
    assert data.d_model and data.vocab  # noqa: S101
    total_items = sum(_numel(s) for _, s in tensors)
    emb_items = sum(
        _numel(s)
        for name, s in tensors
        if name in ("token embedding", "learned position table", "output (unembedding) matrix")
    )
    total_formula, non_emb_formula = _closed_form_params(data, sz)
    rows = [
        row("Parameters N (all tensors)", f"{total_formula}"),
        row(
            "Embedding parameters (token table, position table, untied output matrix)",
            f"{total_formula - non_emb_formula}",
        ),
        row("Non-embedding parameters N_ne (blocks and final norm)", f"{non_emb_formula}"),
    ]
    for name in ("token embedding", "layer 1 W_Q", "layer 1 W_K", "layer 1 W_V", "layer 1 W_O"):
        shape = next((s for nm, s in tensors if nm == name), None)
        if shape is not None:
            rows.append(row(f"Itemised: {name} {shape}", f"{_numel(shape)}"))
    checks = [
        check(
            "The closed-form total equals the itemised sum over every tensor shape",
            total_formula == total_items,
        ),
        check(
            "The closed-form non-embedding count equals the itemised sum without embeddings",
            non_emb_formula == total_items - emb_items,
        ),
    ]
    conditions = [
        "Multi-head attention: n_kv_heads = n_heads."
        if data.n_kv_heads is None
        else f"Grouped-query attention with {sz['nkv']} key/value heads.",
        f"d_head = {sz['dh']}, per-head width used for every projection.",
        "Counts include the biases and norm shifts only if you said biases are present.",
    ]
    if data.n_ctx is not None:
        nl, dh, nkv, nh = sz["nl"], sz["dh"], sz["nkv"], sz["nh"]
        d_attn = nh * dh
        flops_n = 2 * non_emb_formula
        flops_ctx = 2 * nl * data.n_ctx * d_attn
        rows += [
            row("Forward FLOPs per token: 2 N_ne", f"{flops_n}"),
            row(
                "Forward FLOPs per token: 2 n_layers n_ctx d_attn (attention over the context)",
                f"{flops_ctx}",
            ),
            row("Forward FLOPs per token, Kaplan et al. approximation", f"{flops_n + flops_ctx}"),
            row(
                "Extra, not in that approximation: logits 2 V d_model",
                f"{2 * data.vocab * data.d_model}",
            ),
        ]
        item_ne = total_items - emb_items
        checks.append(
            check(
                "The FLOPs terms recomputed from the itemised tensors agree",
                2 * item_ne + 2 * nl * data.n_ctx * d_attn == flops_n + flops_ctx,
            )
        )
        conditions.append(
            "Forward FLOPs use the approximation C = 2N + 2 n_layers n_ctx d_attn with N the non-embedding "
            "parameters (Kaplan et al. 2020); it is an estimate, not a measurement."
        )
        if data.bytes_per_element is not None:
            kv_formula = 2 * nl * data.n_ctx * nkv * dh * data.bytes_per_element
            rows.append(
                row("KV cache bytes = 2 n_layers n_ctx n_kv d_head x bytes", f"{kv_formula}")
            )
            kv_items = (
                sum(2 * _numel((data.n_ctx, nkv, dh)) for _ in range(nl)) * data.bytes_per_element
            )
            checks.append(
                check(
                    "The KV-cache size equals the itemised K and V tensors of every layer",
                    kv_formula == kv_items,
                )
            )
    if data.param_basis is not None:
        n_used = total_formula if data.param_basis == "total" else non_emb_formula
        rows.append(row(f"N used below ({data.param_basis} parameters)", f"{n_used}"))
        if data.tokens is not None:
            tokens = rational(data.tokens)
            rows.append(
                row(
                    "Training compute C = 6 N D (FLOPs, approximation)",
                    sp.Integer(6) * n_used * tokens,
                )
            )
            checks.append(
                check(
                    "6 N D recomputed from the itemised count",
                    sp.Integer(6)
                    * (total_items if data.param_basis == "total" else total_items - emb_items)
                    * tokens
                    == 6 * n_used * tokens,
                )
            )
        rows.append(
            row(
                "Chinchilla rule of thumb D = 20 N (tokens)",
                f"{20 * n_used}",
                "an empirical fit of Hoffmann et al. 2022, not a law",
            )
        )
        conditions.append(
            "D = 20 N is an empirical fit to the compute-optimal runs of one study; it is shown as a rule of thumb."
        )
    elif data.tokens is not None:
        raise _convention("Say whether N in 6 N D means total or non-embedding parameters.")
    return _finish(
        "counts",
        rows,
        checks,
        "Parameter, FLOP and memory counts of a decoder-only Transformer.",
        conditions,
    )


# --- layer norm and residual --------------------------------------------------------------------------


def _ln_row(
    xs: list[sp.Expr], gain: list[sp.Expr], bias: list[sp.Expr], eps: sp.Rational
) -> list[sp.Expr]:
    d = len(xs)
    mean = sum(xs) / d
    var = sum((t - mean) ** 2 for t in xs) / d
    inv = 1 / sp.sqrt(var + eps)
    return [gain[j] * (xs[j] - mean) * inv + bias[j] for j in range(d)]


def _block_row(
    kind: str,
    xs: list[sp.Expr],
    w: sp.Matrix,
    gain: list[sp.Expr],
    bias: list[sp.Expr],
    eps: sp.Rational,
) -> list[sp.Expr]:
    def f(z: list[sp.Expr]) -> list[sp.Expr]:
        return [sum(z[i] * w[i, j] for i in range(len(z))) for j in range(w.cols)]

    if kind == "pre":
        branch = f(_ln_row(xs, gain, bias, eps))
        return [xs[j] + branch[j] for j in range(len(xs))]
    summed = [a + b for a, b in zip(xs, f(xs), strict=True)]
    return _ln_row(summed, gain, bias, eps)


def _mp_block_row(
    kind: str, xs: list[mp.mpf], w: sp.Matrix, gain: list[mp.mpf], bias: list[mp.mpf], eps: mp.mpf
) -> list[mp.mpf]:
    """Independent mpmath version (written with explicit loops over mp numbers)."""
    d = len(xs)

    def ln(z: list[mp.mpf]) -> list[mp.mpf]:
        mean = mp.fsum(z) / d
        var = mp.fsum((t - mean) ** 2 for t in z) / d
        s = mp.sqrt(var + eps)
        return [gain[j] * (z[j] - mean) / s + bias[j] for j in range(d)]

    def f(z: list[mp.mpf]) -> list[mp.mpf]:
        return [mp.fsum(z[i] * _mp(w[i, j]) for i in range(d)) for j in range(d)]

    if kind == "pre":
        br = f(ln(xs))
        return [xs[j] + br[j] for j in range(d)]
    return ln([xs[j] + f(xs)[j] for j in range(d)])


def _block_gradient_fd_ok(
    kind: str,
    x: sp.Matrix,
    w: sp.Matrix,
    gain: list[sp.Expr],
    bias: list[sp.Expr],
    eps: sp.Rational,
    c: sp.Matrix,
    grad: sp.Matrix,
) -> bool:
    """Central differences of L = sum(c * y) with the independent mpmath block."""
    with mp.workdps(DIGITS):
        cm = to_mp(c)
        g_mp, b_mp, e_mp = [_mp(t) for t in gain], [_mp(t) for t in bias], _mp(eps)
        d = x.cols
        for i in range(x.rows):
            for j in range(d):
                values = []
                for sign in (1, -1):
                    xs = [_mp(t) for t in x.row(i)]
                    xs[j] += sign * FD_STEP
                    y = _mp_block_row(kind, xs, w, g_mp, b_mp, e_mp)
                    values.append(mp.fsum(cm[i, t] * y[t] for t in range(d)))
                approx = (values[0] - values[1]) / (2 * FD_STEP)
                if abs(approx - _mp(grad[i, j])) > FD_TOL * max(1, abs(approx)):
                    return False
        return True


def _layer_norm_residual(data: TransformerInput) -> TransformerResult:
    x = _grid(data.x, "X")
    w = _grid(data.w, "the sublayer matrix W")
    if w.shape != (x.cols, x.cols):
        raise _shape(f"W must be {x.cols} x {x.cols} so the residual sum is defined.")
    if data.epsilon is None:
        raise _convention("Give the epsilon inside sqrt(var + epsilon).")
    eps = rational(data.epsilon)
    if eps < 0:
        raise _invalid("epsilon must not be negative.")
    d = x.cols
    gain = [sp.Integer(1)] * d if data.ln_gain is None else list(_vec(data.ln_gain, "the gain", d))
    bias = [sp.Integer(0)] * d if data.ln_bias is None else list(_vec(data.ln_bias, "the bias", d))
    if len(gain) != d or len(bias) != d:
        raise _shape("The gain and bias need one entry per column of X.")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    c = _grid(data.loss_weights, "c") if data.loss_weights is not None else None
    if c is not None and c.shape != x.shape:
        raise _shape("c must have the shape of X.")
    for kind, title in (("pre", "Pre-LN: y = x + F(LN(x))"), ("post", "Post-LN: y = LN(x + F(x))")):
        out = sp.Matrix(
            [
                [sp.simplify(e) for e in _block_row(kind, list(x.row(i)), w, gain, bias, eps)]
                for i in range(x.rows)
            ]
        )
        rows += [
            row(f"{title}, output (exact)", out),
            row(f"{title}, output (30 digits)", _digits(out)),
        ]
        with mp.workdps(DIGITS):
            mp_out = mp.matrix(x.rows, d)
            for i in range(x.rows):
                vals = _mp_block_row(
                    kind,
                    [_mp(t) for t in x.row(i)],
                    w,
                    [_mp(t) for t in gain],
                    [_mp(t) for t in bias],
                    _mp(eps),
                )
                for j in range(d):
                    mp_out[i, j] = vals[j]
            checks.append(
                check(
                    f"{title}: output agrees with an independent mpmath block at 60 digits",
                    _close_matrix(out, mp_out),
                )
            )
        if c is not None:
            grad = sp.zeros(x.rows, d)
            for i in range(x.rows):
                syms = sp.symbols(f"x0:{d}", real=True)
                y = _block_row(kind, list(syms), w, gain, bias, eps)
                loss = sum(c[i, j] * y[j] for j in range(d))
                for j in range(d):
                    grad[i, j] = sp.simplify(
                        sp.diff(loss, syms[j]).subs(dict(zip(syms, x.row(i), strict=True)))
                    )
            norm = sp.sqrt(sp.simplify(sum(g**2 for g in grad)))
            rows += [
                row(f"{title}: dL/dX for L = sum(c * y)", grad),
                row(f"{title}: Frobenius norm of dL/dX", sp.simplify(norm)),
                row(f"{title}: norm (30 digits)", _digits(norm)),
            ]
            with mp.workdps(DIGITS):
                ok = _block_gradient_fd_ok(kind, x, w, gain, bias, eps, c, grad)
                checks.append(
                    check(
                        f"{title}: dL/dX agrees with central differences (h = 1e-20, 60 digits)", ok
                    )
                )
            if kind == "pre":
                branch = (grad - c).applyfunc(sp.simplify)
                rows += [
                    row("Pre-LN: gradient through the residual (identity) path = c", c),
                    row("Pre-LN: gradient through the LN and sublayer branch = dL/dX - c", branch),
                ]
                checks.append(
                    check(
                        "Pre-LN: the identity path contributes exactly c (dL/dX - c is the branch alone)",
                        _zero_matrix(grad - (c + branch)),
                    )
                )
    return _finish(
        "layer_norm_residual",
        rows,
        checks,
        "Pre-LN and post-LN residual blocks on the given numbers.",
        [
            "LayerNorm uses the biased variance (divide by d) and the epsilon you gave; with no gain or bias given, gain 1 and bias 0.",
            "The sublayer is the linear map F(z) = z W; each row of X is one position and rows are independent.",
        ],
    )


# --- sampling -----------------------------------------------------------------------------------------


def _ge(value: sp.Expr, p: sp.Rational) -> bool:
    diff = sp.simplify(value - p)
    if diff.is_Rational:
        return bool(diff >= 0)
    with mp.workdps(DIGITS):
        approx = _mp(diff)
    if abs(approx) < mp.mpf("1e-40"):
        raise _Refusal(
            Status.NOT_VERIFIED,
            "undecidable",
            "The cumulative mass is too close to p to decide at 60 digits.",
        )
    return bool(approx > 0)


def _entropy(probs: list[sp.Expr]) -> sp.Expr:
    return sp.simplify(-sum((p * sp.log(p) for p in probs if p != 0), sp.Integer(0)))


def _renormalise(probs: dict[int, sp.Expr], keep: list[int]) -> dict[int, sp.Expr]:
    total = sp.simplify(sum(probs[i] for i in keep))
    return {i: sp.simplify(probs[i] / total) for i in keep}


def _cut(
    logits: list[sp.Rational],
    probs: dict[int, sp.Expr],
    kind: str,
    k: int | None,
    p: sp.Rational | None,
    tie: str | None,
) -> tuple[list[int], int]:
    """Indices kept and the size of the minimal prefix before any tie rule extends it."""
    order = sorted(probs, key=lambda i: (-logits[i], i))
    if kind == "k":
        assert k is not None  # noqa: S101
        cut = min(k, len(order))
    else:
        assert p is not None  # noqa: S101
        cum: sp.Expr = sp.Integer(0)
        cut = len(order)
        for pos, i in enumerate(order):
            cum = sp.simplify(cum + probs[i])
            if _ge(cum, p):
                cut = pos + 1
                break
    kept = order[:cut]
    if cut < len(order) and logits[order[cut - 1]] == logits[order[cut]]:
        if tie is None:
            raise _convention(
                "Tokens tie at the cut-off; say whether to keep the lower index only (lower_index_first) or every tied token (keep_all_ties)."
            )
        if tie == "keep_all_ties":
            kept = [i for i in order if logits[i] >= logits[order[cut - 1]]]
    return sorted(kept), cut


def _min_subset_size(masses: list[mp.mpf], p: mp.mpf) -> int:
    for size in range(1, len(masses) + 1):
        for combo in itertools.combinations(masses, size):
            if mp.fsum(combo) >= p - mp.mpf("1e-50"):
                return size
    return len(masses)


def _sampling(data: TransformerInput) -> TransformerResult:
    if data.logits is None or (data.logits and isinstance(data.logits[0], list)):
        raise _missing("logits as one list of numbers")
    z = [rational(t) for t in data.logits]  # type: ignore[arg-type]
    if len(z) > 8:
        raise _Refusal(Status.UNSUPPORTED, "too_large", "At most 8 logits.")
    if data.temperature is None:
        raise _convention("Give the temperature T (T = 1 means the plain softmax).")
    temp = rational(data.temperature)
    if temp <= 0:
        raise _invalid("The temperature must be positive.")
    p_val = rational(data.top_p) if data.top_p is not None else None
    if p_val is not None and not (0 < p_val <= 1):
        raise _invalid("top_p must be in (0, 1].")
    if data.top_k is not None and data.top_p is not None and data.filter_order is None:
        raise _convention(
            "With both filters, say which goes first (top_k_first or top_p_first): the result depends on the order."
        )
    scaled = [t / temp for t in z]
    full = {i: pr for i, pr in enumerate(_softmax_exact(scaled))}
    n = len(z)
    rows = [
        row("Logits / T", sp.Matrix([scaled])),
        row("Softmax probabilities (exact)", sp.Matrix([[full[i] for i in range(n)]])),
        row("Softmax probabilities (30 digits)", _digits(sp.Matrix([[full[i] for i in range(n)]]))),
        row("Entropy of the softmax distribution (nats)", _entropy(list(full.values()))),
        row("Entropy (30 digits)", _digits(_entropy(list(full.values())))),
    ]
    checks: list[FieldToolCheck] = [
        check("The softmax probabilities sum to 1 exactly", _is_zero(sum(full.values()) - 1))
    ]
    current = full
    steps: list[str] = []
    if data.top_k is not None:
        steps.append("k")
    if data.top_p is not None:
        steps.append("p")
    if data.filter_order == "top_p_first":
        steps.reverse()
    min_ok = True
    for step in steps:
        if step == "k":
            kept, _ = _cut(z, current, "k", data.top_k, None, data.tie_rule)
        else:
            kept, base_size = _cut(z, current, "p", None, p_val, data.tie_rule)
            with mp.workdps(DIGITS):
                masses = [_mp(current[i]) for i in current]
                assert p_val is not None  # noqa: S101
                min_ok &= _min_subset_size(masses, _mp(p_val)) == base_size
        current = _renormalise(current, kept)
        label = f"top-k (k = {data.top_k})" if step == "k" else f"top-p (p = {data.top_p})"
        rows.append(
            row(
                f"Kept after {label}: positions (1-based)",
                sp.Matrix([[i + 1 for i in sorted(current)]]),
            )
        )
    final = [current.get(i, sp.Integer(0)) for i in range(n)]
    if steps:
        rows += [
            row("Final distribution (exact)", sp.Matrix([final])),
            row("Final distribution (30 digits)", _digits(sp.Matrix([final]))),
            row("Entropy of the final distribution (nats)", _entropy(final)),
            row("Entropy (30 digits)", _digits(_entropy(final))),
        ]
    with mp.workdps(DIGITS):
        t_mp = _mp(temp)
        e = [mp.exp(_mp(t) / t_mp) for t in z]
        zt = mp.fsum(e)
        mp_full = [v / zt for v in e]
        ok_full = all(_close(full[i], mp_full[i]) for i in range(n))
        mass = [mp_full[i] if i in current else mp.mpf(0) for i in range(n)]
        mz = mp.fsum(mass)
        mp_final = (
            [m / mz for m in mass]
            if steps and data.filter_order != "top_p_first" and not (data.top_k and data.top_p)
            else None
        )
        if mp_final is not None:
            ok_final = all(_close(final[i], mp_final[i]) for i in range(n))
        else:
            ok_final = _close(sum(final), mp.mpf(1))
        ent_mp = -mp.fsum(
            m * mp.log(m) for m in (mp_final or [mp.mpf(_mp(f)) for f in final]) if m > 0
        )
        ok_entropy = _close(
            _entropy(final if steps else list(full.values())),
            ent_mp if steps else -mp.fsum(m * mp.log(m) for m in mp_full),
        )
    checks += [
        check(
            "Probabilities agree with an independent mpmath softmax at 60 digits",
            ok_full and ok_final,
        ),
        check("The entropy agrees with an independent mpmath sum at 60 digits", ok_entropy),
    ]
    if steps:
        checks.append(
            check("The renormalised distribution sums to 1 exactly", _is_zero(sum(final) - 1))
        )
        checks.append(
            check(
                "Removed tokens have probability exactly 0",
                all(final[i] == 0 for i in range(n) if i not in current),
            )
        )
    if data.top_p is not None:
        checks.append(
            check(
                "The top-p set is minimal: no smaller subset of the tokens reaches mass p (brute force over all subsets, 60 digits)",
                min_ok,
            )
        )
    return _finish(
        "sampling",
        rows,
        checks,
        "Temperature, top-k and top-p applied to the given logits.",
        [
            "Order: logits divided by T, softmax, then the filters, each followed by renormalisation.",
            "Top-p keeps the smallest set of most probable tokens whose mass reaches p (at least p).",
            "Ties at a cut-off follow the rule you gave."
            if data.tie_rule
            else "No tie at a cut-off needed a rule.",
        ],
    )


# --- SFT loss -----------------------------------------------------------------------------------------


def _nll_exact(zs: list[sp.Expr], target: int) -> sp.Expr:
    return sp.simplify(sp.log(sp.Add(*[sp.exp(t) for t in zs])) - zs[target - 1])


def _sft_loss(data: TransformerInput) -> TransformerResult:
    if data.logits is None or not data.logits or not isinstance(data.logits[0], list):
        raise _missing("logits as rows of numbers, one row per position")
    lg = _grid(data.logits, "the logits", MAX_LEN * 2, 8)
    targets = [_integer(t, "a target") for t in (data.targets or [])]
    if len(targets) != lg.rows:
        raise _shape(f"Give one target per row of logits ({lg.rows}).")
    if any(t < 1 or t > lg.cols for t in targets):
        raise _invalid(f"Targets are 1-based token numbers between 1 and {lg.cols}.")
    mask = (
        [int(_integer(t, "a mask value")) for t in data.loss_mask]
        if data.loss_mask
        else [1] * lg.rows
    )
    if len(mask) != lg.rows or any(t not in (0, 1) for t in mask):
        raise _shape("The loss mask needs one 0 or 1 per position.")
    if sum(mask) == 0:
        raise _invalid("Every position is masked; there is nothing to average.")
    nll: list[sp.Expr] = []
    for i in range(lg.rows):
        zs = list(lg.row(i))
        nll.append(_nll_exact(zs, targets[i]))
    counted = [i for i in range(lg.rows) if mask[i]]
    total = sp.simplify(sum(nll[i] for i in counted))
    mean = sp.simplify(total / len(counted))
    ppl = sp.exp(mean)
    rows = [
        row("Per-position NLL = log sum exp(z) - z_target (exact)", sp.Matrix([nll])),
        row("Per-position NLL (30 digits)", _digits(sp.Matrix([nll]))),
        row("Mask", sp.Matrix([mask])),
        row("Sum of NLL over counted positions", total),
        row("Mean NLL over counted positions", mean),
        row("Mean NLL (30 digits)", _digits(mean)),
        row("Perplexity = exp(mean NLL)", sp.simplify(ppl)),
        row("Perplexity (30 digits)", _digits(ppl)),
    ]
    with mp.workdps(DIGITS):
        mp_nll = []
        for i in range(lg.rows):
            zs = [_mp(t) for t in lg.row(i)]
            top = max(zs)
            mp_nll.append(top + mp.log(mp.fsum(mp.exp(t - top) for t in zs)) - zs[targets[i] - 1])
        mp_mean = mp.fsum(mp_nll[i] for i in counted) / len(counted)
        prob_product = mp.mpf(1)
        for i in counted:
            zs = [_mp(t) for t in lg.row(i)]
            prob_product *= mp.exp(zs[targets[i] - 1]) / mp.fsum(mp.exp(t) for t in zs)
        checks = [
            check(
                "Every per-position NLL agrees with an independent log-sum-exp at 60 digits",
                all(_close(nll[i], mp_nll[i]) for i in range(lg.rows)),
            ),
            check("The mean NLL agrees at 60 digits", _close(mean, mp_mean)),
            check(
                "Perplexity equals the inverse geometric mean of the counted target probabilities (defining identity)",
                _close(ppl, prob_product ** (-mp.mpf(1) / len(counted))),
            ),
            check("Every NLL is nonnegative", all(_mp(e) >= 0 for e in nll)),
        ]
    return _finish(
        "sft_loss",
        rows,
        checks,
        "Token-level cross-entropy with a loss mask, and perplexity.",
        [
            "Masked positions contribute nothing to the sum or to the count; the mean divides by the number of counted positions.",
            "Natural logarithms (nats); perplexity = exp(mean NLL).",
        ]
        + ([] if data.loss_mask else ["No loss mask was given, so every position is counted."]),
    )


# --- DPO ----------------------------------------------------------------------------------------------


def _sigma(z: sp.Expr) -> sp.Expr:
    return 1 / (1 + sp.exp(-z))


def _dpo(data: TransformerInput) -> TransformerResult:
    beta = _num(data.beta, "beta")
    if beta <= 0:
        raise _invalid("beta must be positive.")
    lw, ll = _num(data.logp_w, "logp_w"), _num(data.logp_l, "logp_l")
    rw, rl = _num(data.ref_logp_w, "ref_logp_w"), _num(data.ref_logp_l, "ref_logp_l")
    if any(t > 0 for t in (lw, ll, rw, rl)):
        raise _invalid("Sequence log-probabilities cannot be positive.")
    pw, pl = sp.symbols("lw ll", real=True)
    margin = beta * ((pw - rw) - (pl - rl))
    loss_sym = -sp.log(_sigma(margin))
    delta = beta * ((lw - rw) - (ll - rl))
    loss = sp.simplify(-sp.log(_sigma(delta)))
    g_w = sp.simplify(-beta * _sigma(-delta))
    g_l = sp.simplify(beta * _sigma(-delta))
    r_w, r_l = beta * (lw - rw), beta * (ll - rl)
    rows = [
        row("Implied reward of the preferred answer r_w = beta log(pi / pi_ref)", r_w),
        row("Implied reward of the rejected answer r_l", r_l),
        row("Reward margin r_w - r_l = beta x (log-ratio difference)", sp.simplify(r_w - r_l)),
        row("Bradley-Terry probability sigma(r_w - r_l)", sp.simplify(_sigma(delta))),
        row("DPO loss = -log sigma(beta(...))", loss),
        row("DPO loss (30 digits)", _digits(loss)),
        row("dL/dlogp_w = -beta sigma(-margin)", g_w),
        row("dL/dlogp_l = +beta sigma(-margin)", g_l),
        row("Gradients (30 digits)", _digits(sp.Matrix([[g_w, g_l]]))),
    ]

    with mp.workdps(DIGITS):

        def mp_loss(a: mp.mpf, b: mp.mpf) -> mp.mpf:
            z = _mp(beta) * ((a - _mp(rw)) - (b - _mp(rl)))
            return mp.log(1 + mp.exp(-z))

        a0, b0 = _mp(lw), _mp(ll)
        fd_w = (mp_loss(a0 + FD_STEP, b0) - mp_loss(a0 - FD_STEP, b0)) / (2 * FD_STEP)
        fd_l = (mp_loss(a0, b0 + FD_STEP) - mp_loss(a0, b0 - FD_STEP)) / (2 * FD_STEP)
        checks = [
            check(
                "The loss agrees with an independent mpmath log(1 + exp(-margin)) at 60 digits",
                _close(loss, mp_loss(a0, b0)),
            ),
            check(
                "Both gradients agree with central differences of the loss (h = 1e-20, 60 digits)",
                abs(fd_w - _mp(g_w)) <= FD_TOL * max(1, abs(fd_w))
                and abs(fd_l - _mp(g_l)) <= FD_TOL * max(1, abs(fd_l)),
            ),
        ]
    checks += [
        check("dL/dlogp_w = -dL/dlogp_l exactly", _is_zero(g_w + g_l)),
        check(
            "-log of the Bradley-Terry probability equals the loss",
            _is_zero(-sp.log(sp.simplify(_sigma(r_w - r_l))) - loss)
            or _close(-sp.log(_sigma(r_w - r_l)), _mp(loss)),
        ),
        check(
            "The symbolic loss in (logp_w, logp_l) differentiates to the same gradients",
            _is_zero(sp.diff(loss_sym, pw).subs({pw: lw, pl: ll}) - g_w)
            and _is_zero(sp.diff(loss_sym, pl).subs({pw: lw, pl: ll}) - g_l),
        ),
    ]
    return _finish(
        "dpo",
        rows,
        checks,
        "DPO loss, its gradient and the implied rewards for one preference pair.",
        [
            "Log-probabilities are whole-sequence log pi(y | x); sigma is the logistic function and the loss is for one pair."
        ],
    )


# --- PPO and GAE --------------------------------------------------------------------------------------


def _clip_term(r: sp.Rational, a: sp.Rational, eps: sp.Rational) -> sp.Expr:
    return sp.simplify(sp.Min(r * a, sp.Min(sp.Max(r, 1 - eps), 1 + eps) * a))


def _gae_advantages(delta: list[sp.Expr], decay: sp.Expr) -> list[sp.Expr]:
    adv = [sp.Integer(0)] * (len(delta) + 1)
    for t in reversed(range(len(delta))):
        adv[t] = delta[t] + decay * adv[t + 1]
    return adv


def _ppo_clip(data: TransformerInput) -> TransformerResult:
    if data.ratios is None and data.rewards is None:
        raise _missing("ratios and advantages (clipped surrogate) and/or rewards and values (GAE)")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    conditions: list[str] = []
    if data.ratios is not None:
        r = [rational(t) for t in data.ratios]
        a = [rational(t) for t in (data.advantages or [])]
        if len(a) != len(r):
            raise _shape("Give one advantage per ratio.")
        eps = _num(data.clip_epsilon, "the clip epsilon")
        if not (0 < eps < 1):
            raise _invalid("The clip epsilon must be in (0, 1).")
        if any(t <= 0 for t in r):
            raise _invalid("Ratios are positive.")
        terms = [_clip_term(ri, ai, eps) for ri, ai in zip(r, a, strict=True)]
        objective = sp.simplify(sum(terms) / len(terms))
        rows += [
            row("Unclipped terms r A", sp.Matrix([[ri * ai for ri, ai in zip(r, a, strict=True)]])),
            row("Clipped surrogate min(rA, clip(r, 1-eps, 1+eps) A) per token", sp.Matrix([terms])),
            row("Mean clipped surrogate (to be maximised)", objective),
        ]
        grads: list[sp.Expr] = []
        for ri, ai in zip(r, a, strict=True):
            unclipped_active = (ai >= 0 and ri <= 1 + eps) or (ai < 0 and ri >= 1 - eps)
            grads.append(ai if unclipped_active else sp.Integer(0))
        rows.append(
            row(
                "d(surrogate)/d(ratio) per token (A where the unclipped term is active, 0 where clipped)",
                sp.Matrix([grads]),
            )
        )
        with mp.workdps(DIGITS):

            def case_form(ri: sp.Rational, ai: sp.Rational) -> mp.mpf:
                rr, aa, ee = _mp(ri), _mp(ai), _mp(eps)
                return aa * min(rr, 1 + ee) if aa >= 0 else aa * max(rr, 1 - ee)

            ok_terms = all(
                _close(t, case_form(ri, ai)) for t, ri, ai in zip(terms, r, a, strict=True)
            )
            fd_ok = True
            for ri, ai, g in zip(r, a, grads, strict=True):
                if ri in (1 - eps, 1 + eps):
                    continue
                up, down = _mp(ri) + FD_STEP, _mp(ri) - FD_STEP

                def term(rr: mp.mpf, ai: sp.Rational = ai) -> mp.mpf:
                    aa, ee = _mp(ai), _mp(eps)
                    return min(rr * aa, min(max(rr, 1 - ee), 1 + ee) * aa)

                fd_ok &= abs((term(up) - term(down)) / (2 * FD_STEP) - _mp(g)) <= FD_TOL
        checks += [
            check(
                "Each surrogate term agrees with the case form A min(r, 1+eps) (A >= 0) or A max(r, 1-eps) (A < 0), mpmath",
                ok_terms,
            ),
            check(
                "The ratio gradients agree with central differences away from the clip boundaries",
                fd_ok,
            ),
            check(
                "A clipped term never exceeds the unclipped one",
                all(t <= ri * ai for t, ri, ai in zip(terms, r, a, strict=True)),
            ),
        ]
        total_obj = objective
        if (
            data.kl_coef is not None
            or data.logp is not None
            or data.ref_logp is not None
            or data.kl_estimator is not None
        ):
            if data.logp is None or data.ref_logp is None:
                raise _missing("logp and ref_logp for the KL penalty")
            if data.kl_coef is None:
                raise _convention("Give the KL coefficient.")
            if data.kl_estimator is None:
                raise _convention(
                    "Say which KL estimator: k1 = logp - ref, k2 = half the square, or k3 = e^d - 1 - d."
                )
            lp = [rational(t) for t in data.logp]
            rf = [rational(t) for t in data.ref_logp]
            if len(lp) != len(r) or len(rf) != len(r):
                raise _shape("logp and ref_logp need one entry per ratio.")
            coef = rational(data.kl_coef)
            diffs = [x - y for x, y in zip(lp, rf, strict=True)]
            if data.kl_estimator == "k1":
                kl = list(diffs)
            elif data.kl_estimator == "k2":
                kl = [d_**2 / 2 for d_ in diffs]
            else:
                kl = [sp.exp(-d_) - 1 + d_ for d_ in diffs]
            mean_kl = sp.simplify(sum(kl) / len(kl))
            total_obj = sp.simplify(objective - coef * mean_kl)
            rows += [
                row(
                    f"KL estimates ({data.kl_estimator}) per token",
                    sp.Matrix([[sp.simplify(t) for t in kl]]),
                ),
                row("Mean KL estimate", mean_kl),
                row("Mean KL estimate (30 digits)", _digits(mean_kl)),
                row("Objective = mean surrogate - coefficient x mean KL", total_obj),
                row("Objective (30 digits)", _digits(total_obj)),
            ]
            with mp.workdps(DIGITS):
                if data.kl_estimator == "k1":
                    mp_kl = [_mp(d_) for d_ in diffs]
                elif data.kl_estimator == "k2":
                    mp_kl = [_mp(d_) ** 2 / 2 for d_ in diffs]
                else:
                    mp_kl = [mp.exp(-_mp(d_)) - 1 + _mp(d_) for d_ in diffs]
                checks.append(
                    check(
                        "The mean KL estimate agrees with an independent mpmath computation",
                        _close(mean_kl, mp.fsum(mp_kl) / len(mp_kl)),
                    )
                )
                if data.kl_estimator == "k3":
                    checks.append(
                        check(
                            "The k3 estimate is nonnegative for every token",
                            all(t >= 0 for t in mp_kl),
                        )
                    )
            conditions.append(
                f"KL estimator {data.kl_estimator} on the sampled tokens; it estimates the KL to the reference, it is not the exact KL."
            )
        conditions.append(
            "The surrogate is maximised; ratios are pi_theta / pi_old for the sampled tokens."
        )
    if data.rewards is not None:
        rw = [rational(t) for t in data.rewards]
        vals = [rational(t) for t in (data.values or [])]
        if len(vals) != len(rw) + 1:
            raise _shape(
                "Give one more value than rewards: V_0 .. V_T, where V_T is the bootstrap value."
            )
        gamma = _num(data.discount, "the discount gamma")
        lam = _num(data.lam, "the GAE lambda")
        if not (0 <= gamma <= 1 and 0 <= lam <= 1):
            raise _invalid("gamma and lambda must be in [0, 1].")
        big_t = len(rw)
        delta = [rw[t] + gamma * vals[t + 1] - vals[t] for t in range(big_t)]
        adv = _gae_advantages(delta, gamma * lam)
        closed = [
            sum((gamma * lam) ** l_ * delta[t + l_] for l_ in range(big_t - t))
            for t in range(big_t)
        ]
        returns = [adv[t] + vals[t] for t in range(big_t)]
        rows += [
            row("TD errors delta_t = r_t + gamma V_{t+1} - V_t", sp.Matrix([delta])),
            row("GAE advantages (backward recursion)", sp.Matrix([adv[:big_t]])),
            row("GAE advantages (closed sum of (gamma lambda)^l delta_{t+l})", sp.Matrix([closed])),
            row("Value targets A_t + V_t", sp.Matrix([returns])),
        ]
        checks.append(
            check(
                "The recursion and the closed sum agree exactly",
                all(sp.simplify(x - y) == 0 for x, y in zip(adv[:big_t], closed, strict=True)),
            )
        )
        if lam == 1:
            mc = [
                sum(gamma**l_ * rw[t + l_] for l_ in range(big_t - t))
                + gamma ** (big_t - t) * vals[big_t]
                - vals[t]
                for t in range(big_t)
            ]
            checks.append(
                check(
                    "With lambda = 1 the advantage is the discounted return (bootstrapped) minus V_t",
                    all(x == y for x, y in zip(adv[:big_t], mc, strict=True)),
                )
            )
        if lam == 0:
            checks.append(
                check(
                    "With lambda = 0 the advantage is the TD error",
                    all(x == y for x, y in zip(adv[:big_t], delta, strict=True)),
                )
            )
        conditions.append(
            "V_T is the bootstrap value you gave; advantages beyond the last step are zero."
        )
    return _finish(
        "ppo_clip",
        rows,
        checks,
        "PPO clipped surrogate, KL penalty and GAE on the given numbers.",
        conditions,
    )


# --- LoRA ---------------------------------------------------------------------------------------------


def _update_rank(delta: sp.Matrix) -> int:
    return int(delta.rank())


def _lora(data: TransformerInput) -> TransformerResult:
    w = _grid(data.weight, "W", 8, 8)
    b = _grid(data.lora_b, "B", 8, 8)
    a = _grid(data.lora_a, "A", 8, 8)
    r = b.cols
    if a.rows != r or b.rows != w.rows or a.cols != w.cols:
        raise _shape(
            f"W is {w.rows} x {w.cols}, so B must be {w.rows} x r and A r x {w.cols} with the same r."
        )
    if data.alpha is None:
        raise _convention("Give alpha (the update is scaled by alpha / r).")
    alpha = rational(data.alpha)
    x = _vec(data.activation, "an input vector x")
    if x.rows != w.cols:
        raise _shape(f"x needs {w.cols} entries.")
    scale = alpha / r
    delta = scale * b * a
    merged = w + delta
    rank = _update_rank(delta)
    y_merged = merged * x
    y_unmerged = w * x + scale * (b * (a * x))
    saved = w.rows * w.cols - r * (w.rows + w.cols)
    rows = [
        row("Scale alpha / r", scale),
        row("Update Delta W = (alpha/r) B A", delta),
        row("Merged weight W' = W + Delta W", merged),
        row("Rank of Delta W (exact)", sp.Integer(rank)),
        row("Parameters in W", f"{w.rows * w.cols}"),
        row("Trainable parameters in A and B", f"{r * (w.rows + w.cols)}"),
        row("Parameters saved by training only A and B (negative means more)", f"{saved}"),
        row("W' x (merged)", y_merged),
        row("W x + (alpha/r) B (A x) (unmerged)", y_unmerged),
    ]
    with mp.workdps(DIGITS):
        sv = mp.svd_r(to_mp(delta), compute_uv=False) if not delta.is_zero_matrix else [mp.mpf(0)]
        numeric_rank = sum(1 for s in sv if s > mp.mpf("1e-40"))
        mp_merged = to_mp(w) + (_mp(scale)) * (to_mp(b) * to_mp(a))
        mp_y = mp_merged * to_mp(x)
        mp_y2 = to_mp(w) * to_mp(x) + _mp(scale) * (to_mp(b) * (to_mp(a) * to_mp(x)))
        checks = [
            check(f"rank(Delta W) <= r = {r}, exactly", rank <= r),
            check(
                "The exact rank agrees with the number of singular values above 1e-40 (mpmath SVD)",
                rank == numeric_rank,
            ),
            check(
                "Merged and unmerged outputs are equal exactly", _zero_matrix(y_merged - y_unmerged)
            ),
            check(
                "Merged and unmerged outputs agree in mpmath at 60 digits",
                _close_matrix(y_merged, mp_y) and _close_matrix(y_unmerged, mp_y2),
            ),
        ]
    return _finish(
        "lora",
        rows,
        checks,
        "LoRA update, its rank and the merge identity.",
        ["Convention y = W x with x a column; rank r is the inner dimension of B A."],
    )


# --- KV cache -----------------------------------------------------------------------------------------


def _kv_cache_decode(data: TransformerInput) -> TransformerResult:
    x = _grid(data.x, "X (one row per decoding step)")
    if x.rows < 2:
        raise _invalid("Give at least 2 steps.")
    wq = _grid(data.w_q, "W_Q")
    wk = _grid(data.w_k, "W_K")
    wv = _grid(data.w_v, "W_V")
    if any(m.rows != x.cols for m in (wq, wk, wv)) or wq.shape != wk.shape:
        raise _shape(
            "W_Q, W_K and W_V need as many rows as X has columns, and W_Q, W_K the same shape."
        )
    scale = _scale_of(data, wq.cols)
    q_all, k_all, v_all = x * wq, x * wk, x * wv
    _, w_full, out_full = _attend(q_all, k_all, v_all, scale, True)
    rows: list[FieldToolRow] = [row("Full causal attention output", out_full)]
    inc_rows = []
    inc_weights = []
    cache_k = sp.zeros(0, wq.cols)
    cache_v = sp.zeros(0, wv.cols)
    for t in range(x.rows):
        cache_k = cache_k.col_join(k_all[t, :])
        cache_v = cache_v.col_join(v_all[t, :])
        raw = [(q_all[t, :] * cache_k[j, :].T)[0] * scale for j in range(cache_k.rows)]
        wts = _softmax_exact(raw)
        out_t = sp.Matrix([wts]) * cache_v
        inc_rows.append(out_t)
        inc_weights.append(wts)
        rows.append(
            row(
                f"Step {t + 1}: cache holds {cache_k.rows} key/value row(s); weights",
                sp.Matrix([wts]),
            )
        )
        rows.append(row(f"Step {t + 1}: output with the cache", out_t))
    inc = sp.Matrix.vstack(*inc_rows)
    rows.append(row("Incremental outputs stacked", inc))
    _mp_w, mp_out = _mp_attend(q_all, k_all, v_all, scale, True)
    checks = [
        check(
            "Incremental decoding with the cache equals full causal attention exactly",
            _zero_matrix(inc - out_full),
        ),
        check(
            "The cached weights equal the full causal weights exactly",
            all(
                _is_zero(inc_weights[t][j] - w_full[t, j])
                for t in range(x.rows)
                for j in range(t + 1)
            ),
        ),
        check(
            "Both agree with an independent mpmath full-attention computation at 60 digits",
            _close_matrix(inc, mp_out),
        ),
    ]
    return _finish(
        "kv_cache_decode",
        rows,
        checks,
        "Cached incremental decoding against full causal attention.",
        [
            "Each step computes only the new query, key and value; keys and values of earlier steps come from the cache."
        ],
    )


# --- ablation -----------------------------------------------------------------------------------------


def _complement(v: sp.Matrix) -> sp.Matrix:
    """I - v v^T / (v . v): the projector that removes the direction v."""
    return sp.eye(v.rows) - (v * v.T) / (v.T * v)[0]


def _ablation(data: TransformerInput) -> TransformerResult:
    kind = data.ablation_kind
    if kind is None:
        raise _missing("ablation_kind")
    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    if kind in ("zero", "mean"):
        comps = _grid(data.components, "the component contributions (one row each)", 8, 4)
        j = (data.component_index or 0) - 1
        if j < 0 or j >= comps.rows:
            raise _invalid("Give component_index, 1-based, within the components.")
        w_r = _vec(data.readout, "the readout vector w", 4)
        if w_r.rows != comps.cols:
            raise _shape("The readout needs one entry per coordinate.")
        x = sp.Matrix(comps.cols, 1, lambda i, _: sum(comps[c, i] for c in range(comps.rows)))
        if kind == "zero":
            repl = sp.zeros(comps.cols, 1)
        else:
            ref = _grid(data.mean_reference, "the reference values of that component", 8, 4)
            if ref.cols != comps.cols:
                raise _shape("The reference rows need the same width as the components.")
            repl = sp.Matrix(
                comps.cols, 1, lambda i, _: sum(ref[c, i] for c in range(ref.rows)) / ref.rows
            )
        x_new = x - comps[j, :].T + repl
        before, after = (w_r.T * x)[0], (w_r.T * x_new)[0]
        rows = [
            row("Residual stream x = sum of components", x),
            row(f"Component {j + 1} replaced by", repl),
            row("Ablated x'", x_new),
            row("Readout w . x before", before),
            row("Readout w . x' after", after),
            row("Change in the readout", sp.simplify(after - before)),
        ]
        direct = sp.Matrix(
            comps.cols,
            1,
            lambda i, _: sum(comps[c, i] for c in range(comps.rows) if c != j) + repl[i],
        )
        change_formula = (w_r.T * (repl - comps[j, :].T))[0]
        checks = [
            check(
                "x' equals the sum of the other components plus the replacement",
                _zero_matrix(x_new - direct),
            ),
            check(
                "The change in the readout equals w . (replacement - component) (linearity)",
                sp.simplify(after - before - change_formula) == 0,
            ),
        ]
        if kind == "mean":
            checks.append(
                check(
                    "The reference mean is the average of the given rows",
                    _zero_matrix(
                        repl * ref.rows
                        - sp.Matrix(
                            comps.cols, 1, lambda i, _: sum(ref[c, i] for c in range(ref.rows))
                        )
                    ),
                )
            )
        return _finish(
            "ablation",
            rows,
            checks,
            f"{kind.capitalize()} ablation of one component.",
            ["Linear readout only; the numbers are the ones you gave."],
        )
    if kind == "difference_of_means":
        a_set = _grid(data.set_a, "the first set of activations", 8, 4)
        b_set = _grid(data.set_b, "the second set of activations", 8, 4)
        if a_set.cols != b_set.cols:
            raise _shape("Both sets need the same width.")
        mean_a = sp.Matrix(
            a_set.cols, 1, lambda i, _: sum(a_set[c, i] for c in range(a_set.rows)) / a_set.rows
        )
        mean_b = sp.Matrix(
            b_set.cols, 1, lambda i, _: sum(b_set[c, i] for c in range(b_set.rows)) / b_set.rows
        )
        diff = mean_a - mean_b
        norm2 = (diff.T * diff)[0]
        rows = [
            row("Mean of the first set", mean_a),
            row("Mean of the second set", mean_b),
            row("Direction v = mean(first) - mean(second)", diff),
            row("|v|^2", norm2),
        ]
        if norm2 != 0:
            unit = diff / sp.sqrt(norm2)
            rows.append(row("Unit direction v / |v|", sp.simplify(unit)))
            checks.append(check("|v / |v||^2 = 1 exactly", sp.simplify((unit.T * unit)[0]) == 1))
        with mp.workdps(DIGITS):
            ma = [
                mp.fsum(_mp(a_set[c, i]) for c in range(a_set.rows)) / a_set.rows
                for i in range(a_set.cols)
            ]
            mb = [
                mp.fsum(_mp(b_set[c, i]) for c in range(b_set.rows)) / b_set.rows
                for i in range(b_set.cols)
            ]
            checks.append(
                check(
                    "The direction agrees with an independent mpmath mean at 60 digits",
                    all(_close(diff[i], ma[i] - mb[i]) for i in range(diff.rows)),
                )
            )
        if data.activation is not None and norm2 != 0:
            x = _vec(data.activation, "the activation x", 4)
            if x.rows != diff.rows:
                raise _shape("x needs the width of the sets.")
            x_new = x - ((x.T * diff)[0] / norm2) * diff
            rows += [
                row("x with the direction removed", x_new),
                row("x' . v", sp.simplify((x_new.T * diff)[0])),
            ]
            checks.append(check("x' . v = 0 exactly", sp.simplify((x_new.T * diff)[0]) == 0))
        return _finish(
            "ablation",
            rows,
            checks,
            "Difference-of-means direction of two sets of activations.",
            ["The sign follows your order: first set minus second set."],
        )
    # directional and weight orthogonalisation
    v = _vec(data.direction, "the direction v", 4)
    norm2 = (v.T * v)[0]
    if norm2 == 0:
        raise _invalid("The direction must not be the zero vector.")
    proj = (v * v.T) / norm2
    comp = _complement(v)
    rows = [
        row("Unit direction v / |v|", sp.simplify(v / sp.sqrt(norm2))),
        row("Projector P = v v^T / (v . v) onto the direction", proj),
        row("I - P", comp),
    ]
    checks = [
        check("P is idempotent: P P = P exactly", _zero_matrix(proj * proj - proj)),
        check(
            "I - P is idempotent and (I - P) v = 0 exactly",
            _zero_matrix(comp * comp - comp) and _zero_matrix(comp * v),
        ),
        check("P is symmetric", proj == proj.T),
    ]
    if kind == "directional":
        x = _vec(data.activation, "the activation x", 4)
        if x.rows != v.rows:
            raise _shape("x and the direction need the same length.")
        x_new = comp * x
        formula = x - ((x.T * v)[0] / norm2) * v
        rows += [
            row("x' = x - (x . v_hat) v_hat", x_new),
            row("x' . v", sp.simplify((x_new.T * v)[0])),
        ]
        checks += [
            check("x' . v_hat = 0 exactly", sp.simplify((x_new.T * v)[0]) == 0),
            check("(I - P) x equals x - (x . v / v . v) v exactly", _zero_matrix(x_new - formula)),
        ]
        if data.readout is not None:
            w_r = _vec(data.readout, "the readout w", 4)
            if w_r.rows != x.rows:
                raise _shape("The readout needs the length of x.")
            rows += [
                row("Readout before", (w_r.T * x)[0]),
                row("Readout after", sp.simplify((w_r.T * x_new)[0])),
            ]
        with mp.workdps(DIGITS):
            vm, xm = to_mp(v), to_mp(x)
            dot = mp.fsum(vm[i] * xm[i] for i in range(vm.rows)) / mp.fsum(
                vm[i] ** 2 for i in range(vm.rows)
            )
            checks.append(
                check(
                    "x' agrees with an independent mpmath projection at 60 digits",
                    all(_close(x_new[i], xm[i] - dot * vm[i]) for i in range(x.rows)),
                )
            )
        return _finish(
            "ablation",
            rows,
            checks,
            "Directional ablation of an activation.",
            ["A linear-algebra operation: the component along the direction is removed."],
        )
    # weight orthogonalisation
    wmat = _grid(data.weight, "W (rows write into the stream, so W is d x d_in)", 4, 8)
    if wmat.rows != v.rows:
        raise _shape(f"W needs {v.rows} rows, the length of the direction.")
    ins = _grid(data.inputs, "the input vectors u, one per row", 8, wmat.cols)
    if ins.cols != wmat.cols:
        raise _shape(f"Each input needs {wmat.cols} entries.")
    w_new = comp * wmat
    rows += [row("W' = (I - P) W", w_new)]
    out_orth = sp.Matrix.hstack(*[w_new * ins.row(i).T for i in range(ins.rows)])
    out_abl = sp.Matrix.hstack(*[comp * (wmat * ins.row(i).T) for i in range(ins.rows)])
    rows += [
        row("W' u for each input (columns)", out_orth),
        row("(I - P)(W u) for each input (columns)", out_abl),
    ]
    checks += [
        check("W' u = (I - P)(W u) for every input, exactly", _zero_matrix(out_orth - out_abl)),
        check(
            "v . (W' u) = 0 exactly for every input",
            all(sp.simplify((v.T * out_orth[:, i])[0]) == 0 for i in range(out_orth.cols)),
        ),
        check(
            "Applying the orthogonalisation twice changes nothing: (I - P) W' = W'",
            _zero_matrix(comp * w_new - w_new),
        ),
    ]
    with mp.workdps(DIGITS):
        cm = to_mp(comp)
        mp_out = cm * to_mp(wmat) * to_mp(ins.T)
        checks.append(
            check(
                "W' u agrees with an independent mpmath product at 60 digits",
                _close_matrix(out_orth, mp_out),
            )
        )
    return _finish(
        "ablation",
        rows,
        checks,
        "Weight orthogonalisation against a direction.",
        [
            "Removes the direction from everything W writes; a linear-algebra identity on the numbers given."
        ],
    )


# --- entry point --------------------------------------------------------------------------------------


def transformer(data: TransformerInput) -> TransformerResult:
    runners: dict[str, Callable[[TransformerInput], TransformerResult]] = {
        "attention": _attention,
        "positional": _positional,
        "rope": _rope,
        "counts": _counts,
        "layer_norm_residual": _layer_norm_residual,
        "sampling": _sampling,
        "sft_loss": _sft_loss,
        "dpo": _dpo,
        "ppo_clip": _ppo_clip,
        "lora": _lora,
        "kv_cache_decode": _kv_cache_decode,
        "ablation": _ablation,
    }
    try:
        return runners[data.action](data)
    except InputError as exc:
        return TransformerResult(
            status=Status.PARSE_ERROR, action=data.action, reason="parse_error", message=str(exc)
        )
    except _Refusal as exc:
        return TransformerResult(
            status=exc.status, action=data.action, reason=exc.reason, message=exc.message
        )
