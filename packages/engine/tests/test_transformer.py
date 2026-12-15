"""Transformer maths on explicit numbers: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

import sympy as sp
from minerva_engine import Status
from minerva_engine.field_report import FieldToolCheck
from minerva_engine.mlmath import transformer as tf


def run(**kwargs: object) -> tf.TransformerResult:
    return tf.transformer(tf.TransformerInput(**kwargs))


def rows(result: tf.TransformerResult) -> dict[str, str]:
    return {r.label: r.latex for r in result.rows}


def checks(result: tf.TransformerResult) -> list[FieldToolCheck]:
    return [c for c in result.checks if isinstance(c, FieldToolCheck)]


def ok(result: tf.TransformerResult) -> None:
    assert result.status is Status.OK, (result.reason, result.message)
    assert all(c.passed for c in checks(result)) and checks(result)


def numbers(latex: str) -> list[float]:
    """Floats in a printed matrix of decimals."""
    import re

    return [float(t) for t in re.findall(r"-?\d+\.\d+|-?\d+", latex)]


# --- attention -----------------------------------------------------------------------------------------

EYE = [["1", "0"], ["0", "1"]]
V = [["1", "2"], ["3", "4"]]


def test_attention_without_mask_matches_a_hand_computation() -> None:
    result = run(action="attention", q=EYE, k=EYE, v=V, scale_rule="none")
    ok(result)
    e = sp.E
    # scores = I, so row 0 weights are (e, 1)/(e + 1); output row 0 = (e*[1,2] + [3,4]) / (e + 1)
    expected = [(e * 1 + 3) / (e + 1), (e * 2 + 4) / (e + 1)]
    got = numbers(rows(result)["Output (30 digits)"])
    assert abs(got[0] - float(expected[0])) < 1e-12 and abs(got[1] - float(expected[1])) < 1e-12


def test_causal_mask_gives_exact_zeros_and_a_first_row_copy() -> None:
    result = run(action="attention", q=EYE, k=EYE, v=V, scale_rule="none", causal=True)
    ok(result)
    assert "-\\infty" in rows(result)["Scaled scores (masked entries are -infinity)"]
    out = rows(result)["Output = weights V (exact)"]
    assert out.startswith("\\left[\\begin{matrix}1 & 2\\\\")  # row 0 attends only to itself
    assert any("Masked entries are exactly 0" in c.name for c in checks(result))


def test_inverse_sqrt_scale_is_applied() -> None:
    result = run(action="attention", q=EYE, k=EYE, v=V, scale_rule="inverse_sqrt_dk")
    ok(result)
    assert rows(result)["Scale applied to q . k"] == "\\frac{\\sqrt{2}}{2}"


def test_attention_gradient_of_a_weighted_sum() -> None:
    result = run(
        action="attention",
        q=EYE,
        k=EYE,
        v=V,
        scale_rule="none",
        loss_weights=[["1", "0"], ["0", "1"]],
    )
    ok(result)
    # dL/dV = W^T C; with C = I this is W^T, and W = [[e, 1], [1, e]] / (e + 1) here
    dv = numbers(rows(result)["dL/dV (30 digits)"])
    e = float(sp.E)
    assert all(
        abs(a - b) < 1e-12
        for a, b in zip(dv, [e / (e + 1), 1 / (e + 1), 1 / (e + 1), e / (e + 1)], strict=True)
    )
    assert any("central differences" in c.name and c.passed for c in checks(result))


def test_two_heads_with_an_output_projection() -> None:
    result = run(
        action="attention",
        x=EYE,
        w_q=EYE,
        w_k=EYE,
        w_v=EYE,
        heads=2,
        scale_rule="none",
        w_o=[["1", "0"], ["1", "1"]],
    )
    ok(result)
    found = rows(result)
    assert "Head 1: Softmax weights (exact)" in found and "Head 2: Softmax weights (exact)" in found
    assert "Multi-head output = concat W_O (exact)" in found


def test_attention_needs_the_scale_convention_and_the_head_count() -> None:
    refused = run(action="attention", q=EYE, k=EYE, v=V)
    assert (
        refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.reason == "convention_missing"
    )
    assert (
        run(action="attention", x=EYE, w_q=EYE, w_k=EYE, w_v=EYE, scale_rule="none").reason
        == "convention_missing"
    )
    assert (
        run(action="attention", q=EYE, k=EYE, v=V, scale_rule="none", scale="2").reason
        == "invalid_value"
    )


def test_attention_shape_and_size_refusals() -> None:
    big = [["1"] * 5] * 2
    assert run(action="attention", q=big, k=big, v=big, scale_rule="none").reason == "too_large"
    assert (
        run(
            action="attention", q=EYE, k=[["1", "0", "0"], ["0", "1", "0"]], v=V, scale_rule="none"
        ).reason
        == "shape_mismatch"
    )
    assert (
        run(action="attention", q=[["x"]], k=EYE, v=V, scale_rule="none").status
        is Status.PARSE_ERROR
    )


def test_wrong_softmax_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._softmax_exact

    def wrong(values: list[sp.Expr]) -> list[sp.Expr]:
        out = real(values)
        return [out[0] + sp.Rational(1, 10**6), *out[1:]]

    monkeypatch.setattr(tf, "_softmax_exact", wrong)
    result = run(action="attention", q=EYE, k=EYE, v=V, scale_rule="none")
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_attention_gradient_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._attention_gradients

    def wrong(*args: object) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
        dq, dk, dv = real(*args)
        return dq, dk, dv * (1 + sp.Rational(1, 10**6))

    monkeypatch.setattr(tf, "_attention_gradients", wrong)
    result = run(action="attention", q=EYE, k=EYE, v=V, scale_rule="none", loss_weights=EYE)
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- positional encodings and RoPE ---------------------------------------------------------------------


def test_sinusoidal_encoding_and_relative_matrix() -> None:
    result = run(action="positional", positions=["0", "1"], d_model=2, base="4", shift="1")
    ok(result)
    found = rows(result)
    # d = 2 gives omega_0 = base^0 = 1, so PE(1) = (sin 1, cos 1) and M(1) is the rotation by 1 radian
    table = numbers(found["PE (30 digits)"])
    assert abs(table[2] - float(sp.sin(1))) < 1e-12 and abs(table[3] - float(sp.cos(1))) < 1e-12
    assert (
        "\\sin{\\left(1 \\right)}"
        in found["M(1) for the pair (2i, 2i+1), i = 0 (rotation by k omega_i)"]
    )


def test_positional_needs_the_base() -> None:
    refused = run(action="positional", positions=["0"], d_model=2, shift="1")
    assert (
        refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.reason == "convention_missing"
    )
    assert (
        run(action="positional", positions=["0"], d_model=3, base="10", shift="1").reason
        == "invalid_value"
    )


def test_wrong_rotation_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def wrong(theta: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(theta), -sp.sin(theta)], [sp.sin(theta), sp.cos(theta)]])

    monkeypatch.setattr(tf, "_rot", wrong)
    result = run(action="positional", positions=["0", "1"], d_model=2, base="4", shift="1")
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_rope_inner_product_depends_on_the_difference() -> None:
    # d = 2: theta_0 = 1. q = k = (1, 0): <R_m q, R_n k> = cos((n - m) * 1); m = 1, n = 3 gives cos 2.
    result = run(
        action="rope",
        rope_q=["1", "0"],
        rope_k=["1", "0"],
        pos_m="1",
        pos_n="3",
        base="7",
        shift="5",
        pairing="adjacent",
    )
    ok(result)
    found = rows(result)
    assert found["<R_1 q, R_3 k>"] == "\\cos{\\left(2 \\right)}"
    assert found["<R_6 q, R_8 k> (both positions shifted by 5)"] == "\\cos{\\left(2 \\right)}"


def test_rope_half_split_pairing_and_missing_conventions() -> None:
    result = run(
        action="rope",
        rope_q=["1", "0", "0", "1"],
        rope_k=["1", "0", "0", "1"],
        pos_m="0",
        pos_n="2",
        base="100",
        shift="1",
        pairing="half_split",
    )
    ok(result)
    assert (
        run(
            action="rope",
            rope_q=["1", "0"],
            rope_k=["1", "0"],
            pos_m="0",
            pos_n="1",
            base="2",
            shift="1",
        ).reason
        == "convention_missing"
    )
    assert (
        run(
            action="rope",
            rope_q=["1", "0"],
            rope_k=["1", "0"],
            pos_m="0",
            pos_n="1",
            shift="1",
            pairing="adjacent",
        ).reason
        == "convention_missing"
    )
    assert (
        run(
            action="rope",
            rope_q=["1", "0", "1"],
            rope_k=["1", "0", "1"],
            pos_m="0",
            pos_n="1",
            base="2",
            shift="1",
            pairing="adjacent",
        ).reason
        == "shape_mismatch"
    )


def test_wrong_rope_rotation_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._rope_apply

    def wrong(
        vec: sp.Matrix, pos: int, thetas: list[sp.Expr], pairs: list[tuple[int, int]]
    ) -> sp.Matrix:
        return real(
            vec, pos, [t * (1 + sp.Rational(1, 10**6)) if pos == 3 else t for t in thetas], pairs
        )

    monkeypatch.setattr(tf, "_rope_apply", wrong)
    result = run(
        action="rope",
        rope_q=["1", "0"],
        rope_k=["1", "0"],
        pos_m="1",
        pos_n="3",
        base="7",
        shift="5",
        pairing="adjacent",
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- counts --------------------------------------------------------------------------------------------

GPT2_SMALL = {
    "action": "counts",
    "d_model": 768,
    "n_layers": 12,
    "n_heads": 12,
    "d_ff": 3072,
    "vocab": 50257,
    "n_ctx": 1024,
    "tied_embeddings": True,
    "biases": True,
    "norm": "layernorm",
    "ffn": "mlp",
    "position_encoding": "learned",
    "bytes_per_element": 2,
}


def test_gpt2_small_counts_match_the_published_size() -> None:
    # 124,439,808 is the parameter count of GPT-2 small as loaded by common libraries (tied head, learned positions).
    result = run(**GPT2_SMALL)
    ok(result)
    found = rows(result)
    assert found["Parameters N (all tensors)"] == "124439808"
    assert found["Non-embedding parameters N_ne (blocks and final norm)"] == str(
        124439808 - 50257 * 768 - 1024 * 768
    )
    # per layer: 3*768^2 ... summed by hand elsewhere; KV cache: 2 * 12 * 1024 * 768 * 2 bytes
    assert found["KV cache bytes = 2 n_layers n_ctx n_kv d_head x bytes"] == str(
        2 * 12 * 1024 * 768 * 2
    )
    n_ne = 124439808 - 50257 * 768 - 1024 * 768
    assert found["Forward FLOPs per token: 2 N_ne"] == str(2 * n_ne)
    assert found[
        "Forward FLOPs per token: 2 n_layers n_ctx d_attn (attention over the context)"
    ] == str(2 * 12 * 1024 * 768)


def test_grouped_query_attention_shrinks_the_cache_and_projections() -> None:
    base = {
        **GPT2_SMALL,
        "d_model": 8,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 16,
        "vocab": 10,
        "n_ctx": 5,
        "biases": False,
        "norm": "rmsnorm",
        "ffn": "swiglu",
        "position_encoding": "none",
        "tied_embeddings": False,
    }
    full = run(**base)
    gqa = run(**base, n_kv_heads=2)
    ok(full)
    ok(gqa)
    # d_head = 2. K and V each shrink from 8x8 to 8x4: 2 layers * 2 matrices * 32 fewer parameters
    n_full = int(rows(full)["Parameters N (all tensors)"])
    n_gqa = int(rows(gqa)["Parameters N (all tensors)"])
    assert n_full - n_gqa == 2 * 2 * 32
    assert rows(gqa)["KV cache bytes = 2 n_layers n_ctx n_kv d_head x bytes"] == str(
        2 * 2 * 5 * 2 * 2 * 2
    )


def test_training_compute_and_chinchilla_rule() -> None:
    base = {
        **GPT2_SMALL,
        "d_model": 4,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 8,
        "vocab": 6,
        "n_ctx": 3,
        "position_encoding": "none",
        "biases": False,
        "norm": "rmsnorm",
        "tied_embeddings": True,
    }
    result = run(**base, tokens="1000", param_basis="total")
    ok(result)
    found = rows(result)
    # total = 6*4 (embedding) + [attn 4*4*4=64] + [mlp 2*4*8=64] + 2*4 (block norms) + 4 (final norm) = 164
    assert found["N used below (total parameters)"] == "164"
    assert found["Training compute C = 6 N D (FLOPs, approximation)"] == str(6 * 164 * 1000)
    assert found["Chinchilla rule of thumb D = 20 N (tokens)"] == str(20 * 164)
    assert "empirical fit" in result.conditions[-1]


def test_counts_refusals() -> None:
    no_norm = {k: v for k, v in GPT2_SMALL.items() if k != "norm"}
    assert run(**no_norm).reason == "convention_missing"
    assert (
        run(**{**GPT2_SMALL, "tokens": "100"}).reason == "convention_missing"
    )  # N basis not chosen
    assert run(**{**GPT2_SMALL, "n_heads": 5}).reason == "invalid_value"  # 768 not divisible by 5
    assert run(**{**GPT2_SMALL, "n_kv_heads": 5}).reason == "invalid_value"
    assert run(action="counts", d_model=8).reason == "input_missing"


def test_wrong_closed_form_count_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._closed_form_params

    def wrong(data: tf.TransformerInput, sizes: dict[str, int]) -> tuple[int, int]:
        total, non_emb = real(data, sizes)
        return total + 1, non_emb

    monkeypatch.setattr(tf, "_closed_form_params", wrong)
    result = run(**GPT2_SMALL)
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- layer norm and residual ---------------------------------------------------------------------------


def test_pre_and_post_ln_with_zero_epsilon() -> None:
    # x = (1, 3): mean 2, variance 1, LN(x) = (-1, 1). F = identity.
    result = run(
        action="layer_norm_residual", x=[["1", "3"]], w=EYE, epsilon="0", loss_weights=[["1", "0"]]
    )
    ok(result)
    found = rows(result)
    assert (
        found["Pre-LN: y = x + F(LN(x)), output (exact)"].replace(" ", "")
        == "\\left[\\begin{matrix}0&4\\end{matrix}\\right]"
    )
    # post-LN: LN((2, 6)) = (-1, 1)
    assert (
        found["Post-LN: y = LN(x + F(x)), output (exact)"].replace(" ", "")
        == "\\left[\\begin{matrix}-1&1\\end{matrix}\\right]"
    )
    # eps = 0 and d = 2 make LN locally constant, so the whole pre-LN gradient is the identity path c = (1, 0)
    assert found["Pre-LN: y = x + F(LN(x)): Frobenius norm of dL/dX"] == "1"
    assert found["Post-LN: y = LN(x + F(x)): Frobenius norm of dL/dX"] == "0"


def test_layer_norm_gradient_with_epsilon() -> None:
    result = run(
        action="layer_norm_residual",
        x=[["1", "2"], ["3", "1"]],
        w=[["1", "1"], ["0", "1"]],
        epsilon="1/100",
        ln_gain=["2", "1"],
        ln_bias=["0", "1"],
        loss_weights=[["1", "0"], ["1", "2"]],
    )
    ok(result)
    assert any("central differences" in c.name for c in checks(result))


def test_layer_norm_refusals() -> None:
    assert run(action="layer_norm_residual", x=EYE, w=EYE).reason == "convention_missing"
    assert (
        run(action="layer_norm_residual", x=EYE, w=[["1"]], epsilon="0").reason == "shape_mismatch"
    )
    assert run(action="layer_norm_residual", x=EYE, w=EYE, epsilon="-1").reason == "invalid_value"


def test_wrong_layer_norm_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._ln_row

    def wrong(
        xs: list[sp.Expr], gain: list[sp.Expr], bias: list[sp.Expr], eps: sp.Rational
    ) -> list[sp.Expr]:
        return real(xs, gain, bias, eps + sp.Rational(1, 10**6))

    monkeypatch.setattr(tf, "_ln_row", wrong)
    result = run(action="layer_norm_residual", x=[["1", "3"]], w=EYE, epsilon="1/100")
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- sampling ------------------------------------------------------------------------------------------


def test_temperature_scales_the_logits() -> None:
    result = run(action="sampling", logits=["2", "0"], temperature="2")
    ok(result)
    # (2, 0) / 2 = (1, 0): probabilities (e, 1) / (e + 1)
    probs = numbers(rows(result)["Softmax probabilities (30 digits)"])
    assert abs(probs[0] - float(sp.E / (sp.E + 1))) < 1e-12


def test_top_p_keeps_the_minimal_set() -> None:
    # logits (1, 0): p = (0.731, 0.269); top-p 1/2 needs only the first token
    result = run(action="sampling", logits=["1", "0"], temperature="1", top_p="1/2")
    ok(result)
    final = rows(result)["Final distribution (exact)"].replace(" ", "")
    assert final == "\\left[\\begin{matrix}1&0\\end{matrix}\\right]"
    assert rows(result)["Entropy of the final distribution (nats)"] == "0"
    assert any("minimal" in c.name and c.passed for c in checks(result))


def test_ties_need_a_rule_and_follow_it() -> None:
    base = {
        "action": "sampling",
        "logits": ["0", "0", "0", "0"],
        "temperature": "1",
        "top_p": "1/2",
    }
    refused = run(**base)
    assert (
        refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.reason == "convention_missing"
    )
    low = run(**base, tie_rule="lower_index_first")
    ok(low)  # mass of two tokens is exactly 1/2, which meets p = 1/2
    assert (
        rows(low)["Final distribution (exact)"]
        .replace(" ", "")
        .endswith("\\frac{1}{2}&\\frac{1}{2}&0&0\\end{matrix}\\right]")
    )
    every = run(**base, tie_rule="keep_all_ties")
    ok(every)
    assert rows(every)["Entropy of the final distribution (nats)"] == "\\log{\\left(4 \\right)}"


def test_top_k_and_entropy() -> None:
    result = run(
        action="sampling",
        logits=["0", "0", "0", "0"],
        temperature="1",
        top_k=2,
        tie_rule="lower_index_first",
    )
    ok(result)
    assert rows(result)["Entropy of the final distribution (nats)"] == "\\log{\\left(2 \\right)}"
    assert rows(result)["Entropy of the softmax distribution (nats)"] == "\\log{\\left(4 \\right)}"


def test_both_filters_need_an_order_and_temperature_is_required() -> None:
    assert (
        run(action="sampling", logits=["1", "0"], temperature="1", top_k=1, top_p="1/2").reason
        == "convention_missing"
    )
    assert run(action="sampling", logits=["1", "0"]).reason == "convention_missing"
    assert run(action="sampling", logits=["1", "0"], temperature="0").reason == "invalid_value"
    assert (
        run(action="sampling", logits=["1", "0"], temperature="1", top_p="2").reason
        == "invalid_value"
    )


def test_both_filters_in_the_given_order() -> None:
    result = run(
        action="sampling",
        logits=["2", "1", "0"],
        temperature="1",
        top_k=2,
        top_p="9/10",
        filter_order="top_k_first",
    )
    ok(result)
    final = numbers(rows(result)["Final distribution (30 digits)"])
    assert abs(final[0] - float(sp.E / (sp.E + 1))) < 1e-12 and final[2] == 0


def test_wrong_sampling_softmax_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._softmax_exact

    def wrong(values: list[sp.Expr]) -> list[sp.Expr]:
        out = real(values)
        return [out[0] * (1 + sp.Rational(1, 10**6)), *out[1:]]

    monkeypatch.setattr(tf, "_softmax_exact", wrong)
    result = run(action="sampling", logits=["1", "0"], temperature="1")
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- SFT loss ------------------------------------------------------------------------------------------


def test_cross_entropy_and_perplexity_of_a_uniform_model() -> None:
    result = run(
        action="sft_loss", logits=[["0", "0", "0", "0"], ["1", "1", "1", "1"]], targets=["1", "3"]
    )
    ok(result)
    found = rows(result)
    assert found["Mean NLL over counted positions"] == "\\log{\\left(4 \\right)}"
    assert found["Perplexity = exp(mean NLL)"] == "4"


def test_loss_mask_drops_positions() -> None:
    result = run(
        action="sft_loss", logits=[["0", "0"], ["0", "5"]], targets=["1", "1"], loss_mask=["1", "0"]
    )
    ok(result)
    assert rows(result)["Mean NLL over counted positions"] == "\\log{\\left(2 \\right)}"
    assert rows(result)["Perplexity = exp(mean NLL)"] == "2"


def test_sft_refusals() -> None:
    assert run(action="sft_loss", logits=[["0", "0"]], targets=["3"]).reason == "invalid_value"
    assert (
        run(action="sft_loss", logits=[["0", "0"]], targets=["1", "1"]).reason == "shape_mismatch"
    )
    assert (
        run(action="sft_loss", logits=[["0", "0"]], targets=["1"], loss_mask=["0"]).reason
        == "invalid_value"
    )
    assert run(action="sft_loss", logits=["0", "0"], targets=["1"]).reason == "input_missing"


def test_wrong_nll_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._nll_exact
    monkeypatch.setattr(tf, "_nll_exact", lambda zs, t: real(zs, t) + sp.Rational(1, 10**6))
    result = run(action="sft_loss", logits=[["0", "0"]], targets=["1"])
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- DPO -----------------------------------------------------------------------------------------------


def test_dpo_at_the_reference_policy() -> None:
    # policy = reference: margin 0, loss log 2, gradients -beta/2 and +beta/2
    result = run(
        action="dpo", beta="1/2", logp_w="-2", logp_l="-3", ref_logp_w="-2", ref_logp_l="-3"
    )
    ok(result)
    found = rows(result)
    assert found["DPO loss = -log sigma(beta(...))"] == "\\log{\\left(2 \\right)}"
    assert found["dL/dlogp_w = -beta sigma(-margin)"] == "- \\frac{1}{4}"
    assert found["dL/dlogp_l = +beta sigma(-margin)"] == "\\frac{1}{4}"
    assert found["Bradley-Terry probability sigma(r_w - r_l)"] == "\\frac{1}{2}"


def test_dpo_with_a_margin() -> None:
    # beta = 1, log-ratios 0 and -1: margin 1, loss = log(1 + e^-1), dL/dlogp_w = -1/(1 + e)
    result = run(action="dpo", beta="1", logp_w="-1", logp_l="-2", ref_logp_w="-1", ref_logp_l="-1")
    ok(result)
    values = numbers(rows(result)["Gradients (30 digits)"])
    assert abs(values[0] + float(1 / (1 + sp.E))) < 1e-12
    assert (
        abs(numbers(rows(result)["DPO loss (30 digits)"])[0] - float(sp.log(1 + sp.exp(-1))))
        < 1e-12
    )
    found = rows(result)
    assert found["Implied reward of the preferred answer r_w = beta log(pi / pi_ref)"] == "0"
    assert found["Implied reward of the rejected answer r_l"] == "-1"


def test_dpo_refusals() -> None:
    assert (
        run(action="dpo", logp_w="-1", logp_l="-1", ref_logp_w="-1", ref_logp_l="-1").reason
        == "input_missing"
    )
    assert (
        run(
            action="dpo", beta="0", logp_w="-1", logp_l="-1", ref_logp_w="-1", ref_logp_l="-1"
        ).reason
        == "invalid_value"
    )
    assert (
        run(
            action="dpo", beta="1", logp_w="1", logp_l="-1", ref_logp_w="-1", ref_logp_l="-1"
        ).reason
        == "invalid_value"
    )


def test_wrong_dpo_gradient_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._sigma
    monkeypatch.setattr(tf, "_sigma", lambda z: real(z) * (1 + sp.Rational(1, 10**6)))
    result = run(action="dpo", beta="1", logp_w="-1", logp_l="-2", ref_logp_w="-1", ref_logp_l="-1")
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- PPO and GAE ---------------------------------------------------------------------------------------


def test_clipped_surrogate_by_hand() -> None:
    # eps = 1/5. (r, A) = (3/2, 1): min(3/2, 6/5) = 6/5. (1/2, -1): min(-1/2, -4/5) = -4/5. (1, 2): 2. Mean 4/5.
    result = run(
        action="ppo_clip",
        ratios=["3/2", "1/2", "1"],
        advantages=["1", "-1", "2"],
        clip_epsilon="1/5",
    )
    ok(result)
    found = rows(result)
    assert found["Mean clipped surrogate (to be maximised)"] == "\\frac{4}{5}"
    # gradient: both clipped tokens have zero gradient, the last has A = 2
    assert (
        found[
            "d(surrogate)/d(ratio) per token (A where the unclipped term is active, 0 where clipped)"
        ].replace(" ", "")
        == "\\left[\\begin{matrix}0&0&2\\end{matrix}\\right]"
    )


def test_kl_penalty_estimators() -> None:
    base = {
        "action": "ppo_clip",
        "ratios": ["1", "1"],
        "advantages": ["1", "3"],
        "clip_epsilon": "1/5",
        "logp": ["-1", "-2"],
        "ref_logp": ["-2", "-2"],
        "kl_coef": "1/10",
    }
    k1 = run(**base, kl_estimator="k1")
    ok(k1)
    # k1 = (1, 0), mean 1/2; surrogate mean 2; objective 2 - 1/20 = 39/20
    assert rows(k1)["Objective = mean surrogate - coefficient x mean KL"] == "\\frac{39}{20}"
    k2 = run(**base, kl_estimator="k2")
    ok(k2)
    assert rows(k2)["Mean KL estimate"] == "\\frac{1}{4}"
    k3 = run(**base, kl_estimator="k3")
    ok(k3)
    # d = ref - logp = (-1, 0): k3 = e^(-1) - 1 + 1 = e^(-1) and 0, mean e^-1 / 2
    assert abs(numbers(rows(k3)["Mean KL estimate (30 digits)"])[0] - float(sp.exp(-1) / 2)) < 1e-12
    assert run(**base).reason == "convention_missing"


def test_gae_by_hand() -> None:
    # rewards (1, 0), values (0, 1, 0), gamma = 1/2, lambda = 1:
    # delta_0 = 1 + 1/2 - 0 = 3/2, delta_1 = 0 + 0 - 1 = -1, A_1 = -1, A_0 = 3/2 + 1/2 * (-1) = 1
    result = run(
        action="ppo_clip", rewards=["1", "0"], values=["0", "1", "0"], discount="1/2", lam="1"
    )
    ok(result)
    found = rows(result)
    assert (
        found["TD errors delta_t = r_t + gamma V_{t+1} - V_t"].replace(" ", "")
        == "\\left[\\begin{matrix}\\frac{3}{2}&-1\\end{matrix}\\right]"
    )
    assert (
        found["GAE advantages (backward recursion)"].replace(" ", "")
        == "\\left[\\begin{matrix}1&-1\\end{matrix}\\right]"
    )
    assert (
        found["GAE advantages (closed sum of (gamma lambda)^l delta_{t+l})"]
        == found["GAE advantages (backward recursion)"]
    )
    assert any("lambda = 1" in c.name and c.passed for c in checks(result))
    zero = run(
        action="ppo_clip", rewards=["1", "0"], values=["0", "1", "0"], discount="1/2", lam="0"
    )
    ok(zero)
    assert (
        rows(zero)["GAE advantages (backward recursion)"]
        == rows(zero)["TD errors delta_t = r_t + gamma V_{t+1} - V_t"]
    )


def test_ppo_refusals() -> None:
    assert run(action="ppo_clip").reason == "input_missing"
    assert (
        run(action="ppo_clip", ratios=["1"], advantages=["1", "2"], clip_epsilon="1/5").reason
        == "shape_mismatch"
    )
    assert run(action="ppo_clip", ratios=["1"], advantages=["1"]).reason == "input_missing"
    assert (
        run(action="ppo_clip", rewards=["1"], values=["0"], discount="1", lam="1").reason
        == "shape_mismatch"
    )
    assert (
        run(action="ppo_clip", rewards=["1"], values=["0", "0"], discount="1", lam="3/2").reason
        == "invalid_value"
    )
    assert (
        run(
            action="ppo_clip",
            ratios=["1"],
            advantages=["1"],
            clip_epsilon="1/5",
            logp=["-1"],
            ref_logp=["-1"],
            kl_estimator="k1",
        ).reason
        == "convention_missing"
    )


def test_wrong_clipped_term_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._clip_term
    monkeypatch.setattr(tf, "_clip_term", lambda r, a, e: real(r, a, e) + sp.Rational(1, 10**6))
    result = run(
        action="ppo_clip", ratios=["3/2", "1/2"], advantages=["1", "-1"], clip_epsilon="1/5"
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_gae_recursion_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._gae_advantages
    monkeypatch.setattr(
        tf, "_gae_advantages", lambda d, g: real(d, g * (1 + sp.Rational(1, 10**6)))
    )
    result = run(
        action="ppo_clip", rewards=["1", "0"], values=["0", "1", "0"], discount="1/2", lam="1/2"
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- LoRA ----------------------------------------------------------------------------------------------


def test_lora_merge_by_hand() -> None:
    # W = I, B = (1, 2)^T, A = (1, 1), alpha = 2, r = 1: Delta W = 2 * [[1, 1], [2, 2]], W' = [[3, 2], [4, 5]]
    result = run(
        action="lora",
        weight=EYE,
        lora_b=[["1"], ["2"]],
        lora_a=[["1", "1"]],
        alpha="2",
        activation=["1", "1"],
    )
    ok(result)
    found = rows(result)
    assert (
        found["Merged weight W' = W + Delta W"].replace(" ", "")
        == "\\left[\\begin{matrix}3&2\\\\4&5\\end{matrix}\\right]"
    )
    assert found["Rank of Delta W (exact)"] == "1"
    assert found["Parameters saved by training only A and B (negative means more)"] == "0"
    assert (
        found["W' x (merged)"].replace(" ", "")
        == "\\left[\\begin{matrix}5\\\\9\\end{matrix}\\right]"
    )
    assert found["W x + (alpha/r) B (A x) (unmerged)"] == found["W' x (merged)"]


def test_lora_savings_on_a_larger_matrix() -> None:
    w = [["1"] * 8] * 8
    result = run(
        action="lora",
        weight=w,
        lora_b=[["1"]] * 8,
        lora_a=[["1"] * 8],
        alpha="1",
        activation=["1"] * 8,
    )
    ok(result)
    assert rows(result)["Parameters saved by training only A and B (negative means more)"] == str(
        64 - 16
    )


def test_lora_refusals() -> None:
    assert (
        run(
            action="lora",
            weight=EYE,
            lora_b=[["1"], ["2"]],
            lora_a=[["1", "1"]],
            activation=["1", "1"],
        ).reason
        == "convention_missing"
    )
    assert (
        run(
            action="lora",
            weight=EYE,
            lora_b=[["1"], ["2"]],
            lora_a=[["1", "1", "1"]],
            alpha="2",
            activation=["1", "1"],
        ).reason
        == "shape_mismatch"
    )
    assert (
        run(action="lora", weight=EYE, lora_b=[["1"], ["2"]], lora_a=[["1", "1"]], alpha="2").reason
        == "input_missing"
    )


def test_wrong_lora_rank_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(tf, "_update_rank", lambda delta: 2)
    result = run(
        action="lora",
        weight=EYE,
        lora_b=[["1"], ["2"]],
        lora_a=[["1", "1"]],
        alpha="2",
        activation=["1", "1"],
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- KV cache ------------------------------------------------------------------------------------------


def test_cached_decoding_equals_full_causal_attention() -> None:
    result = run(
        action="kv_cache_decode",
        x=[["1", "0"], ["0", "1"], ["1", "1"]],
        w_q=EYE,
        w_k=[["1", "1"], ["0", "1"]],
        w_v=[["1", "0"], ["1", "1"]],
        scale_rule="inverse_sqrt_dk",
    )
    ok(result)
    assert (
        rows(result)["Incremental outputs stacked"] == rows(result)["Full causal attention output"]
    )
    assert "Step 3: cache holds 3 key/value row(s); weights" in rows(result)
    # step 1 sees only itself, so its output is v_1 = x_1 W_V = (1, 0)
    assert (
        rows(result)["Step 1: output with the cache"].replace(" ", "")
        == "\\left[\\begin{matrix}1&0\\end{matrix}\\right]"
    )


def test_kv_refusals() -> None:
    assert (
        run(
            action="kv_cache_decode", x=[["1", "0"]], w_q=EYE, w_k=EYE, w_v=EYE, scale_rule="none"
        ).reason
        == "invalid_value"
    )
    assert (
        run(action="kv_cache_decode", x=EYE, w_q=EYE, w_k=EYE, w_v=EYE).reason
        == "convention_missing"
    )


def test_wrong_kv_softmax_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._softmax_exact
    monkeypatch.setattr(
        tf, "_softmax_exact", lambda v: [t * (1 + sp.Rational(1, 10**6)) for t in real(v)]
    )
    result = run(action="kv_cache_decode", x=EYE, w_q=EYE, w_k=EYE, w_v=EYE, scale_rule="none")
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- ablation ------------------------------------------------------------------------------------------


def test_zero_and_mean_ablation_by_hand() -> None:
    comps = [["1", "2"], ["3", "4"]]
    zero = run(
        action="ablation",
        ablation_kind="zero",
        components=comps,
        component_index=2,
        readout=["1", "1"],
    )
    ok(zero)
    # x = (4, 6) -> x' = (1, 2); readout 10 -> 3
    assert rows(zero)["Change in the readout"] == "-7"
    mean = run(
        action="ablation",
        ablation_kind="mean",
        components=comps,
        component_index=2,
        mean_reference=[["1", "1"], ["3", "3"]],
        readout=["1", "1"],
    )
    ok(mean)
    # replacement (2, 2): x' = (3, 4), readout 7, change -3
    assert rows(mean)["Readout w . x' after"] == "7" and rows(mean)["Change in the readout"] == "-3"


def test_directional_ablation_by_hand() -> None:
    result = run(
        action="ablation",
        ablation_kind="directional",
        direction=["1", "1"],
        activation=["3", "1"],
        readout=["1", "0"],
    )
    ok(result)
    found = rows(result)
    # x . v / v . v = 2, x' = (3, 1) - 2 (1, 1) = (1, -1), x' . v = 0
    assert (
        found["x' = x - (x . v_hat) v_hat"].replace(" ", "")
        == "\\left[\\begin{matrix}1\\\\-1\\end{matrix}\\right]"
    )
    assert found["x' . v"] == "0"
    assert found["Readout after"] == "1"


def test_weight_orthogonalisation_equals_ablating_the_outputs() -> None:
    result = run(
        action="ablation",
        ablation_kind="weight_orthogonalise",
        direction=["1", "1"],
        weight=[["1", "2", "3"], ["4", "5", "6"]],
        inputs=[["1", "0", "1"], ["2", "1", "0"]],
    )
    ok(result)
    found = rows(result)
    # (I - P) = [[1, -1], [-1, 1]] / 2, so W' has the rows (-3/2, -3/2, -3/2) and (3/2, 3/2, 3/2)
    assert "\\frac{3}{2}" in found["W' = (I - P) W"]
    assert found["W' u for each input (columns)"] == found["(I - P)(W u) for each input (columns)"]
    assert any("idempotent" in c.name and c.passed for c in checks(result))


def test_difference_of_means_direction() -> None:
    result = run(
        action="ablation",
        ablation_kind="difference_of_means",
        set_a=[["1", "2"], ["3", "4"]],
        set_b=[["0", "0"], ["1", "1"]],
        activation=["2", "2"],
    )
    ok(result)
    found = rows(result)
    # means (2, 3) and (1/2, 1/2): v = (3/2, 5/2), |v|^2 = 34/4
    assert (
        found["Direction v = mean(first) - mean(second)"].replace(" ", "")
        == "\\left[\\begin{matrix}\\frac{3}{2}\\\\\\frac{5}{2}\\end{matrix}\\right]"
    )
    assert found["|v|^2"] == "\\frac{17}{2}"
    assert found["x' . v"] == "0"


def test_ablation_refusals() -> None:
    assert run(action="ablation").reason == "input_missing"
    assert (
        run(
            action="ablation",
            ablation_kind="directional",
            direction=["0", "0"],
            activation=["1", "1"],
        ).reason
        == "invalid_value"
    )
    assert (
        run(
            action="ablation",
            ablation_kind="zero",
            components=EYE,
            component_index=3,
            readout=["1", "1"],
        ).reason
        == "invalid_value"
    )
    assert (
        run(
            action="ablation",
            ablation_kind="directional",
            direction=["1", "1"],
            activation=["1", "1", "1"],
        ).reason
        == "shape_mismatch"
    )


def test_wrong_projector_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = tf._complement
    monkeypatch.setattr(tf, "_complement", lambda v: real(v) * (1 + sp.Rational(1, 10**6)))
    result = run(
        action="ablation", ablation_kind="directional", direction=["1", "1"], activation=["3", "1"]
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows
