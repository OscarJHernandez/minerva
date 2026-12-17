"""Synthetic public regressions for algebra and ML tool evidence."""

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_cyclic_eight_subgroups(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "describe", "group": "C8"}, ctx)
    assert out.status == "ok", (out.for_model, out.error_site)
    d = out.card.data["describe"]
    # Each divisor of eight gives one subgroup; all are normal.
    assert d["subgroup_total"] == 4
    assert {r["order"]: r["count"] for r in d["subgroup_counts_by_order"]} == {
        1: 1,
        2: 1,
        4: 1,
        8: 1,
    }
    assert d["center"]["order"] == 8
    assert "never a proof for other groups" in out.for_model


def test_s4_point_stabilizer_is_not_normal(ctx: ToolContext) -> None:
    out = execute(
        "group_theory", {"action": "subgroup", "group": "S4", "subgroup": "(1 2), (1 2 3)"}, ctx
    )
    assert out.status == "ok", (out.for_model, out.error_site)
    # S3 fixes point 4; conjugation by (3 4) moves that fixed point.
    assert "NOT normal" in out.for_model and "witness:" in out.for_model


def test_ridge_solution_and_wrong_penalty(ctx: ToolContext) -> None:
    def solve(ridge: str) -> dict[str, str]:
        out = execute(
            "linear_algebra",
            {
                "action": "least_squares",
                "matrix": [["1", "0"], ["0", "2"]],
                "vector": ["3", "5"],
                "ridge": ridge,
            },
            ctx,
        )
        assert out.status == "ok", (out.for_model, out.error_site)
        assert all(c["passed"] for c in out.card.data["checks"])
        return {r["label"]: r["latex"] for r in out.card.data["rows"]}

    # (A^T A + lambda I)^-1 A^T b = (3/(1+lambda), 10/(4+lambda)).
    one = solve("1")
    two = solve("2")
    first = next(v for k, v in one.items() if k.startswith("Ridge solution"))
    second = next(v for k, v in two.items() if k.startswith("Ridge solution"))
    assert first == r"\left[\begin{matrix}\frac{3}{2}\\2\end{matrix}\right]"
    assert second == r"\left[\begin{matrix}1\\\frac{5}{3}\end{matrix}\right]"
    assert first != second


def test_entropy_and_support_mismatch(ctx: ToolContext) -> None:
    out = execute(
        "information_theory",
        {"action": "entropy", "base": "2", "p": ["1/2", "1/8", "1/8", "1/4"]},
        ctx,
    )
    assert out.status == "ok", (out.for_model, out.error_site)
    # 1/2 + 3/8 + 3/8 + 1/2 = 7/4 bits.
    assert any(r["latex"] == r"\frac{7}{4}" for r in out.card.data["rows"])
    bad = execute(
        "information_theory",
        {"action": "kl", "base": "2", "p": ["1/2", "1/2"], "q": ["1", "0"]},
        ctx,
    )
    assert bad.status == "unsupported", bad.for_model
    assert not bad.card.data["rows"]


def test_missing_pca_convention_is_not_invented(ctx: ToolContext) -> None:
    out = execute("linear_algebra", {"action": "pca", "matrix": [["1", "0"], ["-1", "0"]]}, ctx)
    assert out.status == "conditions_not_satisfied", out.for_model
    assert out.card.data["reason"] == "convention_missing"
    assert not out.card.data["rows"]


def test_linear_neuron_backprop_and_target_change(ctx: ToolContext) -> None:
    def run(target: str) -> dict[str, str]:
        out = execute(
            "neural_network",
            {
                "action": "forward_backward",
                "layers": [{"weights": [["2", "-1"]], "biases": ["1"], "activation": "identity"}],
                "x": ["3", "2"],
                "y": [target],
                "loss": "mse",
                "mse_scale": "half_sum",
            },
            ctx,
        )
        assert out.status == "ok", (out.for_model, out.error_site)
        assert all(c["passed"] for c in out.card.data["checks"])
        return {r["label"]: r["latex"] for r in out.card.data["rows"]}

    # Output is 5. For target 2 the error is 3, for target 6 it is -1.
    first, second = run("2"), run("6")
    assert next(v for k, v in first.items() if k.startswith("Loss")) == r"\frac{9}{2}"
    assert next(v for k, v in second.items() if k.startswith("Loss")) == r"\frac{1}{2}"
    assert next(v for k, v in first.items() if k.startswith("dL/dW1")) == (
        r"\left[\begin{matrix}9 & 6\end{matrix}\right]"
    )
    assert next(v for k, v in second.items() if k.startswith("dL/dW1")) == (
        r"\left[\begin{matrix}-3 & -2\end{matrix}\right]"
    )
