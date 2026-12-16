"""The stochastic calculus actions and the oscillatory Gaussian action through the registered tools."""

from __future__ import annotations

from typing import Any

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def _run(name: str, args: dict[str, Any], ctx: ToolContext) -> Any:
    return execute(name, args, ctx)


def test_ito_integral_through_the_tool(ctx: ToolContext) -> None:
    out = _run(
        "stochastic_process", {"action": "ito_integral", "function": "x", "horizon": "T"}, ctx
    )
    assert out.status == "ok"
    labels = {row["label"]: row["latex"] for row in out.card.data["rows"]}
    assert labels["isometry"] == r"\frac{T^{2}}{2}"


def test_missing_interpretation_is_refused(ctx: ToolContext) -> None:
    out = _run(
        "stochastic_process",
        {"action": "ito_lemma", "drift": "0", "diffusion": "1", "function": "x^2"},
        ctx,
    )
    assert out.status != "ok"


def test_oscillatory_action_through_the_tool(ctx: ToolContext) -> None:
    args = {"action": "oscillatory", "kernel": [["1"]], "regularisation": "gaussian_damping"}
    assert _run("gaussian_functional", args, ctx).status == "ok"
    del args["regularisation"]
    assert _run("gaussian_functional", args, ctx).status != "ok"
