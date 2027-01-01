"""hypothesis_test actions beyond a single test, through the agent tool."""

from __future__ import annotations

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def run(ctx: ToolContext, **kw: object):
    return execute("hypothesis_test", {"assumptions_confirmed": True, **kw}, ctx)


def test_sample_size_through_the_tool(ctx: ToolContext) -> None:
    out = run(
        ctx,
        action="sample_size",
        family="t",
        design="two_sample",
        tails="two_sided",
        effect_size="0.5",
        alpha="0.05",
        target_power="0.8",
    )
    assert out.status == "ok" and "n=64" in out.for_model
    assert "handbook test." not in out.for_model


def test_missing_level_is_asked_for(ctx: ToolContext) -> None:
    out = run(ctx, action="confidence_interval", interval="wilson", successes=7, trials=20)
    assert out.status != "ok" and "level" in out.for_model


def test_holm_through_the_tool(ctx: ToolContext) -> None:
    out = run(
        ctx,
        action="multiple_testing",
        method="holm",
        p_values=["0.011", "0.02", "0.9"],
        alpha="0.05",
    )
    assert out.status == "ok" and "1,2" in out.for_model


def test_a_refused_premise_says_how_to_go_on_when_the_user_described_dependence(
    ctx: ToolContext,
) -> None:
    args = {"action": "test", "test": "binomial", "successes": 60, "trials": 100, "null_value": 0.5}
    refused = execute("hypothesis_test", args, ctx)
    assert refused.status == "conditions_not_satisfied"
    assert "do not ask them to confirm it" in refused.for_model
    assert "do not ask them" not in run(ctx, **args).for_model
