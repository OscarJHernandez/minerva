"""The random_variable_transform chat tool through the validated entry point."""

import re

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_discoverable() -> None:
    assert "random_variable_transform" in GROUP_TOOLS["statistics"]
    for q in (
        "change of variables",
        "convolution",
        "distribution of the maximum",
        "order statistic",
    ):
        assert re.search(GROUP_KEYWORDS["statistics"], q)


def test_square_of_uniform(ctx: ToolContext) -> None:
    out = execute(
        "random_variable_transform",
        {
            "action": "change_of_variables",
            "density": "1",
            "variable": "x",
            "support": ["0", "1"],
            "transform": ["x**2"],
            "outputs": ["y"],
        },
        ctx,
    )
    assert out.status == "ok"


def test_independence_is_required(ctx: ToolContext) -> None:
    out = execute(
        "random_variable_transform",
        {
            "action": "sum_independent",
            "density": "1",
            "variable": "x",
            "support": ["0", "1"],
            "second_variable": "w",
            "second_support": ["0", "1"],
            "second_density": "1",
        },
        ctx,
    )
    assert out.status != "ok"


def test_unnormalised_density_is_refused(ctx: ToolContext) -> None:
    out = execute(
        "random_variable_transform",
        {
            "action": "change_of_variables",
            "density": "2",
            "variable": "x",
            "support": ["0", "1"],
            "transform": ["x**2"],
            "outputs": ["y"],
        },
        ctx,
    )
    assert out.status != "ok"
