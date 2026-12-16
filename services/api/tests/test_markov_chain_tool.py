"""Exercise the Markov chain tool through the validated agent entry point."""

import re
from typing import Any

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

WALK: dict[str, Any] = {
    "time": "discrete",
    "states": ["a", "b", "c"],
    "matrix": [["1/2", "1/2", 0], ["1/4", "1/2", "1/4"], [0, "1/2", "1/2"]],
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_markov_is_in_the_statistics_group_and_found_by_keywords() -> None:
    assert "markov_chain" in GROUP_TOOLS["statistics"]
    for query in (
        "markov chain",
        "transition matrix",
        "stationary distribution",
        "absorbing state",
        "hitting time",
        "generator matrix",
    ):
        assert re.search(GROUP_KEYWORDS["statistics"], query, re.I)
    required = set(TOOLS["markov_chain"].schema()["function"]["parameters"]["required"])
    assert required == {"action", "time", "states", "matrix"}


def test_stationary_is_checked_exactly(ctx: ToolContext) -> None:
    out = execute("markov_chain", WALK | {"action": "stationary"}, ctx)
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.check == "symbolic_zero"
    assert r"\frac{1}{4},\;\frac{1}{2},\;\frac{1}{4}" in out.for_model


def test_continuous_exponential_is_numeric_evidence(ctx: ToolContext) -> None:
    out = execute(
        "markov_chain",
        {
            "action": "n_step",
            "time": "continuous",
            "states": ["u", "d"],
            "matrix": [[-1, 1], [2, -2]],
            "elapsed_time": "1/2",
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.check == "numeric"


def test_invalid_rows_are_refused_with_the_row(ctx: ToolContext) -> None:
    bad = WALK | {"action": "classify", "matrix": [["1/2", "1/3", 0], [0, 1, 0], [0, 0, 1]]}
    out = execute("markov_chain", bad, ctx)
    assert out.status == "conditions_not_satisfied"
    assert "Row 1" in out.for_model


def test_too_many_states_is_a_resource_limit(ctx: ToolContext) -> None:
    n = 13
    out = execute(
        "markov_chain",
        {
            "action": "classify",
            "time": "discrete",
            "states": [f"s{i}" for i in range(n)],
            "matrix": [[int(i == j) for j in range(n)] for i in range(n)],
        },
        ctx,
    )
    assert out.status == "resource_limit"
