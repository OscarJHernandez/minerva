"""How a turn ends when a limit stops it, and the tracing that says why (tutor QA run 2026-12-06).

A model that calls its tools first and writes its answer last (Qwen 4) lost most of its unsolved sessions to
turns cut by a limit: three empty handbook searches counted as a stuck loop, a tool answering `unchanged` again
and again used up the steps, and the last call without tools was told to write an 80-word status note instead
of the answer.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent.loop import (
    DEAD_END_REFUSAL,
    HANDBOOK_NOT_COVERED_NOTE,
    STEP_BUDGET_NOTE,
    WRAP_UP_NOTICE,
    AgentLimits,
    run_agent,
)
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_api.agent.toolsets import group_causes
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FAST = AgentLimits(retry_delay_seconds=0)
NOWHERE = {"query": "zzqx frobnicated quuxtensor"}  # matches no handbook entry
NOWHERE_2 = {"query": "blorptastic wibbleform"}
NOWHERE_3 = {"query": "snarkle grommet invariant"}
SIMPLE = [
    {"latex": "x"},
    {"latex": "y"},
    {"latex": "z"},
]  # already as simple as it gets: `unchanged`


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def play(llm: Any, ctx: ToolContext, limits: AgentLimits = FAST) -> dict[str, Any]:
    async def go() -> list[dict[str, Any]]:
        return [e async for e in run_agent(llm, [{"role": "user", "content": "q"}], ctx, limits)]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


def tool_messages(llm: ReplayLLM, i: int) -> list[str]:
    return [str(m["content"]) for m in llm.seen[i] if m.get("role") == "tool"]


def test_the_wrap_up_asks_for_the_answer_not_a_status_note() -> None:
    assert "Stop calling tools" in WRAP_UP_NOTICE and "Answer the user's question" in WRAP_UP_NOTICE
    assert "80 words" not in WRAP_UP_NOTICE
    assert "verified" in WRAP_UP_NOTICE  # it still has to say what a tool verified


def test_empty_handbook_searches_do_not_end_the_turn(ctx: ToolContext) -> None:
    """Three empty searches used to be three unproductive calls: `repeated_calls`, then a status note."""
    llm = ReplayLLM(
        [
            call("search_handbook", NOWHERE),
            call("search_handbook", NOWHERE_2),
            call("search_handbook", NOWHERE_3),
            say("The handbook does not cover it; from first principles the answer is 2."),
        ]
    )
    msg = play(llm, ctx)
    assert msg["stop_reason"] == "completed"
    assert "the answer is 2" in msg["text"]
    statuses = [(t["status"], t.get("policy")) for t in msg["trace"]]
    assert statuses[:2] == [("no_results", None), ("no_results", None)]
    assert statuses[2][1] == "dead_end"  # the third search is not run
    # after the second empty search the model is told the handbook does not cover the question
    assert HANDBOOK_NOT_COVERED_NOTE in tool_messages(llm, 2)[-1]
    assert DEAD_END_REFUSAL in tool_messages(llm, 3)[-1]
    assert msg["debug"]["dead_end_tools"] == ["search_handbook"]


def test_a_tool_that_keeps_answering_unchanged_is_not_run_again(ctx: ToolContext) -> None:
    llm = ReplayLLM([*(call("simplify", a) for a in SIMPLE), say("So it stays as it is.")])
    msg = play(llm, ctx)
    assert [t["status"] for t in msg["trace"]][:2] == ["unchanged", "unchanged"]
    assert msg["trace"][2]["policy"] == "dead_end"
    assert "simplify has answered 2 times in a row" in tool_messages(llm, 2)[-1]
    assert msg["stop_reason"] == "completed"


def test_a_result_in_between_starts_the_count_afresh(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", SIMPLE[0]),
            call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
            call("simplify", SIMPLE[1]),
            say("Done."),
        ]
    )
    msg = play(llm, ctx)
    assert [t.get("policy") for t in msg["trace"]] == [None, None, None]


def test_the_model_is_told_when_its_last_tool_step_comes(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
            call("simplify", {"latex": r"\frac{x^2-4}{x-2}"}),
            say("Both cancel."),
        ]
    )
    play(llm, ctx, AgentLimits(max_steps=3, retry_delay_seconds=0))
    assert STEP_BUDGET_NOTE not in tool_messages(llm, 1)[-1]  # two tool steps were still left
    assert STEP_BUDGET_NOTE in tool_messages(llm, 2)[-1]  # the third and last step is next


def test_the_trace_says_which_rule_stopped_the_turn_and_how_it_closed(ctx: ToolContext) -> None:
    same = {"latex": r"\frac{x^2-1}{x-1}"}
    llm = ReplayLLM(
        [
            call("simplify", same),
            call("simplify", same),
            call("simplify", same),
            say("It is $x+1$."),
        ]
    )
    msg = play(llm, ctx)
    debug = msg["debug"]
    assert msg["stop_reason"] == "repeated_calls"
    assert debug["stop_trigger"] == "identical_repeat"
    assert debug["closing"] == "model_wrap_up"
    assert [c["purpose"] for c in debug["llm_calls"]][-1] == "wrap_up"
    assert debug["llm_calls"][-1]["tools_offered"] == 0
    assert all(c["tools_offered"] for c in debug["llm_calls"][:-1])
    stopped = next(e for e in debug["events"] if e["event"] == "agent.stopped")
    assert stopped["stop_trigger"] == "identical_repeat" and stopped["closing"] == "model_wrap_up"


def test_a_completed_turn_has_no_closing(ctx: ToolContext) -> None:
    msg = play(ReplayLLM([say("Hello.")]), ctx)
    assert msg["debug"]["closing"] == "" and msg["debug"]["stop_trigger"] is None


def test_group_causes_name_what_loaded_each_group() -> None:
    causes = group_causes(
        [
            ("user", "Find the Christoffel symbols of this metric"),
            ("tool", ("load_tools", {"groups": ["mechanics"]})),
            ("tool", ("simplify", {})),
        ],
        earlier=["matrix"],
    )
    assert causes["matrix"] == "earlier"
    assert causes["mechanics"] == "load_tools"
    assert any(c.startswith("keyword:") for c in causes.values())


def test_the_debug_trace_lists_why_each_group_is_loaded(ctx: ToolContext) -> None:
    async def go() -> list[dict[str, Any]]:
        from minerva_api.agent.params import defaults
        from minerva_api.settings import Settings

        params = defaults(Settings(_env_file=None)).model_copy(update={"toolset": "auto"})
        history = [{"role": "user", "content": "Find the Christoffel symbols of this metric"}]
        return [
            e async for e in run_agent(ReplayLLM([say("Sure.")]), history, ctx, FAST, params=params)
        ]

    msg = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    causes = msg["debug"]["group_causes"]
    assert set(causes) == set(msg["debug"]["groups"])
    assert all(c != "unknown" for c in causes.values())
