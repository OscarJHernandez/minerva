"""A count of steps or calls does not end a turn that has time left (`AgentLimits.use_time_left`)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent.llm import Chunk, ToolCall
from minerva_api.agent.loop import ANSWER_NOW_NOTICE, AgentLimits, run_agent
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

ANSWER = "The powers differentiate one by one, as asked."
ASK = "Differentiate these powers of x."


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def power(n: int) -> list[Chunk]:
    return call("differentiate", {"latex": f"x^{{{n}}}", "variables": [{"name": "x"}]})


def play(llm: ReplayLLM, ctx: ToolContext, **limits: Any) -> dict[str, Any]:
    settings = {"retry_delay_seconds": 0, "use_time_left": True, **limits}

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": ASK}]
        return [e async for e in run_agent(llm, history, ctx, AgentLimits(**settings))]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


def test_more_steps_are_allowed_while_time_is_left(ctx: ToolContext) -> None:
    replies = [power(2), power(3), power(4), say(ANSWER)]
    message = play(ReplayLLM(replies), ctx, max_steps=2)
    assert message["stop_reason"] == "completed" and message["text"] == ANSWER
    assert len(message["trace"]) == 3 and message["debug"]["replaced_stop"] == ""
    # Off, or with too little time, the count ends the turn as before.
    for limits in ({"use_time_left": False}, {"max_seconds": 0.0}):
        message = play(ReplayLLM(replies), ctx, max_steps=2, **limits)
        assert message["stop_reason"] in {"step_limit", "time_limit"}


def test_the_model_is_asked_for_its_answer_when_the_doubled_steps_are_used(
    ctx: ToolContext,
) -> None:
    llm = ReplayLLM([power(2), power(3), power(4), power(5), say(ANSWER)])
    message = play(llm, ctx, max_steps=2)
    assert message["stop_reason"] == "completed" and message["truncated"] is False
    assert message["text"] == ANSWER and message["debug"]["replaced_stop"] == "step_limit"
    assert llm.seen[-1][-1]["content"] == ANSWER_NOW_NOTICE and llm.tools_seen[-1] == []


def test_the_call_limit_is_doubled_and_then_the_answer_is_asked_for(ctx: ToolContext) -> None:
    many = [Chunk(tool_calls=[*power(2)[0].tool_calls, *power(3)[0].tool_calls])]
    more = [Chunk(tool_calls=[*power(4)[0].tool_calls, *power(5)[0].tool_calls])]
    llm = ReplayLLM([many, more, power(6), say(ANSWER)])
    message = play(llm, ctx, max_tool_calls=2)
    assert [t["status"] for t in message["trace"]][:4] == ["ok"] * 4
    assert message["trace"][4]["status"] != "ok"
    assert message["stop_reason"] == "completed" and message["text"] == ANSWER
    assert message["debug"]["replaced_stop"] == "tool_call_limit"


def test_repeated_calls_lead_to_an_answer(ctx: ToolContext) -> None:
    message = play(ReplayLLM([power(2), power(2), power(2), say(ANSWER)]), ctx)
    assert message["debug"]["replaced_stop"] == "repeated_calls"
    assert message["stop_reason"] == "completed" and message["text"] == ANSWER
    # A model that calls a tool again although none was offered: the stop, with the closing call as before.
    message = play(ReplayLLM([power(2), power(2), power(2), power(2), say(ANSWER)]), ctx)
    assert message["stop_reason"] == "repeated_calls" and ANSWER in message["text"]


def test_nothing_written_ends_the_turn_as_before(ctx: ToolContext) -> None:
    llm = ReplayLLM([power(2), power(3)])
    message = play(llm, ctx, max_steps=1)
    assert message["stop_reason"] == "step_limit" and message["truncated"] is True
    assert message["debug"]["replaced_stop"] == "step_limit" and message["text"].strip()


def test_the_same_mistake_sent_several_times_at_once_counts_once(ctx: ToolContext) -> None:
    wrong = [
        ToolCall("differentiate", {"latex": f"foo(x)+{n}+(", "variables": [{"name": "x"}]})
        for n in range(5)
    ]
    fixed = power(3)
    message = play(ReplayLLM([[Chunk(tool_calls=wrong)], fixed, say(ANSWER)]), ctx)
    assert all(t["status"] != "ok" for t in message["trace"][:5])
    assert message["trace"][5]["status"] == "ok", message["trace"][5]["for_model"]
    assert message["stop_reason"] == "completed" and message["debug"]["replaced_stop"] == ""
    # One after another, each refusal was read before the next call: the budget still ends them.
    one_by_one = [[Chunk(tool_calls=[c])] for c in wrong]
    message = play(ReplayLLM([*one_by_one, say(ANSWER)]), ctx)
    assert any("budget" in str(t.get("policy")) for t in message["trace"]) or (
        message["debug"]["replaced_stop"] == "repeated_calls"
    )


def test_invalid_arguments_sent_at_once_count_once_wherever_they_are(ctx: ToolContext) -> None:
    """Live test, 2026-12-26: a flat list for a diagonal matrix in three calls at once named three positions, and
    the corrected calls of the next step were refused as the fourth failure in a row."""
    good = {"name": "A", "rows": 2, "invertible": True}
    bad = {"name": "D", "entries": ["a", "b", "c"]}
    wrong = [
        ToolCall("matrix_calculus", {"action": "simplify", "latex": "A D", "matrices": matrices})
        for matrices in ([bad], [good, bad], [good, {**good, "name": "B"}, bad])
    ]
    message = play(ReplayLLM([[Chunk(tool_calls=wrong)], power(3), say(ANSWER)]), ctx)
    refused = [t["for_model"] for t in message["trace"][:3]]
    assert all(t["status"] != "ok" for t in message["trace"][:3]) and len(set(refused)) == 3
    fixed = call(
        "matrix_calculus",
        {"action": "simplify", "latex": "A + A", "matrices": [{"name": "A", "rows": 2, "cols": 2}]},
    )
    message = play(ReplayLLM([[Chunk(tool_calls=wrong)], fixed, say(ANSWER)]), ctx)
    assert message["trace"][3]["policy"] != "budget_exhausted", message["trace"][3]["for_model"]
    assert message["trace"][3]["status"] == "unchanged"  # it ran: A + A was read as 2A


def test_calls_are_not_doubled_while_they_all_fail(ctx: ToolContext) -> None:
    """Live test, 2026-12-26: fourteen refused calls in a row used the doubled count and the turn's time."""
    wrong = [
        ToolCall("differentiate", {"latex": f"foo(x)+{n}+(", "variables": [{"name": "x"}]})
        for n in range(20)
    ]
    llm = ReplayLLM([[Chunk(tool_calls=wrong)], say(ANSWER)])
    message = play(llm, ctx, max_tool_calls=8)
    ran = [t for t in message["trace"] if t["error_category"] != "limit_reached"]
    assert len(ran) == 8 and message["text"] == ANSWER
    assert message["debug"]["replaced_stop"] == "tool_call_limit"
