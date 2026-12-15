"""A new model call is not started when it could not finish, and a time-limited closing is told to answer in words
(QA after PR 311, 2026-12-14: five turns ran into the time limit inside a model call and ended with the server's
fixed summary; a student's request for a hint went unanswered)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import loop
from minerva_api.agent.llm import Chunk, ToolCall, Usage
from minerva_api.agent.loop import TIME_LIMIT_WRAP_UP_NOTE, WRAP_UP_NOTICE, AgentLimits, run_agent
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


@pytest.fixture(autouse=True)
def _thinking_at_any_time_left(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop, "THINKING_MIN_SECONDS", 0.0)


class SlowFirstCall:
    """The first call (with tools) takes `delay` seconds, then looks up a handbook entry; every later call with
    tools would run past the limit; the closing call (no tools) answers at once. `seen` records each call."""

    name = "slow-first"
    provider = "test"

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.seen: list[tuple[int, str]] = []

    def without_thinking(self) -> SlowFirstCall:
        return self

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.seen.append((len(tools), str(messages[-1].get("content", ""))))
        if tools and len(self.seen) == 1:
            await asyncio.sleep(self.delay)
            yield Chunk(tool_calls=[ToolCall("get_entry", {"id": "log.product"})])
            return
        if tools:
            await asyncio.sleep(60)
        yield Chunk(
            text="Think about which current flows between the plates while the capacitor charges."
        )
        yield Chunk(usage=Usage(finish_reason="stop"))


def play(llm: Any, ctx: ToolContext, limits: AgentLimits) -> dict[str, Any]:
    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": "Can I have a hint?"}]
        return [e async for e in run_agent(llm, history, ctx, limits)]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


def test_no_new_model_call_starts_inside_the_reserve(ctx: ToolContext) -> None:
    llm = SlowFirstCall(delay=3.3)
    limits = AgentLimits(
        retry_delay_seconds=0,
        max_seconds=4.0,
        max_thinking_seconds=None,
        wrap_up_grace_seconds=5.0,
        wrap_up_reserve_seconds=1.0,
    )
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "time_limit"
    assert [tools > 0 for tools, _ in llm.seen] == [
        True,
        False,
    ]  # one step with tools, then the closing
    assert msg["debug"]["closing"] == "model_wrap_up"
    assert "between the plates" in msg["text"]
    closing_prompt = llm.seen[-1][1]
    assert closing_prompt == WRAP_UP_NOTICE + TIME_LIMIT_WRAP_UP_NOTE
    assert "in words" in TIME_LIMIT_WRAP_UP_NOTE


def test_a_short_turn_keeps_no_reserve() -> None:
    """Tests and evaluations with second-long turns: four times the reserve is needed before it applies."""
    assert (
        loop._reserve(AgentLimits(max_seconds=420.0)) == 90.0
    )  # the deployed limit with thinking on
    assert loop._reserve(AgentLimits(max_seconds=180.0)) == 0.0
    assert loop._reserve(AgentLimits(max_seconds=2.0, wrap_up_reserve_seconds=1.0)) == 0.0


def test_the_reserve_grows_to_the_last_model_call() -> None:
    """QA after PR 312: a call started with 73 s left after a 77 s call and ran into the limit."""
    limits = AgentLimits(max_seconds=420.0)
    assert loop._reserve(limits, 77.0) == 90.0  # the configured reserve already covers it
    assert loop._reserve(limits, 100.0) == 100.0  # a longer last call: keep that much
    assert loop._reserve(limits, 180.0) == 105.0  # never more than a quarter of the turn
    assert loop._reserve(AgentLimits(max_seconds=180.0), 170.0) == 0.0  # a short turn keeps none


def test_the_closing_grace_covers_a_slow_first_token() -> None:
    """QA after PR 312: 77 s to the first token on a busy host; the old 45 s grace ended in the fixed summary."""
    assert AgentLimits().wrap_up_grace_seconds >= 80.0


def test_a_step_limit_closing_gets_no_time_note() -> None:
    """The note is for the time limit only: other closings keep the notice they had."""
    assert TIME_LIMIT_WRAP_UP_NOTE not in WRAP_UP_NOTICE
