"""A turn that ran out of time or steps gets a closing call that may reason (`AgentLimits.full_ending`)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import loop
from minerva_api.agent.limits import server_limits
from minerva_api.agent.llm import Chunk, LLMError, ToolCall, Usage
from minerva_api.agent.loop import (
    FULL_ENDING_NOTICE,
    FULL_ENDING_SECONDS,
    WRAP_UP_NOTICE,
    AgentLimits,
    TurnInfo,
    run_agent,
)
from minerva_api.agent.params import EffectiveParams
from minerva_api.agent.tools import ToolContext
from minerva_api.settings import Settings
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

QUESTION = "Which share is left?"
WORDS = "The share that is left is 3/8, from my own working; no tool checked it."


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


class Worker:
    """Calls the same tool until a count ends the turn, then answers the closing requests as scripted."""

    name, provider = "worker", "test"

    def __init__(self, full: list[Chunk | Exception | float], *, short: str = WORDS) -> None:
        self.full, self.short = full, short
        self.think = True
        self.asked: list[tuple[bool, list[dict[str, Any]]]] = []
        self.steps = 0

    def without_thinking(self) -> Any:
        plain = Worker(self.full, short=self.short)
        plain.think, plain.asked = False, self.asked
        return plain

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        if tools:
            self.steps += 1
            yield Chunk(thinking=f"Step {self.steps}: the share is 3/8 after {self.steps}.\n")
            yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "x + x"})])
            yield Chunk(usage=Usage(finish_reason="tool_calls"))
            return
        self.asked.append((self.think, [dict(m) for m in messages]))
        if not self.think:
            yield Chunk(text=self.short)
            yield Chunk(usage=Usage(finish_reason="stop"))
            return
        for item in self.full:
            if isinstance(item, Exception):
                raise item
            if isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item


def turn(
    llm: Worker, ctx: ToolContext, *, on: bool = True, **extra: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits = AgentLimits(retry_delay_seconds=0, keep_reasoning=True, full_ending=on)

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": QUESTION}]
        return [e async for e in run_agent(llm, history, ctx, limits, **extra)]  # type: ignore[arg-type]

    events = asyncio.run(go())
    return next(e["data"] for e in events if e["event"] == "message"), events


def closings(message: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (c["purpose"], c["finish_reason"])
        for c in message["debug"]["llm_calls"]
        if c["purpose"] in ("wrap_up", "full_ending")
    ]


DONE = [Chunk(thinking="check"), Chunk(text=WORDS), Chunk(usage=Usage(finish_reason="stop"))]


def test_the_ending_reasons_over_the_whole_work_of_the_turn(ctx: ToolContext) -> None:
    llm = Worker(list(DONE))
    short: list[list[dict[str, Any]]] = []
    message, events = turn(llm, ctx, info=TurnInfo(on_full_ending=short.append))
    assert WORDS in "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    assert closings(message) == [("full_ending", "stop")]
    assert message["debug"]["closing"] == "model_wrap_up"
    [(think, request)] = llm.asked
    last = request[-1]["content"]
    assert think and last.startswith(FULL_ENDING_NOTICE)
    assert all(f"Step {n}:" in last for n in range(1, llm.steps + 1))
    assert any(m["role"] == "tool" for m in request) and not any(m.get("thinking") for m in request)
    # The evaluation gets the short call's request from the same state.
    assert len(short) == 1 and short[0][-1]["content"].startswith(WRAP_UP_NOTICE)
    assert short[0][:-1] == request[:-1]


@pytest.mark.parametrize(
    ("script", "reason"),
    [
        ([Chunk(thinking="It is 3/8 indeed."), 0.1, Chunk(thinking="still")], "thinking_cut"),
        ([Chunk(thinking="It is 3/8 indeed."), 5.0], "timeout"),
        ([Chunk(thinking="It is 3/8 indeed."), Chunk(text="The sh"), 5.0], "timeout"),
        ([Chunk(thinking="It is 3/8 indeed."), LLMError("gone")], "error"),
        ([Chunk(thinking="It is 3/8 indeed."), Chunk(usage=Usage(finish_reason="stop"))], "stop"),
    ],
)
def test_an_ending_that_is_cut_or_empty_falls_back_to_the_short_call(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, script: list[Any], reason: str
) -> None:
    monkeypatch.setattr(loop, "FULL_ENDING_THINKING", 0.05)
    monkeypatch.setattr(loop, "FULL_ENDING_SECONDS", 0.5)
    llm = Worker(script)
    message, events = turn(llm, ctx)
    assert closings(message) == [("full_ending", reason), ("wrap_up", "stop")]
    assert [think for think, _ in llm.asked] == [True, False]
    fallback = llm.asked[1][1][-1]["content"]
    assert fallback.startswith(WRAP_UP_NOTICE) and "It is 3/8 indeed." in fallback
    shown = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    assert WORDS in shown and "The sh" not in shown.replace("The share", "")


def test_a_cut_text_is_shown_when_the_short_call_writes_nothing(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "FULL_ENDING_SECONDS", 0.3)
    llm = Worker([Chunk(text="The share left is 3/8, because"), 5.0], short="")
    _, events = turn(llm, ctx)
    shown = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    assert "The share left is 3/8, because" in shown


def test_off_the_ending_is_the_short_call(ctx: ToolContext) -> None:
    llm = Worker(list(DONE))
    message, _ = turn(llm, ctx, on=False)
    assert closings(message) == [("wrap_up", "stop")] and [t for t, _ in llm.asked] == [False]


def test_long_reasoning_does_not_push_the_question_out_of_the_window(ctx: ToolContext) -> None:
    class Long(Worker):
        async def chat(self, messages: Any, tools: Any) -> Any:
            if tools:
                lines = "\n".join(f"{self.steps}.{i} gives {i * 7919}" for i in range(3000))
                yield Chunk(thinking=lines)
            async for chunk in super().chat(messages, tools):
                yield chunk

    llm = Long(list(DONE))
    params = EffectiveParams(
        temperature=0.2,
        top_p=None,
        top_k=None,
        num_ctx=32_768,
        num_predict=4096,
        think=True,
        history_messages=20,
        history_tokens=None,
        toolset="auto",
    )
    turn(llm, ctx, params=params)
    request = llm.asked[0][1]
    assert any(m["content"] == QUESTION for m in request)
    assert sum(loop.message_chars(m) for m in request) <= (32_768 - 4096) * loop.CHARS_PER_TOKEN
    assert len(request[-1]["content"]) > len(FULL_ENDING_NOTICE) + loop.CLOSING_REASONING


def test_the_switch_is_for_thinking_turns_on_the_own_host_and_counts_in_the_bound() -> None:
    on = Settings.model_construct(agent_full_ending=True)
    assert server_limits(on, think=True).full_ending
    assert not server_limits(on, think=False).full_ending
    assert not server_limits(on, think=True, own_host=False).full_ending
    assert not server_limits(think=True).full_ending
    off = AgentLimits()
    assert (
        AgentLimits(full_ending=True).longest_seconds == off.longest_seconds + FULL_ENDING_SECONDS
    )
