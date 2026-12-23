"""A model call that only reasons is stopped after `max_thinking_seconds`, and a turn cut by the time limit
still answers (tutor QA run 2026-12-07, Qwen 4 with thinking on).

In that run 11 turns lost their whole 420 s to a single call that reasoned for 30,000+ characters and wrote
nothing, and 17 time-limited turns ended with no answer or with the server's fixed summary.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import loop
from minerva_api.agent.llm import Chunk, ToolCall, Usage
from minerva_api.agent.loop import (
    CLOSING_UNCHECKED_MARK,
    CLOSING_UNCHECKED_NOTE,
    THINKING_CUT_NOTICE,
    THINKING_EXHAUSTED_NOTICE,
    AgentLimits,
    run_agent,
)
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


@pytest.fixture(autouse=True)
def _thinking_at_any_time_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """These turns last seconds; without this every call would answer without thinking (too little time left)."""
    monkeypatch.setattr(loop, "THINKING_MIN_SECONDS", 0.0)


def play(llm: Any, ctx: ToolContext, limits: AgentLimits) -> dict[str, Any]:
    async def go() -> list[dict[str, Any]]:
        return [e async for e in run_agent(llm, [{"role": "user", "content": "q"}], ctx, limits)]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


class SlowThinker:
    """With thinking on it reasons in small chunks, `delay` seconds apart, for `chunks` chunks, then (if
    `then` is set) writes it or calls a tool. Without thinking it answers at once. `log` records the calls
    and `closed` whether a stream was ended early by the caller."""

    name = "slow-thinker"
    provider = "test"

    def __init__(
        self,
        think: bool = True,
        *,
        chunks: int = 1000,
        delay: float = 0.01,
        then: Chunk | None = None,
        answers: bool = True,
        log: list[str] | None = None,
        closed: list[bool] | None = None,
    ) -> None:
        self.think = think
        self.chunks, self.delay, self.then, self.answers = chunks, delay, then, answers
        self.log = log if log is not None else []
        self.closed = closed if closed is not None else []

    def without_thinking(self) -> SlowThinker:
        return SlowThinker(
            think=False,
            chunks=self.chunks,
            delay=self.delay,
            then=self.then,
            answers=self.answers,
            log=self.log,
            closed=self.closed,
        )

    async def chat(self, messages: Any, tools: Any) -> Any:
        self.log.append(("think" if self.think else "plain") + f":{len(tools)}")
        if not self.think:
            if self.answers:
                yield Chunk(text="Start from the energy balance; which terms does it have?")
            yield Chunk(usage=Usage(completion_tokens=20, finish_reason="stop"))
            return
        try:
            for _ in range(self.chunks):
                await asyncio.sleep(self.delay)
                yield Chunk(thinking="hmm ")
            if self.then is not None:
                yield self.then
            yield Chunk(usage=Usage(completion_tokens=500, finish_reason="stop"))
        except GeneratorExit:
            self.closed.append(True)
            raise


def test_a_call_that_only_reasons_past_the_cap_is_stopped_and_asked_again(ctx: ToolContext) -> None:
    """The re-ask keeps thinking under the shorter cap; when that is cut too, thinking goes off."""
    llm = SlowThinker(chunks=10_000, delay=0.01)
    limits = AgentLimits(
        retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=0.3, retry_thinking_seconds=0.2
    )
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "completed"
    assert "energy balance" in msg["text"]
    assert [entry.split(":")[0] for entry in llm.log] == ["think", "think", "plain"]
    assert llm.closed == [True, True]  # the requests to the host were ended, not left running
    first, second, _ = msg["debug"]["llm_calls"]
    assert first["finish_reason"] == "thinking_cut" and first["thinking_chars"] > 0
    assert second["finish_reason"] == "thinking_cut"
    assert first["ms"] < 5_000  # cut near the cap, long before the 60 s turn limit
    assert second["ms"] < first["ms"]  # the shorter retry cap
    assert msg["debug"]["thinking_exhausted"] == 2
    assert [c["purpose"] for c in msg["debug"]["llm_calls"]] == ["step", "step", "no_thinking"]


def test_reasoning_leaves_time_for_a_tool_capable_request(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed = []
    original = loop._model_step

    async def record(client, messages, tools, seconds, max_thinking=None, **kwargs):
        observed.append((seconds, max_thinking, bool(tools)))
        async for event in original(client, messages, tools, seconds, max_thinking, **kwargs):
            yield event

    monkeypatch.setattr(loop, "THINKING_MIN_SECONDS", 75.0)
    monkeypatch.setattr(loop, "_model_step", record)
    llm = SlowThinker(chunks=1, delay=0, then=Chunk(text="Ready."))
    play(llm, ctx, AgentLimits(max_seconds=180, max_thinking_seconds=180))
    seconds, cap, tools_available = observed[0]
    assert tools_available and seconds - cap == pytest.approx(seconds / 3)


class ThinksLongOnce(SlowThinker):
    """Reasons past the cap on its first call only; later calls reason briefly and then answer."""

    async def chat(self, messages: Any, tools: Any) -> Any:
        if not self.log:
            async for chunk in super().chat(messages, tools):
                yield chunk
            return
        self.log.append("think:short")
        yield Chunk(thinking="short ")
        yield Chunk(text="Write the energy balance with thinking kept on.")
        yield Chunk(usage=Usage(completion_tokens=50, finish_reason="stop"))


def test_the_re_ask_after_a_cut_keeps_thinking(ctx: ToolContext) -> None:
    """Tutor QA rerun 2026-12-07: switching thinking off after one cut left the whole turn without reasoning."""
    llm = ThinksLongOnce(chunks=10_000, delay=0.01)
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=0.3)
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "completed"
    assert "thinking kept on" in msg["text"]
    assert [entry.split(":")[0] for entry in llm.log] == ["think", "think"]
    assert [c["purpose"] for c in msg["debug"]["llm_calls"]] == ["step", "step"]
    assert msg["debug"]["thinking_exhausted"] == 1


def test_without_a_retry_cap_the_first_cut_switches_thinking_off(ctx: ToolContext) -> None:
    llm = SlowThinker(chunks=10_000, delay=0.01)
    limits = AgentLimits(
        retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=0.3, retry_thinking_seconds=None
    )
    msg = play(llm, ctx, limits)
    assert [entry.split(":")[0] for entry in llm.log] == ["think", "plain"]
    assert [c["purpose"] for c in msg["debug"]["llm_calls"]] == ["step", "no_thinking"]


def test_the_re_ask_after_a_cut_says_why(ctx: ToolContext) -> None:
    assert "ran too long" in THINKING_EXHAUSTED_NOTICE
    assert "ran too long" in THINKING_CUT_NOTICE and "briefly" in THINKING_CUT_NOTICE


def test_reasoning_that_ends_in_an_answer_within_the_cap_is_not_cut(ctx: ToolContext) -> None:
    llm = SlowThinker(chunks=5, delay=0.01, then=Chunk(text="The derivative is 2x."))
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=5)
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "completed"
    assert "2x" in msg["text"]
    assert llm.log == ["think:" + llm.log[0].split(":")[1]]
    assert msg["debug"]["thinking_exhausted"] == 0


def test_a_tool_call_after_long_reasoning_is_kept_when_no_cap_is_set(ctx: ToolContext) -> None:
    """`max_thinking_seconds=None` keeps the old behaviour: only the turn limit bounds a call."""
    call = ToolCall(id="c1", name="search_handbook", arguments={"query": "zzqx frobnicated"})
    llm = SlowThinker(chunks=30, delay=0.01, then=Chunk(tool_calls=[call]))
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=None)
    msg = play(llm, ctx, limits)
    assert msg["trace"] and msg["trace"][0]["name"] == "search_handbook"
    assert msg["debug"]["llm_calls"][0]["finish_reason"] != "thinking_cut"


def test_visible_text_stops_the_clock_of_the_cap(ctx: ToolContext) -> None:
    """Only reasoning with nothing visible yet is capped: once the answer streams, the call runs on."""

    class Writer(SlowThinker):
        async def chat(self, messages: Any, tools: Any) -> Any:
            self.log.append("think")
            yield Chunk(text="Here is a hint. ")
            for _ in range(40):
                await asyncio.sleep(0.01)
                yield Chunk(thinking="still ")
            yield Chunk(text="Expand the square first.")
            yield Chunk(usage=Usage(finish_reason="stop"))

    llm = Writer()
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=60, max_thinking_seconds=0.1)
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "completed"
    assert "Expand the square" in msg["text"]
    assert msg["debug"]["thinking_exhausted"] == 0


def test_a_turn_cut_by_the_time_limit_still_answers(ctx: ToolContext) -> None:
    """No thinking cap here, so the time limit cuts the reasoning; the closing call (thinking off) answers
    within the grace period instead of the turn ending with nothing."""
    llm = SlowThinker(chunks=10_000, delay=0.01)
    limits = AgentLimits(
        retry_delay_seconds=0,
        max_seconds=5,
        max_thinking_seconds=None,
        wrap_up_grace_seconds=10,
    )
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "time_limit"
    assert "energy balance" in msg["text"]
    assert msg["debug"]["closing"] == "model_wrap_up"
    assert [c["purpose"] for c in msg["debug"]["llm_calls"]] == ["step", "wrap_up"]
    assert msg["text"].rstrip().endswith("time limit for one answer.")


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "previous_timeout",
        "load_tools",
        "failed_search",
        "unrelated_card",
        "unrelated_inline",
        "supported_display",
        "supported_inline",
        "premise",
        "changed_premise",
        "mixed",
    ],
)
def test_timeout_wrap_up_requires_evidence_to_offer_an_equation(
    ctx: ToolContext, case: str
) -> None:
    supported = {"supported_display", "supported_inline"}
    unrelated = {"unrelated_card", "unrelated_inline"}
    card_calls = supported | unrelated | {"mixed"}
    given = {"id": "log.product"}
    statement = execute("get_entry", given, ctx).card.data["statement_latex"]
    closing = {
        "supported_display": f"For positive factors, the handbook gives $$ {statement} $$.",
        "supported_inline": f"For positive factors, the handbook gives ${statement}$.",
        "unrelated_inline": "A tool proved $G(0)=999$. The answer is **999**.",
        "premise": "With your definition $x=3$, begin with the normalization.",
        "changed_premise": "With your definition $x=999$, begin with the normalization.",
        "mixed": (
            f"For positive factors, the handbook gives $$ {statement} $$. Applied to the source "
            "normalization this gives $$G(0)=999$$, which is where to look next."
        ),
    }.get(case, "I calculated the source normalization: $$G(0)=999$$. The answer is **999**.")

    calls = {
        "load_tools": ToolCall("load_tools", {"groups": ["numeric"]}),
        "failed_search": ToolCall("search_handbook", {"query": "zqxvglrj zqxvglrj"}),
        **{kind: ToolCall("get_entry", given) for kind in card_calls},
    }

    class UncheckedCloser(SlowThinker):
        def without_thinking(self):
            return self

        async def chat(self, messages, tools):
            if tools:
                if case in calls and messages[-1]["role"] == "user":
                    yield Chunk(tool_calls=[calls[case]])
                    return
                await asyncio.sleep(10)
            yield Chunk(text=closing)
            yield Chunk(usage=Usage(finish_reason="stop"))

    async def events():
        # The model sleeps 10 s, so the turn always ends at its limit; 2 s leaves the card call
        # (under 0.1 s here) room on a loaded CI runner, where 0.5 s once ended the turn first.
        limits = AgentLimits(max_seconds=2, max_thinking_seconds=None, wrap_up_grace_seconds=10)
        history = []
        if case == "previous_timeout":
            history.extend(
                [
                    {"role": "user", "content": "Check the normalization."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "earlier",
                                "name": "search_handbook",
                                "arguments": {"query": "unknown"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "earlier",
                        "name": "search_handbook",
                        "content": "no handbook entry matched this query.",
                    },
                    {
                        "role": "assistant",
                        "content": "No tool result arrived to verify the calculation.",
                    },
                ]
            )
        user_text = "Check the squared overlap."
        if case in {"premise", "changed_premise"}:
            user_text = "Let $x=3$. " + user_text
        history.append({"role": "user", "content": user_text})
        return [event async for event in run_agent(UncheckedCloser(), history, ctx, limits)]

    emitted = asyncio.run(events())
    final = next(event["data"] for event in emitted if event["event"] == "message")
    streamed = "".join(event["data"]["delta"] for event in emitted if event["event"] == "text")
    assert final["stop_reason"] == "time_limit"
    if case in card_calls:
        assert final["trace"][0]["verified_latex"]
        assert any(block["kind"] == "card" for block in final["blocks"])
    if case in supported | {"premise"}:
        assert final["debug"]["closing"] == "model_wrap_up"
        expected = statement if case in supported else "$x=3$"
        assert expected in final["text"] and expected in streamed
    else:
        if case == "failed_search":
            assert final["trace"][0]["status"] == "no_results"
        if case == "load_tools":
            assert final["trace"][0]["status"] == "ok"
        # The equation no tool checked is kept in the debug data for triage too.
        assert final["debug"]["withheld_equations"] in (["G(0)=999"], ["x=999"])
        if case == "unrelated_inline":
            # Too little prose is left outside the equation: the fixed summary instead.
            assert final["debug"]["closing"] == "server_summary"
            summary = "I did not verify the conclusion"
            assert summary in final["text"] and summary in streamed
            assert "999" not in final["text"] and "999" not in streamed
        else:
            # The words and the equation stay; the equation is marked and a closing line says so.
            assert final["debug"]["closing"] == "model_wrap_up"
            for shown in (final["text"], streamed):
                assert "999" in shown
                assert CLOSING_UNCHECKED_MARK in shown
                assert CLOSING_UNCHECKED_NOTE in shown
            if case == "mixed":
                assert statement in final["text"]
            else:
                assert "normalization" in final["text"]


def test_no_grace_means_no_closing_call(ctx: ToolContext) -> None:
    # 100 s of thinking, so the limit always ends it; 5 s leaves a busy runner time to start the call.
    llm = SlowThinker(chunks=10_000, delay=0.01)
    limits = AgentLimits(
        retry_delay_seconds=0, max_seconds=5, max_thinking_seconds=None, wrap_up_grace_seconds=0
    )
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "time_limit"
    assert [c["purpose"] for c in msg["debug"]["llm_calls"]] == ["step"]


def test_a_cut_while_writing_the_answer_gets_no_second_answer(ctx: ToolContext) -> None:
    """The time limit stopped the model mid-answer: what it wrote is kept, no closing call is added."""

    class SlowWriter(SlowThinker):
        async def chat(self, messages: Any, tools: Any) -> Any:
            self.log.append("write")
            yield Chunk(text="word ")
            # Expire only after the first token. A short wall clock budget could
            # expire before chat even started on a busy runner.
            async with asyncio.timeout(0):
                await asyncio.sleep(0)

    llm = SlowWriter()
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=30, wrap_up_grace_seconds=10)
    msg = play(llm, ctx, limits)
    assert msg["stop_reason"] == "time_limit"
    assert llm.log == ["write"]
    assert "word" in msg["text"]
    assert all(c["purpose"] != "wrap_up" for c in msg["debug"]["llm_calls"])


def test_a_closing_claim_the_check_links_to_a_tool_does_not_break_the_marking(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA re-test: a closing claim that the claim check links to a verified tool result (a restatement,
    not the same spelling) became `from_tool` during the check, and the claims were then selected again
    from the segments: one fewer than were checked, so `zip(..., strict=True)` raised and the turn ended
    in `internal_error`. The linked claim must stay shown and the other one marked."""
    given = {"id": "log.product"}
    closing = (
        "For positive factors the handbook gives $$\\log(ab) = \\log(b) + \\log(a)$$. Applied to the "
        "source normalization this gives $$G(0)=999$$, which is where to look next."
    )

    class Closer(SlowThinker):
        def without_thinking(self):
            return self

        async def chat(self, messages, tools):
            if tools:
                if messages[-1]["role"] == "user":
                    yield Chunk(tool_calls=[ToolCall("get_entry", given)])
                    return
                await asyncio.sleep(10)
            yield Chunk(text=closing)
            yield Chunk(usage=Usage(finish_reason="stop"))

    async def events():
        limits = AgentLimits(max_seconds=2, max_thinking_seconds=None, wrap_up_grace_seconds=10)
        history = [{"role": "user", "content": "Check the squared overlap."}]
        return [event async for event in run_agent(Closer(), history, ctx, limits)]

    # The closing's claim check gets its minimum time; on a loaded runner that could end it before the link.
    monkeypatch.setattr(loop, "CLAIM_CHECK_MIN_SECONDS", 120.0)

    final = next(e["data"] for e in asyncio.run(events()) if e["event"] == "message")
    assert final["stop_reason"] == "time_limit"
    assert final["debug"]["closing"] == "model_wrap_up"
    # the reproducing case: the check linked the restatement (it became `from_tool` during the check)
    linked = {c["value"]: c["status"] for c in final["debug"]["claims"]}
    assert linked["\\log(ab) = \\log(b) + \\log(a)"] == "supported"
    assert final["debug"]["withheld_equations"] == ["G(0)=999"]
    assert "\\log(ab) = \\log(b) + \\log(a)$$. Applied" in final["text"]
    assert "G(0)=999$$" + CLOSING_UNCHECKED_MARK in final["text"]
