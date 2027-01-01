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
from minerva_api.agent.llm import Chunk, OllamaClient, ToolCall, Usage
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
    assert "that no tool checked it" in WRAP_UP_NOTICE  # and what only its own working reached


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


def test_a_number_already_in_simplest_form_is_an_answer_and_not_a_dead_end(
    ctx: ToolContext,
) -> None:
    """`unchanged` for a constant gives its decimal, so asking for three different numbers runs three times;
    symbols (the next test) still stop after two."""
    numbers = [{"latex": r"\sqrt{2}"}, {"latex": r"\sqrt{3}"}, {"latex": r"\sqrt{5}"}]
    llm = ReplayLLM([*(call("simplify", a) for a in numbers), say("Those are the three values.")])
    msg = play(llm, ctx)
    assert [(t["status"], t.get("policy")) for t in msg["trace"]] == [("unchanged", None)] * 3
    results = tool_messages(llm, 3)
    assert [
        d
        for d, text in zip(
            ("1.4142135623731", "1.73205080756888", "2.23606797749979"), results, strict=True
        )
        if f"decimal={d}" in text
    ] == ["1.4142135623731", "1.73205080756888", "2.23606797749979"]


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


class Thinker:
    """A reasoning model whose first reply spends its whole budget on thinking (tutor QA run 2026-12-06,
    Qwen 4 with think=true and num_predict 4096: four replies in a row with 0 characters of answer).

    `without_thinking()` returns a client that answers; the calls record which client was asked."""

    name = "thinker"
    provider = "test"

    def __init__(
        self, think: bool = True, log: list[str] | None = None, answers: bool = True
    ) -> None:
        self.think = think
        self.log = log if log is not None else []
        self.answers = answers

    def without_thinking(self) -> Thinker:
        return Thinker(think=False, log=self.log, answers=self.answers)

    async def chat(self, messages: Any, tools: Any) -> Any:
        self.log.append(("think" if self.think else "plain") + f":{len(tools)}")
        if self.think or not self.answers:
            yield Chunk(thinking="hmm " * 3000)
            yield Chunk(usage=Usage(completion_tokens=4096, finish_reason="length"))
        else:
            yield Chunk(text="Try writing the energy balance first; what terms does it have?")
            yield Chunk(usage=Usage(completion_tokens=40, finish_reason="stop"))


def test_a_reply_lost_to_thinking_is_asked_again_with_thinking_off(ctx: ToolContext) -> None:
    llm = Thinker()
    msg = play(llm, ctx)
    assert msg["stop_reason"] == "completed"
    assert "energy balance" in msg["text"]
    assert [entry.split(":")[0] for entry in llm.log] == ["think", "plain"]
    debug = msg["debug"]
    assert debug["thinking_exhausted"] == 1
    assert [c["purpose"] for c in debug["llm_calls"]] == ["step", "no_thinking"]
    assert debug["llm_calls"][0]["finish_reason"] == "length"
    assert debug["llm_calls"][0]["thinking_chars"] > 0


def test_the_re_ask_happens_once(ctx: ToolContext) -> None:
    """If the second call is cut too, the turn ends at the output limit as before (no loop)."""
    llm = Thinker(answers=False)
    msg = play(llm, ctx)
    assert msg["stop_reason"] == "output_limit"
    assert len(llm.log) == 2
    assert msg["debug"]["thinking_exhausted"] == 1


def test_a_length_cut_with_text_is_not_re_asked(ctx: ToolContext) -> None:
    """A reply cut mid-answer is a real output limit: only a reply with no text at all is re-asked."""
    llm = ReplayLLM([say("The answer begins")])
    original = llm.chat

    async def cut(messages: Any, tools: Any) -> Any:
        async for chunk in original(messages, tools):
            if chunk.usage is None:
                yield chunk
        yield Chunk(usage=Usage(finish_reason="length"))

    llm.chat = cut  # type: ignore[method-assign]
    msg = play(llm, ctx)
    assert msg["stop_reason"] == "output_limit"
    assert msg["debug"]["thinking_exhausted"] == 0


def test_the_ollama_client_switches_thinking_off_for_one_call() -> None:
    client = OllamaClient(
        "http://model-host.invalid", "m", think=True, options={"num_predict": 4096}
    )
    plain = client.without_thinking()
    assert client.think is True and plain.think is False
    assert plain.extra_options == {"num_predict": 4096} and plain.strip_thinking


def test_the_wrap_up_is_written_with_thinking_off(ctx: ToolContext) -> None:
    """The last call without tools only writes the answer; a reasoning model could spend the budget first."""
    log: list[str] = []

    class Looping(Thinker):
        def without_thinking(self) -> Thinker:
            return Thinker(think=False, log=self.log)

        async def chat(self, messages: Any, tools: Any) -> Any:
            self.log.append(f"think:{len(tools)}")
            yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "x"})])
            yield Chunk(usage=Usage(finish_reason="tool_calls"))

    msg = play(Looping(log=log), ctx)
    assert msg["stop_reason"] in {"repeated_calls", "step_limit", "tool_call_limit"}
    assert log[-1] == "plain:0"  # the wrap-up: no tools, thinking off
    assert msg["debug"]["closing"] == "model_wrap_up"


def test_a_call_late_in_the_turn_answers_without_thinking(ctx: ToolContext) -> None:
    from minerva_api.agent.loop import THINKING_MIN_SECONDS

    llm = Thinker()
    msg = play(
        llm, ctx, limits=AgentLimits(retry_delay_seconds=0, max_seconds=THINKING_MIN_SECONDS - 5)
    )
    assert msg["stop_reason"] == "completed"
    assert [entry.split(":")[0] for entry in llm.log] == ["plain"]  # no time for a thinking call
    early = Thinker()
    play(early, ctx, limits=AgentLimits(retry_delay_seconds=0, max_seconds=180))
    assert next(entry.split(":")[0] for entry in early.log) == "think"


def test_after_thinking_ran_out_the_rest_of_the_turn_answers_without_it(ctx: ToolContext) -> None:
    llm = ReplayThinkerThenTool()
    msg = play(llm, ctx)
    assert msg["stop_reason"] == "completed"
    # first call thinks and is cut; the re-ask and every later call in the turn are without thinking
    assert [entry.split(":")[0] for entry in llm.log] == ["think", "plain", "plain"]


class ReplayThinkerThenTool(Thinker):
    """Thinks out its first reply; without thinking it first calls a tool, then answers."""

    def __init__(self, think: bool = True, log: list[str] | None = None) -> None:
        super().__init__(think=think, log=log)
        self.calls = 0

    def without_thinking(self) -> ReplayThinkerThenTool:
        twin = ReplayThinkerThenTool(think=False, log=self.log)
        twin.calls = self.calls
        return twin

    async def chat(self, messages: Any, tools: Any) -> Any:
        self.log.append(("think" if self.think else "plain") + f":{len(tools)}")
        if self.think:
            yield Chunk(thinking="hmm " * 3000)
            yield Chunk(usage=Usage(completion_tokens=4096, finish_reason="length"))
        elif not any(m.get("role") == "tool" for m in messages):
            yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "x + x"})])
        else:
            yield Chunk(text="It is 2x; what does that tell you about the next step?")
            yield Chunk(usage=Usage(completion_tokens=40, finish_reason="stop"))
