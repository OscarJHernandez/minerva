"""Answering twice and keeping the better reply (`two_replies.py`)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from minerva_api.agent import two_replies
from minerva_api.agent.equations import EquationTable
from minerva_api.agent.llm import Chunk, LLMError, OllamaClient, ToolCall, Usage
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FIRST = "The slope at 2 is $$f'(2) = 11$$."
SECOND = "The slope at 2 is $$f'(2) = 12$$."
ASK = "What is the slope of $x^3$ at 2?"
PICK_2 = "The second is right.\nREPLY 1: not correct\nREPLY 2: correct\n**BETTER: 2**"
CALL = ToolCall("differentiate", {"latex": "x^3", "variables": [{"name": "x"}]})


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


class Script:
    """Plays its turns in order and keeps every request."""

    name = "script"
    provider = "test"
    think = True

    def __init__(self, *turns: Any) -> None:
        self.turns = list(turns)
        self.requests: list[list[dict[str, Any]]] = []
        self.tools: list[int] = []

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.requests.append(list(messages))
        self.tools.append(len(tools))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        yield Chunk(tool_calls=[turn]) if isinstance(turn, ToolCall) else Chunk(text=turn)
        yield Chunk(usage=Usage(finish_reason="stop"))


def play(ctx: ToolContext, llm: Script, ask: str = ASK, **extra: Any) -> list[dict[str, Any]]:
    limits = AgentLimits(retry_delay_seconds=0, answer_twice=True)

    async def go() -> list[dict[str, Any]]:
        history = extra.pop("history", [{"role": "user", "content": ask}])
        return [e async for e in run_agent(llm, history, ctx, limits, **extra)]

    return asyncio.run(go())


def only(events: list[dict[str, Any]], kind: str) -> list[Any]:
    return [e["data"] for e in events if e["event"] == kind]


def test_the_reply_judged_better_is_the_one_kept(ctx: ToolContext) -> None:
    llm = Script(FIRST, SECOND, PICK_2)
    table = EquationTable(counter=4)
    events = play(ctx, llm, equations=table)
    (message,) = only(events, "message")
    assert message["text"] == SECOND and message["debug"]["second_reply"] == "took_second"
    assert (
        "".join(d["delta"] for d in only(events, "text")) == FIRST
    )  # streamed while it was all there was
    phases = [d["phase"] for d in only(events, "phase")]
    assert phases[-2:] == ["second_reply", "comparing"]
    compared = llm.requests[2]
    assert len(compared) == 1 and llm.tools[2] == 0
    assert compared[0]["content"].index(FIRST) < compared[0]["content"].index(SECOND)
    assert ASK in compared[0]["content"]
    # The number the unseen attempt used is not given out: the shown reply has the next free one.
    assert table.counter == 5 and "12" in table.items[5].latex
    assert message["debug"]["llm_calls"][-1]["purpose"] == "compare_replies"
    assert message["debug"]["other_reply_calls"] == 1


def test_the_first_stands_when_it_is_picked(ctx: ToolContext) -> None:
    table = EquationTable()
    events = play(ctx, Script(FIRST, SECOND, "BETTER: 1"), equations=table)
    (message,) = only(events, "message")
    assert message["text"] == FIRST and message["debug"]["second_reply"] == "kept_first"
    assert "11" in table.items[table.counter].latex


@pytest.mark.parametrize("last", ["I cannot decide.", LLMError("host gone")])
def test_without_a_pick_the_first_stands(ctx: ToolContext, last: Any) -> None:
    (message,) = only(play(ctx, Script(FIRST, SECOND, last)), "message")
    assert message["text"] == FIRST and message["debug"]["second_reply"] == "no_pick"


class Thinker(Script):
    """A comparison that reasons until its reply budget is gone; held to a schema it answers from `short`."""

    short: Script | None = None

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        if len(self.turns) == 1:
            self.turns.pop()
            self.requests.append(list(messages))
            yield Chunk(thinking="The slope is 3*4 = 12, so reply 2 is right. Let me check again.")
            yield Chunk(usage=Usage(finish_reason="length"))
            return
        async for chunk in super().chat(messages, tools):
            yield chunk

    def with_schema(self, schema: dict[str, Any]) -> Script:
        assert self.short is not None and "better" in schema["required"]
        return self.short


@pytest.mark.parametrize(
    ("answer", "text", "outcome"),
    [
        ('{"reasons": "12 is right", "better": 2}', SECOND, "took_second"),
        ('{"reasons": "11 is right", "better": 1}', FIRST, "kept_first"),
        ('{"reasons": "cut in the mid', FIRST, "no_pick"),
        ('{"better": 3}', FIRST, "no_pick"),
        ("[2]", FIRST, "no_pick"),
        (LLMError("host gone"), FIRST, "no_pick"),
    ],
)
def test_a_comparison_that_only_reasoned_is_asked_for_its_pick(
    ctx: ToolContext, answer: Any, text: str, outcome: str
) -> None:
    llm = Thinker(FIRST, SECOND, None)
    llm.short = Script(answer)
    (message,) = only(play(ctx, llm), "message")
    assert message["text"] == text and message["debug"]["second_reply"] == outcome
    (request,) = llm.short.requests
    assert len(request) == 2 and request[0] == llm.requests[-1][0]
    assert "so reply 2 is right" in request[1]["content"]
    purposes = [call["purpose"] for call in message["debug"]["llm_calls"]]
    assert purposes[-2:] == ["compare_replies", "compare_conclude"]


def test_a_comparison_with_a_pick_is_not_asked_again(ctx: ToolContext) -> None:
    llm = Script(FIRST, SECOND, PICK_2)
    llm.with_schema = lambda _: pytest.fail("asked again")  # type: ignore[attr-defined]
    (message,) = only(play(ctx, llm), "message")
    assert message["debug"]["second_reply"] == "took_second"


def test_the_comparison_is_told_what_the_tools_did(ctx: ToolContext) -> None:
    broken = ToolCall("differentiate", {"latex": "x^", "variables": [{"name": "x"}]})
    llm = Script(broken, FIRST, CALL, SECOND, PICK_2)
    (message,) = only(play(ctx, llm), "message")
    assert message["text"] == SECOND
    asked = llm.requests[-1][0]["content"]
    one = asked.split("<server_record_1>")[1].split("</server_record_1>")[0]
    two = asked.split("<server_record_2>")[1].split("</server_record_2>")[0]
    assert "0 answered, 1 gave no result (differentiate: parse_error)" in one
    assert "accepted" not in one
    assert "1 answered, 0 gave no result" in two and "3 x^{2}" in two


def test_the_server_record() -> None:
    assert two_replies.server_record({"stop_reason": "completed", "trace": [], "blocks": []}) == ""
    step = {"name": "integrate", "status": "unsupported", "verified_latex": ["never shown"]}
    same = {"name": "simplify", "status": "unchanged"}
    long = {"name": "simplify", "status": "ok", "verified_latex": ["x" * 301, "y = 2"]}
    wrong = {"type": "math", "value": "1 = 2", "status": "contradicted"}
    text = two_replies.server_record(
        {
            "stop_reason": "time_limit",
            "trace": [step, step, same, long],
            "blocks": [{"type": "text", "segments": [wrong, {"type": "text", "value": "so"}]}],
        }
    )
    assert "cut this reply off" in text and "(integrate: unsupported x2)" in text
    assert "2 answered, 2 gave no result" in text and "unchanged" not in text
    assert "never shown" not in text and "xxx" not in text
    assert "- $y = 2$" in text and "- $1 = 2$" in text


def test_a_second_attempt_that_breaks_leaves_the_first(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = LLMError("host gone")
    events = play(ctx, Script(FIRST, broken, broken))
    (message,) = only(events, "message")
    assert message["text"] == FIRST and message["debug"]["second_reply"] == "failed"
    assert not only(events, "error")

    async def crash(*_: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(two_replies, "compare", crash)
    (message,) = only(play(ctx, Script(FIRST, SECOND)), "message")
    assert message["text"] == FIRST and message["debug"]["second_reply"] == "failed"


@pytest.mark.parametrize("bad", ["", LLMError("host gone")])
def test_a_second_attempt_that_gave_nothing_is_run_once_more(ctx: ToolContext, bad: Any) -> None:
    turns = [bad, bad] if isinstance(bad, LLMError) else [bad, bad, bad]
    for count in range(
        1, len(turns) + 1
    ):  # how many model calls an attempt makes before it gives up
        llm = Script(FIRST, *turns[:count], SECOND, PICK_2)
        (message,) = only(play(ctx, llm), "message")
        if message["debug"]["second_reply_retries"]:
            break
    assert message["debug"]["second_reply_retries"] == 1
    assert message["text"] == SECOND and message["debug"]["second_reply"] == "took_second"


def test_no_retry_without_time_for_it(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 0.0, 1e6])  # the start, the first attempt, the question of a retry
    monkeypatch.setattr(two_replies, "time", SimpleNamespace(monotonic=lambda: next(clock, 1e6)))
    broken = LLMError("host gone")
    (message,) = only(play(ctx, Script(FIRST, broken, broken)), "message")
    assert message["text"] == FIRST and message["debug"]["second_reply_retries"] == 0


def test_the_other_reply_and_the_comparison_are_kept_for_triage(ctx: ToolContext) -> None:
    sink: list[Any] = []
    llm = Script(FIRST, CALL, SECOND, "BETTER: 1")
    info = TurnInfo(sink=lambda *a, **k: sink.append((a, k)))
    (message,) = only(play(ctx, llm, info=info), "message")
    debug = message["debug"]
    assert debug["other_reply"]["text"] == SECOND and debug["comparison"] == "BETTER: 1"
    assert debug["other_reply"]["tools"] == [{"name": "differentiate", "status": "ok"}]
    assert debug["other_reply"]["stop_reason"] == "completed"
    assert "12" not in message["text"]
    assert SECOND not in str(sink) and SECOND not in str(debug["events"])


def test_equal_replies_are_not_compared(ctx: ToolContext) -> None:
    llm = Script(FIRST, FIRST)
    (message,) = only(play(ctx, llm), "message")
    assert message["debug"]["second_reply"] == "kept_first" and len(llm.requests) == 2


def test_cards_and_trace_belong_to_the_reply_shown(ctx: ToolContext) -> None:
    llm = Script(FIRST, CALL, SECOND, PICK_2)
    events = play(ctx, llm)
    (message,) = only(events, "message")
    assert not only(events, "card")  # the unseen attempt sends nothing while it runs
    assert [t["name"] for t in message["trace"]] == ["differentiate"]
    assert [b["kind"] for b in message["blocks"]] == ["card", "text"]
    # The second attempt starts from the conversation, never from the first reply.
    assert FIRST not in str(llm.requests[1]) and FIRST not in str(llm.requests[2])


@pytest.mark.parametrize(
    ("reply", "ask"),
    [("Hello! What would you like to explore?  Tell me.", "Hi"), (FIRST, "Just give me a hint.")],
)
def test_replies_not_worth_a_second_attempt(ctx: ToolContext, reply: str, ask: str) -> None:
    llm = Script(reply)
    (message,) = only(play(ctx, llm, ask), "message")
    assert message["debug"]["second_reply"] == "" and len(llm.requests) == 1


def test_a_failed_first_attempt_is_reported_as_before(ctx: ToolContext) -> None:
    broken = LLMError("host gone")
    llm = Script(broken, broken)
    events = play(ctx, llm)
    assert only(events, "error") and only(events, "message") and len(llm.requests) == 2


def test_stopping_during_the_second_attempt_keeps_the_first(ctx: ToolContext) -> None:
    async def go() -> tuple[TurnInfo, EquationTable, str]:
        info, table, shown = TurnInfo(), EquationTable(counter=2), ""
        limits = AgentLimits(retry_delay_seconds=0, answer_twice=True)
        turn = run_agent(
            Script(CALL, FIRST, SECOND),
            [{"role": "user", "content": ASK}],
            ctx,
            limits,
            info=info,
            equations=table,
        )
        async for event in turn:
            if event["event"] == "text":
                shown += event["data"]["delta"]
            if event["event"] == "phase" and event["data"]["phase"] == "second_reply":
                break
        await turn.aclose()
        return info, table, shown

    info, table, shown = asyncio.run(go())
    assert shown == FIRST and [t.name for t in info.snapshot.trace] == ["differentiate"]
    assert table.counter == 2  # the route numbers what it stores


def test_earlier_messages_are_shown_once_without_tools() -> None:
    history = [
        {"role": "user", "content": "Q {one}"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "simplify"}]},
        {"role": "tool", "content": "SECRET"},
        {"role": "assistant", "content": "A one"},
        {"role": "user", "content": "with notes"},
    ]
    text = two_replies.compare_request(history, "Q two", "R1", "R2")
    assert text.count("Q {one}") == 1 and "A one" in text and "Q two" in text
    assert "SECRET" not in text and "with notes" not in text


def test_the_pick_is_the_last_one_written() -> None:
    assert two_replies.read_pick("BETTER: 1 maybe\nBetter: Reply 2") == 2
    assert two_replies.read_pick("BETTER: 12") is None and two_replies.read_pick("") is None


def test_the_second_attempt_moves_a_fixed_seed_only() -> None:
    fixed = OllamaClient("http://localhost:1", "m", seed=7)
    assert fixed.with_other_seed(1000).seed == 1007 and fixed.seed == 7
    assert OllamaClient("http://localhost:1", "m").with_other_seed(1000).seed is None


def test_the_watchdog_allows_for_both_attempts() -> None:
    one = AgentLimits(max_seconds=100, wrap_up_grace_seconds=10)
    assert (
        one.longest_seconds == 114
    )  # two claim checks of at least 2 s may follow the closing call
    assert replace(one, answer_twice=True).longest_seconds == 228 + two_replies.COMPARE_SECONDS
