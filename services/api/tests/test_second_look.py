"""The second look at a draft: what the server finds in it, when it runs, and that a draft is never lost."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import second_look
from minerva_api.agent.events import Evidence, TraceStep
from minerva_api.agent.llm import Chunk, LLMError, ToolCall, Usage
from minerva_api.agent.loop import AgentLimits, run_agent
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

LOOK = AgentLimits(retry_delay_seconds=0, max_seconds=420, second_look=True)
DRAFT = "The derivative is $f'(x) = 3x$, so $f'(2) = 6$."
CALL = ToolCall("differentiate", {"latex": "x^3", "variables": [{"name": "x"}]})


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


class Script:
    """Plays one entry per model call: text, a tool call or an error."""

    name = "script"
    provider = "test"

    def __init__(self, *turns: Any) -> None:
        self.turns = list(turns)
        self.last: list[str] = []

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.last.append(str(messages[-1].get("content", "")))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, ToolCall):
            yield Chunk(tool_calls=[turn])
        else:
            yield Chunk(text=turn)
        yield Chunk(usage=Usage(finish_reason="stop"))


def play(
    ctx: ToolContext, *turns: Any, limits: AgentLimits = LOOK, ask: str = "Differentiate it."
) -> tuple[dict[str, Any], str, Script]:
    llm = Script(*turns)

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": ask}]
        return [e async for e in run_agent(llm, history, ctx, limits)]

    events = asyncio.run(go())
    shown = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    return next(e["data"] for e in events if e["event"] == "message"), shown, llm


def test_a_kept_draft_is_shown_once_and_the_answer_keep_never(ctx: ToolContext) -> None:
    message, shown, llm = play(ctx, DRAFT, "KEEP")
    assert message["text"].count("The derivative is") == 1
    assert shown.count("The derivative is") == 1
    assert "KEEP" not in message["text"] and "KEEP" not in shown
    assert message["debug"]["second_look"] == "kept"
    assert "No tool checked" in llm.last[1]


def test_a_revised_reply_replaces_the_draft_everywhere(ctx: ToolContext) -> None:
    message, shown, _ = play(ctx, DRAFT, "The derivative is $f'(x) = 3x^2$, so $f'(2) = 12$.")
    assert "12" in message["text"] and "f'(2) = 6" not in message["text"]
    assert "f'(2) = 6" not in shown
    assert message["debug"]["second_look"] == "revised"


def test_the_second_look_may_call_a_tool_first(ctx: ToolContext) -> None:
    message, shown, _ = play(ctx, DRAFT, CALL, "It is $3x^2$, so the value at 2 is $12$.")
    assert [t["name"] for t in message["trace"]] == ["differentiate"]
    assert "f'(2) = 6" not in shown and "12" in message["text"]
    assert message["stop_reason"] == "completed"


@pytest.mark.parametrize("bad", [LLMError("gone"), "", '{"name": "differentiate"}'])
def test_a_failed_second_look_shows_the_draft(ctx: ToolContext, bad: Any) -> None:
    message, _, _ = play(ctx, DRAFT, bad)
    assert message["text"].startswith("The derivative is")
    assert message["stop_reason"] == "completed"


def test_a_turn_that_ends_inside_the_second_look_shows_the_draft(ctx: ToolContext) -> None:
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=420, max_steps=1, second_look=True)
    message, shown, _ = play(ctx, DRAFT, CALL, limits=limits)
    assert "The derivative is" in shown and "The derivative is" in message["text"]
    assert message["stop_reason"] == "completed"


def test_no_second_look_for_a_question_when_off_or_without_time(ctx: ToolContext) -> None:
    question = "Which variable should I differentiate with respect to?"
    message, _, llm = play(ctx, question)
    assert message["text"] == question and len(llm.last) == 1
    for limits in (
        AgentLimits(retry_delay_seconds=0, max_seconds=420),
        AgentLimits(retry_delay_seconds=0, max_seconds=60, second_look=True),
    ):
        message, _, llm = play(ctx, DRAFT, limits=limits)
        assert len(llm.last) == 1 and message["debug"]["second_look"] == ""


def test_an_equation_that_contradicts_the_tool_is_named(ctx: ToolContext) -> None:
    draft = "So $\\frac{d}{dx}\\left(x^3\\right) = 3x^2$ and $2 + 2 = 5$."
    _, _, llm = play(ctx, CALL, draft, "KEEP")
    assert "$2 + 2 = 5$ in the draft" in llm.last[2]
    assert "No tool checked" not in llm.last[2]


def step(text: str, *latex: str, accepted: bool = True) -> TraceStep:
    evidence = Evidence(
        check="numeric", accepted=accepted, reason="verified" if accepted else "unsupported"
    )
    return TraceStep(
        id="a",
        name="evaluate_numeric",
        arguments={},
        for_model=text,
        evidence=evidence,
        verified_latex=list(latex),
    )


def test_a_number_copied_wrongly_is_found_and_a_rounded_one_is_not() -> None:
    trace = [step("value 0.341344746")]
    assert second_look.number_slips("so $p = 0.3431$", trace) == [
        "the draft says 0.3431, the tool result says 0.341344746"
    ]
    for fine in ("0.3413", "0.34134", "0.341344746", "0.34", "7.25"):
        assert second_look.number_slips(f"so $p = {fine}$", trace) == []
    assert second_look.number_slips("with 0.3431", trace, ["take 0.3431"]) == []
    assert second_look.number_slips("0.3431", [step("value 0.3413", accepted=False)]) == []


def test_a_checked_result_missing_from_the_draft_is_named() -> None:
    trace = [step("ok", r"\frac{24}{89}")]
    assert second_look.unstated_result("the chance is 0.3", trace) == r"\frac{24}{89}"
    assert second_look.unstated_result(r"it is $\frac{24}{89}$", trace) is None
    assert second_look.unstated_result("nothing", []) is None


@pytest.mark.parametrize("text", ["KEEP", "**KEEP**.", "The draft is correct as it stands."])
def test_keep_is_read_from_its_usual_spellings(text: str) -> None:
    assert second_look.keeps(text)


def test_a_new_reply_is_not_read_as_keep() -> None:
    assert not second_look.keeps("We keep $n$ fixed, so $E = 3$.")
