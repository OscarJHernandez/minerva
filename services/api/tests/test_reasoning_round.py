"""Going on from cut reasoning, reading the question again without the draft, and answering under a stated assumption."""

from __future__ import annotations

import asyncio
import copy
from typing import Any, ClassVar

import pytest
from minerva_api.agent import second_look
from minerva_api.agent.budget import CHARS_PER_TOKEN, drop_thinking, fit_request, message_chars
from minerva_api.agent.events import TraceStep
from minerva_api.agent.llm import Chunk, ToolCall, Usage, ollama_messages
from minerva_api.agent.loop import (
    ANSWER_FROM_IT,
    CLAIM_CHECK_MIN_SECONDS,
    REASONING_TAIL,
    WRAP_UP_NOTICE,
    AgentLimits,
    _reasoning_so_far,
    run_agent,
)
from minerva_api.agent.openrouter import openrouter_messages
from minerva_api.agent.params import EffectiveParams
from minerva_api.agent.reasoning import (
    ReasoningGate,
    clean_reply,
    without_said_again,
    without_tool_talk,
)
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


class Recorder:
    """Reasons without end in its first `cuts` calls, then plays `turns`; keeps every request it was sent."""

    name = "recorder"
    provider = "test"
    think = True

    def __init__(self, *turns: Any, cuts: int = 0) -> None:
        self.turns, self.cuts = list(turns), cuts
        self.requests: list[list[dict[str, Any]]] = []
        self.tools: list[int] = []

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.requests.append(list(messages))
        self.tools.append(len(tools))
        if self.cuts:
            self.cuts -= 1
            yield Chunk(thinking="OPENING " + "filler " * 2000)
            for i in range(10_000):
                await asyncio.sleep(0.01)
                yield Chunk(thinking=f"idea{i} ")
        turn = self.turns.pop(0)
        for part in turn if isinstance(turn, list) else [turn]:
            yield Chunk(tool_calls=[part]) if isinstance(part, ToolCall) else Chunk(text=part)
        yield Chunk(usage=Usage(finish_reason="stop"))


def play(ctx: ToolContext, llm: Recorder, ask: str, **limits: Any) -> tuple[dict[str, Any], str]:
    bounds = AgentLimits(**{"retry_delay_seconds": 0, "max_seconds": 420, **limits})

    async def go() -> list[dict[str, Any]]:
        return [e async for e in run_agent(llm, [{"role": "user", "content": ask}], ctx, bounds)]

    events = asyncio.run(go())
    shown = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    return next(e["data"] for e in events if e["event"] == "message"), shown


@pytest.mark.parametrize("keep", [True, False])
def test_a_cut_call_hands_on_the_end_of_its_reasoning(ctx: ToolContext, keep: bool) -> None:
    llm = Recorder("Start from the energy.", cuts=1)
    message, shown = play(ctx, llm, "Help.", max_thinking_seconds=0.2, keep_reasoning=keep)
    asked = llm.requests[1][-1]["content"]
    assert ("idea3 " in asked) is keep and "OPENING" not in asked
    assert len(asked) < REASONING_TAIL + 1000
    assert "idea" not in shown and "idea" not in message["text"]


def test_a_second_cut_hands_on_the_reasoning_too(ctx: ToolContext) -> None:
    llm = Recorder("Start from the energy.", cuts=2)
    play(
        ctx,
        llm,
        "Help.",
        max_thinking_seconds=0.2,
        retry_thinking_seconds=0.2,
        keep_reasoning=True,
    )
    assert "idea3 " in llm.requests[2][-1]["content"]


def test_the_question_is_read_again_without_the_draft(ctx: ToolContext) -> None:
    draft = "The derivative is $f'(x) = 3x$, so $f'(2) = 6$."
    llm = Recorder(draft, "Asked: the slope at 2 of a cubic.", "KEEP")
    message, shown = play(ctx, llm, "Differentiate it.", second_look=True, setup_check=True)
    reading, look = llm.requests[1], llm.requests[2]
    assert draft not in str(reading) and llm.tools[1] == 0
    assert reading[-1]["content"] == second_look.SETUP_REQUEST
    assert "slope at 2 of a cubic" in look[-1]["content"]
    assert shown == draft and "slope at 2" not in message["text"]
    assert [c["purpose"] for c in message["debug"]["llm_calls"]] == [
        "step",
        "setup_check",
        "second_look",
    ]


def test_a_failed_reading_leaves_the_second_look_as_it_was(ctx: ToolContext) -> None:
    draft = "The derivative is $f'(x) = 3x$."
    llm = Recorder(draft, "", "KEEP")
    _, shown = play(ctx, llm, "Differentiate it.", second_look=True, setup_check=True)
    assert shown == draft and "<setup>" not in llm.requests[2][-1]["content"]


def refused(text: str, status: str = "unsupported") -> TraceStep:
    return TraceStep(id="1", name="statistical_model", arguments={}, for_model=text, status=status)


def test_asking_back_after_a_refused_premise_is_recognised() -> None:
    question = "Are the observations independent?"
    trace = [refused("reason: independence_not_declared")]
    assert second_look.asks_back(question, trace)
    assert not second_look.asks_back("They must be independent.", trace)
    assert not second_look.asks_back(question, [])
    assert not second_look.asks_back(question, [refused("premise", "needs_user_choice")])
    assert not second_look.asks_back(question, [refused("the text does not read", "parse_error")])


@pytest.mark.parametrize("on", [True, False])
def test_a_missing_premise_gets_a_conditional_answer(ctx: ToolContext, on: bool) -> None:
    call = ToolCall(
        "statistical_model",
        {
            "action": "mle",
            "family": "poisson",
            "params": {"rate": "lam"},
            "estimate": ["lam"],
            "sample_size": "n",
        },
    )
    question = "Are the observations independent?"
    answer = "Assuming independent observations (my assumption), $\\hat{\\lambda} = \\bar{x}$. Does it hold?"
    llm = Recorder(call, question, answer, "KEEP")
    message, shown = play(
        ctx,
        llm,
        "Find the maximum likelihood estimator of a Poisson rate.",
        second_look=True,
        answer_conditionally=on,
    )
    assert message["trace"][0]["status"] not in {"ok", "parse_error", "error"}, message["trace"][0]
    assert shown == (answer if on else question)


@pytest.mark.parametrize("second", ["KEEP", "Should I take the observations as independent?"])
def test_a_premise_refused_during_the_second_look_still_gets_an_answer(
    ctx: ToolContext, second: str
) -> None:
    call = ToolCall(
        "statistical_model",
        {
            "action": "mle",
            "family": "poisson",
            "params": {"rate": "lam"},
            "estimate": ["lam"],
            "sample_size": "n",
        },
    )
    draft = "With $n = 5$ counts, are the observations independent?"
    answer = "Assuming independent observations (my assumption), $\\hat{\\lambda} = \\bar{x}$. Does it hold?"
    llm = Recorder(draft, call, second, answer, "unused")
    _, shown = play(
        ctx,
        llm,
        "Find the maximum likelihood estimator of a Poisson rate.",
        second_look=True,
        answer_conditionally=True,
    )
    assert shown == answer
    assert len(llm.requests) == 4  # asked once, never again
    assert llm.requests[3][-1]["content"] == second_look.CONDITIONAL_IN_WORDS
    assert (
        llm.tools[2] and not llm.tools[3]
    )  # no tool can be given the premise as if the user had said it


class Switching(Recorder):
    """A recorder whose thinking can be switched off; reasons without end in the call with index `cut_at`."""

    def __init__(self, *turns: Any, cut_at: int) -> None:
        super().__init__(*turns)
        self.cut_at = cut_at
        self.unthinking = 0

    def without_thinking(self) -> Any:
        self.unthinking += 1
        return self

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.cuts = int(len(self.requests) == self.cut_at)
        async for chunk in super().chat(messages, tools):
            yield chunk


@pytest.mark.parametrize(
    ("keep", "end", "shown_is"),
    [
        (True, "The derivative is $f'(x) = 3x^2$.", "end"),
        (True, "KEEP", "draft"),
        (True, "Found: it is $3x$, as in the draft.\nReply: KEEP", "draft"),
        (
            True,
            "Found: it is $3x^2$.\nReply: No, it is $f'(x) = 3x^2$.",
            "No, it is $f'(x) = 3x^2$.",
        ),
        (False, "unused", "draft"),
    ],
)
def test_a_second_look_cut_while_reasoning_says_what_it_found(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, keep: bool, end: str, shown_is: str
) -> None:
    monkeypatch.setattr(second_look, "MAX_THINKING_SECONDS", 0.2)
    draft = "The derivative is $f'(x) = 3x$."
    llm = Switching(draft, end, cut_at=1)
    message, shown = play(ctx, llm, "Differentiate $x^3$.", second_look=True, keep_reasoning=keep)
    assert shown == {"draft": draft, "end": end}.get(shown_is, shown_is)
    assert llm.unthinking == int(keep) and len(llm.requests) == 2 + int(keep)
    if keep:
        assert "idea" in llm.requests[2][-1]["content"]
        assert message["debug"]["second_look"] == ("kept" if shown_is == "draft" else "revised")


@pytest.mark.parametrize("keep", [True, False])
def test_the_look_reasons_although_two_calls_of_the_turn_were_cut(
    ctx: ToolContext, keep: bool
) -> None:
    class TwiceCut(Recorder):
        """The first two calls only reason; `thought` says for every call whether it could reason."""

        thought: ClassVar[list[bool]] = []

        def without_thinking(self) -> Any:
            quiet = copy.copy(self)
            quiet.think = False
            return quiet

        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            self.cuts = int(len(self.requests) < 2)
            self.thought.append(self.think)
            async for chunk in super().chat(messages, tools):
                yield chunk

    llm = TwiceCut("The derivative is $f'(x) = 3x^2$.", "KEEP")
    play(
        ctx,
        llm,
        "Differentiate $x^3$.",
        second_look=True,
        keep_reasoning=keep,
        max_thinking_seconds=0.2,
        retry_thinking_seconds=0.2,
    )
    assert llm.thought == [True, True, False, keep]


def test_asking_what_the_user_meant_without_any_work_is_recognised() -> None:
    assert second_look.asks_back("One ambiguity: did you mean $a$, or was it $b$?", [])
    assert second_look.asks_back("Which convention do you use? Please confirm.", [])
    assert not second_look.asks_back("The slope is $3$. Would you like the next step?", [])
    explained = "Did you mean $a$? I read it as $a$. " + "Then the slope follows. " * 30
    assert not second_look.asks_back(explained + "Does that help?", [])


class Thoughtful(Recorder):
    """Each turn is (reasoning, text or tool call)."""

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.requests.append(list(messages))
        self.tools.append(len(tools))
        thought, turn = self.turns.pop(0)
        yield Chunk(thinking=thought)
        yield Chunk(tool_calls=[turn]) if isinstance(turn, ToolCall) else Chunk(text=turn)
        yield Chunk(usage=Usage(finish_reason="stop"))


CUBE = ToolCall("differentiate", {"latex": "x^3", "variables": [{"name": "x"}]})


@pytest.mark.parametrize("keep", [True, False])
def test_the_reasoning_of_a_finished_call_reaches_the_next_one(
    ctx: ToolContext, keep: bool
) -> None:
    long = "EARLY " + "filler " * 1000 + "so the slope is twelve"
    draft = "The derivative is $f'(x) = 3x^2$."
    llm = Thoughtful((long, CUBE), ("the draft is twelve too", draft), ("", "KEEP"))
    message, shown = play(ctx, llm, "Differentiate $x^3$.", keep_reasoning=keep, second_look=True)
    carried = [str(m.get("thinking", "")) for m in llm.requests[2] if m["role"] == "assistant"]
    assert [c[-6:] for c in carried] == (["twelve", "ve too"] if keep else ["", ""])
    assert "EARLY" not in carried[0] and len(carried[0]) < 3_100
    assert shown == draft and "twelve" not in message["text"]


def test_a_turn_ended_by_a_cut_hands_its_reasoning_to_the_closing(ctx: ToolContext) -> None:
    class Endless(Recorder):
        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            self.cuts = int(bool(tools))
            async for chunk in super().chat(messages, tools):
                yield chunk

    llm = Endless("The speed is right; no tool checked it.")
    message, shown = play(
        ctx,
        llm,
        "Is the speed right?",
        max_thinking_seconds=0.2,
        retry_thinking_seconds=0.2,
        keep_reasoning=True,
    )
    closing = llm.requests[-1][-1]["content"]
    assert ANSWER_FROM_IT in closing and "idea" in closing
    assert "The speed is right" in shown and "idea" not in message["text"]


def test_carried_reasoning_gives_way_oldest_first() -> None:
    def said(n: int) -> dict[str, Any]:
        return {"role": "assistant", "content": f"{n}", "thinking": "t" * 1000}

    current = [said(1), {"role": "tool", "content": "r"}, said(2), said(3)]
    kept = [bool(m.get("thinking")) for m in drop_thinking(current, 100)]
    assert kept == [False, False, True, True]
    assert [bool(m.get("thinking")) for m in drop_thinking(current, 1e9)] == [
        False,
        False,
        False,
        True,
    ]
    assert not any(m.get("thinking") for m in drop_thinking(current, 1e9, newest=True))
    assert drop_thinking(current, 0) == current
    assert message_chars(said(1)) > 1000


def test_only_the_model_host_of_the_operator_gets_the_reasoning() -> None:
    called = {
        "role": "assistant",
        "content": "",
        "thinking": "idea",
        "tool_calls": [{"id": "1", "name": "t", "arguments": {}}],
    }
    drafted = {"role": "assistant", "content": "draft", "thinking": "idea"}
    assert [m.get("thinking") for m in ollama_messages([called, drafted])] == ["idea", "idea"]
    assert "idea" not in str(openrouter_messages([called, drafted]))


def test_reasoning_in_a_notice_is_counted_and_shortened_but_never_the_users_own_text() -> None:
    notice = {"role": "user", "content": _reasoning_so_far(["old " * 1000 + "END"], WRAP_UP_NOTICE)}
    assert message_chars(notice) > len(notice["content"]) * 1.3
    (cut,) = drop_thinking([notice], 2000, newest=True)
    assert cut["content"].startswith(WRAP_UP_NOTICE) and cut["content"].endswith(
        "END\n</reasoning>"
    )
    assert message_chars(notice) - message_chars(cut) >= 2000
    (none,) = drop_thinking([notice], 1e9, newest=True)
    assert "old" not in none["content"] and none["content"].startswith(WRAP_UP_NOTICE)
    own = {"role": "user", "content": "<reasoning>\n" + "old " * 1000 + "\n</reasoning>"}
    assert drop_thinking([own], 1e9, newest=True) == [own]


def test_reasoning_gives_way_before_the_conversation_does() -> None:
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply " * 400},
        {"role": "user", "content": "next"},
    ]
    turn = [
        {"role": "assistant", "content": "", "thinking": "t" * 9000},
        {"role": "tool", "content": "result"},
        {"role": "user", "content": _reasoning_so_far(["r" * 2000], WRAP_UP_NOTICE)},
    ]
    kept, dropped, shortened, current = fit_request(
        history, turn, system_chars=3000, tools_chars=0, num_ctx=4096, num_predict=1024
    )
    assert kept == history and (dropped, shortened) == (0, 0)
    size = 3000 + sum(message_chars(m) for m in [*kept, *current])
    assert size <= (4096 - 1024) * CHARS_PER_TOKEN
    assert current[1:] == turn[1:] and not current[0].get("thinking")
    # Where not even the question fits beside the newest reasoning, that reasoning is shortened, not the question.
    turn[2] = {"role": "user", "content": _reasoning_so_far(["r" * 9000], WRAP_UP_NOTICE)}
    kept, _, _, current = fit_request(
        history, turn, system_chars=3000, tools_chars=0, num_ctx=4096, num_predict=1024
    )
    assert kept == history[-1:] and "rrr" in current[2]["content"]
    assert 3000 + sum(message_chars(m) for m in [*kept, *current]) <= 3072 * CHARS_PER_TOKEN


def test_the_closing_request_fits_the_window(ctx: ToolContext) -> None:
    class Endless(Recorder):
        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            self.cuts = int(bool(tools))
            async for chunk in super().chat(messages, tools):
                yield chunk

    async def last_request(num_ctx: int) -> list[dict[str, Any]]:
        llm = Endless("The speed is right; no tool checked it.")
        params = EffectiveParams(
            num_ctx=num_ctx,
            num_predict=2000,
            temperature=0.0,
            top_p=None,
            top_k=None,
            think=True,
            history_messages=20,
            history_tokens=None,
            toolset="auto",
        )
        bounds = AgentLimits(
            max_thinking_seconds=0.2,
            retry_thinking_seconds=0.2,
            max_seconds=420,
            keep_reasoning=True,
        )
        asked = [
            {"role": "user", "content": "Earlier question."},
            {"role": "assistant", "content": "Earlier answer. " * 300},
            {"role": "user", "content": "Is the speed right?"},
        ]
        async for _ in run_agent(llm, asked, ctx, bounds, params=params):
            pass
        return llm.requests[-1]

    wide = asyncio.run(last_request(65_536))
    system = len(wide[0]["content"])
    window = int((system + 2_500) / CHARS_PER_TOKEN) + 2000
    small = asyncio.run(last_request(window))
    assert sum(message_chars(m) for m in small) <= (window - 2000) * CHARS_PER_TOKEN
    assert any(m["content"] == "Is the speed right?" for m in small)
    assert small[-1]["content"].startswith(WRAP_UP_NOTICE)


def test_the_longest_turn_counts_the_claim_checks_after_the_deadline() -> None:
    one = AgentLimits(max_seconds=600, wrap_up_grace_seconds=90)
    assert one.longest_seconds == 690 + 2 * CLAIM_CHECK_MIN_SECONDS


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_a_repeated_reasoning_block_is_not_shown(size: int) -> None:
    text = "<reasoning>\nso x = 2?\n</reasoning>\nThe root is $x = 2$."
    gate = ReasoningGate()
    parts = [gate.feed(text[i : i + size]) for i in range(0, len(text), size)]
    assert "".join(parts) + gate.finish() == "The root is $x = 2$." == clean_reply(text)
    plain = "<reasonable> x < 3"
    gate = ReasoningGate()
    assert gate.feed(plain) + gate.finish() == plain == clean_reply(plain)


def test_the_look_asks_for_a_verdict_on_what_the_user_believes() -> None:
    assert "silent about it is not finished" in second_look.notice([])
    assert "belief the user states" in second_look.SETUP_REQUEST


def test_words_beside_a_tool_call_lose_the_talk_about_tools() -> None:
    names = ["solve_conditions", "series"]
    text = (
        "The `@r2` reference isn't accepted inside `solve_conditions`.\n\nNow let me load numeric tools.\n\n"
        "The model gives $P = a + b$.\n\nThe series converges for small $x$."
    )
    kept = "The model gives $P = a + b$.\n\nThe series converges for small $x$."
    assert without_tool_talk(text, names, first=False) == kept
    # The first words of the turn may say what comes; later ones may not.
    opening = "I'll set up the likelihood for the model."
    assert without_tool_talk(opening, names, first=True) == opening
    assert without_tool_talk(opening, names, first=False) == ""


def test_an_opening_said_again_in_the_answer_is_shown_once() -> None:
    again = "The beads are not independent, since they come in 1250 pairs, so the variance of the total is larger than usual."
    answer = f"**No**, not at the 5% level.\n\n{again} Corrected z = 1.71."
    own = "For a single bead the mean is zero and the spread is one, which fixes the scale of the whole problem."
    assert without_said_again(again, answer) == ""
    # It goes as a whole or not at all: nothing is cut out of the middle.
    assert without_said_again(f"{again}\n\n{own}", answer) == f"{again}\n\n{own}"
    formula = f"{again}\n\n$$z = 1.71$$"
    assert without_said_again(formula, answer) == formula
    assert without_said_again(formula, answer + "\n\n$$ z = 1.71. $$") == ""
    # A number the answer lacks keeps the paragraph, and so does a short line.
    other = again.replace("1250", "1350")
    assert without_said_again(other, answer) == other
    assert (
        without_said_again("The beads are not independent.", answer)
        == "The beads are not independent."
    )


def test_the_turn_shows_a_repeated_opening_once(ctx: ToolContext) -> None:
    opening = "The gap depends on how the numbers sit, so count the pairs at each distance and divide by all of the pairs."
    call = ToolCall(name="simplify", arguments={"latex": "x + x"})
    llm = Recorder([opening, call], f"It is small.\n\n{opening} That gives two.")
    message, _ = play(ctx, llm, "How big is the gap?")
    assert message["text"].count("The gap depends") == 1
    assert str(message["blocks"]).count("The gap depends") == 1


def test_the_look_asks_for_a_simpler_answer_already_found() -> None:
    assert "simpler or more direct answer" in second_look.notice([])
