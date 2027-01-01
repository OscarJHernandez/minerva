"""What a turn hands on of its own working, and the room that tool descriptions leave for it and for the conversation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import second_look
from minerva_api.agent.budget import fit_history_shortening
from minerva_api.agent.events import Segment
from minerva_api.agent.llm import Chunk, ToolCall, Usage
from minerva_api.agent.loop import (
    ALREADY_SHOWN_NOTE,
    CLOSING_REASONING,
    WRITE_NOW,
    AgentLimits,
    _reasoning_so_far,
    _worth_a_mark,
    run_agent,
)
from minerva_api.agent.params import EffectiveParams
from minerva_api.agent.reasoning import without_loops, working_so_far
from minerva_api.agent.tools import (
    TO_SOLVE_HINT,
    TOOLS,
    CheckIdentityArgs,
    DifferentiateArgs,
    ToolContext,
    run_check_identity,
    run_differentiate,
)
from minerva_api.agent.toolsets import group_of, groups_in_text, make_room
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_a_loop_of_announcements_does_not_hide_the_result() -> None:
    working = "The roots are equal when b^2 = 4ac.\nSo b = 2 sqrt(ac).\n"
    loop = (
        "OK, let me make the call now.\nI'll call the tool.\nActually, I need to just do it.\n"
        * 200
    )
    kept = without_loops(working + loop)
    assert kept == working.strip()
    # A line that announces and states something is working, and the first of two equal lines stays.
    assert without_loops("Let me set x = 2.\nLet me set x = 2.") == "Let me set x = 2."
    assert without_loops("I'll call the tool.") == "I'll call the tool."
    plain = "The sum is odd.\n\nThe product is even."
    assert without_loops(plain) == plain


def test_every_call_hands_on_a_part_of_its_working() -> None:
    calls = ["a" * 5000 + "FIRST", "", "SECOND", "c" * 9000 + "THIRD"]
    told = working_so_far(calls, 6000, 3000, 15_000)
    assert told.index("FIRST") < told.index("SECOND") < told.index("THIRD")
    assert told.count("a") < 3000 and told.count("c") < 6000
    # No room for all: the newest stays.
    short = working_so_far(calls, 6000, 3000, 6000)
    assert "THIRD" in short and "FIRST" not in short
    assert working_so_far([], 6000, 3000, 9000) == ""
    assert _reasoning_so_far([" "], "notice") == "notice"
    assert len(_reasoning_so_far(["x" * 9000] * 9, "", total=CLOSING_REASONING)) < 16_000


class Astray:
    """Finds the result in its first call, calls a tool, then reasons past the cap about something else."""

    name, provider, think = "astray", "test", True

    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        self.requests.append([dict(m) for m in messages])
        n = len(self.requests)
        if n == 1:
            yield Chunk(thinking="The smallest value is c = 7.\n")
            yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "x + x"})])
        elif n == 2:
            for _ in range(10_000):
                await asyncio.sleep(0.01)
                yield Chunk(thinking="Is it c, or d, or neither?\n")
        else:
            yield Chunk(text="The smallest value is 7.")
        yield Chunk(usage=Usage(finish_reason="stop"))


def test_the_notice_after_a_cut_has_the_result_of_an_earlier_call(ctx: ToolContext) -> None:
    llm = Astray()
    limits = AgentLimits(
        retry_delay_seconds=0, max_seconds=420, max_thinking_seconds=0.2, keep_reasoning=True
    )

    async def go() -> None:
        async for _ in run_agent(llm, [{"role": "user", "content": "Find c."}], ctx, limits):
            pass

    asyncio.run(go())
    last = llm.requests[2]
    assert "c = 7" in last[-1]["content"] and "neither" in last[-1]["content"]
    assert not any(m.get("thinking") for m in last)  # said once, in the notice


OLD = [
    {"role": "user", "content": "The cost is 3 q^2 + 5 q."},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "simplify", "arguments": {}}]},
    {"role": "tool", "content": "t" * 3000},
    {"role": "assistant", "content": "Noted. " * 600},
    {"role": "user", "content": "And the revenue?"},
    {"role": "assistant", "content": "It is 9 q. " * 300},
]


def test_the_first_message_survives_in_words() -> None:
    history = [*OLD, {"role": "user", "content": "So what is the best q?"}]
    kept, dropped, shortened = fit_history_shortening(
        history, fixed_chars=0, limit_tokens=1000, words_limit_tokens=1600
    )
    assert kept[0] == OLD[0] and kept[-1] == history[-1]
    assert not any(m["role"] == "tool" for m in kept)
    assert dropped == 0 and shortened > 0
    # With no room in words either, the oldest goes first and nothing overflows.
    kept, dropped, _ = fit_history_shortening(
        history, fixed_chars=0, limit_tokens=400, words_limit_tokens=700
    )
    assert OLD[0] not in kept and kept[-1] == history[-1] and dropped >= 4


SIZES = {"statistics": 15_000, "identity": 4_000, "algebraic": 2_500, "mechanics": 6_000}


def size(groups: Any) -> int:
    return 9_000 + sum(SIZES.get(g, 3_000) for g in groups)


def test_weak_keyword_groups_leave_first() -> None:
    said = [("user", r"Is $\sum_i x_i$ the sample mean of a variance estimator? Likelihood too.")]
    first = groups_in_text(said[0][1])
    assert "statistics" in first
    events = [*said, ("user", "And where are the roots of the polynomial?")]
    active = [*first, "algebraic"]
    assert make_room(active, events, size, 99_999) == active
    kept = make_room(active, events, size, 20_000)
    assert "algebraic" in kept and "statistics" not in kept and size(kept) <= 20_000
    assert [g for g in active if g in kept] == kept  # the order stays, for the host's prompt cache


def test_groups_in_use_are_never_left_out() -> None:
    tool = next(name for name in TOOLS if group_of(name) == "statistics")
    events = [("user", "the likelihood and the variance"), ("tool", (tool, {})), ("user", "go on")]
    for real in (
        events,
        [("user", "go on")],
    ):  # used in the conversation; or handed in without a reason
        assert make_room(["statistics"], real, size, 10) == ["statistics"]


def test_mean_field_alone_is_neither_an_average_nor_variational() -> None:
    physics = groups_in_text("a mean-field free energy and the mean field of the spins")
    assert "numeric" not in physics and "bayes_time" not in physics
    assert "bayes_time" in groups_in_text("a mean-field variational family for the posterior")
    assert "numeric" in groups_in_text("the mean of these five numbers")


def test_a_crowded_conversation_reports_what_was_left_out(ctx: ToolContext) -> None:
    class Plain:
        name, provider = "plain", "test"

        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            yield Chunk(text="Fine.")
            yield Chunk(usage=Usage(finish_reason="stop"))

    ask = (
        "Likelihood, variance, matrix inverse, curl of a vector field, Lagrangian, polynomial roots, "
        "posterior, sum over i, tensor, recurrence, confusion matrix, ranking."
    )
    params = EffectiveParams(
        num_ctx=49_152,
        num_predict=12_288,
        temperature=0.2,
        top_p=0.9,
        top_k=40,
        think=False,
        history_messages=40,
        history_tokens=12_000,
        toolset="auto",
    )

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": ask}]
        return [e async for e in run_agent(Plain(), history, ctx, AgentLimits(), params=params)]

    message = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    debug = message["debug"]
    assert debug["groups_left_out"] and not set(debug["groups_left_out"]) & set(debug["groups"])
    assert debug["prompt_estimate_tokens"] < 36_864 - 5_000


DRAFT = (
    "The profit is $P = 9q - 3q^2$ and its slope is $P' = 9 - 6q$. Setting it to zero gives $q = 2$, so the best "
    "profit is $P(2) = 6$."
)
FIXED = (
    "The profit is $P = 9q - 3q^2$ and its slope is $P' = 9 - 6q$. Setting it to zero gives $q = 3/2$, so the best "
    "profit is $P(3/2) = 27/4$. That answers it, and $P(2) = 6$ is lower."
)


def test_a_rewritten_answer_is_shown_once() -> None:
    shown = second_look.settle(
        f"One correction to the draft: the best is $q = 3/2$.\n\n{FIXED}", DRAFT
    )
    assert shown == FIXED
    # What the opening alone says is kept, without the words about the draft.
    shown = second_look.settle(
        f"One correction to the draft: it assumes $q < 4$.\n\n{FIXED}", DRAFT
    )
    assert shown == f"It assumes $q < 4$.\n\n{FIXED}"
    # A remark that is no rewrite still goes below.
    remark = "One correction to the draft: $q = 3/2$, not $2$."
    shown = second_look.settle(remark, DRAFT)
    assert shown is not None and shown.startswith(DRAFT)


def test_only_results_are_marked_in_a_closing_and_each_once() -> None:
    values = ["a < -b", "x = 0", "s = b^2/4", "s=b^2/4", r"s \to 2"]
    segments = [Segment(type="display_math", value=v) for v in values]
    ordinal = {i: i for i in range(5)}
    assert _worth_a_mark(segments, ordinal, {0, 1, 2, 3, 4}) == {2, 4}
    assert _worth_a_mark(segments, ordinal, {0, 1}) == {
        0,
        1,
    }  # nothing else would carry the warning
    assert _worth_a_mark(segments, ordinal, {0, 3}) == {3}


def test_an_equation_to_solve_points_to_the_tool_that_solves(ctx: ToolContext) -> None:
    out = run_check_identity(CheckIdentityArgs(latex="x^2 - 5x = -6"), ctx)
    assert out.status == "unsupported" and TO_SOLVE_HINT in out.for_model
    assert (
        TO_SOLVE_HINT
        not in run_check_identity(CheckIdentityArgs(latex="x + x = 2x"), ctx).for_model
    )


def test_an_answer_beside_a_tool_call_is_not_asked_for_again(ctx: ToolContext) -> None:
    class Checks:
        name, provider = "checks", "test"

        def __init__(self, first: str) -> None:
            self.first = first
            self.requests: list[list[dict[str, Any]]] = []

        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            self.requests.append([dict(m) for m in messages])
            if len(self.requests) == 1:
                yield Chunk(text=self.first)
                yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "9 - 6 x + x"})])
                yield Chunk(tool_calls=[ToolCall("simplify", {"latex": "x + x"})])
            else:
                yield Chunk(text="The check agrees.")
            yield Chunk(usage=Usage(finish_reason="stop"))

    def told(first: str) -> int:
        llm = Checks(first)

        async def go() -> None:
            history = [{"role": "user", "content": "Where is the profit largest?"}]
            async for _ in run_agent(llm, history, ctx, AgentLimits()):
                pass

        asyncio.run(go())
        results = [m["content"] for m in llm.requests[1] if m["role"] == "tool"]
        assert len(results) == 2
        return sum(ALREADY_SHOWN_NOTE in r for r in results)

    assert told(f"{FIXED} {FIXED}") == 1  # once, whatever the number of calls
    assert told("Let me check $P(2) = 6$ with a tool.") == 0
    assert told("I look at the shape of the curve first. " * 12) == 0


class CallsToTheEnd:
    """Has its result in its reasoning, runs out of time, and answers the closing request with one more call."""

    name, provider, think = "calls", "test", True

    def __init__(self, closings: list[Chunk]) -> None:
        self.closings = closings
        self.asked: list[str] = []

    def without_thinking(self) -> CallsToTheEnd:
        return self

    async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
        if tools:
            for _ in range(10_000):
                await asyncio.sleep(0.01)
                yield Chunk(thinking="The share is 3/8. Next I call evaluate_numeric.\n")
        self.asked.append(messages[-1]["content"])
        yield self.closings[min(len(self.asked), len(self.closings)) - 1]
        yield Chunk(usage=Usage(finish_reason="stop"))


def close(llm: CallsToTheEnd, ctx: ToolContext) -> dict[str, Any]:
    limits = AgentLimits(
        max_seconds=1, wrap_up_reserve_seconds=0, wrap_up_grace_seconds=30, keep_reasoning=True
    )

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": "Which share is left?"}]
        return [e async for e in run_agent(llm, history, ctx, limits)]

    data: dict[str, Any] = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    return data


def test_a_closing_that_calls_a_tool_is_asked_once_more_for_words(ctx: ToolContext) -> None:
    call = Chunk(tool_calls=[ToolCall("simplify", {"latex": "3/8"})])
    words = Chunk(text="The share that is left is 3/8, from my own working; no tool checked it.")
    llm = CallsToTheEnd([call, words])
    message = close(llm, ctx)
    assert "3/8" in str(message["blocks"]) and message["debug"]["closing"] == "model_wrap_up"
    assert len(llm.asked) == 2 and llm.asked[1].startswith(llm.asked[0])
    # The request ends with what to do, not with the plan of a call.
    assert llm.asked[0].endswith(WRITE_NOW) and "3/8" in llm.asked[0]
    wrap_ups = [c for c in message["debug"]["llm_calls"] if c["purpose"] == "wrap_up"]
    assert [c["finish_reason"] for c in wrap_ups] == ["tool_calls", "stop"]
    # Once: a model that never writes ends the turn as before.
    stubborn = CallsToTheEnd([call])
    assert close(stubborn, ctx)["debug"]["closing"] != "model_wrap_up" and len(stubborn.asked) == 2
    # An answer at the first request is not asked for again.
    fine = CallsToTheEnd([words])
    close(fine, ctx)
    assert len(fine.asked) == 1


def test_two_variables_in_one_call_are_said_to_be_one_mixed_partial(ctx: ToolContext) -> None:
    def text(*names: str) -> str:
        args = DifferentiateArgs.model_validate(
            {"latex": "3 a^2 + 5 \\ln(b)", "variables": [{"name": n} for n in names]}
        )
        return run_differentiate(args, ctx).for_model

    both = text("a", "b")
    assert "derivative=$0$" in both
    assert "ONE derivative, by a and then by b (a mixed partial)" in both
    assert "mixed partial" not in text("a")


def test_a_formula_of_thousands_of_characters_is_cut_for_the_model() -> None:
    from minerva_api.agent.loop import without_long_lines

    text = "status=ok\nresult: $" + "1+" * 5000 + "1$\nCheck passed: numeric"
    cut = without_long_lines(text)
    assert len(cut) < 1200 and "more characters" in cut and cut.endswith("Check passed: numeric")
    assert without_long_lines("status=ok\nresult: $x + 1$") == "status=ok\nresult: $x + 1$"


def test_digits_of_a_tool_result_count_as_tokens() -> None:
    from minerva_api.agent.budget import estimate_tokens, message_chars

    assert estimate_tokens(message_chars({"role": "tool", "content": "7" * 7000})) >= 7000
