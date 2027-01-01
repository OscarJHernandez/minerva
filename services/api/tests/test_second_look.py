"""The second look at a draft: what the server finds in it, when it runs, and that a draft is never lost."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent import loop, second_look
from minerva_api.agent.events import Evidence, TraceStep
from minerva_api.agent.llm import Chunk, LLMError, ToolCall, Usage
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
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
    message, shown, llm = play(ctx, DRAFT, CALL, "It is $3x^2$, so the value at 2 is $12$.")
    assert llm.last[2].endswith(second_look.AFTER_CHECK)
    assert [t["name"] for t in message["trace"]] == ["differentiate"]
    assert "f'(2) = 6" not in shown and "12" in message["text"]
    assert message["stop_reason"] == "completed"


@pytest.mark.parametrize("bad", [LLMError("gone"), "", '{"name": "differentiate"}'])
def test_a_failed_second_look_shows_the_draft(ctx: ToolContext, bad: Any) -> None:
    message, _, _ = play(ctx, DRAFT, bad)
    assert message["text"].startswith("The derivative is")
    assert message["stop_reason"] == "completed"


RIGHT = "The derivative is $f'(x) = 3x^2$, so $f'(2) = 12$."


@pytest.mark.parametrize(
    ("said", "text"), [("KEEP", DRAFT), ("", DRAFT), (RIGHT, RIGHT), (LLMError("gone"), DRAFT)]
)
def test_a_look_ended_by_a_count_is_asked_for_its_conclusion(
    ctx: ToolContext, said: Any, text: str
) -> None:
    """Measured run, 2026-12-31: 14 of 29 drafts were shown because the turn ended inside the look."""
    limits = AgentLimits(retry_delay_seconds=0, max_seconds=420, max_steps=1, second_look=True)
    calls = [
        ToolCall("differentiate", {"latex": f"x^{n}", "variables": [{"name": "x"}]})
        for n in (3, 4, 5)
    ]
    message, shown, llm = play(ctx, DRAFT, *calls, said, limits=limits)
    assert llm.last[4] == second_look.CONCLUDE_REQUEST
    assert len(llm.last) == 5
    assert shown == text and message["text"].strip() == text
    assert message["stop_reason"] == "completed"


def test_the_look_is_asked_for_its_conclusion_when_the_time_runs_out(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm_calls: list[int] = []
    reserve = loop._reserve
    # No time is left from the moment the tool of the look has answered.
    monkeypatch.setattr(
        loop,
        "_reserve",
        lambda limits, last=0.0: 1e9 if len(llm_calls) >= 2 else reserve(limits, last),
    )

    class Counting(Script):
        async def chat(self, messages: list[dict[str, Any]], tools: list[Any]) -> Any:
            llm_calls.append(len(tools))
            async for chunk in super().chat(messages, tools):
                yield chunk

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": "Differentiate it."}]
        return [e async for e in run_agent(Counting(DRAFT, CALL, RIGHT), history, ctx, LOOK)]

    events = asyncio.run(go())
    message = next(e["data"] for e in events if e["event"] == "message")
    assert message["text"].strip() == RIGHT and message["stop_reason"] == "completed"
    assert llm_calls[2] == 0


def test_what_failed_before_the_draft_does_not_block_its_check(ctx: ToolContext) -> None:
    wrong = [
        ToolCall("differentiate", {"latex": f"foo(x)+{n}+(", "variables": [{"name": "x"}]})
        for n in range(3)
    ]
    message, shown, _ = play(ctx, *wrong[:2], DRAFT, CALL, RIGHT)
    assert message["trace"][-1]["status"] == "ok", message["trace"][-1]["for_model"]
    assert shown == RIGHT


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
    # The equation of a check is a question put to the tool, not a result the reply must give.
    asked = step("ok", r"x^2 = y").model_copy(update={"name": "check_identity"})
    assert second_look.unstated_result("the chance is 0.3", [asked]) is None
    assert second_look.unstated_result("the chance is 0.3", [*trace, asked]) == r"\frac{24}{89}"
    # A side condition says where a result holds; it is not a result.
    assert second_look.unstated_result("the chance is 0.3", [step("ok", r"m \neq 0")]) is None


@pytest.mark.parametrize(
    "text", ["KEEP", "**KEEP**.", "Nothing is wrong. KEEP", "All good.\nKEEP", "KEEP. 1. Yes."]
)
def test_keep_is_read_from_its_usual_spellings(text: str) -> None:
    assert second_look.keeps(text)


def test_a_new_reply_is_not_read_as_keep() -> None:
    for text in (
        "We keep $n$ fixed, so $E = 3$.",
        "Keep $x = 2$ in mind.",
        "KEEP everything except the last value, which is $12$.",
        "It goes for keep",
    ):
        assert not second_look.keeps(text)


@pytest.mark.parametrize(
    "reply",
    [
        "1. Yes. 2. Yes. 3. n/a. 4. No.\n\nKEEP",
        "The tool confirms the derivative is $3x^2$. KEEP",
        "Nothing is wrong.",
        "Everything checks out.",
        "No changes are needed.",
        "LGTM",
        "The draft is correct as it stands.",
        "The draft is correct: $f'(2) = 6$.",
        "I am 100% sure.",
    ],
)
def test_a_reply_that_adds_no_mathematics_keeps_the_draft(ctx: ToolContext, reply: str) -> None:
    message, shown, _ = play(ctx, DRAFT, reply)
    assert shown == DRAFT and message["debug"]["second_look"] == "kept"


@pytest.mark.parametrize(
    "reply",
    [
        "Keep $x=2$ in mind: the derivative is $3x^2$, so $f'(2) = 12$, not 6.",
        "The answer is as follows: $f'(x) = 3x^2$ and $f'(2) = 12$.",
    ],
)
def test_a_complete_correction_replaces_the_draft(ctx: ToolContext, reply: str) -> None:
    message, shown, _ = play(ctx, DRAFT, reply)
    assert shown == reply and message["debug"]["second_look"] == "revised"


@pytest.mark.parametrize(
    "reply",
    [
        "The draft is right up to the last step: $f'(2) = 12$.",
        "The answer is fine except the derivative: it is $3x^2$, so $f'(2) = 12$.",
        "The draft is right but for the last step.",
        "The only error is in the last step: $f'(2) = 12$.",
        "It is $12$.",
        "The value at the point should have been 12, since the power rule was misapplied.",
    ],
)
def test_a_correction_about_the_draft_is_added_below_it(ctx: ToolContext, reply: str) -> None:
    message, shown, _ = play(ctx, DRAFT, reply)
    told = reply.replace("The draft", "The answer above")  # the user never saw a draft
    assert shown == f"{DRAFT}\n\n{told}" and message["debug"]["second_look"] == "revised"


def test_the_word_keep_is_never_shown() -> None:
    shown = second_look.settle("KEEP everything except the value: $f'(2) = 12$ here.", DRAFT)
    assert shown is not None and "KEEP" not in shown and "12" in shown


def test_a_server_summary_replaces_the_held_draft(ctx: ToolContext) -> None:
    draft = "So $5\\,\\text{eV} = 8.1 \\times 10^{-19}\\,\\text{J}$."
    call = ToolCall("convert_units", {"value": "5", "from_unit": "eV", "to_unit": "J"})
    message, shown, _ = play(ctx, draft, call, "unused", ask="Convert 5 eV to J")
    assert [t["name"] for t in message["trace"]] == ["convert_units"]
    assert "8.1 " not in shown and "8.01088317" in shown
    assert message["debug"]["second_look"] == "tools"


def test_an_unexpected_failure_of_the_look_shows_the_draft_and_is_recorded(
    ctx: ToolContext,
) -> None:
    message, shown, _ = play(ctx, DRAFT, RuntimeError("secret text"))
    assert shown == DRAFT and message["stop_reason"] == "completed"
    assert message["debug"]["second_look"] == "kept"
    assert message["debug"]["error_site"]["error_type"] == "RuntimeError"
    assert "secret text" not in str(message)
    # Without a held draft it is the internal error it always was.
    message, shown, _ = play(ctx, RuntimeError("x"))
    assert shown == "" and message["stop_reason"] == "internal_error"


def test_the_held_draft_is_in_the_snapshot_until_it_is_shown(ctx: ToolContext) -> None:
    info = TurnInfo()
    seen: list[str | None] = []

    async def go() -> None:
        history = [{"role": "user", "content": "Differentiate it."}]
        async for event in run_agent(Script(DRAFT, "KEEP"), history, ctx, LOOK, info=info):
            seen.append(f"{event['event']}:{info.snapshot.draft}")

    asyncio.run(go())
    assert f"phase:{DRAFT}" in seen
    assert "text:None" in seen and seen[-1].endswith(":None")


@pytest.mark.parametrize(
    ("draft", "looks"),
    [
        (r"The probability is $\frac{24}{89}$.", True),
        ("It is $12$.", True),
        ("It is 0.25.", True),
        ("Here $x_1$ and $x^2$ are given.", False),
        ("Which variable do you mean, $x$ or $y$?", False),
        ("There are 3 cases.", False),
    ],
)
def test_a_fraction_or_a_number_in_mathematics_gets_a_look(draft: str, looks: bool) -> None:
    assert second_look.wants_look(draft) is looks


@pytest.mark.parametrize(
    ("draft", "tool", "given", "slip"),
    [
        ("0.4321", "0.4231", "take 0.5", True),  # a short number of the user does not vouch for it
        ("0.9876", "0.9786", "1.0", True),
        ("2.0453", "2.0543", "2.0", True),
        ("0.4321", "0.4231", "0.43214", False),  # a rounding of the user's longer number
        ("0,3431 is 0.3431", "0.3413", "0,3431", False),
        ("9.81", "9.8696", "", False),
        ("1.960", "1.9431803", "", False),
        ("2.54", "2.5066282746", "", False),
        ("0.6931", "0.70711", "", False),
        ("0.3500", "0.3400", "", False),
        ("3.41345", "0.341344746", "", True),  # power of ten
        ("34.1345\\%", "0.341344746", "", False),
        ("1.6022e-18", "1.602176634e-19", "", True),
        (r"1.6022 \times 10^{-19}", "1.602176634e-19", "", False),
        ("12,345.7", "12345.6789", "", False),
        ("x = 0.3413", "x = -0.341344746", "", True),  # sign lost
        ("x = -0.3413", "x = -0.341344746", "", False),
        ("a loss of 0.3413", "x = -0.341344746", "", False),
    ],
)
def test_a_slip_has_the_shape_of_a_copying_mistake(
    draft: str, tool: str, given: str, slip: bool
) -> None:
    assert bool(second_look.number_slips(draft, [step(tool)], [given])) is slip


SIXTH = r"P = \frac{1}{6} \approx 0.1666666667"


@pytest.mark.parametrize(
    ("draft", "stated"),
    [
        (r"$\frac{1}{6}$", True),
        (r"$\frac16$", True),
        (r"$\tfrac{1}{6}$", True),
        ("the chance is 1/6", True),
        ("about 0.1667", True),
        (r"about 16.7\%", True),
        (r"$\frac{1}{60}$", False),
        ("about 0.1676", False),
        (r"$P$ is 0.2", False),
        (r"$\frac{5}{6}$", False),
    ],
)
def test_either_side_of_a_result_states_it(draft: str, stated: bool) -> None:
    assert (second_look.unstated_result(draft, [step("ok", SIXTH)]) is None) is stated


def test_the_user_is_not_told_about_a_draft() -> None:
    reply = "the slope is $f' = 3x^2$, so $f'(2) = 12$ at the point that was asked about here."
    for opening in ("The draft is wrong: ", "**My draft was incorrect:** "):
        assert second_look.settle(opening + reply, DRAFT) == "T" + reply[1:]
    later = "Here " + reply + " The draft used another rule, and the draft was wrong."
    shown = second_look.settle(later, DRAFT)
    assert shown is not None and "draft" not in shown
    assert "My first attempt used another rule, and my first attempt was wrong." in shown
    # The user's own draft, which the answer also speaks of, is not renamed.
    theirs = DRAFT + " So the draft of your proof fails."
    assert second_look.settle(later, theirs) == later


def test_an_opening_that_reports_on_the_draft_is_not_shown() -> None:
    reply = "The function is $f = x^3$, so $f' = 3x^2$ and $f'(2) = 12$ at the point asked about."
    opening = "The draft misstated the value (it said 11; the check gives 12). Corrected reply:\n\n"
    assert second_look.settle(opening + reply, DRAFT) == reply
    # Only a report on the draft is cut: the user's own words about a corrected answer stay.
    kept = "Your step fails at the end. Corrected answer: " + reply
    assert second_look.settle(kept, DRAFT) == kept


def test_the_findings_of_a_cut_look_are_read_apart_from_its_reply() -> None:
    read = second_look.without_findings
    reply = "No: with the pairs kept together z = 1.9.\n\nSo it is not significant."
    assert read(f"Found: z = 1.9, not significant; the draft says yes.\nReply: {reply}") == reply
    assert read(f"**Found:** z = 1.9.\n\n**Reply:** {reply}") == reply
    assert read(f"Found: z = 1.9.\n{reply}") == reply
    assert read(f"Reply: {reply}") == reply
    assert read(reply) == reply
    assert read("I found: nothing new.") == "I found: nothing new."
    assert read("Found: the same value.") == ""
    assert second_look.keeps(read("Found: the same value.\nReply: KEEP"))
    request = second_look.conclude_request("z = 1.9")
    assert request.index("z = 1.9") < request.index("Found:") < request.index("Reply:")


def test_a_remark_about_an_unseen_first_wording_is_left_out() -> None:
    draft = "The check passes: the mean is $3$, and the spread equals the total share."
    reply = (
        "The check passes, with one correction to my earlier wording.\n\n- The mean is $3$.\n"
        '- The spread is the share $p = 0.25$. My earlier draft said "total share"; that was wrong by 0.5.\n- Done.'
    )
    shown = second_look.settle(reply, draft)
    assert shown == (
        "The check passes.\n\n- The mean is $3$.\n- The spread is the share $p = 0.25$.\n- Done."
    )
    part = reply.replace(
        "one correction to my earlier wording", "one part of my earlier wording needing correction"
    )
    assert second_look.settle(part, draft) == shown
    # A reply the user has seen may be corrected by name.
    seen = "The mean is $4$. My earlier reply said $3$; that was wrong."
    assert second_look.settle(seen, draft) == seen


def test_an_ending_that_hands_the_work_back_is_a_finding() -> None:
    def handed_back(draft: str) -> bool:
        return any("asking the user what to do" in f for f in second_look.findings(draft, [], []))

    assert handed_back("The plain test does not apply: $z = 1.9$ is too large. Which do you want?")
    assert handed_back("$p = 0.04$. If you want the clustered version, say the word.")
    assert not handed_back("The corrected statistic is $z = 1.5$, so it is not significant.")
    assert not handed_back("Would you like me to start? " + "The result is $3$. " * 30)


def test_the_second_look_asks_to_test_the_set_up_and_not_only_the_arithmetic() -> None:
    asked = second_look.notice([])
    assert "did not check that it is the right formula" in asked and "add up to 1" in asked
