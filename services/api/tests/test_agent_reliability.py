"""Reliability of the agent loop: stopping, repeated calls, retries, malformed output, references, evidence.

A `ReplayLLM` plays the model; the tools, the engine and the claim checker are the real ones.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest
from minerva_api.agent import loop as loop_module
from minerva_api.agent.events import Evidence, TraceStep
from minerva_api.agent.llm import Chunk, LLMError, ToolCall, Usage
from minerva_api.agent.loop import (
    REPEAT_MESSAGE,
    STOP_SENTENCES,
    AgentLimits,
    closing_summary,
    looks_like_tool_call,
    run_agent,
)
from minerva_api.agent.refs import ResultStore
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.segments import normalize
from minerva_api.agent.tools import ToolContext, execute
from minerva_api.agent.tracing import StopReason
from minerva_engine import Engine, Limits
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

SIMPLIFY = {"latex": r"\frac{x^2-1}{x-1}"}
FAST = AgentLimits(retry_delay_seconds=0)


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def play(
    llm: Any, ctx: ToolContext, text: str = "q", limits: AgentLimits = FAST, **kw: Any
) -> list[dict[str, Any]]:
    async def go() -> list[dict[str, Any]]:
        return [
            e async for e in run_agent(llm, [{"role": "user", "content": text}], ctx, limits, **kw)
        ]

    return asyncio.run(go())


def final(events: list[dict[str, Any]]) -> dict[str, Any]:
    return next(e["data"] for e in events if e["event"] == "message")


def cards(msg: dict[str, Any]) -> list[dict[str, Any]]:
    return [b["card"] for b in msg["blocks"] if b["kind"] == "card"]


def segments(msg: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for b in msg["blocks"] if b["kind"] == "text" for s in b["segments"]]


def event_names(msg: dict[str, Any]) -> list[str]:
    return [e["event"] for e in msg["debug"]["events"]]


@pytest.mark.parametrize(
    ("syntax", "name", "assumption_name"),
    [("latex", "E_{n}", "E_n"), ("text", "En", "En")],
)
def test_reserved_quantity_hint_gives_a_name_the_parser_can_read(
    ctx: ToolContext, syntax: str, name: str, assumption_name: str
) -> None:
    arguments = {"goal": "expand", "format": syntax}
    refused = execute(
        "simplify",
        {"goal": "expand", "latex": "(E+1)^2-E^2", "assumptions": {"E": ["real"]}},
        ctx,
    )
    assert refused.status == "parse_error"
    assert f"`{name}`" in refused.for_model
    repaired = execute(
        "simplify",
        {
            **arguments,
            "latex": f"({name}+1)^2-{name}^2",
            "assumptions": {assumption_name: ["real"]},
        },
        ctx,
    )
    assert repaired.status == "ok" and repaired.evidence and repaired.evidence.accepted


# ------------------------------------------------------------------------------- stop reasons
def test_a_finished_answer_is_completed(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([call("simplify", SIMPLIFY), say("It is $x + 1$.")]), ctx))
    assert msg["stop_reason"] == "completed" and msg["truncated"] is False
    assert msg["debug"]["stop_reason"] == "completed" and msg["debug"]["error"] is None
    assert "stopped here" not in msg["text"]


def test_the_closing_sentence_names_the_limit_and_is_shown_to_the_user(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([call("simplify", SIMPLIFY)]), ctx, limits=AgentLimits(max_steps=1)))
    assert msg["stop_reason"] == "step_limit"
    shown = " ".join(
        s["value"] for b in msg["blocks"] if b["kind"] == "text" for s in b["segments"]
    )
    assert "step limit" in msg["text"] and "step limit" in shown  # in the blocks, not only the text


# ------------------------------------------------- a turn cut short still says what it found
# Issue 137: a turn that spent every step on tool calls ended with the stop sentence alone.
DOUBLE_PENDULUM = (
    r"\frac{1}{2}(m_1 + m_2)l_1^2\dot{\theta}_1^2 + \frac{1}{2}m_2l_2^2\dot{\theta}_2^2 "
    r"+ m_2l_1l_2\dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2) "
    r"+ (m_1+m_2)gl_1\cos\theta_1 + m_2gl_2\cos\theta_2"
)
EXPAND = {
    "lagrangian": DOUBLE_PENDULUM,
    "coordinates": ["theta_1", "theta_2"],
    "equilibrium": {"theta_1": "0", "theta_2": "0"},
    "order": 1,
}
ISSUE_137_CALLS = [
    call("expand_motion", EXPAND),
    call("expand_motion", EXPAND),
    call(
        "approximation",
        {
            "latex": DOUBLE_PENDULUM,
            "method": "taylor",
            "variable": "theta_1",
            "point": "0",
            "order": 2,
        },
    ),
    call(
        "approximation",
        {
            "latex": DOUBLE_PENDULUM,
            "method": "taylor",
            "variables": ["theta_1", "theta_2"],
            "point": "0",
            "order": 2,
        },
    ),
    call("series", {"latex": DOUBLE_PENDULUM, "variable": "theta_1", "point": "0", "order": 2}),
    call("series", {"latex": DOUBLE_PENDULUM, "variable": "theta_2", "point": "0", "order": 2}),
]
SIX_STEPS = AgentLimits(max_steps=6, retry_delay_seconds=0)


def text_of(msg: dict[str, Any]) -> str:
    return " ".join(s["value"] for s in segments(msg) if s["type"] == "text")


def test_the_double_pendulum_turn_ends_with_a_summary_not_only_the_stop_sentence(
    ctx: ToolContext,
) -> None:
    """The six tool calls of the chat trace, at the deployed limit of six steps."""
    summary = "Verified: the series in each angle separately. Not established: both angles at once."
    llm = ReplayLLM([*ISSUE_137_CALLS, say(summary)])
    msg = final(play(llm, ctx, limits=SIX_STEPS))
    assert msg["stop_reason"] == "step_limit" and msg["truncated"] is True
    assert len(llm.seen) == 7 and llm.tools_seen[-1] == []  # a seventh call, without tools
    assert "Stop calling tools" in llm.seen[-1][-1]["content"]
    sentence = STOP_SENTENCES[StopReason.STEP_LIMIT]
    assert summary in msg["text"] and msg["text"].index(summary) < msg["text"].index(sentence)
    by_call = msg["trace"]
    assert by_call[1]["repeated"] is True  # the identical expansion is not run twice
    # Taylor with a list of variables used to be `ok` on the unchanged expression, in the variable x
    assert by_call[3]["status"] == "conditions_not_satisfied"
    assert "fields_not_for_method" in by_call[3]["for_model"]
    assert by_call[3]["result_id"] is None
    assert [t["status"] for t in by_call[4:]] == ["ok", "ok"]
    assert "What was established" not in msg["text"]  # the model summarised: no server fallback


def test_the_tool_call_limit_also_gets_the_summary_call(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", SIMPLIFY),
            call("simplify", {"latex": r"\frac{x^2-4}{x-2}"}),
            say("Verified: the first simplification. The second was not run."),
        ]
    )
    msg = final(play(llm, ctx, limits=AgentLimits(max_tool_calls=1, retry_delay_seconds=0)))
    assert msg["stop_reason"] == "tool_call_limit"
    assert llm.tools_seen[-1] == [] and "The second was not run" in msg["text"]
    assert STOP_SENTENCES[StopReason.TOOL_CALL_LIMIT] in msg["text"]


FALLBACK_ONE = "What was established: 1 calculation gave a verified result, shown in the card above with its checks."


@pytest.mark.parametrize(
    "last",
    [None, say(""), say("   "), say('{"name": "simplify", "arguments": {"latex": "x"}}')],
    ids=["no reply", "empty", "blank", "a tool call written as text"],
)
def test_without_a_usable_summary_the_server_says_what_was_established(
    ctx: ToolContext, last: Any
) -> None:
    replies = [call("simplify", SIMPLIFY), *([last] if last else [])]
    msg = final(play(ReplayLLM(replies), ctx, limits=AgentLimits(max_steps=1)))
    assert msg["stop_reason"] == "step_limit"
    assert FALLBACK_ONE in msg["text"] and "arguments" not in text_of(msg)
    assert msg["text"].rstrip().endswith(STOP_SENTENCES[StopReason.STEP_LIMIT])


def test_a_summary_call_that_fails_falls_back_to_the_server_text(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", SIMPLIFY), say("never reached")])
    llm.fail_on = {1: LLMError("host down")}
    msg = final(play(llm, ctx, limits=AgentLimits(max_steps=1, retry_delay_seconds=0)))
    assert msg["stop_reason"] == "step_limit"  # the stop reason is the turn's, not the summary's
    assert FALLBACK_ONE in msg["text"] and "host down" not in msg["text"]


def test_with_no_time_for_a_summary_call_the_server_text_is_used(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_module, "MIN_WRAP_UP_SECONDS", 10_000.0)
    llm = ReplayLLM([call("simplify", SIMPLIFY), say("never asked")])
    msg = final(play(llm, ctx, limits=AgentLimits(max_steps=1)))
    assert len(llm.seen) == 1 and FALLBACK_ONE in msg["text"]


@pytest.mark.parametrize("with_calculation", [False, True])
def test_lookup_is_reported_as_reference_information(
    ctx: ToolContext, with_calculation: bool
) -> None:
    replies = [call("get_entry", {"id": "test.likelihood_ratio"})]
    if with_calculation:
        replies.append(call("simplify", SIMPLIFY))
    msg = final(play(ReplayLLM(replies), ctx, limits=AgentLimits(max_steps=len(replies))))
    assert "1 lookup returned reference information" in msg["text"]
    assert (FALLBACK_ONE in msg["text"]) == with_calculation
    assert ("No verified result was established" in msg["text"]) != with_calculation


def test_a_turn_that_established_nothing_says_so(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\foo{a}"})])
    msg = final(play(llm, ctx, limits=AgentLimits(max_steps=1)))
    assert "No verified result was established in this answer." in msg["text"]
    assert "1 (the input could not be read)" in msg["text"]
    assert "gave a verified result" not in msg["text"]


def test_a_formula_the_summary_invents_is_marked_unchecked(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", SIMPLIFY), say("Verified: $x + 1$. Also $x^{7} + 3 = 0$.")])
    msg = final(play(llm, ctx, limits=AgentLimits(max_steps=1)))
    assert mark_of(msg, "x + 1") == "from_tool"
    assert mark_of(msg, "x^{7} + 3 = 0") != "from_tool"


def _step(status: str, accepted: bool = False, **kw: Any) -> TraceStep:
    evidence = (
        Evidence(check="none", accepted=accepted, reason="verified" if accepted else "not_verified")
        if status == "ok"
        else None
    )
    return TraceStep(
        id="c",
        name="simplify",
        arguments={"latex": r"\secret{input}"},
        for_model=r"result=$\secret{output}$",
        status=status,
        evidence=evidence,
        **kw,
    )


def test_the_server_summary_is_counts_and_fixed_words_only() -> None:
    assert closing_summary([]) == ""
    assert closing_summary([_step("skipped", repeated=True)]) == ""  # nothing ran
    text = closing_summary(
        [
            _step("ok", accepted=True),
            _step("ok", accepted=True),
            _step("ok"),  # ran, but nothing was accepted as verified: not counted
            _step("resource_limit"),
            _step("resource_limit"),
            _step("unsupported"),
            _step("something_new"),
            _step("skipped", repeated=True),
        ]
    )
    assert (
        "2 calculations gave a verified result, shown in the cards above with their checks" in text
    )
    assert (
        "2 (stopped at the time or resource limit); 1 (not supported); 1 (it did not finish)"
        in text
    )
    for forbidden in ("$", "\\", "secret", "simplify", "@r"):
        assert forbidden not in text


# --------------------------------------------------------------------------- repeated calls
def test_an_identical_call_is_not_run_again(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[str] = []
    real = loop_module.execute

    def counting(name: str, arguments: dict[str, Any], c: ToolContext) -> Any:
        runs.append(name)
        return real(name, arguments, c)

    monkeypatch.setattr(loop_module, "execute", counting)
    llm = ReplayLLM([call("simplify", SIMPLIFY), call("simplify", SIMPLIFY), say("It is $x + 1$.")])
    msg = final(play(llm, ctx))
    assert runs == ["simplify"] and len(cards(msg)) == 1
    first, second = msg["trace"]
    assert not first["repeated"] and second["repeated"] is True and second["status"] == "skipped"
    assert second["error_category"] == "repeated_call"
    told = [m["content"] for m in llm.seen[-1] if m["role"] == "tool"]
    assert told[-1] == REPEAT_MESSAGE
    assert msg["stop_reason"] == "completed"  # one repeat is tolerated


def test_repeating_a_call_that_was_refused_says_so_not_that_a_result_is_above(
    ctx: ToolContext,
) -> None:
    bad = {"latex": r"x+x", "assumptions": ["x", "positive"]}  # the shape is wrong: refused
    llm = ReplayLLM([call("simplify", bad), call("simplify", bad), say("Could not run it.")])
    msg = final(play(llm, ctx))
    first, second = msg["trace"]
    assert first["arguments_valid"] is False and first["status"] == "error"
    assert second["repeated"] is True and second["arguments_valid"] is False
    assert second["error_category"] == "invalid_arguments"
    told = [m["content"] for m in llm.seen[-1] if m["role"] == "tool"]
    assert "its result is above" not in told[-1]
    assert "refused before anything ran" in told[-1] and "invalid arguments" in told[-1]


def test_the_same_call_with_different_arguments_is_not_a_repeat(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", SIMPLIFY),
            call("simplify", {"latex": r"\sin^2 x + \cos^2 x"}),
            say("Done."),
        ]
    )
    msg = final(play(llm, ctx))
    assert len(cards(msg)) == 2 and not any(t["repeated"] for t in msg["trace"])


def test_a_model_that_keeps_repeating_is_stopped_and_asked_to_summarise(ctx: ToolContext) -> None:
    replies = [
        call("simplify", SIMPLIFY),
        call("simplify", SIMPLIFY),
        call("simplify", SIMPLIFY),
        say("Verified: the result is $x + 1$. Nothing else could be established."),
    ]
    llm = ReplayLLM(replies)
    msg = final(play(llm, ctx))
    assert msg["stop_reason"] == "repeated_calls" and msg["truncated"] is True
    assert len(llm.seen) == 4 and llm.tools_seen[-1] == []  # the last call offers no tools
    assert "Stop calling tools" in llm.seen[-1][-1]["content"]
    assert "Nothing else could be established" in msg["text"]
    assert "not producing new results" in msg["text"]
    assert msg["debug"]["events"][-1]["repeated_calls"] == 2


def test_calls_that_establish_nothing_end_the_turn(ctx: ToolContext) -> None:
    # Three different calls in a row, none of which produced a verified result.
    bad = [call("simplify", {"latex": rf"\foo{{{n}}}"}) for n in "abc"]
    llm = ReplayLLM([*bad, say("I could not read these.")])
    msg = final(play(llm, ctx))
    assert msg["stop_reason"] == "repeated_calls"
    assert [t["status"] for t in msg["trace"]] == ["parse_error"] * 3
    assert [t["error_category"] for t in msg["trace"]] == ["parse_error"] * 3


def test_a_verified_result_resets_the_streak(ctx: ToolContext) -> None:
    replies = [
        call("simplify", {"latex": r"\foo{a}"}),
        call("simplify", {"latex": r"\foo{b}"}),
        call("simplify", SIMPLIFY),
        call("simplify", {"latex": r"\foo{c}"}),
        say("Done."),
    ]
    msg = final(play(ReplayLLM(replies), ctx))
    assert msg["stop_reason"] == "completed"


# ---------------------------------------------------------------------------------- retries
def test_a_model_call_that_fails_outright_is_retried_once(ctx: ToolContext) -> None:
    llm = ReplayLLM([[], say("Hello.")])
    llm.fail_on = {0: LLMError("The model host is not reachable.")}
    events = play(llm, ctx)
    msg = final(events)
    assert [e["event"] for e in events if e["event"] != "text"] == [
        "message"
    ]  # no error: it recovered
    assert msg["text"] == "Hello." and msg["stop_reason"] == "completed"
    retry = [e for e in msg["debug"]["events"] if e["event"] == "agent.retry"]
    assert len(retry) == 1 and retry[0]["reason"] == "model_host" and retry[0]["attempt"] == 1
    assert [c["finish_reason"] for c in msg["debug"]["llm_calls"]] == ["error", "stop"]
    assert len(llm.seen) == 2


def test_a_second_failure_ends_the_turn_and_is_not_retried_again(ctx: ToolContext) -> None:
    llm = ReplayLLM()
    llm.error = LLMError("The model host is not reachable.")
    events = play(llm, ctx)
    assert [e["event"] for e in events] == ["error", "message"]
    msg = final(events)
    assert (
        msg["stop_reason"] == "model_error"
        and msg["debug"]["error"] == "The model host is not reachable."
    )
    assert len(llm.seen) == 2
    assert "stopped answering" in msg["text"]


def test_a_failure_after_work_keeps_the_work(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", SIMPLIFY)])
    llm.fail_on = {1: LLMError("The model host answered with status 500."), 2: LLMError("again")}
    events = play(llm, ctx)
    kinds = [e["event"] for e in events]
    assert kinds[-2:] == ["error", "message"]
    msg = final(events)
    assert len(cards(msg)) == 1 and len(msg["trace"]) == 1  # the tool result survives the failure
    assert msg["stop_reason"] == "model_error"
    assert len(llm.seen) == 3  # the model call was tried twice; the tool was not run again


def test_a_retry_after_work_recovers_without_repeating_the_computation(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[str] = []
    real = loop_module.execute

    def counting(name: str, arguments: dict[str, Any], c: ToolContext) -> Any:
        runs.append(name)
        return real(name, arguments, c)

    monkeypatch.setattr(loop_module, "execute", counting)
    llm = ReplayLLM([call("simplify", SIMPLIFY), [], say("It is $x + 1$.")])
    llm.fail_on = {1: LLMError("The model host is not reachable.")}
    msg = final(play(llm, ctx))
    assert runs == ["simplify"] and msg["stop_reason"] == "completed"
    assert mark_of(msg, "x + 1") == "from_tool"


def test_text_that_arrived_before_a_failure_is_kept(ctx: ToolContext) -> None:
    class Dies:
        name = "dies"

        async def chat(
            self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
        ) -> AsyncIterator[Chunk]:
            yield Chunk(text="The first part of an answer. ")
            raise LLMError("The model host sent an unreadable reply.")

    msg = final(play(Dies(), ctx))
    assert "first part of an answer" in msg["text"] and msg["stop_reason"] == "model_error"
    assert [c["finish_reason"] for c in msg["debug"]["llm_calls"]] == ["error"]


# --------------------------------------------------------------------------- malformed output
def test_a_call_with_unusable_arguments_is_reported_to_the_model(ctx: ToolContext) -> None:
    bad = [Chunk(tool_calls=[ToolCall("simplify", {}, malformed="arguments_not_json")])]
    llm = ReplayLLM([bad, call("simplify", SIMPLIFY), say("It is $x + 1$.")])
    msg = final(play(llm, ctx))
    first = msg["trace"][0]
    assert first["status"] == "error" and first["error_category"] == "malformed_model_output"
    assert first["arguments_valid"] is False and "not valid JSON" in first["for_model"]
    assert msg["stop_reason"] == "completed" and len(msg["trace"]) == 2
    retry = [e for e in msg["debug"]["events"] if e["event"] == "agent.retry"]
    assert [r["reason"] for r in retry] == ["malformed_model_output"]


def test_a_call_without_a_name_does_not_crash_the_turn(ctx: ToolContext) -> None:
    nameless = [Chunk(tool_calls=[ToolCall("", {}, malformed="missing_name")])]
    msg = final(play(ReplayLLM([nameless, say("Sorry.")]), ctx))
    assert msg["trace"][0]["error_category"] == "malformed_model_output"
    assert msg["trace"][0]["name"] == "unknown" or msg["trace"][0]["name"] == ""


def test_repeated_malformed_calls_end_the_turn(ctx: ToolContext) -> None:
    bad = [Chunk(tool_calls=[ToolCall("simplify", {}, malformed="arguments_not_object")])]
    msg = final(play(ReplayLLM([bad], repeat_last=True), ctx))
    assert msg["stop_reason"] == "malformed_output" and "could not be used" in msg["text"]
    assert len(msg["trace"]) == 2


def test_a_tool_call_written_as_prose_is_detected_and_not_shown(ctx: ToolContext) -> None:
    prose = say('{"name": "simplify", "arguments": {"latex": "x"}}')
    llm = ReplayLLM([prose, call("simplify", SIMPLIFY), say("It is $x + 1$.")])
    msg = final(play(llm, ctx))
    assert '"name"' not in msg["text"] and msg["stop_reason"] == "completed"
    assert any("tool call as text" in str(m["content"]) for m in llm.seen[1])
    assert [e["reason"] for e in msg["debug"]["events"] if e["event"] == "agent.retry"] == [
        "malformed_model_output"
    ]
    twice = final(play(ReplayLLM([prose], repeat_last=True), ctx))
    assert twice["stop_reason"] == "malformed_output"


def test_looks_like_tool_call() -> None:
    assert looks_like_tool_call('{"name": "simplify", "arguments": {}}')
    assert looks_like_tool_call('```json\n{"name": "integrate", "arguments": {}}\n```')
    assert looks_like_tool_call('{"function": {"name": "series"}}')
    assert not looks_like_tool_call('{"name": "simplify"} is the tool I would use.')
    assert not looks_like_tool_call('{"name": "not_a_tool", "arguments": {}}')
    assert not looks_like_tool_call("Use simplify.")
    assert not looks_like_tool_call("[1, 2]")


# ------------------------------------------------------------------------ result references
def test_a_reference_is_replaced_by_the_engines_own_formula(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("integrate", {"latex": r"x \cos x", "variable": "x"}),
            call("differentiate", {"latex": "@r1", "variables": [{"name": "x"}]}),
            say("Done."),
        ]
    )
    msg = final(play(llm, ctx))
    first, second = msg["trace"]
    assert first["result_id"] == "r1" and "result_id=r1" in llm.seen[1][-1]["content"]
    assert "result_id" not in first["for_model"]  # the stored text stays what the tool returned
    engine_latex = cards(msg)[0]["data"]["result_latex"]
    assert second["arguments"]["latex"] == engine_latex  # exactly what the first tool printed
    assert second["model_arguments"]["latex"] == "@r1"
    assert second["status"] == "ok" and cards(msg)[1]["data"]["result_text"] == "x*cos(x)"


def test_a_reference_inside_an_expression_keeps_precedence(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}),
            call("differentiate", {"latex": "2 @r1", "variables": [{"name": "x"}]}),
            say("Done."),
        ]
    )
    msg = final(play(llm, ctx))
    assert msg["trace"][1]["arguments"]["latex"] == r"2 \left(x + 1\right)"
    assert cards(msg)[1]["data"]["result_text"] == "2"


def test_an_unknown_reference_is_an_error_naming_the_valid_ones(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", SIMPLIFY),
            call("differentiate", {"latex": "@r9", "variables": [{"name": "x"}]}),
            say("Sorry."),
        ]
    )
    msg = final(play(llm, ctx))
    bad = msg["trace"][1]
    assert bad["status"] == "error" and bad["arguments_valid"] is False
    assert "@r9" in bad["for_model"] and "@r1" in bad["for_model"]
    assert bad["error_category"] == "invalid_arguments"


def test_a_result_that_was_not_verified_has_no_id(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\sqrt{x^2}"}), say("It needs an assumption.")])
    msg = final(play(llm, ctx))
    assert msg["trace"][0]["status"] == "conditions_not_satisfied"
    assert msg["trace"][0]["result_id"] is None
    store = ResultStore()
    assert store.register("simplify", execute("simplify", {"latex": r"\sqrt{x^2}"}, ctx)) is None
    assert (
        store.register("search_handbook", execute("search_handbook", {"query": "gauss"}, ctx))
        is None
    )


def test_references_continue_across_turns(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [call("differentiate", {"latex": "@r1", "variables": [{"name": "x"}]}), say("Done.")]
    )
    msg = final(play(llm, ctx, prior_results={"r1": "x^{2}"}))
    assert msg["trace"][0]["arguments"]["latex"] == "x^{2}"
    assert cards(msg)[0]["data"]["result_text"] == "2*x"
    again = ReplayLLM([call("simplify", SIMPLIFY), say("ok")])
    msg2 = final(play(again, ctx, prior_results={"r1": "x", "r4": "y"}))
    assert msg2["trace"][0]["result_id"] == "r5"  # ids continue where the conversation left off


def test_reference_substitution_is_strict() -> None:
    store = ResultStore(results={"r1": "x + 1"})
    assert store.resolve({"latex": "@r1"}).arguments["latex"] == "x + 1"
    assert (
        store.resolve({"latex": "@r1 + @r1"}).arguments["latex"]
        == r"\left(x + 1\right) + \left(x + 1\right)"
    )
    assert store.resolve({"query": "@r1"}).arguments["query"] == "@r1"  # not an expression argument
    assert store.resolve({"latex": "a@rx"}).arguments["latex"] == "a@rx"
    assert store.resolve({"latex": "@r2"}).error
    assert store.resolve({"latex": "x", "variable": "@r1"}).count == 0


# ------------------------------------------------------------------- evidence for the marks
def mark_of(msg: dict[str, Any], latex: str) -> str | None:
    key = normalize(latex)
    return next((s["status"] for s in segments(msg) if normalize(s["value"]) == key), None)


def test_a_result_is_marked_verified_but_the_users_own_input_is_only_quoted(
    ctx: ToolContext,
) -> None:
    llm = ReplayLLM(
        [
            call("simplify", SIMPLIFY),
            say(r"You gave $\frac{x^{2} - 1}{x - 1}$ and the result is $x + 1$."),
        ]
    )
    msg = final(play(llm, ctx))
    assert mark_of(msg, "x + 1") == "from_tool"
    assert mark_of(msg, r"\frac{x^{2} - 1}{x - 1}") == "quoted"
    quoted = next(s for s in segments(msg) if s["status"] == "quoted")
    assert "your input" in quoted["note"]


def test_nothing_from_a_result_that_was_not_verified_is_marked_verified(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", {"latex": r"\log x + \log y"}),
            say(
                r"The identity $\log{\left(a b \right)} = \log{\left(a \right)} + \log{\left(b \right)}$ would apply."
            ),
        ]
    )
    msg = final(play(llm, ctx))
    assert msg["trace"][0]["status"] == "conditions_not_satisfied"
    assert msg["trace"][0]["verified_latex"] == []
    assert (
        mark_of(msg, r"\log{\left(a b \right)} = \log{\left(a \right)} + \log{\left(b \right)}")
        == "quoted"
    )
    quoted = [s for s in segments(msg) if s["status"] == "quoted"]
    assert quoted and "not applied" in quoted[0]["note"]


def test_a_stated_handbook_entry_is_quoted_not_verified(ctx: ToolContext) -> None:
    statement = execute("get_entry", {"id": "const.c"}, ctx).card.data["statement_latex"]
    llm = ReplayLLM(
        [call("get_entry", {"id": "const.c"}), say(f"The handbook states ${statement}$.")]
    )
    msg = final(play(llm, ctx))
    assert mark_of(msg, statement) == "quoted"
    assert "only stated" in next(s for s in segments(msg) if s["status"] == "quoted")["note"]
    checked = execute("get_entry", {"id": "log.product"}, ctx).card.data["statement_latex"]
    msg2 = final(
        play(ReplayLLM([call("get_entry", {"id": "log.product"}), say(f"${checked}$ holds.")]), ctx)
    )
    assert mark_of(msg2, checked) == "from_tool"  # a machine-checked entry is vouched for


def test_a_matrix_equation_is_a_result_not_an_input(ctx: ToolContext) -> None:
    args = {
        "latex": r"\int_0^1 \exp(tA)\,dt",
        "matrices": [{"name": "A", "rows": 2, "cols": 2}],
        "action": "integrate",
        "variable": "t",
        "lower": "0",
        "upper": "1",
    }
    out = execute("matrix_calculus", {**args, "latex": r"\exp(tA)"}, ctx)
    equation = out.card.data["result"].get("equation_latex")
    if equation and out.evidence and out.evidence.accepted:
        assert equation in out.known_latex  # computed by the engine, so verified when the result is


def test_verified_marks_survive_into_later_turns(ctx: ToolContext) -> None:
    first = final(play(ReplayLLM([call("simplify", SIMPLIFY), say("ok")]), ctx))
    step = first["trace"][0]
    known = {normalize(x) for x in step["verified_latex"]}
    quoted = dict(step["quoted"])
    assert normalize("x + 1") in known and quoted
    msg = final(
        play(ReplayLLM([say("Earlier: $x + 1$.")]), ctx, prior_known=known, prior_quoted=quoted)
    )
    assert mark_of(msg, "x + 1") == "from_tool"


def test_a_hallucinated_formula_is_never_verified(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say(r"Surely $\int_0^1 x\,dx = \frac{1}{3}$.")]), ctx))
    assert all(
        s["status"] in ("unchecked", "contradicted") for s in segments(msg) if s["type"] != "text"
    )
    assert msg["debug"]["formulas"] == 1 and msg["debug"]["formulas_with_evidence"] == 0
    assert msg["debug"]["evidence_pct"] == 0.0


def test_evidence_percentage_counts_only_formulas_with_engine_evidence(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [call("simplify", SIMPLIFY), say(r"The result is $x + 1$, not $\frac{x^2}{7} + 1$.")]
    )
    d = final(play(llm, ctx))["debug"]
    assert d["formulas"] == 2 and d["formulas_with_evidence"] == 1 and d["evidence_pct"] == 50.0


def test_evidence_records_what_the_engine_established(ctx: ToolContext) -> None:
    simplify = execute("simplify", SIMPLIFY, ctx).evidence
    assert simplify and simplify.accepted and simplify.check == "symbolic_zero"
    assert simplify.symbolic_zero is True and simplify.restrictions == 1
    assert simplify.points_checked and simplify.points_agreed == simplify.points_checked
    definite = execute(
        "integrate", {"latex": r"\sin x", "variable": "x", "lower": "0", "upper": r"\pi"}, ctx
    ).evidence
    assert definite and definite.check == "quadrature" and definite.points_checked
    blocked = execute("simplify", {"latex": r"\sqrt{x^2}"}, ctx).evidence
    assert blocked and not blocked.accepted and blocked.reason == "conditions_not_satisfied"
    lookup = execute("search_handbook", {"query": "gaussian"}, ctx).evidence
    assert lookup and lookup.check == "lookup" and lookup.accepted and lookup.reason == "lookup"
    none = execute("search_handbook", {"query": "zzzqqqxxx"}, ctx)
    assert none.status == "no_results" and none.evidence and not none.evidence.accepted
    refused = execute("simplify", {}, ctx)
    assert refused.arguments_valid is False and refused.evidence and not refused.evidence.accepted
    assert refused.error_category == "invalid_arguments"
    assert execute("nope", {}, ctx).error_category == "unknown_tool"


def test_an_unsupported_derivative_is_reported_as_such_in_the_trace(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("differentiate", {"latex": "|z|", "variables": [{"name": "z"}]}),
            say("It has no complex derivative."),
        ]
    )
    step = final(play(llm, ctx))["trace"][0]
    assert step["status"] == "unsupported" and step["error_category"] == "unsupported"
    assert step["evidence"]["accepted"] is False and step["evidence"]["check"] == "none"


# ---------------------------------------------------------------------------- assumptions
def test_a_call_that_drops_a_declared_assumption_is_flagged(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\sqrt{x^2}"}), say("Done.")])
    msg = final(play(llm, ctx, prior_assumptions={"x": ["positive"], "y": ["real"]}))
    assert msg["trace"][0]["assumptions_dropped"] == ["x"]  # y is not in this formula
    kept = ReplayLLM(
        [
            call("simplify", {"latex": r"\sqrt{x^2}", "assumptions": {"x": ["positive"]}}),
            say("Done."),
        ]
    )
    ok = final(play(kept, ctx, prior_assumptions={"x": ["positive"]}))
    assert ok["trace"][0]["assumptions_dropped"] == []


def test_assumptions_declared_earlier_in_the_turn_count(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("simplify", {"latex": r"\sqrt{x^2}", "assumptions": {"x": ["positive"]}}),
            call("simplify", {"latex": r"\sqrt{x^4}"}),
            say("Done."),
        ]
    )
    msg = final(play(llm, ctx))
    assert msg["trace"][0]["assumptions_dropped"] == [] and msg["trace"][1][
        "assumptions_dropped"
    ] == ["x"]


# ----------------------------------------------------------------------- claim check status
def test_a_failed_claim_check_is_recorded_not_hidden(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any) -> Any:
        raise RuntimeError("secret formula text")

    monkeypatch.setattr(ctx.engine, "check_claims", boom)
    msg = final(play(ReplayLLM([say(r"Surely $(x+1)^2 = x^2 + 1$.")]), ctx))
    assert msg["debug"]["claim_check"] == "error" and msg["debug"]["claims"] == []
    assert "secret" not in str(msg["debug"])
    assert segments(msg)[1]["status"] == "unchecked"


def test_nothing_to_check_is_not_a_failure(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say("No formulas here.")]), ctx))
    assert msg["debug"]["claim_check"] == "none"
    ok = final(play(ReplayLLM([say(r"Surely $(x+1)^2 = x^2 + 1$.")]), ctx))
    assert ok["debug"]["claim_check"] == "ok" and ok["debug"]["claims"]


# ------------------------------------------------------------------------ model usage
def test_token_usage_and_finish_reason_are_recorded_when_the_host_reports_them(
    ctx: ToolContext,
) -> None:
    reply = [
        Chunk(
            text="Hello.", usage=Usage(prompt_tokens=120, completion_tokens=7, finish_reason="stop")
        )
    ]
    msg = final(play(ReplayLLM([reply]), ctx))
    c = msg["debug"]["llm_calls"][0]
    assert (c["prompt_tokens"], c["completion_tokens"], c["finish_reason"]) == (120, 7, "stop")
    assert c["first_token_ms"] is not None
    done = msg["debug"]["events"][-1]
    assert done["tokens_in"] == 120 and done["tokens_out"] == 7


def test_missing_usage_stays_missing(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say("Hello.")]), ctx))
    c = msg["debug"]["llm_calls"][0]
    assert c["prompt_tokens"] is None and c["completion_tokens"] is None
    assert msg["debug"]["events"][-1]["tokens_in"] is None


# ------------------------------------------------------------------------ resource limits
def test_a_resource_limit_in_the_sandbox_gets_a_specific_category() -> None:
    tiny = ToolContext(
        engine=Engine(Limits(timeout_seconds=0.001, max_concurrency=1)), kb=KnowledgeBase.load()
    )
    msg = final(play(ReplayLLM([call("simplify", SIMPLIFY), say("It timed out.")]), tiny))
    step = msg["trace"][0]
    assert step["status"] == "resource_limit"
    assert step["error_category"] in {"timeout", "sandbox_killed", "busy"}
    assert step["engine_ms"] is not None
    verification = [e for e in msg["debug"]["events"] if e["event"] == "verification.completed"]
    assert verification and verification[0]["accepted"] is False
    assert verification[0]["reason"] == "resource_limit"


# ----------------------------------------------------------------- who chose the numbers of a run
RUN = {
    "equations": ["y'' + y = 0"],
    "independent": "t",
    "conditions": ["y(0) = 1", "y'(0) = 0"],
    "t_end": 3,
}


def test_a_user_who_says_you_choose_gets_a_labelled_run(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("ode_solve_numerical", RUN), say("Done.")])
    msg = final(play(llm, ctx, text="Solve it numerically, just choose something reasonable"))
    card = cards(msg)[0]
    assert card["data"]["values_chosen_by"] == "assistant_delegated"
    assert ctx.user_numbers is None and ctx.numbers_delegated is False  # not left on the context


def test_the_same_run_without_a_hand_over_is_labelled_as_the_assistants(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("ode_solve_numerical", RUN), say("Done.")])
    msg = final(play(llm, ctx, text="Solve y'' + y = 0 numerically"))
    data = cards(msg)[0]["data"]
    assert data["values_chosen_by"] == "assistant"
    assert "t_end = 3" in data["assistant_values"]


def test_numbers_in_the_users_message_are_theirs(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("ode_solve_numerical", RUN), say("Done.")])
    text = "Solve y'' + y = 0 numerically with y(0) = 1, y'(0) = 0 up to t = 3"
    assert cards(final(play(llm, ctx, text=text)))[0]["data"]["values_chosen_by"] == "user"


# --------------------------------------------------------------------- leaked reasoning, length limit
def _length_cut(text: str) -> list[Chunk]:
    return [Chunk(text=text), Chunk(usage=Usage(completion_tokens=1200, finish_reason="length"))]


def test_leaked_reasoning_is_not_shown_streamed_or_stored(ctx: ToolContext) -> None:
    leak = "thought\nWait, I should call simplify first.\n<channel|>It is $x + 1$."
    llm = ReplayLLM([call("simplify", SIMPLIFY), [Chunk(text=leak)]])
    events = play(llm, ctx)
    streamed = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    msg = final(events)
    assert "thought" not in streamed and "channel" not in streamed and "Wait" not in streamed
    assert "thought" not in msg["text"] and "Wait" not in msg["text"]
    assert "$x + 1$" in msg["text"] and msg["stop_reason"] == "completed"


def test_a_call_that_ends_inside_leaked_reasoning_is_an_output_limit_not_a_completed_answer(
    ctx: ToolContext,
) -> None:
    cut = _length_cut("thought\nI should now substitute r_0 into the derivative. Wait, rule 1 says")
    llm = ReplayLLM([call("simplify", SIMPLIFY), cut])
    msg = final(play(llm, ctx))
    assert msg["stop_reason"] == "output_limit" and msg["truncated"] is True
    assert "length limit" in msg["text"] and "substitute r_0" not in msg["text"]
    assert msg["debug"]["llm_calls"][-1]["finish_reason"] == "length"


def test_a_reply_cut_off_by_the_length_limit_keeps_what_arrived_and_says_so(
    ctx: ToolContext,
) -> None:
    llm = ReplayLLM([_length_cut("The first three steps are clear and the fourth is")])
    msg = final(play(llm, ctx))
    assert msg["stop_reason"] == "output_limit"
    assert msg["text"].startswith("The first three steps are clear")
    assert "length limit" in msg["text"]


def test_a_length_limit_with_a_tool_call_is_not_an_output_limit(ctx: ToolContext) -> None:
    first = [
        Chunk(text="Let me check. "),
        Chunk(tool_calls=[ToolCall("simplify", SIMPLIFY)]),
        Chunk(usage=Usage(finish_reason="length")),
    ]
    msg = final(play(ReplayLLM([first, say("It is $x + 1$.")]), ctx))
    assert msg["stop_reason"] == "completed"


def test_a_handbook_search_for_something_it_does_not_cover_says_so(ctx: ToolContext) -> None:
    out = execute("search_handbook", {"query": "flowering of orchids"}, ctx)
    assert out.status == "no_results" and out.card.data["entries"] == []
    assert "may simply not cover it" in out.for_model and out.known_latex == []
    # a query that the handbook does cover still returns its entries
    found = execute("search_handbook", {"query": "Euler Lagrange equations"}, ctx)
    assert found.status == "ok" and "method.mech.euler_lagrange" in found.for_model


# ------------------------------------------- issue 137: the whole four-turn chat, turn 4 replayed
# The earlier turns are the stored text of the reported conversation. The last user message names `l1`,
# a rod length: the replayed model then does what the trace shows (both angles small, a Taylor call
# with a list of variables, then one series per angle) at the deployed limit of six steps.
CHAT_137 = [
    {"role": "user", "content": "Whats the lagrangian for a double pendulum"},
    {"role": "assistant", "content": f"The Lagrangian is $$L = {DOUBLE_PENDULUM}$$ (1)"},
    {"role": "user", "content": "What are the symmetries of Equation (1)"},
    {"role": "assistant", "content": "L has no explicit time dependence: the energy is conserved."},
    {"role": "user", "content": "Are there any hidden symmetries?"},
    {"role": "assistant", "content": "None was found within the families searched."},
    {
        "role": "user",
        "content": "Can we approximate system if the l1 is moving as a small angle thing",
    },
]


def play_chat(llm: Any, ctx: ToolContext, limits: AgentLimits) -> dict[str, Any]:
    async def go() -> list[dict[str, Any]]:
        return [e async for e in run_agent(llm, CHAT_137, ctx, limits)]

    return final(asyncio.run(go()))


def test_issue_137_chat_turn_four_has_no_false_success_and_ends_with_the_scoped_summary(
    ctx: ToolContext,
) -> None:
    summary = (
        "Verified: the Taylor series of $L$ in $\\theta_1$ alone, and separately in $\\theta_2$. "
        "Not established: a joint expansion; only the first rod was asked to be small."
    )
    llm = ReplayLLM([*ISSUE_137_CALLS, say(summary)])
    msg = play_chat(llm, ctx, SIX_STEPS)
    trace = msg["trace"]
    tools = [t["name"] for t in trace]
    assert tools == ["expand_motion"] * 2 + ["approximation"] * 2 + ["series"] * 2
    # the stored conversation reached the model, with the user's last message
    assert any("l1 is moving" in str(m.get("content")) for m in llm.seen[0])
    # the first expansion is a definite outcome (ok within the test budget, resource_limit at 10 s in the
    # trace) and the identical retry is not run again
    assert trace[0]["status"] in {"ok", "resource_limit"} and trace[0]["repeated"] is False
    assert trace[1]["repeated"] is True
    # a `variables`-only Taylor call is refused with its typed reason: no ok result, no result id
    assert trace[3]["status"] == "conditions_not_satisfied" and trace[3]["result_id"] is None
    assert "fields_not_for_method" in trace[3]["for_model"]
    # the univariate calls that were asked for are the ones that succeeded
    assert [trace[2]["status"], trace[4]["status"], trace[5]["status"]] == ["ok"] * 3
    # cut at the step limit, yet the model's scoped summary comes before the stop sentence
    assert msg["stop_reason"] == "step_limit" and len(llm.seen) == 7 and llm.tools_seen[-1] == []
    text = msg["text"]
    sentence = STOP_SENTENCES[StopReason.STEP_LIMIT]
    assert summary in text and text.index(summary) < text.index(sentence)


def test_issue_137_chat_turn_four_when_the_model_says_nothing_the_server_closes_it(
    ctx: ToolContext,
) -> None:
    msg = play_chat(ReplayLLM([*ISSUE_137_CALLS]), ctx, SIX_STEPS)
    assert msg["stop_reason"] == "step_limit"
    assert (
        msg["text"].strip() != STOP_SENTENCES[StopReason.STEP_LIMIT]
    )  # not only the generic sentence
    assert "What was established" in msg["text"]
    assert "I did not get to combine these" in msg["text"]


def test_issue_137_chat_expand_motion_at_a_short_limit_is_a_resource_limit_not_repeated() -> None:
    """The reported first call at a limit it cannot meet: `resource_limit`, the identical retry is
    skipped, and the turn still says that nothing was established."""
    short = ToolContext(
        engine=Engine(Limits(timeout_seconds=0.5, max_concurrency=2)), kb=KnowledgeBase.load()
    )
    llm = ReplayLLM([call("expand_motion", EXPAND), call("expand_motion", EXPAND)])
    msg = play_chat(llm, short, AgentLimits(max_steps=2, retry_delay_seconds=0))
    trace = msg["trace"]
    assert trace[0]["status"] == "resource_limit" and trace[1]["repeated"] is True
    assert "No verified result was established" in msg["text"]
    assert "stopped at the time or resource limit" in msg["text"]


def test_single_stated_theorem_search_identifies_the_derivation_card(ctx: ToolContext) -> None:
    result = execute(
        "search_handbook", {"query": "Gauss Markov theorem ordinary least squares BLUE"}, ctx
    )
    assert "call get_entry with id prob.gauss_markov_blue" in result.for_model
