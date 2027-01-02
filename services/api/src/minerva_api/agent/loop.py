"""The agent loop: model <-> tools, with limits, tracing and honest stopping, streaming events as it goes.

The model only plans, asks and explains. Every turn is bounded (steps, tool calls, seconds), every stop
has a reason, and every step is recorded as a content-free trace event (see tracing.py). What the loop
refuses to do: re-run a call that already ran, keep calling tools that cannot help, retry a mathematical
result into a different answer, or show a formula as verified without engine evidence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

from fastapi.concurrency import run_in_threadpool
from minerva_engine import (
    ClaimEvidence,
    OperationEvidence,
    PointEvidence,
    SeriesEvidence,
    trace_scope,
)
from minerva_engine.notation.models import Normalization
from minerva_engine.parameter_bounds import read_bound
from minerva_engine.sandbox import cancel_event
from minerva_knowledge.problems import disclosure_markers

from ..logging import error_fields
from . import second_look
from .arguments import repair_arguments
from .budget import (
    CHARS_PER_TOKEN,
    THINKING_WEIGHT,
    estimate_tokens,
    fit_history_shortening,
    fit_request,
    message_chars,
    request_chars,
    without_notice_reasoning,
)
from .card_equations import result_formula, result_restrictions
from .choice import asks_for_the_closed_form, delegation_active, names_a_method, numbers_in
from .constrained import MAX_PER_TURN as MAX_CONSTRAINED_PER_TURN
from .constrained import parse_arguments, recoverable_name, schema_of
from .constrained import with_notice as constrained_messages
from .decay_route import decay_clarification, decay_close
from .declarations import declared_in_reply, typed_scalar_names
from .diagnosis import diagnose
from .equations import EquationTable, number_blocks, strip_equation_tags
from .events import (
    AssistantMessage,
    Block,
    Card,
    ClaimDebug,
    LLMCallDebug,
    Segment,
    TraceStep,
    TurnDebug,
)
from .evidence import measured_verify_ms
from .field_followup import is_card_restatement
from .handbook_guard import HANDBOOK_TOOLS, handbook_text, handbook_withheld
from .llm import LLMClient, LLMError, ToolCall, Usage
from .mathinput import MATH_FIELDS, prepare_arguments
from .normal_cdf import read_normal_cdf
from .params import EffectiveParams
from .pion_route import pion_close
from .problem_scope import explicit_conversion, formulation_issue
from .prompts import LOAD_TOOLS_NOTICE, SYSTEM_PROMPT
from .reasoning import (
    ReasoningGate,
    clean_reply,
    without_loops,
    without_said_again,
    without_tool_talk,
    working_so_far,
)
from .recovery import (
    BUDGET_EXHAUSTED,
    BUDGETED,
    EQUIVALENT_FAILED,
    FailureClass,
    canonical_key,
    classify,
    failure_signature,
    rerun_arguments,
    rerun_summary,
)
from .refs import (
    ResultStore,
    inherited_note,
    quote_reason,
    unverified_note,
)
from .routing import Route, RouteContext, plan_route
from .scope import (
    HELD_BACK,
    HELD_BACK_STATEMENT,
    HINT_ONLY_NOTE,
    REWRITE_NOTICE,
    VERIFY_NOTE,
    ExplorationState,
    asks_hint_only,
    verify_note_due,
    violated_markers,
    with_turn_calls,
)
from .segments import formula_spans, leave_out_formulas, mark_formulas, normalize, split_segments
from .selected_product import selected_product
from .statmech_route import bounded_statmech_close
from .tools import (
    NEEDS_CHOICE,
    ODE_SOLVERS,
    TOOLS,
    ToolContext,
    ToolOutput,
    _error,
    check_arguments,
    execute,
    known_formulas,
    quoted_formulas,
    reference_refusal,
    schemas,
)
from .toolsets import (
    HISTORY_SHARE,
    LOAD_TOOLS,
    TURN_SHARE,
    conversation_groups,
    group_causes,
    group_of,
    grow,
    make_room,
    prompt_for,
    requested_groups,
    resolve_tool_name,
    tool_names,
)
from .tracing import (
    AgentCompleted,
    AgentRetry,
    AgentRouted,
    AgentStarted,
    AgentStopped,
    DisclosureHeld,
    ErrorCategory,
    LLMRequest,
    LLMResponse,
    OutcomeKind,
    RetryReason,
    RouteReason,
    Sink,
    StopReason,
    ToolCompleted,
    ToolDeclined,
    ToolFailed,
    ToolStarted,
    Tracer,
    VerificationCompleted,
    activate,
    category_for,
    deactivate,
    outcome_kind,
    tool_status,
)
from .two_replies import COMPARE_SECONDS, answer_twice
from .vector_summary import (
    bounded_cross_check,
    electric_divergence_result,
    electric_divergence_summary,
    referenced_electric_field,
)
from .verification_claims import (
    NOTE_LABEL,
    replacement_note,
    stated_inputs,
    unbacked_claims,
    unchecked_claimed_formulas,
    unchecked_note,
    unchecked_replacements,
    uncompared_claims,
    uncompared_gamma_verdicts,
    without_copied_note,
)


@dataclass
class AgentLimits:
    max_steps: int = 6
    max_seconds: float = 180.0
    max_tool_calls: int = 12  # across the whole turn, whatever the steps
    retry_delay_seconds: float = 0.5  # before the one retry of a model call that failed outright
    # Failures in a row of one tool before it is not run again this turn.
    max_failures_per_tool: int = 3
    # Answers in a row of one tool that establish nothing new (`unchanged`, `unsupported`, an empty
    # handbook search ...) before it is not run again this turn: they are honest answers, so they never
    # end the turn, but a model that keeps asking spends its steps instead of writing the answer.
    max_dead_ends_per_tool: int = 2
    # One model call may reason (thinking on) for at most this long before anything visible or a tool call
    # arrives; then the call is stopped and asked again (see `retry_thinking_seconds`). In the 50-problem tutor QA run
    # (2026-12-07) every call that thought for more than 233 s wrote nothing, and 11 turns lost their whole
    # 420 s to one such call; productive calls finished in under 180 s at the 95th percentile. None: no cap.
    max_thinking_seconds: float | None = 180.0
    # After one call was cut by that cap, the turn keeps thinking, but each later call (the re-ask first) may
    # reason for at most this long. A second cut in the turn switches thinking off for the rest of it. In the
    # rerun of the 50-problem tutor QA (2026-12-07) a first cut switched thinking off for the whole turn: 157
    # calls answered without reasoning, and sessions with such calls were judged `wrong_math` 15 times in 24
    # (3 in 26 without). None: the first cut switches thinking off, as before.
    retry_thinking_seconds: float | None = 90.0
    # A turn cut at the time limit gets one last call without tools or thinking, bounded by this many extra
    # seconds, to answer from what it has (it used to end with no answer, or with the server's fixed summary).
    # In the QA after PR 312 (2026-12-14) a busy host took 77 s to the first token of a call without thinking on a
    # ~20k-token prompt, so 45 s gave both time-limited turns the fixed summary.
    wrap_up_grace_seconds: float = 90.0
    # A new model call is not started with less than this left (and only in a turn of at least four times as
    # long): it could not finish, so the turn goes straight to the closing call with the time that is left plus
    # the grace above. In the QA after PR 311 (2026-12-14) five turns ran into the limit in a model call and ended
    # with the fixed summary; a student's request for a hint went unanswered. The reserve also grows to the length
    # of the turn's last model call (at most a quarter of the turn): after PR 312 a call started with 73 s left,
    # after calls of 77 s and 90 s, and ran into the limit.
    wrap_up_reserve_seconds: float = 90.0
    # Before a reply that states mathematics is shown, the model reads its draft once more with what the
    # server found in it (`second_look.py`). Off here; the chat route switches it on (`agent_second_look`).
    second_look: bool = False
    # A model call cut while it was still reasoning is asked again with the end of that reasoning, to go on from
    # it instead of starting over (`_reasoning_so_far`). Never shown, never checked, dropped with the turn.
    keep_reasoning: bool = False
    # The second look first reads the question again without the draft and the tool results, and compares
    # (`second_look.SETUP_REQUEST`): most wrong answers start from a wrong setup, which a re-read of the
    # same draft rarely notices.
    setup_check: bool = False
    # The second look also asks for a conditional answer when a draft only asks the user back after a tool
    # refused for a missing premise (`second_look.asks_back`).
    answer_conditionally: bool = False
    # The turn runs twice and one more model call picks the better reply (`two_replies.py`). Each attempt has the
    # limits above to itself, so a turn takes two to three times as long.
    answer_twice: bool = False
    # The counts above (steps, tool calls, repeated or unproductive calls) are there to bound the time a turn
    # takes. While at least a third of `max_seconds` is left, a turn may use up to twice as many steps and tool
    # calls, and a count that would still end it asks the model for its answer, with thinking and the second
    # look, instead of the short closing call. `max_seconds` is unchanged and still ends the turn.
    use_time_left: bool = False
    # A turn that ends without an answer (time, steps or repeated calls) gets a closing call that may reason, with the
    # whole work of the turn and its own time (`FULL_ENDING_SECONDS`), instead of a rushed one without thinking. That
    # one stays as the fallback. Only for a client that thinks; the time is added to the turn's own.
    full_ending: bool = False

    @property
    def longest_seconds(self) -> float:
        """The longest a whole turn may take, closing calls included."""
        # The closing's claim check and the reply's may each start at the deadline.
        one = self.max_seconds + self.wrap_up_grace_seconds + 2 * CLAIM_CHECK_MIN_SECONDS
        if self.full_ending:
            one += FULL_ENDING_SECONDS
        return 2 * one + COMPARE_SECONDS if self.answer_twice else one


@dataclass
class TurnSnapshot:
    """What a turn had FINISHED when it was last updated, for a reply the client abandons (A-006).

    The loop calls `record` once per tool step that ended with a card, just before the card is sent, so a
    card the client received always has its trace step, result id and events here. A call that is still
    running, or that failed before it produced a card, is never in it, so it can never become a result.
    The values are copies: the loop goes on changing its own.
    """

    trace: list[TraceStep] = field(default_factory=list)
    result_ids: dict[str, str] = field(default_factory=dict)
    debug: TurnDebug | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    events_dropped: int = 0
    # The finished reply the model is taking a second look at (`second_look.py`), which the client has not
    # received. The loop keeps it only here, and clears it just before it shows the draft or what replaces it.
    draft: str | None = None

    def record(
        self,
        trace: Sequence[TraceStep],
        result_ids: Mapping[str, str],
        debug: TurnDebug,
        tracer: Tracer,
    ) -> None:
        self.trace = [t.model_copy(deep=True) for t in trace]
        self.result_ids = dict(result_ids)
        self.debug = debug.model_copy(deep=True)
        # The loop sets this only when the turn ends; a stopped reply is stored from here, so count it now
        # from the same steps the snapshot holds.
        self.debug.routed_calls = sum(1 for t in self.trace if t.routed)
        self.events = list(tracer.events)
        self.events_dropped = tracer.dropped


@dataclass
class TurnInfo:
    """Facts about the request that the loop cannot know itself, copied into the debug record."""

    request_id: str = ""
    mode: str = ""
    api_version: str = ""
    trace_id: str = ""  # one per agent request; generated here when the caller has none
    sink: Sink | None = None  # where trace events go as they happen (the server log); may be None
    # Run a tool without asking the model when the request leaves no doubt which (see routing.py). Off by
    # default so scripted tests see only what they scripted; the chat route turns it on from settings.
    routing: bool = False
    # What the turn had finished so far (see `TurnSnapshot`); read by the chat route if the client leaves.
    snapshot: TurnSnapshot = field(default_factory=lambda: TurnSnapshot())
    # Evaluation only: given the request of the short closing call from the same state, just before a full ending
    # (`AgentLimits.full_ending`), so that the two can be compared on one turn. Never set by the chat route.
    on_full_ending: Callable[[list[dict[str, Any]]], None] | None = None


# What the user reads when a turn ends for a reason other than a finished answer. Fixed text: it names
# the cause and never repeats anything the user or the model wrote.
STOP_SENTENCES: dict[StopReason, str] = {
    StopReason.STEP_LIMIT: "I stopped here because I reached the step limit for one answer.",
    StopReason.TOOL_CALL_LIMIT: "I stopped here because I reached the limit on tool calls for one answer.",
    StopReason.TIME_LIMIT: "I stopped here because I reached the time limit for one answer.",
    StopReason.REPEATED_CALLS: "I stopped here because further tool calls were not producing new results.",
    StopReason.OUTPUT_LIMIT: (
        "I stopped here because my reply reached the model's length limit before it was finished. "
        "Ask me to continue, or to answer more briefly."
    ),
    StopReason.MODEL_ERROR: "I stopped here because the model host stopped answering.",
    StopReason.MALFORMED_OUTPUT: "I stopped here because the model's tool calls could not be used.",
    StopReason.INTERNAL_ERROR: "I stopped here because of an internal error.",
}
REPEAT_MESSAGE = (
    "error: this exact call already ran in this turn; its result is above. Do not repeat it: answer the "
    "user now with that result, and say what could not be established."
)
REPEAT_INVALID_MESSAGE = (
    "These are the same arguments as the call above, which was refused before anything ran: change "
    "the arguments as described, or tell the user what could not be established."
)
CAP_MESSAGE = "error: not run, the limit on tool calls or time for one answer was reached"
NOTICE_PREFIX = "[notice from Minerva, not from the user] "
TEXT_TOOL_NOTICE = (
    NOTICE_PREFIX + "Your last message wrote a tool call as text. Call the tool through the tool "
    "interface, or answer in words."
)
EMPTY_REPLY_NOTICE = (
    NOTICE_PREFIX
    + "Your last message was empty. Call the next tool through the tool interface, or "
    "answer the user in words."
)
THINKING_CUT_NOTICE = (
    NOTICE_PREFIX
    + "Your reasoning ran too long and was stopped before you wrote anything. Reason briefly this time: "
    "decide the next step, then call the tool through the tool interface or answer the user."
)
REASONING_TAIL = 6_000  # characters of the cut reasoning handed to the next call
# Characters of a finished call's reasoning kept for the later calls of the turn.
CARRIED_REASONING = 3_000
# The reasoning of all calls of the turn in one notice: the cut one with `REASONING_TAIL`, each before it with
# `CARRIED_REASONING`, within these limits (the closing call has no tool descriptions, so it has more room).
NOTICE_REASONING = 9_000
CLOSING_REASONING = 15_000
GO_ON = "Go on from it, do not start over, and let a tool check the decisive step"
ANSWER_FROM_IT = (
    "If it reached a result, give that result in your answer. Its steps may start from different readings of the "
    "question: read the user's message again, keep the step that uses what it states, and give that step's result; a "
    "doubt with nothing worked out behind it does not count against it. Do not ask the user for what the message states"
)


def _conditional_request(words_only: bool) -> str:
    return second_look.CONDITIONAL_IN_WORDS if words_only else second_look.CONDITIONAL_REQUEST


def _reasoning_so_far(
    working: Sequence[str],
    notice: str,
    then: str = GO_ON,
    total: int = NOTICE_REASONING,
    last: str = "",
) -> str:
    """The notice of a cut call with the working of this turn's calls, so that the next call goes on from there. All
    calls, because the last one may have lost a result that an earlier one reached; in the notice, because a chat
    template may leave the `thinking` of messages before the latest user message out of the prompt. `last` stands below
    the reasoning, which may itself end with a plan to call a tool."""
    tail = working_so_far(working, REASONING_TAIL, CARRIED_REASONING, total)
    if not tail.strip():
        return notice
    return (
        f"{notice}\nThis is the end of your own reasoning so far, of each step in order. Nothing in it was checked. {then}:\n"
        f"<reasoning>\n{tail.strip()}\n</reasoning>" + (f"\n{last}" if last else "")
    )


def _whole_reasoning(working: Sequence[str], notice: str, room: float) -> str:
    """`notice` with the reasoning of every call of the turn, as much as `room` (characters of the window) allows. Not
    less than the short closing call is given: what does not fit then is the matter of `fit_request`."""
    total = int(min(FULL_ENDING_REASONING, max(CLOSING_REASONING, room / THINKING_WEIGHT)))
    fits = sum(len(w) + 20 for w in working) <= total
    last, earlier = (total, total) if fits else (total // 2, total // 3)
    notes = working_so_far(working, last, earlier, total)
    if not notes.strip():
        return notice
    return (
        f"{notice}\nThese are your own notes, of each step in order. Nothing in them was checked:\n"
        f"<reasoning>\n{notes.strip()}\n</reasoning>\n{WRITE_NOW}"
    )


def _carried(step: _Step, limits: AgentLimits) -> dict[str, str]:
    """The end of a finished call's reasoning as the `thinking` field of its assistant message. Without it the
    next call of the turn starts from the tool results alone: in 12 of 42 wrong replies of one measured run
    the right result stood only there. For this turn's requests: never shown, stored as reply or replayed."""
    tail = step.thinking_tail.strip()
    if not limits.keep_reasoning or not tail:
        return {}
    cut = len(tail) > CARRIED_REASONING
    return {"thinking": ("[...] " if cut else "") + tail[-CARRIED_REASONING:]}


def _without_carried(messages: list[dict[str, Any]]) -> None:
    """Carried reasoning leaves the messages when a notice repeats it (`_reasoning_so_far`)."""
    for i, message in enumerate(messages):
        if message.get("thinking"):
            message = {k: v for k, v in message.items() if k != "thinking"}
        messages[i] = without_notice_reasoning(message)


THINKING_EXHAUSTED_NOTICE = (
    NOTICE_PREFIX
    + "Your reasoning used the whole reply, or ran too long, and no answer was written. Do not reason at length again: "
    "call the next tool through the tool interface, or answer the user now, briefly, from what you have. "
    "If your reasoning reached a result, state it and say that no tool checked it."
)
WRAP_UP_NOTICE = (
    NOTICE_PREFIX
    + "Stop calling tools. Answer the user's question now, every part of it, result first, from the tool results "
    "above and your own working so far. Say once which steps a tool verified. Give a result that only your own "
    "working reached too, and say that no tool checked it; if there is none, say what remains to be done. Call "
    "a statement of the user wrong only if a tool result or a complete step of your working shows it. Do not "
    "recount the calls you made."
)
# Added after WRAP_UP_NOTICE when the time limit ended the turn: an equation no tool checked is kept in the
# closing but marked (`CLOSING_UNCHECKED_MARK`), so words and the checked results are preferred, and a hint
# the user asked for must come in words (QA after PR 311: a student's request for a hint ended with the fixed
# summary).
# The last line of a closing request: the working above it may end with the plan of a tool call, and a model that
# follows the plan writes nothing (QA chat b02: 36 tokens of a call, and the answer was lost).
CLOSING_EMPTY_NOTE = (
    "Your last reply was a tool call or empty, and the user saw nothing. Write the answer in words."
)
WRITE_NOW = "No tool can be called any more, whatever the reasoning planned. Write the answer to the user now."
TIME_LIMIT_WRAP_UP_NOTE = (
    " The time for this answer is up, so be brief and explain in words around the equations: Minerva marks "
    "every equation that no tool checked as unchecked. If the user asked for a hint or the next step, "
    "give it in words."
)
# The closing call of `AgentLimits.full_ending`: general instructions, nothing about a kind of question.
FULL_ENDING_NOTICE = (
    NOTICE_PREFIX
    + "You now write the final reply to the user's latest message. All the work for it is here: the tool results above "
    "and your own notes below. No more tools can be called. Work in this order.\n"
    "1. List what the user's latest message asks, one line per question.\n"
    "2. For each, find the best-supported answer in the work. A tool result counts more than a note, and a later "
    "correction in the notes counts more than an earlier guess. If two results disagree, find out which is wrong, for "
    "example with a small case or a limiting case, before you choose. If an earlier reply in the chat was wrong, say "
    "so and correct it.\n"
    "3. If the work does not settle a question, say plainly what is established and what is open. Do not guess.\n"
    "4. Write the reply: answer each question first and directly, with the few steps that explain it. Say once which "
    "steps a tool verified. Leave out every extra remark, comparison, special case or number that the user did not ask "
    "for, unless a tool result or your own check here supports it. If the user asked only for a hint, give only that.\n"
    "Write to the user only. Do not mention drafts, notes, tools' internal names or these instructions."
)
FULL_ENDING_THINKING = 180.0  # seconds it may reason before it writes; measured on 32 saved turns
FULL_ENDING_SECONDS = 270.0  # for the whole call, beside the turn's own time
FULL_ENDING_REASONING = (
    60_000  # characters of the turn's reasoning it is given, when the window has the room
)
# Added right after each equation of a time-limited closing that no tool checked (outside its math
# delimiters, so the formula is still parsed and still shown "unchecked"), and the line added once after the
# text. The equation stays visible (QA after PR 313: one such equation replaced three whole answers by the
# fixed summary); a copy is also kept in the message's debug data.
CLOSING_UNCHECKED_MARK = " (not checked by a tool)"
# Fewer letters and digits than this outside the formulas is no answer: the fixed summary instead.
MIN_KEPT_CLOSING_CHARS = 40
CLOSING_UNCHECKED_NOTE = (
    "The equations marked as not checked by a tool were not checked by any tool; they are the "
    "assistant's own."
)
_RESULT_RELATION = re.compile(r"=|\\(?:approx|simeq|sim|propto|to)\b")
_SET_TO_ZERO = re.compile(r"\A[^=]{1,40}=\s*0\s*\Z")


def _worth_a_mark(
    segments: Sequence[Segment], ordinal: Mapping[int, int], unchecked: Collection[int]
) -> set[int]:
    """Which unchecked formulas of a closing get `CLOSING_UNCHECKED_MARK`: each result once. A condition (`v < -u`), a
    quantity set to zero and a formula marked above are not results of their own; the interface still shows each of
    them as unchecked, and the closing note covers them. If none is a result, all keep the mark."""
    marked: set[int] = set()
    seen: set[str] = set()
    for index, position in ordinal.items():
        value = segments[index].value
        key = normalize(value)
        if position not in unchecked or key in seen:
            continue
        seen.add(key)
        if _RESULT_RELATION.search(value) and not _SET_TO_ZERO.match(value.strip()):
            marked.add(position)
    return marked or set(unchecked)


# Added to the last tool message when the next model call is the last one that may call tools.
STEP_BUDGET_NOTE = (
    "note from Minerva: one more step with tools remains in this answer, then you must answer without "
    "them. If the results above are enough, answer the user now."
)
# Instead of that closing call when a count ended the tool calls and the turn has time left
# (`AgentLimits.use_time_left`): a full answer, so the model may finish the working itself.
ANSWER_NOW_NOTICE = (
    NOTICE_PREFIX
    + "No more tool calls in this answer. Answer the user's whole question now. Use the tool results above, "
    "and finish by your own working what they do not cover, step by step. Say which results a tool verified "
    "and which steps are your own working that no tool checked."
)
# Stops after which the model gets one last call without tools to say what was established. A turn
# that used every step on tool calls otherwise ends with the stop sentence alone (issue 137).
WRAP_UP_STOPS = frozenset(
    {StopReason.REPEATED_CALLS, StopReason.STEP_LIMIT, StopReason.TOOL_CALL_LIMIT}
)
# Stops after which the server says what the tool calls established when the model did not (no
# time for the last call, or it failed, was empty or wrote a tool call as text).
CLOSING_STOPS = WRAP_UP_STOPS | {StopReason.TIME_LIMIT}
# Why a calculation gave no verified result, in fixed words, by the tool's own status.
CLOSING_REASONS = {
    "resource_limit": "stopped at the time or resource limit",
    "unsupported": "not supported",
    "conditions_not_satisfied": "its conditions were not established",
    "not_verified": "a result was found but not verified, so it is not shown",
    "parse_error": "the input could not be read",
    "unchanged": "no other verified form was found",
    "no_results": "no matching entry was found",
}
CLOSING_OTHER = "it did not finish"


def closing_summary(trace: Sequence[TraceStep]) -> str:
    """What this turn's tool calls established, in fixed words built from counts and statuses.

    Written by the server when the turn was cut short and the model said nothing about its results.
    It holds no formula, no argument and nothing the user or the model wrote, so there is nothing in
    it to verify: the results themselves are in the cards, each with its own checks.
    """
    ran = [t for t in trace if not t.repeated and t.status != "skipped"]
    if not ran:
        return ""
    successful = [
        t.evidence
        for t in ran
        if t.name != "load_tools" and t.status == "ok" and t.evidence and t.evidence.accepted
    ]
    lookups = sum(e.check == "lookup" for e in successful)
    accepted = len(successful) - lookups
    reasons: dict[str, int] = {}
    for t in ran:
        if t.status == "ok":
            continue
        reason = CLOSING_REASONS.get(t.status or "", CLOSING_OTHER)
        reasons[reason] = reasons.get(reason, 0) + 1
    if accepted:
        noun = "calculation" if accepted == 1 else "calculations"
        parts = [
            f"What was established: {accepted} {noun} gave a verified result, shown in the "
            f"{'card' if accepted == 1 else 'cards'} above with {'its' if accepted == 1 else 'their'} checks."
        ]
    else:
        parts = ["No verified result was established in this answer."]
    if lookups:
        noun = "lookup" if lookups == 1 else "lookups"
        parts.append(f"{lookups} {noun} returned reference information.")
    if reasons:
        listed = "; ".join(f"{count} ({reason})" for reason, count in reasons.items())
        parts.append(f"Tool calls without a verified result: {listed}.")
    parts.append("I did not get to combine these into an answer to your question.")
    return " ".join(parts)


MALFORMED_TEXT = {
    "missing_name": "the call had no tool name",
    "arguments_not_json": "the arguments were not valid JSON",
    "arguments_not_object": "the arguments were not a JSON object",
}
# Statuses that are a definite answer from the engine, however unwelcome.
# An empty handbook search is an honest answer too ("the handbook does not cover it"), not a stuck loop.
ANSWER_STATUSES = frozenset(
    {"unchanged", "unsupported", "conditions_not_satisfied", "no_results", "not_requested"}
)
# Answers that establish nothing new for the question: a tool that gives one `max_dead_ends_per_tool` times
# in a row is not run again in this turn (`policy: dead_end`), and the model is told to answer.
DEAD_END_STATUSES = ANSWER_STATUSES
DEAD_END_NOTE = (
    "note from Minerva: {tool} has answered {n} times in a row in this answer without a new result, so it "
    "will not be run again in this answer. Answer the user now with what you have."
)
HANDBOOK_NOT_COVERED_NOTE = (
    "note from Minerva: the handbook does not cover this question. Do not search it again in this "
    "answer: answer from your own knowledge and say once that this part is not from the handbook."
)
DEAD_END_REFUSAL = (
    "error: not run. This tool has already answered several times in a row in this answer without a new "
    "result. Do not call it again: answer the user now with what you have, and say what could not be "
    "established."
)
DROPPED_ASSUMPTIONS_NOTE = (
    "note: {symbols} was declared earlier in this conversation with assumptions, but this call did "
    "not repeat them, so the result holds for general complex symbols. If the earlier assumptions "
    "were meant to apply, call again with them."
)
MAX_UNPRODUCTIVE = 3  # consecutive executed calls that established nothing
MAX_FRUITLESS = 6  # calls since the last result: from here on the count of calls is not extended
LOOK_STEPS = 3  # model calls the second look has at least, whatever the turn used before it
LOOK_CALLS = 4  # tool calls it has at least
ANSWER_CHARS = 300  # text beside a tool call this long that states mathematics is an answer, not an announcement
ALREADY_SHOWN_NOTE = (
    "note from Minerva: the user can already read what you wrote before this call. Do not write it again. Add only "
    "what this result changes or confirms, in one or two sentences, and anything that is still missing. If it shows "
    "a mistake above, say which statement was wrong and give the right one."
)
MAX_REPEATS = 2  # identical calls in one turn before the turn is wrapped up
MIN_WRAP_UP_SECONDS = 3.0
# A model call with thinking on is made only while at least this much of the turn is left; later calls in the
# turn answer without thinking (a thinking call took 70-135 s in the tutor QA benchmark, and one started with
# too little time left was cut by the time limit with nothing written).
THINKING_MIN_SECONDS = 75.0


def prompt_sha() -> str:
    """Short fingerprint of the prompt catalogue: the full system prompt, the tool schemas and the fixed notices
    the loop adds to a conversation. Which version of the text produced a turn; what one call actually sent
    (a subset of tools, the rule blocks loaded so far) is `request_sha`."""
    blob = "\0".join(
        [SYSTEM_PROMPT, LOAD_TOOLS_NOTICE, TEXT_TOOL_NOTICE, WRAP_UP_NOTICE, FULL_ENDING_NOTICE]
    ) + json.dumps(schemas(), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def request_sha(system: str, tools: Sequence[dict[str, Any]]) -> str:
    """Fingerprint of the system prompt and the tool schemas one model call was actually sent."""
    blob = system + "\0" + json.dumps(list(tools), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


_SCHEMA_BY_NAME: dict[str, dict[str, Any]] = {s["function"]["name"]: s for s in schemas()}


def _schemas_for(names: Sequence[str]) -> list[dict[str, Any]]:
    return [_SCHEMA_BY_NAME[n] for n in names if n in _SCHEMA_BY_NAME]


def _events(history: Sequence[dict[str, Any]]) -> list[tuple[str, Any]]:
    """The (user text / tool call) events of a neutral history, for `conversation_groups`."""
    out: list[tuple[str, Any]] = []
    for m in history:
        if m.get("role") == "user":
            out.append(("user", str(m.get("content") or "")))
        for call in m.get("tool_calls") or []:
            out.append(("tool", (str(call.get("name", "")), call.get("arguments", {}))))
    return out


def _latest_user_message(history: Sequence[dict[str, Any]]) -> tuple[str, bool]:
    """The user's current message, and whether it answers a list of ODE methods the assistant just
    offered (an `ode_analyze` call sits between the previous user message and this one)."""
    users = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if not users:
        return "", False
    last = users[-1]
    text = str(history[last].get("content") or "")
    before = history[(users[-2] if len(users) > 1 else 0) : last]
    replying = any(
        m.get("name") == "ode_analyze"
        or any(c.get("name") == "ode_analyze" for c in m.get("tool_calls") or [])
        for m in before
    )
    return text, replying


_RESULT_ID = re.compile(r"\bresult_id=(r\d+)\b")


def latest_result_ids(history: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """Ids of the verified results the assistant's previous turn produced: the tool messages between the
    previous user message and the current one (empty when there is no previous turn)."""
    users = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if len(users) < 2:
        return ()
    ids: list[str] = []
    for message in history[users[-2] + 1 : users[-1]]:
        if message.get("role") == "tool":
            ids += [
                i for i in _RESULT_ID.findall(str(message.get("content") or "")) if i not in ids
            ]
    return tuple(ids)


def previous_calls(history: Sequence[dict[str, Any]]) -> tuple[tuple[str, dict[str, Any]], ...]:
    """The tool calls the assistant's previous turn made (between the previous user message and the current one)."""
    users = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if len(users) < 2:
        return ()
    return tuple(
        (str(c.get("name", "")), dict(c.get("arguments") or {}))
        for message in history[users[-2] + 1 : users[-1]]
        for c in message.get("tool_calls") or []
    )


TOOL_MIN_SECONDS = (
    0.1  # a tool is never started with less than this left: the turn's deadline holds
)


def _ms(since: float) -> int:
    return int((time.monotonic() - since) * 1000)


@dataclass
class _Routed:
    """A call decided by rule (routing.py) that already ran, its result waiting for the loop to record."""

    call: ToolCall
    output: ToolOutput
    reason: RouteReason
    duration_ms: int = (
        0  # what the computation cost, measured where it ran (not when it is recorded)
    )
    sandbox: list[Any] = field(default_factory=list)


async def _run_route(
    route: Any,
    make_ctx: Callable[[tuple[Normalization, ...]], ToolContext],
    store: ResultStore,
    tracer: Tracer,
    debug: TurnDebug,
    remaining: Any,
) -> _Routed | None:
    """Run the routed call like any other: references resolved, shape repaired, transport cleaned, the
    per-call context (declared matrices, numbers) applied. Anything but an outcome the rule accepts drops the
    route, and the model plans the turn as if there had been none (the decision is recorded either way)."""
    call = ToolCall(route.tool, dict(route.arguments))
    started = time.monotonic()
    mark = tracer.sandbox_mark()
    output: ToolOutput | None
    try:
        reason = RouteReason(route.reason)
        resolution = store.resolve(dict(route.arguments))
        if resolution.error:
            raise ValueError("unresolved reference")
        arguments = resolution.arguments
        known_tool = TOOLS.get(route.tool)
        shape_notes: tuple[Normalization, ...] = ()
        if known_tool is not None:
            arguments, shape_notes = repair_arguments(known_tool.args_model, arguments)
        arguments, clean_notes = prepare_arguments(route.tool, arguments)
        arguments, phi_notes = read_normal_cdf(route.tool, arguments, make_ctx(()).user_messages)
        output = await _cancellable(
            max(remaining(), TOOL_MIN_SECONDS),
            run_in_threadpool,
            execute,
            call.name,
            arguments,
            make_ctx((*shape_notes, *clean_notes, *phi_notes)),
        )
    except Exception:
        output = None
    duration = _ms(started)
    sandbox = tracer.sandbox_since(mark)
    if output is None or not output.arguments_valid or output.status not in route.answers:
        tracer.emit(AgentRouted, decision="declined", reason=RouteReason.DECLINED, tool=route.tool)
        debug.routing = {
            "decision": "declined",
            "reason": RouteReason.DECLINED.value,
            "tool": route.tool,
            "duration_ms": duration,
        }
        return None
    tracer.emit(AgentRouted, decision="routed", reason=reason, tool=route.tool)
    debug.routing = {"decision": "routed", "reason": reason.value, "tool": route.tool}
    return _Routed(call, output, reason, duration, sandbox)


def _verified_free_field_close(routed: _Routed | None, trace: Sequence[TraceStep]) -> str:
    """Close scope-complete free-field routes from their emitted card and its engine checks."""
    if routed is None or routed.reason not in (
        RouteReason.FREE_SCALAR_POSITION_KERNEL,
        RouteReason.PHOTON_SCALAR_COMMUTATOR,
    ):
        return ""
    card = routed.output.card
    if (
        card.tool != "free_field_kernel"
        or routed.output.status != "ok"
        or not any(step.id == card.id and step.routed and step.status == "ok" for step in trace)
    ):
        return ""
    if routed.reason is RouteReason.PHOTON_SCALAR_COMMUTATOR:
        return (
            "The checked card gives the photon commutator relative to the scalar commutator. "
            "Inverting the gauge-fixed kinetic tensor fixes its tensor multiplier and sign "
            "in the stated convention."
        )
    rows = {row["label"]: row["latex"] for row in card.data.get("rows", [])}
    if (
        "Position-space distribution (Abel limit, r is spatial radius)" in rows
        and rows.get("Scalar coefficient of delta(t) in the wave equation") == "0"
        and any(
            isinstance(check, str) and "mass-shell multiplier" in check
            for check in card.data.get("checks", [])
        )
    ):
        return (
            "The checked card gives the normalized principal-value distribution and a zero contact term. "
            "The wave operator multiplies the Fourier distribution by a factor that vanishes on the "
            "mass shell, so the scalar anticommutator solves the homogeneous wave equation."
        )
    return (
        "The checked card gives the requested scalar kernel and its wave-equation source "
        "in the stated convention."
    )


async def _cancellable(timeout: float, make: Any, *args: Any) -> Any:
    """Await `make()` for at most `timeout` seconds, and tell the sandbox to stop what the call started.

    A Python thread cannot be cancelled: without this a timed-out call leaves its child process running up to
    the sandbox's own limit, holding one of its few slots. The event is part of the context the worker thread
    copies, so every sandbox call the tool makes sees it; one set after the timeout starts no further child.
    """
    event = threading.Event()
    token = cancel_event.set(event)
    try:
        return await asyncio.wait_for(make(*args), timeout=timeout)
    except (
        BaseException
    ):  # a timeout, a client that left, anything: the work has no reader any more
        event.set()
        raise
    finally:
        cancel_event.reset(token)


def _already_run(output: ToolOutput) -> Any:
    """Stands in for `execute` for the routed call, which ran before the first step."""

    def run(*_args: Any) -> ToolOutput:
        return output

    return run


def _resolve_calls(calls: Sequence[ToolCall]) -> tuple[list[ToolCall], dict[str, tuple[str, str]]]:
    """Calls with accepted aliases replaced by the registered name; `{call id: (requested, kind)}`."""
    resolved: list[ToolCall] = []
    aliases: dict[str, tuple[str, str]] = {}
    for call in calls:
        name, kind = resolve_tool_name(call.name, TOOLS) if call.name else (call.name, None)
        if kind is not None:
            aliases[call.id] = (call.name, kind)
            call = ToolCall(
                name=name, arguments=call.arguments, id=call.id, malformed=call.malformed
            )
        resolved.append(call)
    return resolved, aliases


def _sanitized(name: str) -> str:
    """A tool name that is safe to put in an event: one of the registry's, or `unknown`."""
    return name if name in TOOLS else "unknown"


Outcomes = list[tuple[str, ErrorCategory | None, OutcomeKind | None]]


def _arg_fields(name: str, arguments: Mapping[str, Any]) -> list[str]:
    """The argument names the model filled that belong to the tool's own schema, sorted. A name the
    schema does not have is dropped, so what is logged is never chosen by the model."""
    tool = TOOLS.get(name)
    if tool is None:
        return []
    fields = tool.args_model.model_fields
    return sorted(k for k in arguments if isinstance(k, str) and k in fields)


def _emit_outcome(
    tracer: Tracer,
    outcomes: Outcomes,
    step: int,
    *,
    name: str,
    log_name: str,
    call_id: str,
    status: str,
    category: ErrorCategory | None,
    arguments: Mapping[str, Any],
    valid: bool,
    repeated: bool = False,
    references: int = 0,
    duration_ms: int = 0,
    engine_ms: int | None = None,
    output: ToolOutput | None = None,
) -> None:
    """One line, at the default log setting, for a call that did not deliver a verified result:
    `tool.failed` for something to fix, `tool.declined` for an honest answer or a call not run."""
    kind = outcome_kind(status, category)
    outcomes.append((log_name, category, kind))
    if kind is None:
        return
    extra: dict[str, Any] = {}
    if output is not None:
        extra = {
            "reason_code": output.reason_code,
            "invalid_fields": list(output.invalid_fields),
            **output.error_site,
        }
    tracer.emit(
        ToolFailed if kind == "failure" else ToolDeclined,
        step,
        tool=log_name,
        call_id=call_id,
        status=tool_status(status),
        error_category=category,
        outcome_kind=kind,
        arguments_valid=valid,
        repeated=repeated,
        references=references,
        duration_ms=duration_ms,
        engine_ms=engine_ms,
        arg_fields=_arg_fields(name, arguments),
        **extra,
    )


_TOOL_JSON = re.compile(r"^\s*(```(?:json)?)?\s*(\{.*\})\s*(```)?\s*$", re.DOTALL)


def prose_tool_name(text: str) -> str | None:
    """The registered tool a tool call written as prose names (`{"name": "simplify", ...}`), else None."""
    match = _TOOL_JSON.match(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(2))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name")
    function = data.get("function")
    if name is None and isinstance(function, dict):
        name = function.get("name")
    return name if isinstance(name, str) and name in TOOLS else None


MAX_RESULT_LINE = 3000  # characters of one line of a tool result; digits cost about a token each
_LINE_CUT = (
    " [... {n} more characters: too long to repeat here. The card shows all of it. Use the result id if there is one, "
    "or ask a tool for the number or the simpler form you need; never copy it out.]"
)


def without_long_lines(text: str) -> str:
    """A tool result for the model with every formula of thousands of characters cut: several of them filled the
    window, and the reply stopped in the middle of its reasoning."""
    lines = []
    for line in text.split("\n"):
        if len(line) > MAX_RESULT_LINE and ("$" in line or "\\" in line):
            keep = MAX_RESULT_LINE // 5
            line = line[:keep] + _LINE_CUT.format(n=len(line) - keep)
        lines.append(line)
    return "\n".join(lines)


def looks_like_tool_call(text: str) -> bool:
    """Did the model write a tool call as prose (`{"name": "simplify", "arguments": {...}}`)?"""
    return prose_tool_name(text) is not None


def _call_key(name: str, arguments: dict[str, Any]) -> str:
    return name + "\u0000" + json.dumps(arguments, sort_keys=True, default=str)


def _dropped_assumptions(arguments: dict[str, Any], declared: Mapping[str, list[str]]) -> list[str]:
    """Symbols declared earlier that this call uses in its formula but does not declare again."""
    formula = " ".join(str(arguments[k]) for k in MATH_FIELDS if k in arguments)
    given = arguments.get("assumptions")
    given = given if isinstance(given, dict) else {}
    return [
        symbol
        for symbol in declared
        if symbol not in given
        and re.search(rf"(?<![A-Za-z\\]){re.escape(symbol)}(?![A-Za-z])", formula)
    ]


@dataclass
class _Step:
    """What one model call produced."""

    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    latency_ms: int = 0
    first_token_ms: int | None = None
    timed_out: bool = False
    # The call reasoned for longer than `AgentLimits.max_thinking_seconds` with nothing visible and no tool
    # call, and was stopped (`_model_step`): treated like reasoning that used the whole reply.
    thinking_cut: bool = False
    error: LLMError | None = None
    thinking: str = ""  # the model's reasoning, cut at THINKING_CAP; trace only
    thinking_chars: int = 0  # its full length
    # Its working without repeated and announcing lines (`reasoning.without_loops`), for later calls of this turn only.
    thinking_tail: str = ""


def _wrap_up_debug(call: _Step, purpose: str = "wrap_up") -> LLMCallDebug:
    usage = call.usage
    return LLMCallDebug(
        ms=call.latency_ms,
        text_chars=len(call.text),
        tool_calls=0,  # no tool is offered here, and none is run
        purpose=purpose,
        tools_offered=0,
        first_token_ms=call.first_token_ms,
        finish_reason=_finish(call),
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        cost_usd=usage.cost_usd if usage else None,
        gen_tokens_per_s=usage.gen_tokens_per_s if usage else None,
        prompt_tokens_per_s=usage.prompt_tokens_per_s if usage else None,
        **_thinking_fields(call),
    )


async def _model_step(
    llm: LLMClient,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    seconds: float,
    max_thinking: float | None = None,
    *,
    hold: bool = False,
) -> AsyncGenerator[dict[str, Any]]:
    """Stream one model call: yields text events, then a final `_step` record (not for the client).

    With `max_thinking`, a call that has only reasoned (no visible text, no tool call) for longer than that
    many seconds is stopped and marked `thinking_cut`; the caller asks again (`AgentLimits.retry_thinking_seconds`).
    With `hold` no text event is yielded at all: the caller checks the reply (the disclosure guard, `scope.py`)
    and shows it itself.
    """
    step = _Step()
    parts: list[str] = []  # the raw text of the call
    thoughts: list[
        str
    ] = []  # the model's reasoning (trace only), kept up to THINKING_CAP characters
    thought_chars = 0
    whole: list[
        str
    ] = []  # all of it, up to WORKING_CAP characters, for the later calls of this turn
    gate = ReasoningGate()  # what may be shown while it streams: no leaked reasoning
    shown: list[str] = []
    started = time.monotonic()
    # Text that starts like JSON or a code fence may be a tool call written as prose: it is held back until
    # the call ends, and shown only if it turns out to be prose. (The stored reply never contained it; the
    # live view used to show it and then lose it.) Once the text starts like anything else it streams as usual.
    holding = True

    def visible(delta: str) -> list[dict[str, Any]]:
        nonlocal holding
        if not delta or hold:
            return []
        shown.append(delta)
        if holding:
            so_far = "".join(shown).lstrip()
            if not so_far or so_far.startswith(("{", "`")):
                return []
            holding = False
            return [{"event": "text", "data": {"delta": "".join(shown)}}]
        return [{"event": "text", "data": {"delta": delta}}]

    try:
        # The model host's own timeout is per read: a stream that keeps trickling is cut here.
        async with asyncio.timeout(seconds):
            stream = llm.chat(messages, tools)
            async for chunk in stream:
                if (
                    max_thinking is not None
                    and chunk.thinking
                    and not parts
                    and not step.calls
                    and time.monotonic() - started > max_thinking
                ):
                    step.thinking_cut = True
                    if thought_chars < THINKING_CAP:
                        thoughts.append(chunk.thinking)
                    thought_chars += len(chunk.thinking)
                    if thought_chars <= WORKING_CAP:
                        whole.append(chunk.thinking)
                    closer = getattr(stream, "aclose", None)
                    if callable(closer):
                        await closer()  # ends the request to the model host
                    break
                if chunk.text:
                    if step.first_token_ms is None:
                        step.first_token_ms = _ms(started)
                    parts.append(chunk.text)
                    for event in visible(gate.feed(chunk.text)):
                        yield event
                if chunk.thinking:
                    if thought_chars < THINKING_CAP:
                        thoughts.append(chunk.thinking)
                    thought_chars += len(chunk.thinking)
                    if thought_chars <= WORKING_CAP:
                        whole.append(chunk.thinking)
                step.calls.extend(chunk.tool_calls)
                if chunk.usage is not None:
                    step.usage = chunk.usage
    except TimeoutError:
        step.timed_out = True
    except LLMError as exc:
        step.error = exc
    for event in visible(gate.finish()):
        yield event
    # What is stored is the raw text without leaked reasoning, wherever in it the reasoning sits.
    step.text = clean_reply("".join(parts))
    step.thinking = "".join(thoughts)[:THINKING_CAP]
    step.thinking_chars = thought_chars
    step.thinking_tail = without_loops("".join(whole))
    if holding and not hold and step.text.strip() and not looks_like_tool_call(step.text):
        yield {"event": "text", "data": {"delta": "".join(shown) or step.text}}
    step.latency_ms = _ms(started)
    yield {"event": "_step", "data": step}


WORKING_CAP = 200_000  # characters of one call's reasoning read for what is handed on
THINKING_CAP = 20_000  # characters of one call's reasoning kept in the stored debug


def _thinking_fields(step: _Step) -> dict[str, Any]:
    """The reasoning of one model call as `LLMCallDebug` fields (nothing when the model did not think)."""
    if not step.thinking_chars:
        return {}
    return {
        "thinking": step.thinking,
        "thinking_chars": step.thinking_chars,
        "thinking_truncated": step.thinking_chars > len(step.thinking),
    }


def _finish(step: _Step) -> str:
    if step.timed_out:
        return "timeout"
    if step.thinking_cut:
        return "thinking_cut"
    if step.error is not None:
        return "error"
    if step.usage is not None and step.usage.finish_reason == "length":
        return "length"
    if step.calls:
        return "tool_calls"
    return (step.usage.finish_reason if step.usage else None) or "stop"


def _tool_failure(name: str, why: str, category: ErrorCategory) -> ToolOutput:
    # Fixed text: no expression, no exception message (conversations are never logged or leaked).
    return _error(name, f"the tool could not finish: {why}", category.value)


async def run_agent(
    llm: LLMClient,
    history: Sequence[dict[str, Any]],
    ctx: ToolContext,
    limits: AgentLimits | None = None,
    *,
    prior_known: set[str] | None = None,
    prior_quoted: Mapping[str, str] | None = None,
    prior_relations: Sequence[str] = (),
    prior_assumptions: dict[str, list[str]] | None = None,
    prior_matrices: Sequence[str] = (),
    prior_results: Mapping[str, str] | None = None,
    prior_restrictions: Mapping[str, Sequence[str]] | None = None,
    prior_groups: Sequence[str] = (),
    params: EffectiveParams | None = None,
    equations: EquationTable | None = None,
    prior_unverified: Mapping[str, Sequence[str]] | None = None,
    info: TurnInfo | None = None,
    declared_for_tools: Mapping[str, str] | None = None,
    prior_evidence: Sequence[Mapping[str, Any]] = (),
    vector_kind_names: Collection[str] = (),
    prior_vectors: Sequence[str] = (),
    scalar_names: Collection[str] = (),
) -> AsyncGenerator[dict[str, Any]]:
    """Yield events: {"event": "text"|"tool_call"|"card"|"message"|"error", "data": {...}}.

    A failed turn yields `error` and then still a `message` holding what was done before the failure,
    so the caller can store the trace.
    """
    limits = limits or AgentLimits()
    info = info or TurnInfo()
    if limits.answer_twice:
        both = answer_twice(
            llm,
            history,
            ctx,
            limits,
            info=info,
            equations=equations,
            prior_known=prior_known,
            prior_quoted=prior_quoted,
            prior_relations=prior_relations,
            prior_assumptions=prior_assumptions,
            prior_matrices=prior_matrices,
            prior_results=prior_results,
            prior_restrictions=prior_restrictions,
            prior_groups=prior_groups,
            params=params,
            prior_unverified=prior_unverified,
            declared_for_tools=declared_for_tools,
            prior_evidence=prior_evidence,
            vector_kind_names=vector_kind_names,
            prior_vectors=prior_vectors,
            scalar_names=scalar_names,
        )
        async with aclosing(both) as events:
            async for event in events:
                yield event
        return
    tracer = Tracer(info.trace_id or uuid.uuid4().hex, info.sink)
    activate(tracer, ctx.engine)
    try:
        with trace_scope(tracer.trace_id):
            async for event in _run_turn(
                llm,
                history,
                ctx,
                limits,
                info,
                tracer,
                prior_known or set(),
                prior_quoted or {},
                prior_relations,
                prior_assumptions,
                prior_results,
                prior_matrices,
                prior_restrictions,
                prior_groups,
                params,
                equations,
                prior_unverified,
                declared_for_tools,
                prior_evidence,
                vector_kind_names,
                prior_vectors,
                scalar_names,
            ):
                yield event
    finally:
        deactivate(tracer)


async def _run_turn(
    llm: LLMClient,
    history: Sequence[dict[str, Any]],
    ctx: ToolContext,
    limits: AgentLimits,
    info: TurnInfo,
    tracer: Tracer,
    prior_known: set[str],
    prior_quoted: Mapping[str, str],
    prior_relations: Sequence[str],
    prior_assumptions: dict[str, list[str]] | None,
    prior_results: Mapping[str, str] | None,
    prior_matrices: Sequence[str] = (),
    prior_restrictions: Mapping[str, Sequence[str]] | None = None,
    prior_groups: Sequence[str] = (),
    params: EffectiveParams | None = None,
    equations: EquationTable | None = None,
    prior_unverified: Mapping[str, Sequence[str]] | None = None,
    declared_for_tools: Mapping[str, str] | None = None,
    prior_evidence: Sequence[Mapping[str, Any]] = (),
    vector_kind_names: Collection[str] = (),
    prior_vectors: Sequence[str] = (),
    scalar_names: Collection[str] = (),
) -> AsyncIterator[dict[str, Any]]:
    started = time.monotonic()
    # Without parameters (tests, scripts that predate them) everything is sent and nothing is trimmed.
    toolset = params.toolset if params is not None else "all"
    active: list[str] = grow(prior_groups, conversation_groups(_events(history)))
    causes = group_causes(_events(history), prior_groups)
    left_out: list[str] = []
    if params is not None and toolset == "auto":
        reserve = min(params.num_predict or 4096, params.num_ctx // 4)
        room = params.num_ctx - reserve
        talk = estimate_tokens(sum(message_chars(m) for m in history))
        enough = make_room(
            active,
            _events(history),
            lambda groups: estimate_tokens(
                len(prompt_for(groups, toolset))
                + len(json.dumps(_schemas_for(tool_names(groups, toolset))))
            ),
            room - int(room * TURN_SHARE) - min(talk, int(room * HISTORY_SHARE)),
        )
        left_out = [g for g in active if g not in enough]
        active = enough
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": prompt_for(active, toolset)},
        *history,
    ]
    kept_history = len(history)
    store = ResultStore.from_prior(
        prior_results,
        prior_restrictions,
        equations.items if equations is not None else None,
        prior_unverified,
        retired_results=ctx.retired_results,
    )
    result_ids: dict[str, str] = {}  # card id -> the id of the verified result it is
    outputs: list[ToolOutput] = []
    order: list[str | Card] = []  # prose and cards in the order they happened
    trace: list[TraceStep] = []
    outcomes: Outcomes = []
    full_text: list[str] = []
    debug = TurnDebug(
        request_id=info.request_id,
        api_version=info.api_version,
        mode=info.mode,
        provider=getattr(llm, "provider", ""),
        model=llm.name,
        prompt_sha=prompt_sha(),
        max_steps=limits.max_steps,
        max_seconds=limits.max_seconds,
        max_tool_calls=limits.max_tool_calls,
        trace_id=tracer.trace_id,
        params=params.model_dump(mode="json") if params is not None else {},
        context_window=params.num_ctx if params is not None else 0,
    )
    declared: dict[str, list[str]] = dict(prior_assumptions or {})
    seen: dict[str, str] = {}
    # A call whose arguments failed validation, with what the model was told: sending the same
    # arguments again is told the same thing, not "its result is above" (there is no result).
    invalid_seen: dict[str, str] = {}
    # A call that ran and failed (parse error, unsupported...) with what the model was told, so an
    # equivalent call is not run again; how often each tool failed this turn (its budget); and the
    # diagnostic codes already seen per tool (a new code means the model is converging).
    failed_seen: dict[str, str] = {}
    fail_counts: dict[str, int] = {}
    # Answers in a row per tool that established nothing new (see `DEAD_END_STATUSES`).
    dead_ends: dict[str, int] = {}
    stop_trigger: str | None = None  # which rule ended a `repeated_calls` turn (closed vocabulary)
    # (code, symbols) of the recoverable failures seen per tool this turn: a new one is progress, not a strike.
    failure_signatures: dict[str, set[tuple[str, tuple[str, ...]]]] = {}
    codes_seen: set[tuple[str, str]] = set()
    stop = StopReason.COMPLETED
    failure: str | None = None
    failure_kind: str | None = None  # LLMError.kind, or `internal`
    failure_site: dict[str, Any] = {}  # class and code location of an unexpected exception
    failure_category: ErrorCategory | None = None
    tool_calls_made = repeats = unproductive = malformed_streak = 0
    calls_at_result = 0  # tool_calls_made when a call last gave a result or an honest answer
    queue_total = 0  # ms the turn's sandbox calls waited for a slot (a total, not stored per step)
    # Differential equations: when the analysis offers several methods and the user's message named
    # none, a solver call is refused and the model asks which one (`needs_user_choice`).
    user_text, replying = _latest_user_message(history)
    # Prompt notes carry earlier scope and references. Only the current request
    # supplies the operation and its premises for a deterministic route.
    if ctx.user_messages and user_text.startswith(ctx.user_messages[-1] + "\n\n"):
        user_text = ctx.user_messages[-1]
    if history and history[-1].get("role") == "user" and asks_hint_only(user_text):
        # On the message itself: the model may answer without calling a tool.
        noted = {**history[-1], "content": f"{history[-1]['content']}\n\n{HINT_ONLY_NOTE}"}
        history = [*history[:-1], noted]
        messages[-1] = noted
    cross_check = bounded_cross_check(user_text)
    method_named = names_a_method(user_text, replying=replying)
    # An initial-value problem to solve: the closed form is tried without a menu. Any other method (and the
    # numerical one, whose interval is the user's) still waits for the user.
    closed_form_first = asks_for_the_closed_form(user_text)
    # The user's messages of the whole conversation (the route passes them; the history window may have
    # dropped old ones): did they hand the numbers over, and which numbers did they write?
    user_messages = (
        list(ctx.user_messages)
        if ctx.user_messages is not None
        else [str(m.get("content") or "") for m in history if m.get("role") == "user"]
    )
    standalone = not replying and user_messages == [user_text] and not prior_results
    referenced_field = (
        referenced_electric_field(user_messages[-1], store.equations) if user_messages else None
    )
    selected = selected_product(user_messages, store.equations) if info.routing else None
    distributional_followup: Route | None = None
    numbers_delegated = delegation_active(user_messages)
    user_numbers = frozenset(x for text in user_messages for x in numbers_in(text))
    offered: tuple[str, ...] = ()
    host_retried = False
    empty_retried = False
    thinking_retried = False  # thinking is off for the rest of the turn
    thinking_cuts = (
        0  # calls stopped by `max_thinking_seconds` (then the shorter retry cap) this turn
    )
    cut_mid_text = False  # the time limit stopped a call while it was writing visible text
    # A client for the next model call only (thinking off after the reasoning used the whole reply).
    once: LLMClient | None = None
    # Constrained re-ask of an unusable call's arguments (`constrained.py`): Ollama only, operator setting.
    constrained_ok = bool(getattr(llm, "constrained_tools", False)) and callable(
        getattr(llm, "with_schema", None)
    )
    constrained_used = 0
    held = info.snapshot  # `held.draft`: the reply the model is taking a second look at
    looked = False  # one second look per turn
    look_finished = False  # a second look cut while reasoning was asked once for its conclusion
    asked_conditionally = False  # one request per turn to answer under a stated assumption
    look_now = False  # the next model call is the second look
    max_steps = limits.max_steps
    extra_steps = 0  # steps allowed beyond `limits.max_steps` because the turn has time left
    # The stop a count would have caused, once the model was asked for its answer instead (one per turn).
    replaced_stop: tuple[StopReason, str | None, ErrorCategory | None] | None = None
    # The second look was asked for its conclusion: no more tools, and the grace time may be used.
    concluding = False
    words_only = (
        False  # the conditional answer rests on a premise no tool call may state for the user
    )
    look_call_cap = 0  # tool calls allowed up to the end of the second look
    working: list[
        str
    ] = []  # the reasoning of this turn's calls (`_Step.thinking_tail`), for notices only
    step = 0

    def remaining() -> float:
        return limits.max_seconds - (time.monotonic() - started)

    def time_is_left() -> bool:
        """Whether the turn may go past its counts (`AgentLimits.use_time_left`)."""
        return limits.use_time_left and remaining() > max(
            limits.max_seconds / 3, _reserve(limits, _last_call_seconds(debug))
        )

    def tool_call_cap() -> int:
        # More calls only while they lead somewhere: a run of failures ends at the ordinary count.
        extend = tool_calls_made - calls_at_result < MAX_FRUITLESS and time_is_left()
        cap = limits.max_tool_calls * (2 if extend else 1)
        return max(cap, look_call_cap) if held.draft is not None else cap

    def conclude_look() -> bool:
        """Ask the second look once for its conclusion instead of showing a draft that it may have refuted. In a
        measured run 14 of 29 drafts were shown because the turn ended inside the look."""
        nonlocal concluding, look_now, max_steps
        if (
            held.draft is None
            or concluding
            or remaining() + limits.wrap_up_grace_seconds <= second_look.CONCLUDE_SECONDS
        ):
            return False
        concluding = look_now = True
        max_steps = max(max_steps, step + 1)
        messages.append({"role": "user", "content": second_look.CONCLUDE_REQUEST})
        tracer.emit(AgentRetry, max(step, 1), reason=RetryReason.SECOND_LOOK, attempt=3)
        return True

    checking_own_step = verify_note_due(user_messages)

    def exploration_now() -> ExplorationState:
        """What exploration cards the conversation holds, with this turn's own earlier calls counted."""
        return with_turn_calls(
            ctx.exploration,
            [
                (t.arguments, t.status)
                for t in trace
                if t.name == "classic_problem" and not t.repeated
            ],
            user_messages[-1] if user_messages else "",
        )

    def disclosure_hits(reply: str) -> int:
        """Disclosure markers of the active exploration problems the reply matches too early (a count)."""
        return violated_markers(reply, exploration_now(), user_messages, disclosure_markers)

    async def guard_reply(
        reply: str, has_calls: bool, at_step: int, *, closing: bool = False
    ) -> AsyncIterator[dict[str, Any]]:
        """The disclosure guard (`scope.py`): the held reply of a model call is shown only if it does not reveal
        part of an exploration problem's solution that the conversation has not unlocked. A reply before a tool
        call (or a closing summary) that matches is dropped; a final reply that matches is asked for once more
        with a fixed note (thinking off, no tools, the matched text never repeated), and replaced by a fixed
        sentence if the rewrite matches too. Yields the client's text event, then `_text` with what was kept.
        Only counts reach the trace and the debug record."""
        final = reply
        hits = disclosure_hits(reply)
        if hits:
            debug.disclosure_guard += 1
            if has_calls or closing:
                tracer.emit(DisclosureHeld, at_step, held_as="dropped", markers_matched=hits)
                final = ""
            else:
                tracer.emit(AgentRetry, at_step, reason=RetryReason.DISCLOSURE_GUARD, attempt=1)
                switch = getattr(llm, "without_thinking", None)
                rewriter = switch() if callable(switch) else llm
                again = _Step()
                async for ev in _model_step(
                    rewriter,
                    [*messages, {"role": "user", "content": REWRITE_NOTICE}],
                    [],
                    max(remaining(), 1.0),
                    hold=True,
                ):
                    if ev["event"] == "_step":
                        again = ev["data"]
                debug.llm_calls.append(
                    LLMCallDebug(
                        ms=again.latency_ms,
                        text_chars=len(again.text),
                        tool_calls=0,
                        purpose="disclosure_guard",
                        tools_offered=0,
                        first_token_ms=again.first_token_ms,
                        finish_reason=_finish(again),
                        prompt_tokens=again.usage.prompt_tokens if again.usage else None,
                        completion_tokens=again.usage.completion_tokens if again.usage else None,
                        cost_usd=again.usage.cost_usd if again.usage else None,
                        gen_tokens_per_s=again.usage.gen_tokens_per_s if again.usage else None,
                        prompt_tokens_per_s=again.usage.prompt_tokens_per_s
                        if again.usage
                        else None,
                        **_thinking_fields(again),
                    )
                )
                usable = (
                    again.text.strip()
                    and again.error is None
                    and not again.timed_out
                    and not looks_like_tool_call(again.text)
                    and not disclosure_hits(again.text)
                )
                stated = any(
                    t.name == "classic_problem"
                    and t.status == "ok"
                    and t.arguments.get("action") == "statement"
                    for t in trace
                )
                final = again.text if usable else (HELD_BACK_STATEMENT if stated else HELD_BACK)
                tracer.emit(
                    DisclosureHeld,
                    at_step,
                    held_as="rewritten" if usable else "replaced",
                    markers_matched=hits,
                )
        if final.strip() and not looks_like_tool_call(final):
            yield {"event": "text", "data": {"delta": final}}
        yield {"event": "_text", "data": final}

    def make_call_ctx(input_notes: tuple[Normalization, ...]) -> ToolContext:
        """The context one tool call runs in. What refuses a scalar tool is the strict reading of earlier
        messages (a name a sentence declares, a user sentence can clear it); `prior_matrices`, the generous
        reading, only leaves claims unchecked. The worker thread gets its own copy: a call that timed out
        leaves a thread that may still be reading it, and the next call must not change what it sees."""
        gate = (
            {*prior_matrices, *prior_vectors} if declared_for_tools is None else declared_for_tools
        )
        return replace(
            ctx,
            matrices=(
                frozenset(matrix_names(trace)) | frozenset(vector_names(trace)) | frozenset(gate)
            ),
            matrix_sources=dict(declared_for_tools or {}),
            vector_names=frozenset(vector_names(trace)) | frozenset(vector_kind_names),
            numbers_delegated=numbers_delegated,
            user_numbers=user_numbers,
            input_notes=input_notes,
            exploration=exploration_now(),
        )

    tracer.emit(
        AgentStarted,
        request_id=info.request_id,
        model=llm.name,
        prompt_sha=debug.prompt_sha,
        mode=info.mode,
        api_version=info.api_version,
        max_steps=limits.max_steps,
        max_seconds=limits.max_seconds,
        max_tool_calls=limits.max_tool_calls,
        history_messages=len(history),
    )

    def redisplay_field_card(card: Card) -> Card:
        return card.model_copy(
            update={
                "id": uuid.uuid4().hex[:8],
                "title": f"Earlier checked result · {card.title}",
            }
        )

    pre: _Routed | None = None
    restated = False
    try:
        selection_reply = selected.reply if selected else ""
        if selected and selected.route:
            comparison = ctx.selected_comparisons.get(selected.number)

            def selected_ctx(notes: tuple[Normalization, ...]) -> ToolContext:
                return replace(make_call_ctx(notes), selected_product_comparison=comparison)

            selected_assumptions = dict(prior_assumptions or {})
            sample_size = ctx.selected_sample_sizes.get(selected.number)
            if sample_size:
                selected_assumptions[sample_size] = list(
                    dict.fromkeys(
                        [*selected_assumptions.get(sample_size, []), "integer", "positive"]
                    )
                )
            selection_route = replace(
                selected.route,
                arguments={**selected.route.arguments, "assumptions": selected_assumptions},
            )
            pre = await _run_route(selection_route, selected_ctx, store, tracer, debug, remaining)
            if pre is None:
                tool_calls_made += 1
                selection_reply = (
                    f"I could not verify the requested rewrite of equation ({selected.number})."
                )
        if standalone and info.routing and not selected:
            selection_reply = decay_clarification(user_text)
        if selection_reply:
            full_text.append(selection_reply)
            order.append(selection_reply)
            restated = True
            debug.closing = "server_summary"
            yield {"event": "text", "data": {"delta": selection_reply}}
        elif not selected and ctx.earlier_field_card is not None and is_card_restatement(user_text):
            redisplayed = redisplay_field_card(ctx.earlier_field_card)
            order.append(redisplayed)
            restated = True
            info.snapshot.record(trace, result_ids, debug, tracer)
            yield {"event": "card", "data": redisplayed.model_dump(mode="json")}
        route_context = RouteContext(
            user_messages=user_messages,
            results=store.results,
            latest=latest_result_ids(history),
            previous_calls=previous_calls(history),
        )
        if (
            info.routing
            and selected is None
            and not restated
            and not replying
            and (route := plan_route(user_text, route_context)) is not None
        ):
            pre = await _run_route(route, make_call_ctx, store, tracer, debug, remaining)
            if pre is None:
                tool_calls_made += 1  # it ran: a declined route is in the budget, not a step
            if pre is not None and toolset == "auto":
                needed = group_of(pre.call.name)
                active = grow(active, [needed] if needed else [])
                if needed:
                    causes.setdefault(needed, "route")
        while not restated and step < max_steps:
            if (
                not concluding
                and (
                    remaining() <= 0
                    or (step > 0 and remaining() <= _reserve(limits, _last_call_seconds(debug)))
                )
                and not conclude_look()
            ):
                stop = StopReason.TIME_LIMIT
                break
            step += 1
            routed_now = pre if step == 1 else None
            if distributional_followup is not None:
                routed_now = await _run_route(
                    distributional_followup, make_call_ctx, store, tracer, debug, remaining
                )
                distributional_followup = None
                if routed_now is None:
                    tool_calls_made += 1
            tools_now = (
                # Asked for its answer: no tools, except while the second look checks it.
                []
                if concluding or words_only or (replaced_stop is not None and held.draft is None)
                else _schemas_for(tool_names(active, toolset))
            )
            system_now = prompt_for(active, toolset)
            trimmed = 0
            if params is not None:
                kept, trimmed, shortened, current = fit_request(
                    history,
                    messages[1 + kept_history :],
                    system_chars=len(system_now),
                    tools_chars=len(json.dumps(tools_now)),
                    num_ctx=params.num_ctx,
                    num_predict=params.num_predict,
                )
                if params.history_tokens:
                    kept, more_dropped, more = fit_history_shortening(
                        kept, fixed_chars=0, limit_tokens=params.history_tokens
                    )
                    shortened += more
                    trimmed += more_dropped
                debug.history_shortened = max(debug.history_shortened, shortened)
                messages = [{"role": "system", "content": system_now}, *kept, *current]
                kept_history = len(kept)
                debug.history_dropped = max(debug.history_dropped, trimmed)
            else:
                messages[0] = {"role": "system", "content": system_now}
            estimate = estimate_tokens(request_chars(system_now, tools_now, messages[1:]))
            breakdown = {
                "est_system": estimate_tokens(len(system_now)),
                "est_tools": estimate_tokens(len(json.dumps(tools_now))),
                "est_history": estimate_tokens(
                    sum(message_chars(m) for m in messages[1 : 1 + kept_history])
                ),
                "est_turn": estimate_tokens(
                    sum(message_chars(m) for m in messages[1 + kept_history :])
                ),
            }
            debug.prompt_estimate_tokens = max(debug.prompt_estimate_tokens, estimate)
            debug.groups = list(active)
            debug.groups_left_out = [g for g in left_out if g not in active]
            debug.group_causes = {g: causes.get(g, "unknown") for g in active}
            sent_sha = request_sha(system_now, tools_now)
            if routed_now is None:
                tracer.emit(
                    LLMRequest,
                    step,
                    message_count=len(messages),
                    tool_count=len(tools_now),
                    prompt_estimate_tokens=estimate,
                    window=params.num_ctx if params is not None else 0,
                    dropped_messages=trimmed,
                    groups_loaded=len(active),
                    request_sha=sent_sha,
                )
            # With an exploration problem in the conversation the reply is held back until it was checked
            # against the problem's disclosure markers (below); nothing of it reaches the client before.
            hold_now = routed_now is None and bool(exploration_now().active)
            # The second look needs the draft before the user sees it.
            hold_draft = (
                routed_now is None
                and not hold_now
                and limits.second_look
                and (held.draft is not None or not looked)
            )
            looking, look_now = look_now, False
            result = _Step()
            if (
                routed_now is not None
            ):  # the call was decided by rule and already ran: no model call
                result = _Step(calls=[routed_now.call])
            else:
                client, once = (once or llm), None
                # The look still reasons after two cuts: it checks a finished text, it has its own cap, and its
                # conclusion is asked for when it is cut. Without reasoning it replaced a wrong result by another.
                no_more = thinking_retried and not (looking and limits.keep_reasoning)
                if client is llm and (no_more or remaining() < THINKING_MIN_SECONDS):
                    # Once thinking has used a whole reply in this turn, the rest of the turn answers without it
                    # (on a hard problem the next call thought past the budget again: tutor QA smoke run 3).
                    # Too little of the turn is left for a thinking call (60-135 s on a hard problem in the
                    # tutor QA runs): this one answers without thinking rather than be cut with nothing.
                    switch = getattr(llm, "without_thinking", None)
                    if callable(switch) and getattr(llm, "think", False):
                        client = switch()
                cap: float | None = None
                if getattr(client, "think", False):
                    cap = limits.max_thinking_seconds
                    if (
                        thinking_cuts
                        and limits.retry_thinking_seconds is not None
                        and cap is not None
                    ):
                        cap = min(cap, limits.retry_thinking_seconds)
                call_seconds = remaining() + (limits.wrap_up_grace_seconds if concluding else 0.0)
                if (
                    cap is not None
                    and tools_now
                    and callable(getattr(client, "without_thinking", None))
                ):
                    # A thinking-only request used the entire 180 s researcher turn. The closing
                    # request has no tools. Leave a tool-capable retry time inside the turn.
                    retry_seconds = min(THINKING_MIN_SECONDS, call_seconds / 3)
                    cap = min(cap, call_seconds - retry_seconds)
                if looking and cap is not None:
                    cap = min(cap, second_look.MAX_THINKING_SECONDS)
                if concluding and cap is not None:
                    # Leaves time to ask for the conclusion without reasoning.
                    cap = max(1.0, min(cap, call_seconds - second_look.CONCLUDE_SECONDS - 5.0))
                async for ev in _model_step(
                    client, messages, tools_now, call_seconds, cap, hold=hold_now or hold_draft
                ):
                    if ev["event"] == "_step":
                        result = ev["data"]
                    else:
                        yield ev
            usage = result.usage
            if routed_now is None:
                debug.llm_calls.append(
                    LLMCallDebug(
                        ms=result.latency_ms,
                        text_chars=len(result.text),
                        tool_calls=len(result.calls),
                        first_token_ms=result.first_token_ms,
                        finish_reason=_finish(result),
                        prompt_tokens=usage.prompt_tokens if usage else None,
                        completion_tokens=usage.completion_tokens if usage else None,
                        cost_usd=usage.cost_usd if usage else None,
                        gen_tokens_per_s=usage.gen_tokens_per_s if usage else None,
                        prompt_tokens_per_s=usage.prompt_tokens_per_s if usage else None,
                        request_sha=sent_sha,
                        groups=list(active),
                        tools_offered=len(tools_now),
                        purpose="second_look"
                        if looking
                        else "step"
                        if client is llm
                        else "no_thinking",
                        **_thinking_fields(result),
                        **breakdown,
                    )
                )
                tracer.emit(
                    LLMResponse,
                    step,
                    latency_ms=result.latency_ms,
                    first_token_ms=result.first_token_ms,
                    finish_reason=_finish(result),
                    tool_calls=len(result.calls),
                    proposed_tool=_sanitized(result.calls[0].name) if result.calls else None,
                    text_chars=len(result.text),
                    tokens_in=usage.prompt_tokens if usage else None,
                    tokens_out=usage.completion_tokens if usage else None,
                    thinking_chars=result.thinking_chars,
                )
            if limits.keep_reasoning and result.thinking_tail:
                working.append(result.thinking_tail)
            text = result.text
            calls, aliases = _resolve_calls(result.calls)
            if concluding:
                calls = []  # none was offered
            if hold_now and text:
                text = ""
                async for ev in guard_reply(result.text, bool(calls), step):
                    if ev["event"] == "_text":
                        text = ev["data"]
                    else:
                        yield ev
            conclude = getattr(llm, "without_thinking", None)
            if (
                held.draft is not None
                and not calls
                and not text.strip()
                and limits.keep_reasoning
                and not look_finished
                and callable(conclude)
                and _finish(result) in ("thinking_cut", "length", "timeout")
                and result.thinking_tail.strip()
                and remaining() + limits.wrap_up_grace_seconds > second_look.CONCLUDE_SECONDS
            ):
                # Its reasoning may already hold the correction: ask once for the conclusion, without more reasoning.
                look_finished = concluding = True
                once = conclude()
                look_now = True
                max_steps += 1
                debug.thinking_exhausted += 1
                tracer.emit(AgentRetry, step, reason=RetryReason.THINKING_EXHAUSTED, attempt=1)
                messages.append(
                    {
                        "role": "user",
                        "content": second_look.conclude_request(
                            result.thinking_tail[-REASONING_TAIL:]
                        ),
                    }
                )
                continue
            if held.draft is not None and not calls:
                # The second look ended: the draft stands, is replaced or gets a correction (`settle`).
                if look_finished:
                    text = second_look.without_findings(text)
                revised = (
                    second_look.settle(text, held.draft)
                    if text.strip() and _finish(result) == "stop" and not looks_like_tool_call(text)
                    else None
                )
                if revised is not None or debug.second_look != "revised":
                    debug.second_look = "kept" if revised is None else "revised"
                settled = revised or held.draft
                if (
                    limits.answer_conditionally
                    and not asked_conditionally
                    and text.strip()
                    and _finish(result) == "stop"
                    and remaining() > max(second_look.MIN_SECONDS, _reserve(limits, 0.0))
                    and second_look.asks_back(settled, trace)
                ):
                    # A tool refused for a missing premise during the look, and the reply still only asks back.
                    asked_conditionally = True
                    held.draft = settled
                    max_steps += 1
                    words_only = second_look.user_only_premise(trace)
                    messages += [
                        {"role": "assistant", "content": settled},
                        {"role": "user", "content": _conditional_request(words_only)},
                    ]
                    look_now, concluding = True, False
                    tracer.emit(AgentRetry, step, reason=RetryReason.SECOND_LOOK, attempt=2)
                    continue
                text, held.draft = settled, None
                full_text.append(text)
                order.append(text)
                yield {"event": "text", "data": {"delta": text}}
                break
            if (
                hold_draft
                and not looked
                and text
                and not calls
                and _finish(result) == "stop"
                and not looks_like_tool_call(text)
                and remaining() > max(second_look.MIN_SECONDS, _reserve(limits, 0.0))
                and (
                    second_look.wants_look(text)
                    or (limits.answer_conditionally and second_look.asks_back(text, trace))
                )
            ):
                looked = True
                held.draft = text  # before anything that can fail or be stopped
                yield {"event": "phase", "data": {"phase": "checking"}}
                draft_block = Block(
                    kind="text",
                    segments=split_segments(text, known_formulas(outputs) | prior_known),
                )
                await _check_claims_in_budget(
                    [draft_block],
                    ctx,
                    trace,
                    min(second_look.CLAIM_SECONDS, remaining()),
                    prior_relations,
                    prior_assumptions,
                    prior_matrices,
                    prior_evidence,
                    prior_vectors,
                    scalar_names,
                )
                found = second_look.findings(
                    text,
                    trace,
                    [
                        s.value
                        for s in draft_block.segments
                        if s.differs or s.status == "contradicted"
                    ],
                    user_messages,
                )
                asked_back = limits.answer_conditionally and second_look.asks_back(text, trace)
                asked_conditionally = asked_back
                words_only = asked_back and second_look.user_only_premise(trace)
                setup = ""
                if (
                    limits.setup_check
                    and not asked_back
                    and remaining() > second_look.SETUP_SECONDS + second_look.MIN_SECONDS
                ):
                    # The question alone: neither the draft nor this turn's tool results are in the request.
                    async for ev in _model_step(
                        llm,
                        [
                            *messages[: 1 + kept_history],
                            {"role": "user", "content": second_look.SETUP_REQUEST},
                        ],
                        [],
                        second_look.SETUP_SECONDS,
                        second_look.SETUP_SECONDS,
                        hold=True,
                    ):
                        if ev["event"] != "_step":
                            continue
                        reading: _Step = ev["data"]
                        if _finish(reading) == "stop":
                            setup = reading.text.strip()[: second_look.MAX_SETUP]
                        debug.llm_calls.append(
                            LLMCallDebug(
                                ms=reading.latency_ms,
                                text_chars=len(reading.text),
                                tool_calls=0,
                                finish_reason=_finish(reading),
                                purpose="setup_check",
                                **_thinking_fields(reading),
                            )
                        )
                look_now = True
                debug.second_look_findings = len(found)
                # The second look is not one of the turn's steps, and what went wrong on the way to the
                # draft does not count against its checks.
                max_steps = max(max_steps, step + LOOK_STEPS)
                look_call_cap = tool_calls_made + LOOK_CALLS
                repeats = unproductive = 0
                dead_ends.clear()
                fail_counts.clear()
                tracer.emit(AgentRetry, step, reason=RetryReason.SECOND_LOOK, attempt=1)
                messages += [
                    {"role": "assistant", "content": text, **_carried(result, limits)},
                    {
                        "role": "user",
                        "content": _conditional_request(words_only)
                        if asked_back
                        else second_look.notice(found, setup),
                    },
                ]
                continue
            if hold_draft and held.draft is None and calls and text:
                text = without_tool_talk(text, TOOLS, first=not full_text)
            if hold_draft and held.draft is None and text and not looks_like_tool_call(text):
                yield {"event": "text", "data": {"delta": text}}
            elif held.draft is not None and calls:
                # Tool calls of the second look: words before them speak about the draft, not to the user.
                debug.second_look = "tools"
                text = ""

            if result.timed_out:
                stop = StopReason.TIME_LIMIT
                cut_mid_text = bool(text)
                if text:
                    full_text.append(text)
                    order.append(text)
                break
            if result.error is not None:
                if (
                    not (text or calls)
                    and not host_retried
                    and remaining() > limits.retry_delay_seconds + 1
                ):
                    # Nothing arrived: one retry is safe, nothing mathematical is repeated.
                    host_retried = True
                    tracer.emit(AgentRetry, step, reason=RetryReason.MODEL_HOST, attempt=1)
                    await asyncio.sleep(limits.retry_delay_seconds)
                    step -= 1  # a retry is not a new step
                    continue
                stop = StopReason.MODEL_ERROR
                failure = str(result.error)
                failure_kind = result.error.kind
                failure_category = ErrorCategory.MODEL_HOST
                if text:
                    full_text.append(text)
                    order.append(text)
                break

            if (
                constrained_ok
                and constrained_used < MAX_CONSTRAINED_PER_TURN
                and result.error is None
                and not result.timed_out
                and remaining() > 15
            ):
                # An unusable call (arguments that are not a JSON object, or a call written as prose) of a tool
                # the model named: ONE request for just its arguments, the reply constrained to that tool's
                # schema (`constrained.py`). The object goes into a call of the same name and takes the normal
                # path below; a reply that does not parse leaves everything as it was.
                wanted: list[tuple[int | None, str]] = []
                for idx, c in enumerate(calls):
                    if (cname := recoverable_name(c, TOOLS)) is not None:
                        wanted.append((idx, cname))
                if not calls and text and (pname := prose_tool_name(text)) is not None:
                    wanted.append((None, pname))
                for slot, cname in wanted[: MAX_CONSTRAINED_PER_TURN - constrained_used]:
                    constrained_used += 1
                    schema = schema_of(TOOLS[cname])
                    tracer.emit(
                        AgentRetry, step, reason=RetryReason.CONSTRAINED_ARGUMENTS, attempt=1
                    )
                    again = _Step()
                    async for ev in _model_step(
                        llm.with_schema(schema),  # type: ignore[attr-defined]
                        constrained_messages(messages, cname, schema),
                        [],
                        min(remaining(), 60.0),
                        hold=True,
                    ):
                        if ev["event"] == "_step":
                            again = ev["data"]
                    debug.llm_calls.append(
                        LLMCallDebug(
                            ms=again.latency_ms,
                            text_chars=len(again.text),
                            tool_calls=0,
                            purpose="constrained_arguments",
                            tools_offered=0,
                            first_token_ms=again.first_token_ms,
                            finish_reason=_finish(again),
                            prompt_tokens=again.usage.prompt_tokens if again.usage else None,
                            completion_tokens=again.usage.completion_tokens
                            if again.usage
                            else None,
                            **_thinking_fields(again),
                        )
                    )
                    parsed = parse_arguments(again.text) if again.error is None else None
                    if parsed is None:
                        continue
                    if slot is None:
                        calls, text = [ToolCall(name=cname, arguments=parsed)], ""
                    else:
                        calls[slot] = ToolCall(name=cname, arguments=parsed, id=calls[slot].id)
            if not calls and text and looks_like_tool_call(text):
                # A tool call written as prose: never shown as an answer; one correction, then stop.
                malformed_streak += 1
                if malformed_streak >= 2:
                    stop, failure_category = (
                        StopReason.MALFORMED_OUTPUT,
                        ErrorCategory.MALFORMED_MODEL_OUTPUT,
                    )
                    break
                tracer.emit(
                    AgentRetry,
                    step,
                    reason=RetryReason.MALFORMED_MODEL_OUTPUT,
                    attempt=malformed_streak,
                )
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": TEXT_TOOL_NOTICE},
                ]
                continue
            if (
                not calls
                and not text
                and not empty_retried
                and _finish(result) != "length"  # a length cut is an output_limit, reported below
                and not result.thinking_cut  # asked again below, under the shorter cap or with thinking off
                and remaining() > 10
            ):
                # The model call ended with nothing visible (reasoning that never closed, an empty stop): not
                # an answer. One re-ask is safe; nothing mathematical is repeated, and a second empty call ends
                # the turn as before.
                empty_retried = True
                tracer.emit(AgentRetry, step, reason=RetryReason.EMPTY_REPLY, attempt=1)
                messages.append({"role": "user", "content": EMPTY_REPLY_NOTICE})
                continue
            if (
                result.thinking_cut
                and not calls
                and not text
                and not thinking_retried
                and thinking_cuts == 0
                and limits.retry_thinking_seconds is not None
                and remaining() > 10
            ):
                # The first call in the turn that reasoned past the cap: asked again WITH thinking, under the
                # shorter retry cap, with a notice to reason briefly. Turning thinking off here made the rest of
                # the turn answer without reasoning (tutor QA rerun 2026-12-07: wrong maths 4 -> 18 sessions).
                thinking_cuts += 1
                max_steps += 1  # nothing was done in this step
                debug.thinking_exhausted += 1
                tracer.emit(AgentRetry, step, reason=RetryReason.THINKING_EXHAUSTED, attempt=1)
                if limits.keep_reasoning:
                    _without_carried(messages)
                messages.append(
                    {
                        "role": "user",
                        "content": _reasoning_so_far(working, THINKING_CUT_NOTICE)
                        if limits.keep_reasoning
                        else THINKING_CUT_NOTICE,
                    }
                )
                continue
            if (
                not calls
                and not text
                and not thinking_retried
                and (_finish(result) == "length" or result.thinking_cut)
                and result.thinking_chars > 0
                and remaining() > 10
            ):
                # The reply budget (num_predict covers reasoning and answer together) went on reasoning and
                # nothing was written. Not an answer: asked once more with thinking off where the client can
                # switch it off, with a notice to answer. Nothing mathematical is repeated.
                thinking_retried = True
                thinking_cuts += int(result.thinking_cut)
                max_steps += 1
                debug.thinking_exhausted += 1
                tracer.emit(AgentRetry, step, reason=RetryReason.THINKING_EXHAUSTED, attempt=1)
                switch = getattr(llm, "without_thinking", None)
                if callable(switch):
                    once = switch()
                if limits.keep_reasoning:
                    _without_carried(messages)
                messages.append(
                    {
                        "role": "user",
                        "content": _reasoning_so_far(working, THINKING_EXHAUSTED_NOTICE)
                        if limits.keep_reasoning
                        else THINKING_EXHAUSTED_NOTICE,
                    }
                )
                continue
            if result.thinking_cut and not calls and not text:
                # Reasoned past the cap again (or too little time is left to ask again): nothing to show. The
                # turn ends as cut by time, so the closing call below answers from what the turn has.
                stop = StopReason.TIME_LIMIT
                break
            if text and not (calls and text in full_text):  # "Let me check ..." said again
                full_text.append(text)
                order.append(text)
            if not calls:
                if replaced_stop is not None and not text:
                    # Asked for its answer and wrote nothing: the turn ends as it would have without that.
                    stop, stop_trigger, failure_category = replaced_stop
                elif _finish(result) == "length":
                    # Cut off by the model's own length limit, mid-sentence or mid-reasoning: not an
                    # answer. Said plainly, so the user (and the next turn) know what happened.
                    stop = StopReason.OUTPUT_LIMIT
                break  # an answer without more tool calls: the turn is complete

            messages.append(
                {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments} for c in calls
                    ],
                    **_carried(result, limits),
                }
            )
            all_malformed = all(c.malformed or not c.name for c in calls)
            step_failures: set[str] = set()  # the tools that failed in this step's calls
            # An answer written beside its tool calls is already on the page: the first result says so, or the model
            # writes the whole answer once more below it.
            answered_already = (
                held.draft is None and len(text) >= ANSWER_CHARS and second_look.wants_look(text)
            )
            for call in calls:
                log_name = _sanitized(call.name)
                capped = tool_calls_made >= tool_call_cap()
                if capped or remaining() <= 0:
                    if stop is StopReason.COMPLETED:
                        stop = StopReason.TOOL_CALL_LIMIT if capped else StopReason.TIME_LIMIT
                    call_id = uuid.uuid4().hex[:8]
                    trace.append(
                        TraceStep(
                            id=call_id,
                            call_id=call.id,
                            name=call.name or "unknown",
                            arguments=call.arguments,
                            for_model=CAP_MESSAGE,
                            status="skipped",
                            error_category=ErrorCategory.LIMIT_REACHED.value,
                        )
                    )
                    tracer.emit(
                        ToolCompleted,
                        step,
                        tool=log_name,
                        call_id=call_id,
                        status="skipped",
                        error_category=ErrorCategory.LIMIT_REACHED,
                    )
                    _emit_outcome(
                        tracer,
                        outcomes,
                        step,
                        name=call.name,
                        log_name=log_name,
                        call_id=call_id,
                        status="skipped",
                        category=ErrorCategory.LIMIT_REACHED,
                        arguments=call.arguments,
                        valid=True,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": CAP_MESSAGE,
                        }
                    )
                    continue
                tool_calls_made += 1
                call_id = uuid.uuid4().hex[:8]
                if toolset == "auto" and (needed := group_of(call.name)) is not None:
                    active = grow(active, [needed])  # calling a tool of a group loads the group
                    causes.setdefault(needed, "direct_call")
                arguments, references, refusal = call.arguments, 0, None
                inherited: list[str] = []
                inherited_from: list[str] = []
                unverified_inputs: list[str] = []
                input_notes: tuple[Normalization, ...] = ()
                if call.malformed or not call.name:
                    defect = MALFORMED_TEXT.get(call.malformed or "missing_name", "it was unusable")
                    refusal = _error(
                        call.name or "unknown",
                        f"the tool call could not be used: {defect}. Send a valid call with a JSON "
                        "object as arguments.",
                        ErrorCategory.MALFORMED_MODEL_OUTPUT.value,
                        arguments_valid=False,
                    )
                else:
                    resolution = store.resolve(call.arguments, call.name)
                    if resolution.error:
                        refusal = (
                            reference_refusal(call.name, resolution.error, resolution.diagnostic)
                            if resolution.diagnostic is not None
                            else _error(
                                call.name,
                                resolution.error,
                                ErrorCategory.INVALID_ARGUMENTS.value,
                                arguments_valid=False,
                            )
                        )
                    else:
                        arguments, references = resolution.arguments, resolution.count
                        inherited, inherited_from = resolution.inherited, resolution.inherited_from
                        unverified_inputs = resolution.unverified
                        # Transport damage (markdown escapes, a `$` wrapper, `L =`) is removed before the
                        # call is keyed, so a retry that differs only by it is the same call.
                        known_tool = TOOLS.get(call.name)
                        shape_notes: tuple[Normalization, ...] = ()
                        if known_tool is not None:
                            arguments, shape_notes = repair_arguments(
                                known_tool.args_model, arguments
                            )
                        arguments, clean_notes = prepare_arguments(call.name, arguments)
                        arguments, phi_notes = read_normal_cdf(call.name, arguments, user_messages)
                        input_notes = (*shape_notes, *clean_notes, *phi_notes)
                if (
                    standalone
                    and refusal is None
                    and (issue := formulation_issue(user_text, call.name, arguments))
                ):
                    refusal = _error(call.name, issue, ErrorCategory.CONDITIONS_NOT_SATISFIED.value)
                if (
                    refusal is None
                    and call.name in ODE_SOLVERS
                    and len(offered) >= 2
                    and not method_named
                    and not (
                        closed_form_first
                        and call.name == "ode_solve_symbolic"
                        and arguments.get("method", "closed_form") == "closed_form"
                    )
                ):
                    refusal = _error(call.name, NEEDS_CHOICE, ErrorCategory.NEEDS_USER_CHOICE.value)
                policy: str | None = None
                fresh_signature = False  # this call failed about something not reported before
                # Another call of this step to the same tool failed: those calls were sent together, before the
                # model could read the first refusal, so they count as one failure, whatever each names.
                same_failure = False
                if (
                    refusal is None
                    and fail_counts.get(call.name, 0) >= limits.max_failures_per_tool
                ):
                    refusal = _error(call.name, BUDGET_EXHAUSTED, ErrorCategory.LIMIT_REACHED.value)
                    policy = "budget_exhausted"
                if refusal is None and dead_ends.get(call.name, 0) >= limits.max_dead_ends_per_tool:
                    refusal = _error(call.name, DEAD_END_REFUSAL, ErrorCategory.LIMIT_REACHED.value)
                    policy = "dead_end"
                key = canonical_key(call.name, arguments)
                if refusal is None and key in seen:
                    repeats += 1
                    earlier_error = invalid_seen.get(key)
                    earlier_failure = failed_seen.get(key)
                    repeat_valid = earlier_error is None
                    repeat_category = (
                        ErrorCategory.REPEATED_CALL
                        if repeat_valid
                        else ErrorCategory.INVALID_ARGUMENTS
                    )
                    if earlier_error is not None:
                        repeat_text = f"{earlier_error}\n{REPEAT_INVALID_MESSAGE}"
                    elif earlier_failure is not None:
                        repeat_text = f"{earlier_failure}\n{EQUIVALENT_FAILED}"
                    else:
                        repeat_text = REPEAT_MESSAGE
                    trace.append(
                        TraceStep(
                            id=call_id,
                            call_id=call.id,
                            name=call.name,
                            arguments=arguments,
                            for_model=repeat_text,
                            status="skipped",
                            repeated=True,
                            arguments_valid=repeat_valid,
                            error_category=repeat_category.value,
                            policy="refused_equivalent",
                        )
                    )
                    tracer.emit(
                        ToolStarted,
                        step,
                        tool=log_name,
                        call_id=call_id,
                        arguments_valid=repeat_valid,
                        repeated=True,
                    )
                    tracer.emit(
                        ToolCompleted,
                        step,
                        tool=log_name,
                        call_id=call_id,
                        status="skipped",
                        error_category=repeat_category,
                    )
                    _emit_outcome(
                        tracer,
                        outcomes,
                        step,
                        name=call.name,
                        log_name=log_name,
                        call_id=call_id,
                        status="skipped",
                        category=repeat_category,
                        arguments=arguments,
                        valid=repeat_valid,
                        repeated=True,
                        references=references,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": repeat_text,
                        }
                    )
                    continue

                valid = refusal is None and check_arguments(call.name, arguments)
                tracer.emit(
                    ToolStarted,
                    step,
                    tool=log_name,
                    call_id=call_id,
                    arguments_valid=valid,
                    references=references,
                )
                yield {
                    "event": "tool_call",
                    "data": {"id": call_id, "name": call.name, "arguments": arguments},
                }
                tool_started = time.monotonic()
                mark = tracer.sandbox_mark()
                timed_out = False
                if refusal is not None:
                    output = refusal
                else:
                    call_ctx = make_call_ctx(input_notes)
                    run_tool: Any = execute
                    recovered_key: str | None = None
                    if routed_now is not None and call.id == routed_now.call.id:
                        run_tool = _already_run(routed_now.output)
                    try:
                        output = await _cancellable(
                            max(remaining(), TOOL_MIN_SECONDS),
                            run_in_threadpool,
                            run_tool,
                            call.name,
                            arguments,
                            call_ctx,
                        )
                        # The one deterministic correction, before the model hears about the failure.
                        alternative = (
                            rerun_arguments(call.name, arguments, output)
                            if run_tool is execute and tool_calls_made < tool_call_cap()
                            else None
                        )
                        if alternative is not None:
                            tool_calls_made += 1
                            try:
                                retried = await _cancellable(
                                    max(remaining(), TOOL_MIN_SECONDS),
                                    run_in_threadpool,
                                    run_tool,
                                    call.name,
                                    alternative[0],
                                    call_ctx,
                                )
                            except TimeoutError:
                                retried = None  # keep what the first reading said, not a timeout
                            if retried is not None and retried.status == "ok":
                                retried.for_model += (
                                    "\nrecovered: the first reading failed, so the input was read "
                                    f"with format {alternative[0]['format']}."
                                )
                                output, arguments, policy = retried, alternative[0], alternative[1]
                                recovered_key = canonical_key(call.name, arguments)
                            elif retried is not None:
                                # Say what the other reading found too: "use format text" is no advice
                                # when text cannot read the input either (`2M` in a text cell).
                                output.for_model += "\n" + rerun_summary(
                                    alternative[0]["format"], retried
                                )
                    except TimeoutError:
                        output = _tool_failure(
                            call.name,
                            "it did not finish within the time limit",
                            ErrorCategory.TIMEOUT,
                        )
                        timed_out = True
                        stop = StopReason.TIME_LIMIT
                    except Exception as exc:
                        output = _tool_failure(
                            call.name, "it failed unexpectedly", ErrorCategory.TOOL_FAILURE
                        )
                        output.error_site = error_fields(
                            exc
                        )  # class and location, never the message
                    if (
                        call.name in HANDBOOK_TOOLS
                        and output.status == "ok"
                        and disclosure_hits(handbook_text(output)) > 0
                    ):
                        # a handbook card goes to the user as it is: the reply guard never sees it
                        output = handbook_withheld(call.name)
                    if not timed_out:
                        seen[key] = call_id  # a call that never finished has no result to point to
                        if recovered_key is not None:
                            seen[recovered_key] = call_id  # the corrected spelling is the same call
                    if not output.arguments_valid:
                        invalid_seen[key] = output.for_model
                    failure_class = classify(output)
                    if failure_class is None:
                        calls_at_result = tool_calls_made
                    if failure_class is not None and failure_class is not FailureClass.TIMEOUT:
                        if output.arguments_valid:
                            failed_seen[key] = output.for_model
                        signature = failure_signature(output)
                        reported = failure_signatures.setdefault(call.name, set())
                        same_failure = call.name in step_failures
                        step_failures.add(call.name)
                        if signature is not None and signature not in reported:
                            # A failure about something not reported before is the model converging on a
                            # readable input: it does not use up the budget. The same one again does, so a
                            # model cycling through the same mistakes still ends in budget_exhausted.
                            reported.add(signature)
                            fresh_signature = True
                        elif failure_class in BUDGETED and not same_failure:
                            fail_counts[call.name] = fail_counts.get(call.name, 0) + 1
                    elif output.status == "ok":
                        fail_counts[call.name] = 0  # consecutive failures: a result starts afresh
                if (
                    call.name == LOAD_TOOLS
                    and refusal is None
                    and output.status == "ok"
                    and toolset == "auto"
                ):
                    active = grow(active, requested_groups(arguments))
                    for g in requested_groups(arguments):
                        causes.setdefault(g, "load_tools")
                if refusal is None and call.name == "ode_analyze" and output.status == "ok":
                    offered = output.choices
                duration = _ms(tool_started)
                sandbox = tracer.sandbox_since(mark)
                if refusal is None and routed_now is not None and call.id == routed_now.call.id:
                    duration, sandbox = routed_now.duration_ms, routed_now.sandbox  # it ran earlier
                engine_ms = sum(c.ms for c in sandbox) if sandbox else None
                queue_ms = sum(c.wait_ms for c in sandbox) if sandbox else None
                queue_total += queue_ms or 0
                bad_outcome = next((c.outcome for c in sandbox if c.outcome != "ok"), None)
                site = next((c for c in sandbox if c.error_type), None)
                if site is not None and not output.error_site:
                    # the sandbox child's own exception: class and where our code raised it
                    output.error_site = {
                        "error_type": site.error_type,
                        "error_module": site.error_module,
                        "error_line": site.error_line,
                    }
                category = category_for(output.status, bad_outcome)
                if timed_out:
                    category = ErrorCategory.TIMEOUT
                error_category = category.value if category else output.error_category
                if refusal is None and inherited and output.status == "ok":
                    own = output.card.data.get("restrictions_latex") or []
                    new = [r for r in inherited if r not in own]
                    if new:
                        # The new result is valid only where the one it was computed from was.
                        output.card.data["inherited_restrictions_latex"] = new
                        output.for_model += "\n" + inherited_note(new, inherited_from)
                if refusal is None and unverified_inputs and output.status == "ok":
                    # A verified computation on an input nobody verified: say so, and never let the
                    # result's formulas count as verified (they are quoted, with the reason).
                    output.card.data["unverified_inputs"] = list(unverified_inputs)
                    output.for_model += "\n" + unverified_note(unverified_inputs)
                    output.quoted_latex = [
                        *output.quoted_latex,
                        *(
                            (
                                normalize(f),
                                quote_reason(unverified_inputs),
                            )
                            for f in output.known_latex
                            if f
                        ),
                    ]
                    output.known_latex = []
                    output.operation = (
                        None  # a link would present it as the call's own verified statement
                    )
                result_id = (
                    store.register(
                        call.name,
                        output,
                        inherited if output.status == "ok" else (),
                        unverified_inputs if output.status == "ok" else (),
                    )
                    if refusal is None
                    else None
                )
                if result_id:
                    result_ids[call_id] = result_id

                output.card.id = call_id
                outputs.append(output)
                order.append(output.card)
                dropped = _dropped_assumptions(arguments, declared) if refusal is None else []
                given = arguments.get("assumptions")
                if isinstance(given, dict):
                    for name, items in given.items():
                        if isinstance(items, list):
                            declared[str(name)] = [str(i) for i in items if not read_bound(str(i))]
                trace.append(
                    TraceStep(
                        id=call_id,
                        call_id=call.id,
                        name=call.name,
                        arguments=arguments,
                        for_model=output.for_model,
                        duration_ms=duration,
                        status=output.status,
                        evidence=output.evidence,
                        arguments_valid=output.arguments_valid and valid,
                        error_category=error_category,
                        engine_ms=engine_ms,
                        result_id=result_id,
                        model_arguments=call.arguments if arguments != call.arguments else None,
                        routed=routed_now is not None and call.id == routed_now.call.id,
                        claim_verdict=_claim_verdict(output.card.data),
                        computed_number=_computed_number(output),
                        formula_roles={
                            f: r for f, r in output.formula_roles.items() if f in output.known_latex
                        },
                        variables=list(output.variables),
                        restrictions=[
                            r
                            for r in [
                                *result_restrictions(output.card.type, output.card.data),
                                *(output.card.data.get("inherited_restrictions_latex") or []),
                            ]
                            if isinstance(r, str)
                        ],
                        policy=policy,
                        requested_name=aliases[call.id][0] if call.id in aliases else None,
                        alias_kind=aliases[call.id][1] if call.id in aliases else None,
                        assumptions_dropped=dropped,
                        verified_latex=list(output.known_latex),
                        quoted=dict(output.quoted_latex),
                        series=output.series if output.status == "ok" else None,
                        operation=output.operation if output.status == "ok" else None,
                        places=output.places if output.status == "ok" else None,
                    )
                )
                tracer.emit(
                    ToolCompleted,
                    step,
                    tool=log_name,
                    call_id=call_id,
                    status=tool_status(output.status),
                    duration_ms=duration,
                    engine_ms=engine_ms,
                    queue_ms=queue_ms,
                    sandbox_calls=len(sandbox),
                    error_category=ErrorCategory(error_category) if error_category else None,
                    result_id=result_id,
                )
                _emit_outcome(
                    tracer,
                    outcomes,
                    step,
                    name=call.name,
                    log_name=log_name,
                    call_id=call_id,
                    status=output.status,
                    category=ErrorCategory(error_category) if error_category else None,
                    arguments=arguments,
                    valid=output.arguments_valid and valid,
                    references=references,
                    duration_ms=duration,
                    engine_ms=engine_ms,
                    output=output,
                )
                evidence = output.evidence
                if evidence is not None and refusal is None:
                    tracer.emit(
                        VerificationCompleted,
                        step,
                        scope="tool",
                        tool=log_name,
                        check=evidence.check,
                        accepted=evidence.accepted,
                        reason=evidence.reason,
                        points_checked=evidence.points_checked,
                        points_agreed=evidence.points_agreed,
                        symbolic_zero=evidence.symbolic_zero,
                        restrictions=evidence.restrictions,
                        restrictions_complete=evidence.restrictions_complete,
                        verify_ms=measured_verify_ms(output.card.data),
                    )
                accepted = evidence.accepted if evidence else False
                # An answer is not a stuck loop: "unchanged", "unsupported" and "conditions not
                # satisfied" are what the engine established. Only errors, refused or invalid calls
                # and unverified candidates count towards the limit.
                # A plot that drew is an answer, though never an accepted result (evidence reason `sampled`).
                answered = output.status in ANSWER_STATUSES or (
                    output.status == "ok"
                    and output.evidence is not None
                    and output.evidence.reason == "sampled"
                )
                new_code = fresh_signature or (
                    bool(output.reason_code)
                    and (call.name, output.reason_code or "") not in codes_seen
                )
                if output.reason_code:
                    codes_seen.add((call.name, output.reason_code))
                # A failure with a diagnostic code not seen before for this tool is the model converging
                # on a readable input, not a stuck loop; the same code again is.
                unproductive = (
                    0
                    if (accepted or answered)
                    else (
                        unproductive
                        if same_failure or (new_code and unproductive < MAX_UNPRODUCTIVE - 1)
                        else unproductive + 1
                    )
                )
                dead_end_note = ""
                if refusal is None:
                    if (
                        output.status in DEAD_END_STATUSES
                        and not accepted
                        and not output.gave_value
                    ):
                        dead_ends[call.name] = dead_ends.get(call.name, 0) + 1
                        if dead_ends[call.name] == limits.max_dead_ends_per_tool:
                            dead_end_note = (
                                HANDBOOK_NOT_COVERED_NOTE
                                if call.name == "search_handbook"
                                else DEAD_END_NOTE.format(tool=call.name, n=dead_ends[call.name])
                            )
                    elif output.status == "ok":
                        dead_ends[call.name] = 0  # in a row: a result starts afresh
                info.snapshot.record(
                    trace, result_ids, debug, tracer
                )  # before the client can see it
                yield {"event": "card", "data": output.card.model_dump(mode="json")}
                content = without_long_lines(output.for_model) + (
                    f"\n{store.note_for(result_id)}" if result_id else ""
                )
                if dead_end_note:
                    content += "\n" + dead_end_note
                if dropped:
                    content += "\n" + DROPPED_ASSUMPTIONS_NOTE.format(symbols=", ".join(dropped))
                if checking_own_step:
                    content += "\n" + VERIFY_NOTE
                if answered_already:
                    content += "\n" + ALREADY_SHOWN_NOTE
                    answered_already = False
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}
                )
                if (
                    selected
                    and routed_now is not None
                    and routed_now.reason == RouteReason.SELECTED_PRODUCT
                ):
                    selected_result = output.card.data.get("result") or {}
                    if output.status != "ok":
                        selection_text = f"I could not verify the requested rewrite of equation ({selected.number})."
                    elif selected_result.get("sign_comparison") == "opposite":
                        selection_text = f"Equation ({selected.number}) has the opposite exponent sign from the checked likelihood. The displayed sum uses the corrected sign."
                    else:
                        selection_text = f"Equation ({selected.number}) with the exponents summed."
                    held.draft = None  # the server's summary answers the request
                    full_text.append(selection_text)
                    order.append(selection_text)
                    debug.closing = "server_summary"
                    info.snapshot.record(trace, result_ids, debug, tracer)
                    yield {"event": "text", "data": {"delta": selection_text}}
                    break
                if len(calls) == 1 and not inherited and not unverified_inputs:
                    ready_summary = ""
                    if (
                        standalone
                        and accepted
                        and call.name == "convert_units"
                        and explicit_conversion(user_text)
                    ):
                        # Only a single explicit conversion is complete at this point.
                        # Preserve uncertainty and conditions verbatim from the engine.
                        ready_summary = "\n\n".join(
                            [output.card.data["message"], *output.card.data.get("conditions", [])]
                        )
                    elif (
                        standalone
                        and accepted
                        and call.name == "evaluate_numeric"
                        and arguments.get("action") == "two_body_decay"
                    ):
                        ready_summary = decay_close(output.card, user_text)
                    elif standalone and call.name == "statistical_mechanics" and accepted:
                        ready_summary = bounded_statmech_close(output.card, user_text)
                    elif (
                        routed_now is not None
                        and routed_now.reason == RouteReason.STATIC_PION_EXCHANGE
                        and accepted
                    ):
                        ready_summary = pion_close(output.card, user_text)
                    elif (
                        cross_check is not None
                        and call.name == "vector_calculus"
                        and not any(
                            previous.status == "ok" and previous.name != LOAD_TOOLS
                            for previous in trace[:-1]
                        )
                    ):
                        ready_summary = cross_check.summary(output)
                    elif referenced_field and call.name == "vector_calculus" and not dropped:
                        field_result = electric_divergence_result(output, referenced_field)
                        if field_result and field_result.singular:
                            ready_summary = electric_divergence_summary(
                                field_result, referenced_field
                            )
                        elif (
                            field_result
                            and field_result.action == "evaluate"
                            and field_result.singular_hint
                            and info.routing
                            and step < limits.max_steps
                            and tool_calls_made < tool_call_cap()
                        ):
                            distributional_followup = Route(
                                "vector_calculus",
                                {**arguments, "action": "distributional"},
                                RouteReason.POINT_SOURCE_DIVERGENCE,
                            )
                    if ready_summary:
                        held.draft = None  # the server's summary answers the request
                        full_text.append(ready_summary)
                        order.append(ready_summary)
                        debug.closing = "server_summary"
                        info.snapshot.record(trace, result_ids, debug, tracer)
                        yield {"event": "text", "data": {"delta": ready_summary}}
                        break

            if debug.closing == "server_summary":
                break
            if all_malformed:
                malformed_streak += 1
                if malformed_streak >= 2:
                    stop, failure_category = (
                        StopReason.MALFORMED_OUTPUT,
                        ErrorCategory.MALFORMED_MODEL_OUTPUT,
                    )
                    break
                tracer.emit(
                    AgentRetry,
                    step,
                    reason=RetryReason.MALFORMED_MODEL_OUTPUT,
                    attempt=malformed_streak,
                )
            else:
                malformed_streak = 0
            if stop is StopReason.TOOL_CALL_LIMIT:
                pass  # below: the answer is asked for if the turn has time left
            elif stop is StopReason.TIME_LIMIT and held.draft is not None:
                pass  # below: the second look is asked for its conclusion
            elif stop is not StopReason.COMPLETED:
                break
            elif repeats >= MAX_REPEATS or unproductive >= MAX_UNPRODUCTIVE:
                stop = StopReason.REPEATED_CALLS
                failure_category = ErrorCategory.REPEATED_CALL
                stop_trigger = (
                    "identical_repeat" if repeats >= MAX_REPEATS else "unproductive_streak"
                )
            elif step >= max_steps:
                if extra_steps < limits.max_steps and time_is_left():
                    max_steps += 1
                    extra_steps += 1
                elif limits.use_time_left or held.draft is not None:
                    stop = StopReason.STEP_LIMIT
            if stop is not StopReason.COMPLETED:
                if conclude_look():
                    stop, stop_trigger, failure_category = StopReason.COMPLETED, None, None
                    continue
                if replaced_stop is None and held.draft is None and time_is_left():
                    # A count ended the tool calls and there is time: the model writes its answer in an
                    # ordinary call (thinking, the second look), not in the short closing call.
                    replaced_stop = (stop, stop_trigger, failure_category)
                    debug.replaced_stop = stop.value
                    stop, stop_trigger, failure_category = StopReason.COMPLETED, None, None
                    messages.append({"role": "user", "content": ANSWER_NOW_NOTICE})
                    max_steps = max(max_steps, step + 1)
                    continue
                break
            if (
                step == max_steps - 1
                and limits.max_steps > 1
                and not time_is_left()
                and messages
                and messages[-1].get("role") == "tool"
            ):
                # The next model call is the last one that may call tools: say so, so that a model that
                # calls tools first and writes last does not spend it on one more probe.
                messages[-1] = {
                    **messages[-1],
                    "content": f"{messages[-1]['content']}\n{STEP_BUDGET_NOTE}",
                }
            if held.draft is not None and messages and messages[-1].get("role") == "tool":
                messages[-1] = {
                    **messages[-1],
                    "content": f"{messages[-1]['content']}\n{second_look.AFTER_CHECK}",
                }
        else:
            if not restated:
                stop = StopReason.STEP_LIMIT

        summarised = False
        verified_close = _verified_free_field_close(pre, trace) if stop in CLOSING_STOPS else ""
        if verified_close:
            held.draft = None
            full_text.append(verified_close)
            order.append(verified_close)
            summarised = True
            debug.closing = "verified_route_summary"
            info.snapshot.record(trace, result_ids, debug, tracer)
            yield {"event": "text", "data": {"delta": verified_close}}
        if (
            not summarised
            and stop is StopReason.TIME_LIMIT
            and not full_text
            and held.draft is None
            and ctx.earlier_field_card is not None
            and not any(t.status == "ok" and not t.repeated and t.name != LOAD_TOOLS for t in trace)
        ):
            redisplayed = redisplay_field_card(ctx.earlier_field_card)
            order.append(redisplayed)
            recovered = "These rows come from the earlier checked card. The follow-up calculation remains open."
            full_text.append(recovered)
            order.append(recovered)
            summarised = True
            debug.closing = "server_summary"
            info.snapshot.record(trace, result_ids, debug, tracer)
            yield {"event": "card", "data": redisplayed.model_dump(mode="json")}
            yield {"event": "text", "data": {"delta": recovered}}
        if held.draft is not None:
            # The second look called tools and the turn ended before a new reply was written: the draft is
            # an answer, so it is shown, and the turn is not reported as cut.
            kept_draft, held.draft = held.draft, None
            full_text.append(kept_draft)
            order.append(kept_draft)
            debug.second_look = "kept"
            yield {"event": "text", "data": {"delta": kept_draft}}
            stop, stop_trigger, failure_category = StopReason.COMPLETED, None, None
        # A turn cut by the time limit gets the closing call too, with a short grace period beyond the limit
        # (`AgentLimits.wrap_up_grace_seconds`), unless the cut came while the model was already writing its
        # answer. Without it such a turn ended with no answer at all (tutor QA, 2026-12-07: 17 turns).
        grace = (
            limits.wrap_up_grace_seconds
            if stop is StopReason.TIME_LIMIT and not cut_mid_text and debug.llm_calls
            else 0.0  # a turn that never reached the model (no time at all) gets no extra call
        )
        if (
            not summarised
            and ((stop in WRAP_UP_STOPS and trace) or grace > 0)
            and remaining() + grace > MIN_WRAP_UP_SECONDS
        ):
            # One last call without tools, so the user gets what was and was not established.
            def closing_request(full: bool) -> list[dict[str, Any]]:
                """The messages of the closing call, fitted to the window."""
                bare = list(messages)
                if limits.keep_reasoning or full:
                    _without_carried(bare)
                notice = FULL_ENDING_NOTICE if full else WRAP_UP_NOTICE
                if stop is StopReason.TIME_LIMIT and not full:
                    notice += TIME_LIMIT_WRAP_UP_NOTE
                if full:
                    room = math.inf
                    if params is not None:
                        reserve = min(params.num_predict or 4096, params.num_ctx // 4)
                        room = (params.num_ctx - reserve) * CHARS_PER_TOKEN
                        room -= sum(message_chars(m) for m in bare) + len(notice) + 500
                    notice = _whole_reasoning(working, notice, room)
                elif limits.keep_reasoning:
                    notice = _reasoning_so_far(
                        working, notice, ANSWER_FROM_IT, CLOSING_REASONING, WRITE_NOW
                    )
                bare.append({"role": "user", "content": notice})
                if params is None or bare[0].get("role") != "system":
                    return bare
                # No tools are offered, but the notice may carry reasoning: the request is fitted like every other.
                kept, trimmed, shortened, current = fit_request(
                    bare[1 : 1 + kept_history],
                    bare[1 + kept_history :],
                    system_chars=len(str(bare[0]["content"])),
                    tools_chars=0,
                    num_ctx=params.num_ctx,
                    num_predict=params.num_predict,
                )
                debug.history_dropped = max(debug.history_dropped, dropped_before + trimmed)
                debug.history_shortened = max(debug.history_shortened, shortened)
                return [bare[0], *kept, *current]

            dropped_before = debug.history_dropped
            full_ending = limits.full_ending and bool(getattr(llm, "think", False))
            request = closing_request(full_ending)
            if full_ending and info.on_full_ending is not None:
                info.on_full_ending(closing_request(False))
            step += 1
            tracer.emit(
                LLMRequest,
                step,
                message_count=len(request),
                tool_count=0,
                window=params.num_ctx if params is not None else 0,
                groups_loaded=len(active),
                request_sha=request_sha(system_now, []),
            )
            summary = _Step()
            # Thinking off where the client can switch it off: this call only writes the answer from the
            # results so far, and a reasoning model could spend the whole reply budget before writing it.
            switch = getattr(llm, "without_thinking", None)
            closer = switch() if callable(switch) else llm
            # A tool-free closing call cannot substantiate a new result by pointing to an unrelated
            # checked card. Hold its displayed equations until they can be checked.
            time_limit_close = stop is StopReason.TIME_LIMIT
            no_evidence = (
                time_limit_close
                and not any(
                    not t.repeated
                    and t.name != LOAD_TOOLS
                    and (t.verified_latex or (t.evidence and t.evidence.accepted))
                    for t in trace
                )
                and not prior_known
                and not prior_evidence
                and not prior_results
            )
            hold_closing = bool(exploration_now().active) or time_limit_close or full_ending
            closing_ends = (
                time.monotonic() + remaining() + grace
            )  # when the short call must be done
            unfinished = ""  # what the full ending had written when it was cut
            if full_ending:
                full = _Step()
                async for ev in _model_step(
                    llm, request, [], FULL_ENDING_SECONDS, FULL_ENDING_THINKING, hold=True
                ):
                    if ev["event"] == "_step":
                        full = ev["data"]
                usable = bool(full.text.strip()) and not looks_like_tool_call(full.text)
                if usable and _finish(full) not in ("timeout", "length", "error"):
                    summary = full
                else:
                    # Cut, empty or failed: the short call answers, and it gets this reasoning too.
                    unfinished = full.text if usable else ""
                    debug.llm_calls.append(_wrap_up_debug(full, "full_ending"))
                    tracer.emit(AgentRetry, step, reason=RetryReason.THINKING_EXHAUSTED, attempt=1)
                    if full.thinking_tail:
                        working.append(full.thinking_tail)
                    request = closing_request(False)
                    full_ending = False
                    closing_ends = max(
                        closing_ends, time.monotonic() + limits.wrap_up_grace_seconds
                    )
            for attempt in () if full_ending else (1, 2):
                async for ev in _model_step(
                    closer, request, [], closing_ends - time.monotonic(), hold=hold_closing
                ):
                    if ev["event"] == "_step":
                        summary = ev["data"]
                    else:
                        yield ev
                written = bool(summary.text.strip()) and not looks_like_tool_call(summary.text)
                if (
                    written
                    or attempt == 2
                    or summary.error is not None
                    or summary.timed_out
                    or closing_ends - time.monotonic() <= MIN_WRAP_UP_SECONDS
                ):
                    break
                # A tool call, or nothing at all, where only words can be used: asked once more.
                debug.llm_calls.append(_wrap_up_debug(summary))
                tracer.emit(AgentRetry, step, reason=RetryReason.EMPTY_REPLY, attempt=1)
                request[-1] = {
                    "role": "user",
                    "content": f"{request[-1]['content']}\n{CLOSING_EMPTY_NOTE}",
                }
            if unfinished and (not summary.text.strip() or looks_like_tool_call(summary.text)):
                summary.text = unfinished  # part of an answer is better than none
            withheld_equation = False
            if time_limit_close and summary.text:
                closing_segments = split_segments(
                    summary.text, known_formulas(outputs) | prior_known
                )
                user_premises = {
                    formula
                    for message in user_messages
                    for _, formula in introduced_premises(split_segments(message, set()))
                }
                cited_premises = {
                    index
                    for index, formula in introduced_premises(closing_segments)
                    if formula in user_premises
                }
                # `n = 7` that the user gave, or a checked call was made with, is an input and not a claim.
                given_values = stated_inputs(
                    closing_segments,
                    [split_segments(message, set()) for message in user_messages],
                    trace,
                )
                # Chosen once, before the check: the check marks a claim it links to a tool result
                # `from_tool`, so a second selection after it would be shorter than `claims.segments`.
                claim_indices = [
                    index
                    for index, segment in enumerate(closing_segments)
                    if segment.type != "text"
                    and is_claim(segment.value)
                    and segment.status != "from_tool"
                    and index not in cited_premises
                    and index not in given_values
                ]
                claims = Block(
                    kind="text", segments=[closing_segments[index] for index in claim_indices]
                )
                if claims.segments and not no_evidence:
                    await _check_claims_in_budget(
                        [claims],
                        ctx,
                        trace,
                        0.0,
                        (),  # unverified equations from earlier model prose are not evidence
                        prior_assumptions,
                        prior_matrices,
                        prior_evidence,
                        prior_vectors,
                        scalar_names,
                    )
                # The position of each claim among the closing's formulas (`formula_spans` order).
                ordinal = {}
                count = 0
                for index, segment in enumerate(closing_segments):
                    if segment.type != "text":
                        ordinal[index] = count
                        count += 1
                unmarked = {
                    ordinal[index]
                    for index, segment in zip(claim_indices, claims.segments, strict=True)
                    if segment.status not in {"from_tool", "checked"}
                }
                withheld_equation = bool(unmarked)
                if withheld_equation:
                    debug.withheld_equations.extend(
                        segment.value
                        for segment in claims.segments
                        if segment.status not in {"from_tool", "checked"}
                    )
                    closing_kept = mark_formulas(
                        summary.text,
                        _worth_a_mark(closing_segments, ordinal, unmarked),
                        CLOSING_UNCHECKED_MARK,
                    )
                    prose = leave_out_formulas(
                        summary.text, set(range(len(formula_spans(summary.text)))), ""
                    )
                    words = re.sub(r"[\s\W]+", "", prose)
                    if len(words) >= MIN_KEPT_CLOSING_CHARS:
                        summary.text = closing_kept.rstrip() + "\n\n" + CLOSING_UNCHECKED_NOTE
                    elif no_evidence:
                        summary.text = "No tool result arrived to verify the requested calculation."
                    else:
                        summary.text = (
                            "The checked results are shown in the tool cards. "
                            "I did not verify the conclusion of the requested calculation."
                        )
            if summary.text and hold_closing:
                guarded = ""
                async for gev in guard_reply(summary.text, False, step, closing=True):
                    if gev["event"] == "_text":
                        guarded = gev["data"]
                    else:
                        yield gev
                summary.text = guarded
            debug.llm_calls.append(
                _wrap_up_debug(summary, "full_ending" if full_ending else "wrap_up")
            )
            tracer.emit(
                LLMResponse,
                step,
                latency_ms=summary.latency_ms,
                first_token_ms=summary.first_token_ms,
                finish_reason=_finish(summary),
                text_chars=len(summary.text),
                tokens_in=summary.usage.prompt_tokens if summary.usage else None,
                tokens_out=summary.usage.completion_tokens if summary.usage else None,
            )
            if summary.text.strip() and not looks_like_tool_call(summary.text):
                full_text.append(summary.text)
                order.append(summary.text)
                summarised = True
                debug.closing = (
                    "server_summary"
                    if withheld_equation and CLOSING_UNCHECKED_NOTE not in summary.text
                    else "model_wrap_up"
                )
        if stop in CLOSING_STOPS and not summarised:
            closing = closing_summary(trace)
            if closing:
                full_text.append(closing)
                order.append(closing)
                debug.closing = "server_summary"
        if stop is not StopReason.COMPLETED and not debug.closing:
            debug.closing = "none"
    except Exception as exc:
        failure_category = ErrorCategory.TOOL_FAILURE
        failure_site = error_fields(exc)  # class and location only, never the message
        if held.draft is not None:
            # The second look failed, not the reply it was about: the draft is the answer. The error is still
            # recorded (its site on `agent.stopped`).
            stop, stop_trigger = StopReason.COMPLETED, None
            kept_draft, held.draft = held.draft, None
            full_text.append(kept_draft)
            order.append(kept_draft)
            debug.second_look = "kept"
            yield {"event": "text", "data": {"delta": kept_draft}}
        else:
            stop = StopReason.INTERNAL_ERROR
            failure = "The assistant hit an internal error."
            failure_kind = "internal"

    # ---- the end of the turn: one place builds the message, whatever way the turn ended ----------
    # A label the model wrote on a displayed formula is dropped before the reply is split and numbered. A
    # formula that is already numbered as written (a tool result of this or an earlier turn, a formula of
    # the conversation) is left as it is.
    as_written = formulas_numbered_as_written(order, outputs, prior_known, prior_quoted, equations)
    if stop is StopReason.COMPLETED and len(full_text) > 1:
        # Words written beside the tool calls that the finished answer says again are shown once, in the answer.
        answer = full_text[-1]
        first = {t: without_said_again(t, answer) for t in full_text[:-1] if t != answer}
        full_text = [first.get(t, t) for t in full_text]
        order = [first.get(i, i) if isinstance(i, str) else i for i in order]
        full_text, order = [t for t in full_text if t], [i for i in order if i != ""]
    # Only the server writes a verification note: one the model copied from an earlier reply is dropped.
    raw, removed_labels = strip_equation_tags(
        without_copied_note("\n\n".join(full_text)).strip(), as_written
    )
    order = [
        strip_equation_tags(without_copied_note(i), as_written)[0] if isinstance(i, str) else i
        for i in order
    ]
    debug.removed_labels = removed_labels
    if stop is not StopReason.COMPLETED:
        sentence = STOP_SENTENCES[stop]
        raw = (raw + "\n\n" if raw else "") + sentence
        order.append(sentence)
    known = known_formulas(outputs) | prior_known
    quoted = {**prior_quoted, **quoted_formulas(outputs)}
    blocks = [
        Block(kind="card", card=item)
        if isinstance(item, Card)
        else Block(kind="text", segments=split_segments(item, known, quoted))
        for item in order
    ]
    if _pending_claims(blocks):  # formulas the model wrote are about to be tested: tell the user
        yield {"event": "phase", "data": {"phase": "checking"}}
    claims_started = time.monotonic()
    debug.claims, debug.claim_check, debug.claim_check_site = await _check_claims_in_budget(
        blocks,
        ctx,
        trace,
        remaining(),
        prior_relations,
        prior_assumptions,
        prior_matrices,
        prior_evidence,
        prior_vectors,
        scalar_names,
    )
    claims_ms = _ms(claims_started)
    # Check the explanation separately from the cards it accompanies.
    # A claim the user made that a tool could not compare (or found wrong) and the reply still calls true: counted too.
    debug.unbacked_verification_claims = unbacked_claims(
        _prose_of(blocks), trace, prior_evidence
    ) + uncompared_claims(_prose_of(blocks), trace)
    unsupported = bool(debug.unbacked_verification_claims)
    unchecked = unchecked_claimed_formulas(
        blocks, trace, prior_evidence, [split_segments(m, set()) for m in user_messages]
    )
    debug.unbacked_verification_claims += len(unchecked)
    debug.uncompared_gamma_verdicts = uncompared_gamma_verdicts(user_text, _prose_of(blocks), trace)
    # Keep the researcher's derivation visible. Report the scope of the
    # evidence in both the live stream and the persisted answer.
    warning = ""
    if any(
        segment.differs or segment.status == "contradicted"
        for block in blocks
        for segment in block.segments
    ):
        warning = "Check the marked equations before using this result. At least one conflicts with the checked evidence or fails under the stated assumptions."
    elif replaced := unchecked_replacements(user_text, blocks):
        warning = replacement_note(replaced)
    elif unsupported or debug.uncompared_gamma_verdicts:
        warning = "The available checks do not support every verification claim in this explanation. Treat those claims as unconfirmed."
    elif unchecked:  # the only gap is a formula: name it, and leave the rest of the reply alone
        warning = unchecked_note(unchecked)
    reply_blocks = list(blocks)
    if warning:
        notice = NOTE_LABEL + warning
        raw += "\n\n" + notice
        blocks.append(Block(kind="text", segments=split_segments(notice, set())))
        yield {"event": "text", "data": {"delta": "\n\n" + notice}}
    reused_before = equations.reused if equations is not None else 0
    if equations is not None:  # numbers are assigned here, in reading order, never by the model
        number_blocks(blocks, equations, result_ids)
    # A lone symbol (`\\theta`) asserts nothing: it is not counted as a formula that lacks evidence. An
    # expression that is not a relation still counts, and is not sent to the claim checker.
    formulas = [
        s
        for b in reply_blocks  # not the note, which repeats formulas of the reply
        if b.kind == "text"
        for s in b.segments
        if s.type != "text" and not is_lone_symbol(s.value)
    ]
    backed = sum(1 for s in formulas if s.status in ("from_tool", "checked", "conditional"))
    debug.formulas, debug.formulas_with_evidence = len(formulas), backed
    debug.evidence_pct = round(100 * backed / len(formulas), 1) if formulas else None
    statuses = [c.status for c in debug.claims]
    if debug.claim_check != "none":
        tracer.emit(
            VerificationCompleted,
            scope="claims",
            check="claims",
            accepted=debug.claim_check == "ok",
            reason=(
                "verified"
                if debug.claim_check == "ok"
                else "timeout"
                if debug.claim_check == "timeout"
                else "error"
            ),
            verify_ms=claims_ms,
            claims=len(debug.claims),
            claims_holding=statuses.count("holds") + statuses.count("supported"),
            claims_conditional=statuses.count("conditional"),
            claims_contradicted=statuses.count("fails"),
            claims_unchecked=len(debug.claims)
            - sum(statuses.count(s) for s in ("holds", "supported", "conditional", "fails")),
            **debug.claim_check_site,
        )
    debug.duration_ms = _ms(started)
    debug.routed_calls = sum(1 for t in trace if t.routed)
    debug.error = failure
    debug.error_kind = failure_kind
    debug.error_site = failure_site
    debug.stop_reason = stop.value
    debug.stop_trigger = stop_trigger
    debug.dead_end_tools = sorted({t.name for t in trace if t.policy == "dead_end" and t.name})
    debug.diagnosis = diagnose(trace, debug)
    in_tokens = [c.prompt_tokens for c in debug.llm_calls if c.prompt_tokens is not None]
    out_tokens = [c.completion_tokens for c in debug.llm_calls if c.completion_tokens is not None]
    tracer.emit(
        AgentStopped,
        reason=stop,
        steps=len(debug.llm_calls),
        tool_calls=len(trace),
        routed_calls=debug.routed_calls,
        error_category=failure_category,
        stop_trigger=stop_trigger,
        closing=debug.closing or None,
        **failure_site,
    )
    tracer.emit(
        AgentCompleted,
        status="ok" if failure is None else "error",
        total_ms=debug.duration_ms,
        steps=len(debug.llm_calls),
        tool_calls=len(trace),
        routed_calls=debug.routed_calls,
        tool_errors=sum(1 for t in trace if t.status == "error"),
        invalid_calls=sum(1 for t in trace if t.arguments_valid is False),
        repeated_calls=repeats,
        llm_ms=sum(c.ms for c in debug.llm_calls),
        tool_ms=sum(t.duration_ms or 0 for t in trace),
        engine_ms=sum(t.engine_ms or 0 for t in trace),
        queue_ms=queue_total,
        verify_ms=claims_ms,
        tokens_in=sum(in_tokens) if in_tokens else None,
        tokens_out=sum(out_tokens) if out_tokens else None,
        formulas=debug.formulas,
        formulas_with_evidence=debug.formulas_with_evidence,
        evidence_pct=debug.evidence_pct,
        equation_labels_removed=len(debug.removed_labels),
        unbacked_verification_claims=debug.unbacked_verification_claims,
        equations_reused=(equations.reused - reused_before) if equations is not None else 0,
        equation_aliases_resolved=equations.aliases_resolved if equations is not None else 0,
        stop_reason=stop,
        error_category=failure_category,
        events_dropped=tracer.dropped,
        tools_called=list(dict.fromkeys(name for name, _, _ in outcomes)),
        failed_tools=list(dict.fromkeys(n for n, _, kind in outcomes if kind == "failure")),
        declined_tools=list(dict.fromkeys(n for n, _, kind in outcomes if kind == "answer")),
        first_failure_code=next((c for _, c, kind in outcomes if kind == "failure" and c), None),
        **failure_site,
    )
    debug.events = list(tracer.events)
    debug.events_dropped = tracer.dropped
    final = AssistantMessage(
        text=raw,
        blocks=blocks,
        trace=trace,
        truncated=stop is not StopReason.COMPLETED,
        debug=debug,
        stop_reason=stop.value,
        context_trimmed=debug.history_dropped,
    )
    if failure is not None:
        yield {
            "event": "error",
            "data": {
                "message": failure,
                "debug": debug.model_dump(mode="json"),
                "trace": [t.model_dump(mode="json") for t in trace],
            },
        }
    yield {"event": "message", "data": final.model_dump(mode="json")}


def formulas_numbered_as_written(
    order: Sequence[str | Card],
    outputs: list[ToolOutput],
    prior_known: set[str],
    prior_quoted: Mapping[str, str],
    equations: EquationTable | None,
) -> Callable[[str], bool]:
    """Whether a displayed formula the model wrote is one that is numbered as it stands: the conversation's
    equations, results and quoted formulas of earlier turns, and the cards and tool formulas of this one.
    The model restating one of them cannot change it (see `equations.strip_label`)."""
    keys = (
        set(prior_known)
        | set(prior_quoted)
        | known_formulas(outputs)
        | set(quoted_formulas(outputs))
    )
    for item in order:
        if isinstance(item, Card):
            latex = result_formula(item.type, item.data)
            if latex is not None:
                keys.add(normalize(latex))
    index = equations.index if equations is not None else {}
    return lambda body: (key := normalize(body)) in keys or key in index


def matrix_names(trace: Sequence[TraceStep | dict[str, Any]]) -> set[str]:
    """Names this conversation declared as matrices: in `matrix_calculus` calls, or as
    `noncommutative` in the assumptions of any tool call (a refused or failed call counts: the
    cautious reading)."""
    names: set[str] = set()
    for step in trace:
        name = step.name if isinstance(step, TraceStep) else step.get("name")
        arguments = step.arguments if isinstance(step, TraceStep) else step.get("arguments", {})
        if not isinstance(arguments, dict):
            continue
        if name == "matrix_calculus":
            for decl in arguments.get("matrices", []) or []:
                if isinstance(decl, dict) and isinstance(decl.get("name"), str):
                    names.add(decl["name"])
        declared = arguments.get("assumptions")
        if isinstance(declared, dict):
            names.update(
                str(n)
                for n, items in declared.items()
                if isinstance(items, list) and "noncommutative" in items
            )
    return names


def vector_names(trace: Sequence[TraceStep | dict[str, Any]]) -> set[str]:
    """Names this conversation declared as vector fields in `vector_calculus` calls (a refused or
    failed call counts: the cautious reading)."""
    names: set[str] = set()
    for step in trace:
        name = step.name if isinstance(step, TraceStep) else step.get("name")
        arguments = step.arguments if isinstance(step, TraceStep) else step.get("arguments", {})
        if name != "vector_calculus" or not isinstance(arguments, dict):
            continue
        for decl in arguments.get("fields", []) or []:
            if (
                isinstance(decl, dict)
                and decl.get("kind") == "vector"
                and isinstance(decl.get("name"), str)
            ):
                names.add(decl["name"])
    return names


def momentum_names(trace: Sequence[TraceStep | dict[str, Any]]) -> set[str]:
    """Names a `dirac_algebra` call listed in `momenta` (a refused or failed call counts), in both spellings
    the prose uses (`p1` and `p_1`). They are four-vectors: for the CLAIM CHECKER only (a claim about them is
    left unverified, never sampled as scalars). Not part of `vector_names`: that one feeds tool refusals."""
    names: set[str] = set()
    for step in trace:
        name = step.name if isinstance(step, TraceStep) else step.get("name")
        arguments = step.arguments if isinstance(step, TraceStep) else step.get("arguments", {})
        if name != "dirac_algebra" or not isinstance(arguments, dict):
            continue
        momenta = arguments.get("momenta")
        for item in momenta if isinstance(momenta, list) else []:
            if not isinstance(item, str):
                continue
            plain = item.strip().replace("{", "").replace("}", "")
            if not re.fullmatch(r"[A-Za-z]+(?:_?\d+)?", plain):
                continue
            names.add(plain)
            match = re.fullmatch(r"([A-Za-z]+)_?(\d+)", plain)
            if match:
                names |= {f"{match[1]}{match[2]}", f"{match[1]}_{match[2]}"}
    return names


def _reserve(limits: AgentLimits, last_call_seconds: float = 0.0) -> float:
    """Seconds below which no new model call starts: `AgentLimits.wrap_up_reserve_seconds`, or the length of the
    turn's last model call if that is longer (a call is likely to take about as long), at most a quarter of the
    turn. None in a short turn (under four times the reserve)."""
    reserve = limits.wrap_up_reserve_seconds
    if limits.max_seconds < 4 * reserve:
        return 0.0
    return max(reserve, min(last_call_seconds, limits.max_seconds / 4))


def _last_call_seconds(debug: TurnDebug) -> float:
    return debug.llm_calls[-1].ms / 1000 if debug.llm_calls else 0.0


def _claim_verdict(data: Mapping[str, Any]) -> str | None:
    """The engine's verdict on a value the user claimed, from a card's own data (closed vocabulary only)."""
    verdict = data.get("claim_verdict")
    return verdict if verdict in ("confirmed", "differs", "not_confirmed") else None


def _computed_number(output: ToolOutput) -> list[str]:
    """The exact value and the decimal of a call whose input was already a number, as the tool gave them."""
    if not output.gave_value or output.status != "unchanged":
        return []
    result = output.card.data.get("result")
    data = result if isinstance(result, Mapping) else output.card.data
    texts = (data.get("result_latex") or data.get("input_latex"), data.get("decimal"))
    return [t for t in texts if isinstance(t, str) and t]


def _prose_of(blocks: list[Block]) -> list[str]:
    """The model's own text of this turn, formulas put back in `$...$`, to read declarations from."""
    texts: list[str] = []
    for b in blocks:
        if b.kind == "text":
            texts.append(
                "".join(s.value if s.type == "text" else f"${s.value}$" for s in b.segments)
            )
    return texts


MAX_CLAIMS = 12
MAX_EVIDENCE = 40
# An equation or inequality is a claim Minerva can test; a lone symbol such as `r` or `\\theta` is not
# (same rule as `isClaim` in apps/web/src/components/chat/rich-text.tsx).
_RELATION = re.compile(
    r"=|<|>|≈|\\(?:le|ge|leq|geq|neq|ne|approx|equiv|sim|simeq|propto|to|implies)\b"
)


def is_claim(latex: str) -> bool:
    return _RELATION.search(latex) is not None


_PREMISE_INTRODUCTION = re.compile(
    r"\b(?:let|define|set|assume|given|with)(?: your(?: (?:definition|assumption))?)?\s*:?\s*$",
    re.IGNORECASE,
)


def introduced_premises(segments: Sequence[Segment]) -> list[tuple[int, str]]:
    """Equations the prose introduces as premises, rather than asserts as results."""
    return [
        (index, normalize(formula.value))
        for index, (previous, formula) in enumerate(pairwise(segments), start=1)
        if previous.type == "text"
        and formula.type != "text"
        and is_claim(formula.value)
        and _PREMISE_INTRODUCTION.search(previous.value)
    ]


# A symbol on its own: a letter or Greek command, optionally accented, subscripted or primed (`\\theta`,
# `m`, `x_1`, `\\dot{\\phi}`, `p_{\\theta}`). Naming it asserts nothing, so there is nothing to verify.
_LONE_SYMBOL = re.compile(
    r"\s*(?:\\(?:dot|ddot|bar|hat|vec|tilde)\s*\{\s*)?(?:\\[A-Za-z]+|[A-Za-z])\s*\}?"
    r"(?:_\s*(?:\{[^{}]*\}|\\[A-Za-z]+|\w))?(?:'+)?\s*"
)


def is_lone_symbol(latex: str) -> bool:
    return _LONE_SYMBOL.fullmatch(latex) is not None


def claim_evidence(
    trace: Sequence[TraceStep], prior: Sequence[Mapping[str, Any]] = ()
) -> list[ClaimEvidence]:
    """The verified equations of this conversation, newest last, for linking the model's equations to them.

    Only formulas a verified result produced (`verified_latex`) and that are equations. How each was
    established comes from the engine's own result; a result without a symbolic zero is `numeric`.
    """
    rows: list[Mapping[str, Any]] = [*prior, *(step.model_dump() for step in trace)]
    found: list[ClaimEvidence] = []
    for row in rows:
        if row.get("status") not in ("ok", None) or row.get("repeated"):
            continue
        evidence = row.get("evidence") or {}
        symbolic = isinstance(evidence, Mapping) and evidence.get("check") == "symbolic_zero"
        roles = row.get("formula_roles") or {}
        for latex in row.get("verified_latex") or []:
            if "=" not in latex and roles.get(latex) != "statmech_expansion":
                continue
            found.append(
                ClaimEvidence(
                    latex=latex,
                    source=str(row.get("result_id") or ""),
                    basis="symbolic" if symbolic else "numeric",
                    role=str(roles.get(latex, "")),
                    variables=[str(v) for v in row.get("variables") or []],
                    restrictions=[str(r) for r in row.get("restrictions") or []],
                )
            )
    return found[-MAX_EVIDENCE:]


def series_evidence(
    trace: Sequence[TraceStep], prior: Sequence[Mapping[str, Any]] = ()
) -> list[SeriesEvidence]:
    """The Taylor series the series tool verified in this conversation, newest last (`claim_evidence.SeriesIndex`).

    Read from the typed record the tool stored (`TraceStep.series`), never from the model's text or the card."""
    rows: list[Mapping[str, Any]] = [*prior, *(step.model_dump() for step in trace)]
    found: list[SeriesEvidence] = []
    for row in rows:
        record = row.get("series")
        if not isinstance(record, Mapping) or row.get("repeated"):
            continue
        if row.get("status") not in ("ok", None):
            continue
        try:
            found.append(SeriesEvidence(**{**record, "source": str(row.get("result_id") or "")}))
        except ValueError:
            continue  # a malformed stored record contributes nothing
    return found[-MAX_EVIDENCE:]


def place_evidence(
    trace: Sequence[TraceStep], prior: Sequence[Mapping[str, Any]] = ()
) -> list[PointEvidence]:
    """The places verified `complex_plane` calls named in this conversation (`point_evidence.py`), newest last.

    Read from the typed record the tool stored (`TraceStep.places`), never from the model's text or the card."""
    rows: list[Mapping[str, Any]] = [*prior, *(step.model_dump() for step in trace)]
    found: list[PointEvidence] = []
    for row in rows:
        record = row.get("places")
        if not isinstance(record, Mapping) or row.get("repeated"):
            continue
        if row.get("status") not in ("ok", None):
            continue
        try:
            found.append(PointEvidence(**{**record, "source": str(row.get("result_id") or "")}))
        except ValueError:
            continue  # a malformed stored record contributes nothing
    return found[-MAX_EVIDENCE:]


def operation_evidence(
    trace: Sequence[TraceStep], prior: Sequence[Mapping[str, Any]] = ()
) -> list[OperationEvidence]:
    """The derivatives and integrals tools verified in this conversation, newest last (`operation_evidence.py`).

    Read from the typed record the tool stored (`TraceStep.operation`), never from the model's text or the card. The
    restrictions of the step (its own and the ones it inherited from a reused result) join the record's own
    (an integral's convergence conditions)."""
    rows: list[Mapping[str, Any]] = [*prior, *(step.model_dump() for step in trace)]
    found: list[OperationEvidence] = []
    for row in rows:
        record = row.get("operation")
        if not isinstance(record, Mapping) or row.get("repeated"):
            continue
        if row.get("status") not in ("ok", None):
            continue
        try:
            own = [str(r) for r in record.get("restrictions") or []]
            more = [str(r) for r in row.get("restrictions") or [] if str(r) not in own]
            found.append(
                OperationEvidence(
                    **{
                        **record,
                        "source": str(row.get("result_id") or ""),
                        "restrictions": [*own, *more],
                    }
                )
            )
        except ValueError:
            continue  # a malformed stored record contributes nothing
    return found[-MAX_EVIDENCE:]


def _supported_note(result: Any) -> str:
    if result.evidence_rule == "series":
        return f"{result.detail}."
    where = (
        " It holds where " + ", ".join(f"${r}$" for r in result.restrictions)
        if result.restrictions
        else ""
    )
    basis = (
        "equivalent by a symbolic zero"
        if result.evidence_basis == "symbolic"
        else "equivalent when sampled"
    )
    return f"{result.detail}; {basis}.{where}"


CLAIM_CHECK_MIN_SECONDS = 2.0  # the claim check may run a little past the deadline, never unbounded


async def _check_claims_in_budget(
    blocks: list[Block],
    ctx: ToolContext,
    trace: list[TraceStep],
    seconds_left: float,
    prior_relations: Sequence[str] = (),
    prior_assumptions: dict[str, list[str]] | None = None,
    prior_matrices: Sequence[str] = (),
    prior_evidence: Sequence[Mapping[str, Any]] = (),
    prior_vectors: Sequence[str] = (),
    scalar_names: Collection[str] = (),
) -> tuple[list[ClaimDebug], str, dict[str, Any]]:
    """Run the claim check inside what is left of the turn's time.

    On any failure the claims stay unchecked, and the reason is recorded: `none` (nothing to check),
    `ok`, `timeout` or `error`. "Could not check" is never the same as "nothing to check". An `error`
    also returns where it was raised (`error_fields`: class, module and line of our code, never the
    message); the third value is empty otherwise.
    """
    if not _pending_claims(blocks):
        return [], "none", {}
    try:
        report = await _cancellable(
            max(seconds_left, CLAIM_CHECK_MIN_SECONDS),
            check_model_claims,
            blocks,
            ctx,
            trace,
            prior_relations,
            prior_assumptions,
            prior_matrices,
            prior_evidence,
            prior_vectors,
            scalar_names,
        )
        return report, "ok", {}
    except TimeoutError:
        return [], "timeout", {}
    except Exception as exc:
        return [], "error", error_fields(exc)


def _pending_claims(blocks: list[Block]) -> list[Any]:
    return [
        s
        for b in blocks
        if b.kind == "text"
        for s in b.segments
        if s.type != "text"
        and s.status == "unchecked"
        and len(s.value) <= 500
        and is_claim(s.value)
    ][:MAX_CLAIMS]


async def check_model_claims(
    blocks: list[Block],
    ctx: ToolContext,
    trace: list[TraceStep],
    prior_relations: Sequence[str] = (),
    prior_assumptions: dict[str, list[str]] | None = None,
    prior_matrices: Sequence[str] = (),
    prior_evidence: Sequence[Mapping[str, Any]] = (),
    prior_vectors: Sequence[str] = (),
    scalar_names: Collection[str] = (),
) -> list[ClaimDebug]:
    """Test the equations the model wrote itself; mark them checked, contradicted or unchecked.

    Assumptions the model declared in its own tool calls apply to its claims too (an equation about
    a positive x is checked for positive x), as do those of earlier turns. An equation with a symbol
    on one side only is a relation, not an identity: it is never called false by sampling, only
    checked against definitions stated earlier (`prior_relations`, then the model's own formulas in
    order), and the result names them.
    """
    pending = _pending_claims(blocks)
    if not pending:
        return []
    assumptions: dict[str, list[str]] = dict(prior_assumptions or {})
    for step in trace:
        declared = step.arguments.get("assumptions")
        if isinstance(declared, dict):
            for name, items in declared.items():
                if isinstance(items, list):
                    assumptions[str(name)] = [str(i) for i in items if not read_bound(str(i))]
    # What the reply itself declares, minus what the conversation settled as scalars (`r = |\\mathbf{r}|`,
    # or the user's word): the reply repeating "the position vector" must not undo that for its own claims.
    said_matrices, said_vectors = declared_in_reply(_prose_of(blocks), scalar_names)
    # A name a verified tool result typed as a scalar (`C_3` of a discovery result, a coordinate) is not a vector
    # because the reply calls the constants "the Laplace-Runge-Lenz vector" (#146). Only the reply's own prose is
    # corrected: a vector_calculus field, a user declaration and the notation test in `claims` are untouched.
    typed = typed_scalar_names([*prior_evidence, *(s.model_dump() for s in trace)])
    said_vectors -= typed
    # Likewise for matrices: "with the transfer matrix, $Z = \\mathrm{tr}\\, T^N$" does not make the verified
    # statistical-mechanics quantities `Z` and `N` matrices (QA re-test).
    said_matrices -= typed
    matrices = matrix_names(trace) | set(prior_matrices) | said_matrices
    results = await run_in_threadpool(
        ctx.engine.check_claims,
        [s.value for s in pending],
        assumptions,
        list(prior_relations),
        sorted(matrices),
        sorted(said_vectors | set(prior_vectors) | vector_names(trace) | momentum_names(trace)),
        claim_evidence(trace, prior_evidence),
        series_evidence(trace, prior_evidence),
        operation_evidence(trace, prior_evidence),
        place_evidence(trace, prior_evidence),
    )
    report: list[ClaimDebug] = []
    for segment, result in zip(pending, results, strict=True):
        report.append(
            ClaimDebug(
                value=segment.value,
                status=str(result.status),
                detail=result.detail,
                kind=result.kind,
                given=list(result.given),
                evidence_source=result.evidence_source,
                evidence_rule=result.evidence_rule,
                evidence_basis=result.evidence_basis,
            )
        )
        if result.status == "supported":
            # The same statement as a result a tool verified, found by mathematics, not by spelling.
            segment.status = "from_tool"
            segment.note = _supported_note(result)
        elif result.status == "holds":
            segment.status = "checked"
        elif result.status == "conditional":
            segment.status = "conditional"
            segment.note = result.detail
        elif result.status == "fails":
            segment.status = "contradicted"
            segment.note = result.detail
        elif result.evidence_rule == "mismatch":
            # The tool's own name with a provably different right side: still unchecked (never "false"), but
            # marked so the reader sees that it differs from the verified equation the note names.
            segment.differs = True
            segment.note = result.detail
        elif result.status == "not_identity" or result.kind == "relation":
            segment.note = result.detail  # stays unchecked; the reason is shown, never "false"
    return report
