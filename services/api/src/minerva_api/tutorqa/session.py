"""One tutoring session: the student and Minerva take turns until the student is done or the turns run out.

Counters are read from Minerva's own stored replies (trace, evidence, segment marks, stop reason), not from
the judge, so they are exact and comparable across runs.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .actors import Student
from .minerva import MinervaBackend, Reply, is_lone_formula
from .problems import Problem

EndReason = Literal[
    "student_solved", "student_gave_up", "max_turns", "minerva_error", "student_error"
]
# Stop reasons of a Minerva turn that ended early (tracing.StopReason).
EARLY_STOPS = frozenset(
    {
        "step_limit",
        "tool_call_limit",
        "time_limit",
        "repeated_calls",
        "output_limit",
        "model_error",
        "malformed_output",
        "internal_error",
    }
)
FAILED_STATUSES = frozenset(
    {"parse_error", "error", "resource_limit", "not_verified", "internal_error", "timeout"}
)


@dataclass
class Turn:
    speaker: Literal["student", "minerva"]
    text: str
    seconds: float = 0.0
    message: dict[str, Any] | None = None  # Minerva's stored message (blocks, trace, debug)
    partial_message: dict[str, Any] | None = None  # emitted events when no final message arrived
    error: str = ""


@dataclass
class Session:
    problem: Problem
    backend: str  # the model label under test
    turns: list[Turn] = field(default_factory=list)
    end_reason: EndReason = "max_turns"
    seconds: float = 0.0
    model: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def dialogue(self) -> list[tuple[str, str]]:
        return [(t.speaker, t.text) for t in self.turns]

    def minerva_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "minerva"]

    def transcript(self) -> str:
        lines = []
        for t in self.turns:
            who = "Student" if t.speaker == "student" else "Minerva"
            body = t.text or (f"(no reply: {t.error})" if t.error else "(empty)")
            lines.append(f"### {who}\n\n{body}")
        return "\n\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return {
            "problem": self.problem.descriptor(),
            "backend": self.backend,
            "model": self.model,
            "end_reason": self.end_reason,
            "seconds": round(self.seconds, 2),
            "note": self.note,
            "turns": [asdict(t) for t in self.turns],
            "counters": counters(self),
        }


async def run_session(
    problem: Problem, student: Student, minerva: MinervaBackend, *, max_turns: int = 6
) -> Session:
    """Up to `max_turns` student messages, each answered by Minerva. Never raises."""
    session = Session(problem=problem, backend=minerva.label)
    started = time.monotonic()
    try:
        conversation = await minerva.start()
    except Exception as exc:
        session.end_reason, session.note = "minerva_error", f"could not start: {type(exc).__name__}"
        return session
    # The label can name the deployed model only once the backend has signed in (`HttpMinerva._sign_in`); read
    # before `start`, sessions run in parallel were split between "deployed" and "deployed:<model>".
    session.backend = minerva.label
    for number in range(1, max_turns + 1):
        try:
            said = await student.next_message(problem, session.dialogue(), last=number == max_turns)
        except Exception as exc:
            session.end_reason, session.note = "student_error", f"student: {type(exc).__name__}"
            break
        if said.text:
            session.turns.append(Turn(speaker="student", text=said.text))
        if (
            said.text and not said.done
        ):  # a closing "thanks" is not sent: it would only add a turn to score
            reply: Reply = await minerva.send(conversation, said.text)
            session.turns.append(
                Turn(
                    speaker="minerva",
                    text=reply.text,
                    seconds=reply.seconds,
                    message=reply.message,
                    partial_message=reply.partial_message,
                    error=reply.error,
                )
            )
            if reply.model and not session.model:
                session.model = reply.model
            if reply.message is None:
                session.end_reason = "minerva_error"
                break
        if said.done:
            session.end_reason = "student_solved" if said.done == "solved" else "student_gave_up"
            break
    session.seconds = time.monotonic() - started
    release = getattr(
        minerva, "finished", None
    )  # a pool of hosts frees the host for the next session
    if release is not None:
        release(conversation)
    return session


def counters(session: Session) -> dict[str, Any]:
    """Exact numbers from Minerva's replies. Ids, counts and fixed words only: safe to store and compare."""
    statuses: Counter[str] = Counter()
    error_categories: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    marks: Counter[str] = Counter()
    stops: Counter[str] = Counter()
    triggers: Counter[str] = Counter()
    closings: Counter[str] = Counter()
    lone_unchecked = 0  # unchecked marks on a single symbol or number: not claims
    cut_reply_chars: list[int] = []  # length of each reply whose turn stopped early
    accepted = tool_calls = empty_searches = dead_end_refusals = 0
    errors: list[str] = []
    seconds: list[float] = []
    for turn in session.minerva_turns():
        seconds.append(turn.seconds)
        if turn.error:
            errors.append(turn.error)
        message = turn.message or {}
        if stop := message.get("stop_reason"):
            stops[str(stop)] += 1
            if stop in EARLY_STOPS:
                cut_reply_chars.append(len(str(message.get("text") or "")))
        debug = message.get("debug") or {}
        if debug.get("stop_trigger"):
            triggers[str(debug["stop_trigger"])] += 1
        if debug.get("closing"):
            closings[str(debug["closing"])] += 1
        for step in message.get("trace") or []:
            tool_calls += 1
            if step.get("status") == "no_results":
                empty_searches += 1
            if step.get("policy") == "dead_end":
                dead_end_refusals += 1
            tools[str(step.get("name"))] += 1
            status = str(step.get("status") or "unknown")
            statuses[status] += 1
            if step.get("error_category"):
                error_categories[str(step["error_category"])] += 1
            evidence = step.get("evidence") or {}
            if evidence.get("accepted"):
                accepted += 1
        for block in message.get("blocks") or []:
            for seg in block.get("segments") or []:
                if seg.get("type") != "text" and seg.get("status"):
                    marks[str(seg["status"])] += 1
                    if seg["status"] == "unchecked" and is_lone_formula(str(seg.get("value", ""))):
                        lone_unchecked += 1
    tool_failures = sum(n for s, n in statuses.items() if s in FAILED_STATUSES)
    return {
        "end_reason": session.end_reason,
        "student_turns": sum(1 for t in session.turns if t.speaker == "student"),
        "minerva_turns": len(seconds),
        "minerva_seconds": round(sum(seconds), 2),
        "max_turn_seconds": round(max(seconds), 2) if seconds else 0.0,
        "tool_calls": tool_calls,
        "tools": dict(tools),
        "tool_statuses": dict(statuses),
        "tool_failures": tool_failures,
        "error_categories": dict(error_categories),
        "accepted_results": accepted,
        "formula_marks": dict(marks),
        # Claims only: a lone symbol or number is not a claim (the server's own rule, `is_lone_symbol`).
        "unchecked_formulas": marks.get("unchecked", 0) - lone_unchecked,
        "unchecked_symbols": lone_unchecked,
        "contradicted_formulas": marks.get("contradicted", 0),
        "stop_reasons": dict(stops),
        "early_stops": sum(n for s, n in stops.items() if s in EARLY_STOPS),
        "stop_triggers": dict(triggers),
        "closings": dict(closings),
        "cut_reply_chars": cut_reply_chars,
        "empty_searches": empty_searches,
        "dead_end_refusals": dead_end_refusals,
        "errors": errors,
    }


def deterministic_categories(c: dict[str, Any]) -> list[str]:
    """Failure categories that need no judge: read from the counters."""
    found: list[str] = []
    if c["errors"] or c["end_reason"] == "minerva_error":
        found.append("minerva_turn_failed")
    if c["early_stops"]:
        found.append("turn_cut_short")
    if c["tool_failures"]:
        found.append("tool_failure")
    if c["contradicted_formulas"]:
        found.append("contradicted_formula_shown")
    if c["tool_calls"] == 0 and c["minerva_turns"]:
        found.append("no_tool_calls")
    if c["max_turn_seconds"] > 60:
        found.append("slow_turn")
    return found


def stops_summary(sessions: Sequence[Session]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for s in sessions:
        total.update(counters(s)["stop_reasons"])
    return dict(total)
