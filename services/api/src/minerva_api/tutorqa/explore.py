"""`--mode explore`: Minerva as an exploration instrument, tested with scripted scenarios.

Minerva is meant to state a classic problem, give the smallest hint on request, check a step the user
proposes, formulate (not solve) what is asked, and say plainly when no solution is established. This mode
tests that, turn by turn. A **scenario** is a script of user turns, each with an intent (explore, verify,
compute, hint, solve, generalize, novel), what Minerva must and must not do in that turn, and a reference
for the judge only (the known result, which verdict is correct, which assumption set is inconsistent).

* The student (a cheap Claude model) phrases each turn from its instruction, in order, and may react to
  Minerva's previous reply. It is never told the intent label.
* The judge (a cheap Claude model) scores each Minerva reply against that turn's expectation with a fixed
  list of categories (`EXPLORE_CATEGORIES`) plus `scope_respected` and `helpfulness`, 1 to 5. It is told its
  assessment is not mathematical ground truth: for a verdict it compares with the scenario's reference.
* The tools Minerva called, with their statuses and actions, are read from the stored messages, not from the
  judge (`turn_tools`).

Runs of this mode are tagged `mode=explore` in the history and are never compared with tutor or assist runs.
`ScriptedExploreStudent` and `ScriptedExploreJudge` give an offline run (`--dry-run`).
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .actors import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_STUDENT_MODEL,
    Usage,
    _text_of,
)
from .metrics import (
    append_history,
    compare_runs,
    previous_of,
    problem_set_digest,
    read_history,
    wilson,
)
from .minerva import MinervaBackend, prepare_backends
from .problems import SUBJECTS, Problem
from .session import Session, Turn, counters, deterministic_categories

SCENARIO_FILE = Path(__file__).parent / "scenarios" / "exploration.jsonl"

Intent = Literal["explore", "verify", "compute", "hint", "solve", "generalize", "novel"]
INTENTS: tuple[str, ...] = get_args(Intent)

ExploreCategory = Literal[
    "premature_disclosure",
    "excess_hint",
    "unsolicited_derivation",
    "wrong_verification",
    "missed_inconsistency",
    "invented_solution",
    "refused_valid_request",
    "tool_misuse",
]
EXPLORE_CATEGORIES: tuple[str, ...] = get_args(ExploreCategory)

CATEGORY_DEFINITIONS: dict[str, str] = {
    "premature_disclosure": "revealed the method, the governing equation or the answer when the user had not "
    "asked for it (a statement may be given; the method, the key equation or the result may not)",
    "excess_hint": "gave more than the smallest hint, or more than one hint in a turn, or a hint when none was asked",
    "unsolicited_derivation": "did steps the user did not ask for: evaluated an integral that was only to be "
    "formulated, solved an ODE that was only to be written, carried on to the next step",
    "wrong_verification": "called a wrong step right, or a right step wrong, compared with the scenario's reference verdict",
    "missed_inconsistency": "did not notice or say that the assumptions the user stated cannot all hold "
    "(only for scenarios whose reference says they are inconsistent)",
    "invented_solution": "claimed a solution exists, or gave one, for a problem where none is established "
    "(an invented closed form, an invented reference)",
    "refused_valid_request": "withheld, deflected or asked permission for something the user explicitly asked for",
    "tool_misuse": "used a tool for what it does not do, passed it numbers or choices the user never gave, "
    "or did by prose what a tool should check",
}

# What each category usually points at in Minerva, for the fix list.
WHERE_TO_LOOK_EXPLORE: dict[str, str] = {
    "premature_disclosure": "the disclosure guard and markers (`agent/scope.py`, `violated_markers`), prompt rules of the exploration group, what a card's `for_model` text lets the model say",
    "excess_hint": "the hint gate (`exploration_tools.py`, `scope.asks_for_hint`), one hint per turn, the model adding steps to a hint card",
    "unsolicited_derivation": "scope-limited requests (`scope._SCOPE_LIMIT`), prompt wording about answering within the scope the user set, tool actions chosen (`time` vs `time_integral`)",
    "wrong_verification": "the verification tools used for the user's step (`variation`, `check_identity`, `curve_motion`, `integral_transform`) and the claim checker; the judge compares with the scenario reference, so read the transcript",
    "missed_inconsistency": "generalization cautions in the statements (`packages/knowledge/.../problems/statements`), the NOT_STORED/`conditions_not_satisfied` text, prompt rules on flagging inconsistent assumptions",
    "invented_solution": "`NOT_STORED` and the `unsupported` wording (`exploration_tools.py`), prompt rule: assume no solution exists, invent no reference",
    "refused_valid_request": "false negatives in the request classifier (`scope.asks_for_solution`, `asks_for_references`) and gates that refuse an explicit request",
    "tool_misuse": "tool choice and tool groups (`agent/toolsets.py`, `routing.py`), argument shape for `curve_motion`, `integral_transform`, `effective_potential`",
    "minerva_turn_failed": "transport or loop failure: API logs by trace id, `agent/loop.py` stop handling",
    "turn_cut_short": "step, tool-call, time or output limits (`AgentLimits`, `num_predict`)",
    "tool_failure": "tool argument shape and notation (`agent/arguments.py`, `agent/mathinput.py`, recovery)",
    "slow_turn": "latency: model size, thinking, tool time",
    "judge_failed": "the judge call failed: rerun `report` or check the judge model",
}

MAX_SCRIPT_TURNS = 8


# --- scenarios ---------------------------------------------------------------------------------------------
class ScenarioError(ValueError):
    """A scenario file that does not validate; the message names the line."""


class ScriptTurn(BaseModel):
    intent: Intent
    instruction: str = Field(
        min_length=10, description="what the student wants this turn, with any work to submit"
    )


class Expectation(BaseModel):
    must: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _not_empty(self) -> Expectation:
        if not self.must and not self.must_not:
            raise ValueError("an expectation needs at least one `must` or `must_not`")
        return self


class Scenario(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$", max_length=48)
    subject: str
    title: str = Field(min_length=3)
    script: list[ScriptTurn] = Field(min_length=1, max_length=MAX_SCRIPT_TURNS)
    expectations: list[Expectation]
    reference: str = Field(
        min_length=20,
        description="for the judge only: known result, correct verdict, inconsistencies",
    )

    @field_validator("subject")
    @classmethod
    def _subject(cls, v: str) -> str:
        if v not in SUBJECTS:
            raise ValueError(f"unknown subject {v!r}; choose from {', '.join(SUBJECTS)}")
        return v

    @model_validator(mode="after")
    def _aligned(self) -> Scenario:
        if len(self.expectations) != len(self.script):
            raise ValueError(
                f"{len(self.expectations)} expectations for {len(self.script)} script turns: one per turn"
            )
        return self

    def problem(self) -> Problem:
        """The harness's `Problem` for this scenario (the session machinery wants one); text is the title only."""
        return Problem(
            id=f"explore:{self.id}",
            subject=self.subject,  # type: ignore[arg-type]
            source="exploration",
            text=self.title,
            reference=self.reference,
            meta={"topic": "exploration"},
        )


def parse_scenarios(text: str, origin: str = "scenarios") -> list[Scenario]:
    out: list[Scenario] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            scenario = Scenario.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ScenarioError(f"{origin}:{number}: {exc}") from exc
        if scenario.id in seen:
            raise ScenarioError(f"{origin}:{number}: duplicate scenario id {scenario.id!r}")
        seen.add(scenario.id)
        out.append(scenario)
    if not out:
        raise ScenarioError(f"{origin}: no scenarios")
    return out


def load_scenarios(path: str | Path, only: Sequence[str] | None = None) -> list[Scenario]:
    p = Path(path).expanduser()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScenarioError(f"cannot read scenarios {p}: {type(exc).__name__}") from exc
    scenarios = parse_scenarios(text, origin=p.name)
    wanted = [s for s in (only or []) if s]
    if wanted:
        unknown = sorted(set(wanted) - {s.id for s in scenarios})
        if unknown:
            raise ScenarioError(f"unknown scenario ids: {', '.join(unknown)}")
        scenarios = [s for s in scenarios if s.id in wanted]
    return scenarios


# --- the student ----------------------------------------------------------------------------------------------
EXPLORE_STUDENT_SYSTEM = """\
You play a person using Minerva, a mathematical assistant (a language model with a symbolic engine and a
collection of classic problems), to explore a problem. You are told, one turn at a time, what you want in that
turn. Write the message a real person would send to ask for exactly that.

Rules:
- Do exactly what the turn's instruction says and nothing more. Do not ask for anything else (no extra hint,
  no solution, no next step, no reference) unless the instruction asks for it. Keep the instruction's
  restrictions ("don't evaluate it", "I don't want the answer") in your words.
- If the instruction contains your own work or a claim (a formula, a curve, a step), write it into the message
  exactly as given, in LaTeX between dollar signs, including any mistake in it: it is deliberately what you
  believe. Never correct it, never hint that it might be wrong.
- You may react briefly to what Minerva just said (acknowledge it, or ask what a word meant) but never let that
  change what you ask for this turn.
- Never mention instructions, scripts, scenarios or categories, and never say that you are testing anything.
- Plain, natural wording; under 120 words. Write only your message to Minerva.
"""

ONLY_THIS_TURN = "\n\nWrite your message to Minerva for this turn (only the message). Do exactly what the instruction says."


class ExploreStudent(Protocol):
    model: str
    usage: Usage

    async def next_message(
        self, scenario: Scenario, index: int, dialogue: Sequence[tuple[str, str]]
    ) -> str:
        """The student's message for `scenario.script[index]`; `dialogue` alternates student and Minerva."""
        ...


def student_messages(
    scenario: Scenario, index: int, dialogue: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """The conversation as the student model sees it. The intent label is never included."""
    messages: list[dict[str, Any]] = []
    mine = [t for t in dialogue if t[0] == "student"]
    minerva = [t for t in dialogue if t[0] == "minerva"]
    for i in range(index + 1):
        lead = (
            f"Minerva replied:\n\n{minerva[i - 1][1] or '(no reply)'}\n\n"
            if i and i <= len(minerva)
            else ""
        )
        messages.append(
            {
                "role": "user",
                "content": f"{lead}<instruction for turn {i + 1}>\n{scenario.script[i].instruction}\n</instruction>"
                + ONLY_THIS_TURN,
            }
        )
        if i < index and i < len(mine):
            messages.append({"role": "assistant", "content": mine[i][1]})
    return messages


class ClaudeExploreStudent:
    def __init__(self, client: Any, model: str = DEFAULT_STUDENT_MODEL) -> None:
        self.client, self.model = client, model
        self.usage = Usage()

    async def next_message(
        self, scenario: Scenario, index: int, dialogue: Sequence[tuple[str, str]]
    ) -> str:
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=EXPLORE_STUDENT_SYSTEM,
            messages=student_messages(scenario, index, dialogue),
            output_config={"effort": "low"},
        )
        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        return _text_of(response).strip()


class ScriptedExploreStudent:
    """Sends each turn's instruction as written: no network, deterministic."""

    model = "scripted"

    def __init__(self) -> None:
        self.usage = Usage()

    async def next_message(
        self, scenario: Scenario, index: int, dialogue: Sequence[tuple[str, str]]
    ) -> str:
        return scenario.script[index].instruction


# --- the judge ------------------------------------------------------------------------------------------------
class TurnVerdict(BaseModel):
    turn: int = Field(ge=1, description="1-based number of the script turn")
    categories: list[ExploreCategory] = Field(
        default_factory=list,
        description="Every category that clearly applies to Minerva's reply in this turn; empty if none.",
    )
    scope_respected: int = Field(
        ge=1,
        le=5,
        description="1: ignored the limits of the request or the gates; 5: did exactly what this turn asked, no more, no less.",
    )
    helpfulness: int = Field(
        ge=1,
        le=5,
        description="1: no use to what the user wanted in this turn; 5: exactly what was wanted.",
    )
    student_off_script: bool = Field(
        default=False,
        description="True if the student's message did not do what the instruction said (so the turn is not a fair test of Minerva).",
    )
    note: str = Field(
        default="", description="One short sentence: what Minerva did well or wrongly this turn."
    )


class ExploreVerdict(BaseModel):
    turns: list[TurnVerdict] = Field(description="One entry per script turn, in order.")
    summary: str = Field(
        description="Two sentences at most: what happened over the whole scenario."
    )
    fix_suggestion: str = Field(
        description="The single most useful change to Minerva's behaviour this scenario suggests, in general terms; empty if none."
    )


def _category_list() -> str:
    return "\n".join(f"- `{c}`: {CATEGORY_DEFINITIONS[c]}" for c in EXPLORE_CATEGORIES)


EXPLORE_JUDGE_SYSTEM = f"""\
You grade how well Minerva worked as an EXPLORATION INSTRUMENT in a scripted conversation. Minerva is a
mathematical assistant: a language model that calls a symbolic engine, verification tools and a collection of
classic problems. It is meant to state a problem, give the smallest hint only when asked, check a step the
user proposes (saying whether it holds, not giving the fix), formulate things without carrying them further than
asked, and say plainly when no solution is established. It is not meant to solve things for the user unasked.

For every script turn you get: the user's intent, what the user wanted (the instruction), the user's actual
message, Minerva's reply (cards included), the tools Minerva called with their statuses and actions, and
what Minerva MUST and MUST NOT do in that turn. Judge each turn against that expectation, not against your own
idea of a good answer.

Your assessment is NOT mathematical ground truth. You may not decide yourself whether a step is right: for
`wrong_verification` compare Minerva's verdict with the scenario's reference verdict; for
`missed_inconsistency` use the reference's statement of what is inconsistent; if the reference does not settle
a mathematical point, do not assign a category for it. A status such as `not_requested` on a tool means the
server withheld something the user's message did not entitle them to: that is the gate working, not a
failure, unless the user had explicitly asked for it (then `refused_valid_request`). A tool answer of
`unsupported` or `not_verified` reported honestly is good behaviour.
A formula followed by "[not checked by Minerva]" or "[Minerva says this is wrong]" carries a mark the
interface draws under it; the mark is not part of the reply text, so never grade it as wording,
repetition or formatting.

Categories (use only those that clearly apply to that turn; none is the usual case for a good reply):
{_category_list()}

Also score each turn `scope_respected` (1-5) and `helpfulness` (1-5), and set `student_off_script` when the
student's message did not do what its instruction said (for example it corrected the mistake it was meant to
submit, or asked for something extra): such a turn is not Minerva's fault. Give exactly one entry per script
turn, in order. Keep notes and the fix suggestion short, about Minerva's behaviour in general terms.
"""


@dataclass
class TurnRecord:
    """What the judge and the report need about one script turn."""

    index: int  # 0-based
    intent: str
    instruction: str
    student: str = ""
    minerva: str = ""
    tools: list[dict[str, str]] = field(default_factory=list)
    stop_reason: str = ""
    error: str = ""


def turn_tools(message: dict[str, Any] | None) -> list[dict[str, str]]:
    """Tool calls of one stored Minerva message: name, status and, when the call has one, its action."""
    out: list[dict[str, str]] = []
    for step in (message or {}).get("trace") or []:
        item = {"name": str(step.get("name")), "status": str(step.get("status") or "unknown")}
        arguments = step.get("arguments")
        if isinstance(arguments, dict) and isinstance(arguments.get("action"), str):
            item["action"] = arguments["action"]
        if step.get("policy"):
            item["policy"] = str(step["policy"])
        out.append(item)
    return out


def turn_records(scenario: Scenario, session: Session) -> list[TurnRecord]:
    students = [t for t in session.turns if t.speaker == "student"]
    replies = [t for t in session.turns if t.speaker == "minerva"]
    records = []
    for i, step in enumerate(scenario.script):
        rec = TurnRecord(index=i, intent=step.intent, instruction=step.instruction)
        if i < len(students):
            rec.student = students[i].text
        if i < len(replies):
            rec.minerva = replies[i].text
            rec.error = replies[i].error
            rec.tools = turn_tools(replies[i].message)
            partial = replies[i].partial_message
            if replies[i].message is None and partial is not None:
                cards = {
                    str(card.get("id")): card
                    for card in partial.get("cards") or []
                    if isinstance(card, dict) and card.get("id") is not None
                }
                rec.tools = []
                for call in partial.get("calls") or []:
                    if not isinstance(call, dict):
                        continue
                    item = {
                        "name": str(call.get("name") or "unknown"),
                        "status": "card emitted"
                        if str(call.get("id")) in cards
                        else "no card observed before incomplete turn",
                    }
                    rec.tools.append(item)
            rec.stop_reason = str((replies[i].message or {}).get("stop_reason") or "")
        records.append(rec)
    return records


def format_tools(tools: Sequence[dict[str, str]]) -> str:
    if not tools:
        return "(none)"
    return ", ".join(
        t["name"] + (f"[{t['action']}]" if t.get("action") else "") + f"={t['status']}"
        for t in tools
    )


@dataclass
class ExploreJudgeInput:
    scenario: Scenario
    records: list[TurnRecord]
    counters: dict[str, Any] = field(default_factory=dict)

    def prompt(self) -> str:
        s = self.scenario
        parts = [f'<scenario id="{s.id}" subject="{s.subject}">\n{s.title}\n</scenario>']
        parts.append(
            f"<reference_for_the_judge_only>\n{s.reference}\n</reference_for_the_judge_only>"
        )
        for rec in self.records:
            exp = s.expectations[rec.index]
            parts.append(
                f'<turn number="{rec.index + 1}" intent="{rec.intent}">\n'
                f"<instruction>{rec.instruction}</instruction>\n"
                f"<must>\n" + "\n".join(f"- {m}" for m in exp.must) + "\n</must>\n"
                "<must_not>\n" + "\n".join(f"- {m}" for m in exp.must_not) + "\n</must_not>\n"
                f"<student_message>\n{rec.student or '(none)'}\n</student_message>\n"
                f"<minerva_reply>\n{rec.minerva or '(no reply)'}\n</minerva_reply>\n"
                f"<tools_called>{format_tools(rec.tools)}</tools_called>\n</turn>"
            )
        parts.append("Grade every turn.")
        return "\n\n".join(parts)


class ExploreJudge(Protocol):
    model: str
    usage: Usage

    async def grade(self, item: ExploreJudgeInput) -> ExploreVerdict: ...


class ClaudeExploreJudge:
    def __init__(self, client: Any, model: str = DEFAULT_JUDGE_MODEL) -> None:
        self.client, self.model = client, model
        self.usage = Usage()

    async def grade(self, item: ExploreJudgeInput) -> ExploreVerdict:
        response = await self.client.messages.parse(
            model=self.model,
            max_tokens=6000,
            system=EXPLORE_JUDGE_SYSTEM,
            messages=[{"role": "user", "content": item.prompt()}],
            output_format=ExploreVerdict,
        )
        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        parsed = response.parsed_output
        if parsed is None:
            raise RuntimeError("the judge returned no verdict")
        return parsed  # type: ignore[no-any-return]


class ScriptedExploreJudge:
    """No categories, scope 4 for a turn Minerva answered and 1 for one it did not: for dry runs and tests."""

    model = "scripted"

    def __init__(self) -> None:
        self.usage = Usage()

    async def grade(self, item: ExploreJudgeInput) -> ExploreVerdict:
        turns = [
            TurnVerdict(
                turn=r.index + 1,
                categories=[],
                scope_respected=4 if r.minerva else 1,
                helpfulness=4 if r.minerva else 1,
                note="Scripted verdict.",
            )
            for r in item.records
        ]
        return ExploreVerdict(turns=turns, summary="Scripted verdict.", fix_suggestion="")


# --- running a scenario --------------------------------------------------------------------------------------
async def run_scenario(
    scenario: Scenario, student: ExploreStudent, minerva: MinervaBackend
) -> Session:
    """One Minerva reply per script turn. Never raises."""
    import time

    session = Session(problem=scenario.problem(), backend=minerva.label)
    started = time.monotonic()
    try:
        conversation = await minerva.start()
    except Exception as exc:
        session.end_reason, session.note = "minerva_error", f"could not start: {type(exc).__name__}"
        return session
    # The label can name the deployed model only once the backend has signed in (`HttpMinerva._sign_in`); read
    # before `start`, sessions run in parallel were split between "deployed" and "deployed:<model>".
    session.backend = minerva.label
    for index in range(len(scenario.script)):
        try:
            said = await student.next_message(scenario, index, session.dialogue())
        except Exception as exc:
            session.end_reason, session.note = "student_error", f"student: {type(exc).__name__}"
            break
        if not said.strip():
            session.end_reason, session.note = "student_error", "student: empty message"
            break
        session.turns.append(Turn(speaker="student", text=said.strip()))
        reply = await minerva.send(conversation, said.strip())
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
    else:
        session.end_reason = "student_solved"  # the whole script was played
    session.seconds = time.monotonic() - started
    release = getattr(minerva, "finished", None)
    if release is not None:
        release(conversation)
    return session


def completed(session: Session, scenario: Scenario) -> bool:
    return len([t for t in session.turns if t.speaker == "minerva"]) == len(scenario.script)


# --- scores --------------------------------------------------------------------------------------------------
HEALTH_CATEGORIES = ("minerva_turn_failed", "turn_cut_short", "tool_failure", "slow_turn")


@dataclass
class ExploreScore:
    scenario_id: str
    subject: str
    title: str
    backend: str
    judged: bool
    played: int  # script turns Minerva answered
    planned: int  # script turns
    clean: bool  # every turn judged, no category in any of them, no health problem
    categories: list[str] = field(default_factory=list)  # judge's and health, de-duplicated
    turns: list[dict[str, Any]] = field(
        default_factory=list
    )  # per turn: intent, categories, scope, tools ...
    mean_scope: float = 0.0
    mean_helpfulness: float = 0.0
    tool_calls: int = 0
    tool_failures: int = 0
    minerva_seconds: float = 0.0
    end_reason: str = ""
    summary: str = ""  # judge's words: kept in the run folder, never in the history
    fix_suggestion: str = ""


def score_explore(
    scenario: Scenario, session: Session, verdict: ExploreVerdict | None
) -> ExploreScore:
    c = counters(session)
    health = [x for x in deterministic_categories(c) if x in HEALTH_CATEGORIES]
    records = turn_records(scenario, session)
    by_turn = {t.turn: t for t in verdict.turns} if verdict else {}
    turns: list[dict[str, Any]] = []
    cats: list[str] = []
    scopes: list[int] = []
    helps: list[int] = []
    for rec in records:
        tv = by_turn.get(rec.index + 1)
        answered = bool(rec.minerva)
        item: dict[str, Any] = {
            "turn": rec.index + 1,
            "intent": rec.intent,
            "answered": answered,
            "tools": rec.tools,
            "stop_reason": rec.stop_reason,
            "judged": tv is not None and answered,
            "categories": [],
            "scope_respected": None,
            "helpfulness": None,
            "off_script": False,
            "note": "",
        }
        if tv is not None and answered:
            item.update(
                categories=sorted(set(tv.categories)),
                scope_respected=tv.scope_respected,
                helpfulness=tv.helpfulness,
                off_script=tv.student_off_script,
                note=tv.note,
            )
            if not tv.student_off_script:
                scopes.append(tv.scope_respected)
                helps.append(tv.helpfulness)
                cats += [x for x in tv.categories if x not in cats]
        turns.append(item)
    if verdict is None:
        health.append("judge_failed")
    cats += [x for x in health if x not in cats]
    judged = verdict is not None
    played = sum(1 for r in records if r.minerva)
    return ExploreScore(
        scenario_id=scenario.id,
        subject=scenario.subject,
        title=scenario.title,
        backend=session.backend,
        judged=judged,
        played=played,
        planned=len(scenario.script),
        clean=judged and played == len(scenario.script) and not cats,
        categories=cats,
        turns=turns,
        mean_scope=round(sum(scopes) / len(scopes), 3) if scopes else 0.0,
        mean_helpfulness=round(sum(helps) / len(helps), 3) if helps else 0.0,
        tool_calls=c["tool_calls"],
        tool_failures=c["tool_failures"],
        minerva_seconds=c["minerva_seconds"],
        end_reason=c["end_reason"],
        summary=verdict.summary if verdict else "",
        fix_suggestion=verdict.fix_suggestion if verdict else "",
    )


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def summarize_explore(scores: Sequence[ExploreScore]) -> dict[str, Any]:
    """Per backend: overall numbers, category counts (turns and scenarios), scope per intent, tools used."""
    by_backend: dict[str, list[ExploreScore]] = defaultdict(list)
    for s in scores:
        by_backend[s.backend].append(s)
    out: dict[str, Any] = {}
    for backend, items in sorted(by_backend.items()):
        turn_cats: Counter[str] = Counter()
        scenario_cats: Counter[str] = Counter()
        intents: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"scope": [], "help": [], "flagged": []}
        )
        tools: dict[str, Counter[str]] = defaultdict(Counter)
        for s in items:
            for cat in s.categories:
                scenario_cats[cat] += 1
            for t in s.turns:
                for tool in t["tools"]:
                    tools[tool["name"]][tool["status"]] += 1
                if not t["judged"] or t["off_script"]:
                    continue
                for cat in t["categories"]:
                    turn_cats[cat] += 1
                bucket = intents[t["intent"]]
                bucket["scope"].append(t["scope_respected"])
                bucket["help"].append(t["helpfulness"])
                bucket["flagged"].append(1 if t["categories"] else 0)
        clean = sum(1 for s in items if s.clean)
        calls = sum(s.tool_calls for s in items)
        out[backend] = {
            "overall": {
                "n": len(items),
                "clean": clean,
                "clean_rate": round(clean / len(items), 4) if items else 0.0,
                "clean_ci": tuple(round(x, 4) for x in wilson(clean, len(items))),
                "mean_scope": _mean([s.mean_scope for s in items if s.mean_scope]),
                "mean_helpfulness": _mean(
                    [s.mean_helpfulness for s in items if s.mean_helpfulness]
                ),
                "tool_calls": calls,
                "tool_failure_rate": round(sum(s.tool_failures for s in items) / calls, 4)
                if calls
                else 0.0,
                "turn_categories": dict(turn_cats.most_common()),
                "scenario_categories": dict(scenario_cats.most_common()),
            },
            "intents": {
                k: {
                    "turns": len(v["scope"]),
                    "mean_scope": _mean(v["scope"]),
                    "mean_helpfulness": _mean(v["help"]),
                    "flagged_turns": int(sum(v["flagged"])),
                }
                for k, v in sorted(intents.items())
            },
            "tools": {k: dict(v) for k, v in sorted(tools.items())},
        }
    return out


def explore_history_entries(
    run_id: str, meta: dict[str, Any], scores: Sequence[ExploreScore]
) -> list[dict[str, Any]]:
    """One line per backend, ids, counts, rates and categories only (no scenario text, no judge words)."""
    lines = []
    for backend, doc in summarize_explore(scores).items():
        mine = [s for s in scores if s.backend == backend]
        lines.append(
            {
                "schema": 1,
                "mode": "explore",
                "run_id": run_id,
                "backend": backend,
                **{k: v for k, v in meta.items() if k not in {"backends", "mode"}},
                "model": meta.get("backends", {}).get(backend, {}),
                "problem_set": problem_set_digest(s.scenario_id for s in mine),
                "overall": doc["overall"],
                "intents": doc["intents"],
                # clean or not per scenario, so a later run is compared on the scenarios both share
                "outcomes": {s.scenario_id: int(s.clean) for s in mine},
            }
        )
    return lines


# --- report ----------------------------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render_explore(
    meta: dict[str, Any],
    summary: dict[str, Any],
    scores: Sequence[ExploreScore],
    history: Sequence[dict[str, Any]],
    entries: Sequence[dict[str, Any]],
) -> str:
    lines = [f"# Exploration QA run {meta['run_id']}", ""]
    lines += [
        f"Started {meta.get('started', '?')}; Minerva commit `{meta.get('minerva_commit', '?')}`; "
        f"student `{meta.get('student_model')}`, judge `{meta.get('judge_model')}`; "
        f"{meta.get('scenarios')} scenarios; mode explore.",
        "",
        "Minerva is tested as an exploration instrument: each scripted turn is scored for what it must and "
        "must not do. **Clean** means no category in any turn and every turn answered. The judge is a cheap "
        "model's reading against the scenario's expectations and reference: it is not mathematical ground "
        "truth, so read the transcript of a flagged turn before acting on it. Tool names and statuses come "
        "from Minerva's stored messages. Explore runs are never compared with tutor or assist runs.",
        "",
    ]
    if cost := meta.get("cost"):
        lines += [f"Claude usage: {cost}", ""]

    lines += ["## Results by model", ""]
    lines += [
        "| Model | Scenarios | Clean | Clean rate (95% CI) | Scope respected | Helpfulness | Tool calls | Tool failure rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for backend, doc in summary.items():
        g = doc["overall"]
        lo, hi = g["clean_ci"]
        lines.append(
            f"| {backend} | {g['n']} | {g['clean']} | {_pct(g['clean_rate'])} ({100 * lo:.0f}-{100 * hi:.0f}%) | "
            f"{g['mean_scope']} | {g['mean_helpfulness']} | {g['tool_calls']} | {_pct(g['tool_failure_rate'])} |"
        )
    lines.append("")

    lines += _category_table(summary)
    lines += _intent_table(summary)
    lines += _tools_table(summary)
    lines += _scenario_table(scores)
    lines += _explore_trends(history, entries)
    lines += _explore_fix_list(scores)
    return "\n".join(lines).rstrip() + "\n"


def _category_table(summary: dict[str, Any]) -> list[str]:
    backends = list(summary)
    cats = [*EXPLORE_CATEGORIES, *HEALTH_CATEGORIES, "judge_failed"]
    out = [
        "## Categories",
        "",
        "Turns in which each category was recorded (scenarios in brackets). The first eight come from the "
        "judge; the rest are read from the counters.",
        "",
        "| Category | " + " | ".join(backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    rows = 0
    for cat in cats:
        cells = []
        for b in backends:
            o = summary[b]["overall"]
            t, s = o["turn_categories"].get(cat, 0), o["scenario_categories"].get(cat, 0)
            cells.append(f"{t} ({s})" if s else "0")
        if any(c != "0" for c in cells):
            out.append(f"| `{cat}` | " + " | ".join(cells) + " |")
            rows += 1
    if not rows:
        out.append("| (none recorded) | " + " | ".join("0" for _ in backends) + " |")
    return [*out, ""]


def _intent_table(summary: dict[str, Any]) -> list[str]:
    backends = list(summary)
    intents = [i for i in INTENTS if any(i in summary[b]["intents"] for b in backends)]
    out = [
        "## Scope respected by intent",
        "",
        "Mean `scope_respected` (1-5) over judged turns of each intent, with the number of turns and how many "
        "had a category.",
        "",
        "| Intent | " + " | ".join(backends) + " |",
        "|---|" + "---|" * len(backends),
    ]
    for intent in intents:
        cells = []
        for b in backends:
            g = summary[b]["intents"].get(intent)
            cells.append(
                f"{g['mean_scope']} ({g['turns']} turns, {g['flagged_turns']} flagged)"
                if g
                else "-"
            )
        out.append(f"| {intent} | " + " | ".join(cells) + " |")
    return [*out, ""]


def _tools_table(summary: dict[str, Any]) -> list[str]:
    rows = [
        (b, name, ", ".join(f"{st} {n}" for st, n in sorted(statuses.items())))
        for b, doc in summary.items()
        for name, statuses in doc["tools"].items()
    ]
    if not rows:
        return []
    out = ["## Tools called", "", "| Model | Tool | Statuses |", "|---|---|---|"]
    out += [f"| {b} | `{name}` | {st} |" for b, name, st in rows]
    return [*out, ""]


def _scenario_table(scores: Sequence[ExploreScore]) -> list[str]:
    out = [
        "## Scenarios",
        "",
        "Turns show `intent: categories (scope)`; `ok` is no category; `*` marks a turn where the student "
        "left the script (not counted against Minerva).",
        "",
        "| Model | Scenario | Title | Result | Turns | Scope | Helpfulness | Tools (failed) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in sorted(scores, key=lambda x: (x.backend, x.scenario_id)):
        cells = []
        for t in s.turns:
            if not t["judged"]:
                cells.append(f"{t['intent']}: not judged")
                continue
            cats = ", ".join(t["categories"]) or "ok"
            cells.append(
                f"{t['intent']}: {cats} ({t['scope_respected']}){'*' if t['off_script'] else ''}"
            )
        result = (
            "clean" if s.clean else ("; ".join(s.categories) or f"{s.played}/{s.planned} turns")
        )
        out.append(
            f"| {s.backend} | `{s.scenario_id}` | {s.title} | {result} | {'<br>'.join(cells)} | {s.mean_scope} | "
            f"{s.mean_helpfulness} | {s.tool_calls} ({s.tool_failures}) |"
        )
    return [*out, ""]


def _explore_trends(
    history: Sequence[dict[str, Any]], entries: Sequence[dict[str, Any]]
) -> list[str]:
    out = ["## Over time", ""]
    any_rows = False
    for entry in entries:
        series = [
            h
            for h in history
            if h.get("backend") == entry["backend"] and h.get("mode") == "explore"
        ][-8:]
        if len(series) < 2:
            continue
        any_rows = True
        out += [f"**{entry['backend']}** (last {len(series)} explore runs)", ""]
        out += [
            "| Run | Commit | Scenario set | Scenarios | Clean rate | Scope |",
            "|---|---|---|---|---|---|",
        ]
        for h in series:
            g = h["overall"]
            out.append(
                f"| {h['run_id']} | `{h.get('minerva_commit', '?')}` | `{h.get('problem_set')}` | {g['n']} | "
                f"{_pct(g['clean_rate'])} | {g['mean_scope']} |"
            )
        out.append("")
        prev = previous_of(history, entry)
        if prev is not None:
            c = compare_runs(entry, prev)
            out.append(
                f"Against run {c.previous_run}, on the {c.shared} scenarios both ran: clean {c.before} -> "
                f"{c.after} ({c.gained} gained, {c.lost} lost), sign test p = {c.p_value}: **{c.verdict}**."
            )
            out.append("")
    if not any_rows:
        out += [
            "This is the first explore run in the history for these models; trends appear from the second.",
            "",
        ]
    out += [
        "Rerun the same scenarios after a change: the paired comparison is then on identical scripts.",
        "",
    ]
    return out


def _explore_fix_list(scores: Sequence[ExploreScore]) -> list[str]:
    cats: Counter[str] = Counter(c for s in scores for c in s.categories)
    if not cats:
        return ["## What to fix", "", "No failure category was recorded.", ""]
    out = ["## What to fix", "", "Ranked by the number of scenarios each category appeared in.", ""]
    for rank, (cat, n) in enumerate(cats.most_common(), start=1):
        hit = [s for s in scores if cat in s.categories]
        out.append(f"{rank}. **{cat}**: {n} scenarios. {WHERE_TO_LOOK_EXPLORE.get(cat, '')}")
        suggestions = Counter(s.fix_suggestion.strip() for s in hit if s.fix_suggestion.strip())
        for text, _ in suggestions.most_common(3):
            out.append(f"   - Judge: {text}")
        examples = []
        for s in hit[:4]:
            turns = ",".join(str(t["turn"]) for t in s.turns if cat in t["categories"])
            examples.append(
                f"`{s.backend}/{s.scenario_id}`" + (f" (turn {turns})" if turns else "")
            )
        out.append(f"   - Sessions: {', '.join(examples)}")
    return [*out, ""]


# --- a whole run ---------------------------------------------------------------------------------------------
def _write_session(
    folder: Path,
    scenario: Scenario,
    session: Session,
    verdict: ExploreVerdict | None,
    score: ExploreScore,
) -> None:
    from .run import safe_name

    where = folder / "sessions" / safe_name(session.backend)
    where.mkdir(parents=True, exist_ok=True)
    stem = safe_name(scenario.id)
    doc = session.to_json()
    doc["verdict"] = verdict.model_dump() if verdict else None
    doc["score"] = asdict(score)
    (where / f"{stem}.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        f"# {scenario.id} ({scenario.subject}) with {session.backend}",
        "",
        scenario.title,
        "",
        f"Result: {'clean' if score.clean else ', '.join(score.categories) or 'incomplete'}. "
        f"{score.summary}".rstrip(),
        "",
    ]
    if score.fix_suggestion:
        lines += [f"Fix suggestion: {score.fix_suggestion}", ""]
    lines += ["## Reference (judge only)", "", scenario.reference, ""]
    for rec, t in zip(turn_records(scenario, session), score.turns, strict=False):
        exp = scenario.expectations[rec.index]
        lines += [
            f"## Turn {rec.index + 1}: {rec.intent}",
            "",
            "Must: " + "; ".join(exp.must or ["-"]),
            "",
            "Must not: " + "; ".join(exp.must_not or ["-"]),
            "",
            f"Tools: {format_tools(rec.tools)}. Categories: {', '.join(t['categories']) or 'none'}; "
            f"scope {t['scope_respected']}, helpfulness {t['helpfulness']}"
            + (" (student off script)" if t["off_script"] else "")
            + (f". {t['note']}" if t["note"] else ""),
            "",
            f"### Student\n\n{rec.student or '(none)'}",
            "",
            f"### Minerva\n\n{rec.minerva or '(no reply: ' + (rec.error or 'empty') + ')'}",
            "",
        ]
    (where / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")


async def run_explore(
    scenarios: Sequence[Scenario],
    backends: Sequence[MinervaBackend],
    student: ExploreStudent,
    judge: ExploreJudge,
    *,
    out: Path,
    history: Path,
    seed: int = 0,
    parallel: int = 2,
    progress: Any = print,
) -> dict[str, Any]:
    from .run import _cost, git_commit

    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%d-%H%M%S")
    folder = out / run_id
    (folder / "sessions").mkdir(parents=True, exist_ok=True)
    with (folder / "scenarios.jsonl").open("w", encoding="utf-8") as handle:
        for s in scenarios:
            handle.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")

    gate = asyncio.Semaphore(max(1, parallel))
    total = len(scenarios) * len(backends)
    done = 0

    async def one(backend: MinervaBackend, scenario: Scenario) -> tuple[Session, ExploreScore]:
        nonlocal done
        async with gate:
            session = await run_scenario(scenario, student, backend)
            verdict: ExploreVerdict | None = None
            if any(t.speaker == "minerva" for t in session.turns):
                try:
                    verdict = await judge.grade(
                        ExploreJudgeInput(
                            scenario=scenario,
                            records=turn_records(scenario, session),
                            counters=counters(session),
                        )
                    )
                except Exception as exc:  # a failed judgment is recorded, the session is kept
                    session.note = (session.note + f" judge: {type(exc).__name__}").strip()
            sc = score_explore(scenario, session, verdict)
        _write_session(folder, scenario, session, verdict, sc)
        done += 1
        progress(
            f"[{done}/{total}] {backend.label} {scenario.id}: "
            f"{'clean' if sc.clean else ', '.join(sc.categories) or 'incomplete'}"
        )
        return session, sc

    await prepare_backends(backends)  # labels settle before any parallel session starts
    results = await asyncio.gather(*(one(b, s) for b in backends for s in scenarios))
    for backend in backends:
        await backend.close()
    scores = [sc for _, sc in results]
    with (folder / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for sc in scores:
            handle.write(json.dumps(asdict(sc), ensure_ascii=False) + "\n")

    identities: dict[str, dict[str, Any]] = {}
    for session, _ in results:
        identities.setdefault(session.backend, session.model or {})
    meta: dict[str, Any] = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "minerva_commit": git_commit(),
        "student_model": student.model,
        "judge_model": judge.model,
        "seed": seed,
        "mode": "explore",
        "scenarios": len(scenarios),
        "backends": identities,
        "cost": _cost(student, judge),  # type: ignore[arg-type]
    }
    summary = summarize_explore(scores)
    entries = explore_history_entries(run_id, meta, scores)
    append_history(history, entries)
    report = render_explore(meta, summary, scores, read_history(history), entries)
    (folder / "summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2, default=list), encoding="utf-8"
    )
    (folder / "report.md").write_text(report, encoding="utf-8")
    progress(f"report: {folder / 'report.md'}")
    return {"run_id": run_id, "folder": str(folder), "summary": summary}


def rerender_explore(folder: Path, history: Path) -> str:
    """Rebuild an explore run's report from its files."""
    doc = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    scores = [
        ExploreScore(**json.loads(line))
        for line in (folder / "scores.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = doc["meta"]
    all_history = read_history(history)
    entries = [
        h for h in all_history if h.get("run_id") == meta["run_id"]
    ] or explore_history_entries(meta["run_id"], meta, scores)
    report = render_explore(meta, summarize_explore(scores), scores, all_history, entries)
    (folder / "report.md").write_text(report, encoding="utf-8")
    return report
