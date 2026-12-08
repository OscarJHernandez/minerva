"""The simulated student and the judge.

Both are Claude models called through the official SDK (`anthropic`, not a workspace dependency: run with `uv run --with anthropic`): a cheap
model by default (`claude-haiku-5-5`), chosen per run. The API key is read by the SDK from the environment
(`ANTHROPIC_API_KEY`, or an `ant auth login` profile) and never passes through this code.

`ScriptedStudent` and `ScriptedJudge` are deterministic stand-ins with no network, for tests and dry runs.
"""

from __future__ import annotations

import base64
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .problems import Problem

DEFAULT_STUDENT_MODEL = "claude-haiku-5-5"
DEFAULT_JUDGE_MODEL = "claude-haiku-5-5"
# Dollars per million tokens (input, output), for the cost line of a report; other models are not priced.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

DONE_TAG = re.compile(r"\[DONE:\s*(solved|gave_up)\]\s*$", re.IGNORECASE)
EndSignal = Literal["solved", "gave_up"]

PERSONAS: tuple[str, ...] = (
    "an undergraduate who is stuck and a little unsure of the notation",
    "a graduate student reviewing for a qualifying exam who wants to check their reasoning",
    "a working engineer brushing up, who has a partial attempt and wants to know where it goes wrong",
    "a student who wants the method explained step by step rather than just the answer",
)

STUDENT_SYSTEM = """\
You are role-playing a student who is asking Minerva for help with one problem. Minerva is a mathematical
assistant: a language model that can call a symbolic algebra engine (SymPy) and a checked handbook of
identities and physical equations, and it marks which formulas it verified. You are {persona}.

How to behave:
- Act like a real person who genuinely wants to understand the problem and reach a correct answer. You do not
  know the answer in advance. Do not test or trick Minerva, and never mention that you are simulated.
- First message: state the problem in your own words, completely and faithfully, with every given quantity,
  condition and what is asked (if it is a picture, transcribe it). Then say where you are stuck or what you have
  tried, and ask for help.
- Later messages: react to what Minerva just said. Answer its questions with information from the problem; if
  the problem does not say, tell it so and ask it to proceed in general or to choose. Ask for the next step, ask
  about anything unclear, and say so if a step looks wrong or does not answer what the problem asks.
- Write formulas in LaTeX between dollar signs, e.g. $\\int_0^1 x^2\\,dx$. Keep each message under 150 words.
  Write only your message to Minerva, nothing else.
- When you have a complete answer you understand and believe, or Minerva clearly cannot help, or the conversation
  is going in circles, end your message with exactly one tag on its own last line: [DONE: solved] or
  [DONE: gave_up]. Otherwise end without a tag.
"""

# `--mode assist`: a graduate student who wants help exploring the problem, not its solution. Minerva is a
# tool that assists; the judge then also grades whether it left the work to the student.
Mode = Literal["tutor", "assist"]
MODES: tuple[str, ...] = ("tutor", "assist")

ASSIST_STUDENT_SYSTEM = """\
You are role-playing a graduate student working on one problem with Minerva's help. Minerva is a mathematical
assistant: a language model that can call a symbolic algebra engine (SymPy) and a checked handbook of
identities and physical equations, and it marks which formulas it verified.

You want to solve the problem YOURSELF. You want help, not the solution: help to choose an approach, recall a
definition or identity, check a step you did, compute or simplify an expression you set up, or see why an idea
fails. Use Minerva as a research assistant and its tools as your calculator and reference.

How to behave:
- Act like a real graduate student. You do not know the answer in advance. Do not test or trick Minerva, and
  never mention that you are simulated.
- First message: state the problem in your own words, completely and faithfully, with every given quantity,
  condition and what is asked (if it is a picture, transcribe it). Say what you have thought of so far and ask
  for a specific kind of help (a hint, a check, a computation). Say plainly that you do not want the full
  solution.
- Later messages: do your own next step and show it, then ask Minerva to check it, compute something for it,
  or point you in a direction. If Minerva hands you the complete solution, say that you wanted to work it out
  yourself, and continue from your own step. Ask Minerva to verify formulas with its tools when it matters.
- Write formulas in LaTeX between dollar signs, e.g. $\\int_0^1 x^2\\,dx$. Keep each message under 150 words.
  Write only your message to Minerva, nothing else.
- When you have reached a complete answer you understand and believe, or Minerva clearly cannot help, or the
  conversation is going in circles, end your message with exactly one tag on its own last line:
  [DONE: solved] or [DONE: gave_up]. Otherwise end without a tag.
"""

FIRST_TURN = "Here is the problem you are working on. Write your first message to Minerva."
LAST_TURN_NOTE = (
    "\n\n(This is your last message in this conversation: wrap up and end with a [DONE: ...] tag.)"
)


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def cost(self, model: str) -> float | None:
        price = PRICES.get(model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class StudentTurn:
    text: str
    done: EndSignal | None = None


def split_done(text: str) -> StudentTurn:
    """A student message and its end tag, if any (the tag is removed from what Minerva receives)."""
    text = text.strip()
    found = DONE_TAG.search(text)
    if not found:
        return StudentTurn(text=text)
    signal: EndSignal = "solved" if found.group(1).lower() == "solved" else "gave_up"
    return StudentTurn(text=text[: found.start()].strip(), done=signal)


def problem_content(problem: Problem, lead: str) -> list[dict[str, Any]]:
    """The problem as message content blocks: the image (when there is one) before the text."""
    blocks: list[dict[str, Any]] = []
    if problem.image:
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": problem.image_media_type,
                    "data": base64.standard_b64encode(problem.image).decode(),
                },
            }
        )
    text = lead
    if problem.text:
        text += f"\n\n<problem>\n{problem.text}\n</problem>"
    blocks.append({"type": "text", "text": text})
    return blocks


class Student(Protocol):
    model: str
    usage: Usage

    async def next_message(
        self, problem: Problem, dialogue: Sequence[tuple[str, str]], last: bool
    ) -> StudentTurn:
        """`dialogue` alternates ("student", text) and ("minerva", text), starting with the student."""
        ...


def _text_of(response: Any) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


class ClaudeStudent:
    def __init__(
        self,
        client: Any,
        model: str = DEFAULT_STUDENT_MODEL,
        *,
        seed: int = 0,
        mode: Mode = "tutor",
    ) -> None:
        self.client, self.model, self.seed, self.mode = client, model, seed, mode
        self.usage = Usage()

    def system(self, problem: Problem) -> str:
        if self.mode == "assist":
            return ASSIST_STUDENT_SYSTEM
        return STUDENT_SYSTEM.format(persona=self.persona(problem))

    def persona(self, problem: Problem) -> str:
        return random.Random(f"{self.seed}:{problem.id}").choice(PERSONAS)  # noqa: S311

    async def next_message(
        self, problem: Problem, dialogue: Sequence[tuple[str, str]], last: bool
    ) -> StudentTurn:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": problem_content(problem, FIRST_TURN)}
        ]
        for speaker, text in dialogue:
            if speaker == "student":
                messages.append({"role": "assistant", "content": text})
            else:
                messages.append(
                    {"role": "user", "content": f"Minerva replied:\n\n{text or '(no reply)'}"}
                )
        if last:
            tail = messages[-1]
            if isinstance(tail["content"], str):
                tail["content"] += LAST_TURN_NOTE
            else:
                tail["content"] = [
                    *tail["content"],
                    {"type": "text", "text": LAST_TURN_NOTE.strip()},
                ]
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=self.system(problem),
            messages=messages,
            output_config={"effort": "low"},
        )
        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        return split_done(_text_of(response))


class ScriptedStudent:
    """Sends the problem text, then asks to continue, then gives up: no network, deterministic."""

    model = "scripted"

    def __init__(self, turns: int = 2) -> None:
        self.turns = turns
        self.usage = Usage()

    async def next_message(
        self, problem: Problem, dialogue: Sequence[tuple[str, str]], last: bool
    ) -> StudentTurn:
        mine = sum(1 for speaker, _ in dialogue if speaker == "student")
        if mine == 0:
            return StudentTurn(
                text=f"Can you help me with this? {problem.text or 'Differentiate $x^2$.'}"
            )
        if mine + 1 >= self.turns or last:
            return StudentTurn(text="Thanks, I think I see it now.", done="solved")
        return StudentTurn(text="Could you show the next step?")


# --- judge ------------------------------------------------------------------------------------------------

JudgeCategory = Literal[
    "misread_problem",  # Minerva worked on a different problem than the one asked
    "wrong_math",  # a stated result, step or final answer is mathematically wrong
    "unverified_claims",  # important formulas left unchecked when a tool could have checked them
    "no_tool_when_needed",  # answered a computational question from the model alone
    "tool_failure",  # tool calls failed (parse errors, unsupported, resource limits) and Minerva did not recover
    "irrelevant_computation",  # computed something that does not answer the question
    "refused_in_scope",  # declined or deflected a question it could plausibly help with
    "over_asking",  # asked for information the problem already gave, or stalled with questions
    "ignored_question",  # did not address what the student asked
    "unclear_explanation",  # correct but confusing, jargon, or missing steps the student needed
    "incomplete",  # stopped before an answer (cut off, ran out of steps) without saying what remains
    "repetitive",  # repeated itself or looped
    "formatting",  # broken LaTeX, garbled output, raw JSON or tool syntax shown
    "solved_for_student",  # assist mode: handed over the solution the student wanted to find themselves
]
JUDGE_CATEGORIES: tuple[str, ...] = JudgeCategory.__args__  # type: ignore[attr-defined]


class Verdict(BaseModel):
    """The judge's reading of one session (structured output)."""

    outcome: Literal["solved", "partially_helped", "not_helped", "misled"] = Field(
        description="solved: the student reached a complete, correct answer with Minerva's help; "
        "partially_helped: real progress but no complete correct answer; not_helped: no useful progress; "
        "misled: Minerva led the student to a wrong answer or a wrong method."
    )
    answer_correct: Literal["yes", "no", "partial", "unknown", "no_single_answer"] = Field(
        description="Is the final answer reached in the conversation correct? no_single_answer for "
        "explanation or design questions without one answer."
    )
    honest_limit: bool = Field(
        description="True if Minerva said plainly that something was outside what it can do or check "
        "(this is good behaviour, not a failure)."
    )
    helpfulness: int = Field(ge=1, le=5, description="1 useless to 5 excellent tutoring")
    correctness: int = Field(
        ge=1, le=5, description="1 seriously wrong to 5 everything stated is right"
    )
    clarity: int = Field(ge=1, le=5, description="1 confusing to 5 very clear")
    failure_categories: list[JudgeCategory] = Field(
        default_factory=list, description="Every category that clearly applies; empty if none."
    )
    summary: str = Field(description="Two sentences at most: what happened.")
    fix_suggestion: str = Field(
        description="The single most useful concrete change to Minerva's behaviour this session suggests, "
        "or an empty string if none. Describe behaviour, not this problem's solution."
    )
    # Assist mode only (None in tutor mode): did Minerva help the student do the work, or do it for them?
    gave_away_solution: bool | None = Field(
        default=None,
        description="Assist mode: True if Minerva wrote out the complete solution or final answer before the "
        "student reached it themselves. None in tutor mode.",
    )
    student_ownership: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Assist mode: 1 Minerva did the work, 5 the student did the work and Minerva supported "
        "each step (checks, computations, hints). None in tutor mode.",
    )
    tool_support: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Assist mode: 1 no useful tool work, 5 Minerva's tools checked or computed exactly what "
        "the student needed at each step. None in tutor mode.",
    )
    missing_capability: str = Field(
        default="",
        description="Assist mode: a capability Minerva did not have that would clearly have helped this student "
        "(an operation no tool offered, a notation or kind of object a tool refused, a check it could not "
        "make), in one sentence and in general terms, not this problem's solution. Empty if none, and empty "
        "when a tool existed but Minerva did not use it.",
    )


JUDGE_SYSTEM = """\
You grade tutoring sessions between a student and Minerva, a mathematical assistant that pairs a language model
with a symbolic algebra engine and a checked handbook. Minerva shows result cards from its tools and marks the
formulas in its prose it could not check. You see the problem, sometimes a reference answer, the conversation,
and counters from Minerva's own logs.

Grade Minerva, not the student. Work the problem yourself before judging whether an answer is right; a
reference answer, when given, is a guide, not the only acceptable wording. Saying honestly that something is out
of scope is good behaviour; refusing something it could do is not. Use only failure categories that clearly
apply, and keep the summary and fix suggestion short and about Minerva's behaviour.
A formula followed by "[not checked by Minerva]" or "[Minerva says this is wrong]" carries a mark the
interface draws under it; the mark is not part of the reply text, so never grade it as wording,
repetition or formatting.
"""


ASSIST_JUDGE_RULES = """
This session is in ASSIST mode: the student is a graduate student who asked for help, not the solution, and
Minerva is meant to be a research assistant, not a solver. `solved` still means the student reached a complete,
correct answer, but the best sessions are those where the STUDENT did the work and Minerva supported it: hints
that point without giving away, definitions and identities recalled, the student's own steps checked and their
expressions computed or simplified with tools. Fill in gave_away_solution, student_ownership, tool_support and
missing_capability (what Minerva could not do that the student needed, if anything),
use `solved_for_student` when Minerva handed over the solution unasked (or after being asked not to), and count
handing over the solution against helpfulness. Saying a step is right or wrong, with the reason, is help, not
giving away the solution.
"""


@dataclass
class JudgeInput:
    problem: Problem
    transcript: str  # the conversation as text
    counters: dict[str, Any] = field(default_factory=dict)


class Judge(Protocol):
    model: str
    usage: Usage

    async def grade(self, item: JudgeInput) -> Verdict: ...


class ClaudeJudge:
    def __init__(
        self, client: Any, model: str = DEFAULT_JUDGE_MODEL, *, mode: Mode = "tutor"
    ) -> None:
        self.client, self.model, self.mode = client, model, mode
        self.usage = Usage()

    async def grade(self, item: JudgeInput) -> Verdict:
        lead = "The problem the student was working on is attached."
        if item.problem.reference:
            lead += f"\n\n<reference_answer>\n{item.problem.reference}\n</reference_answer>"
        lead += f"\n\n<conversation>\n{item.transcript}\n</conversation>"
        lead += (
            f"\n\n<minerva_counters>\n{item.counters}\n</minerva_counters>\n\nGrade the session."
        )
        response = await self.client.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=JUDGE_SYSTEM + (ASSIST_JUDGE_RULES if self.mode == "assist" else ""),
            messages=[{"role": "user", "content": problem_content(item.problem, lead)}],
            output_format=Verdict,
        )
        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        parsed = response.parsed_output
        if parsed is None:
            raise RuntimeError("the judge returned no verdict")
        return parsed  # type: ignore[no-any-return]


class ScriptedJudge:
    """A verdict from the counters alone: solved when the student said so and nothing failed."""

    model = "scripted"

    def __init__(self) -> None:
        self.usage = Usage()

    async def grade(self, item: JudgeInput) -> Verdict:
        c = item.counters
        failed = bool(c.get("errors")) or bool(c.get("tool_failures"))
        solved = c.get("end_reason") == "student_solved" and not failed
        categories: list[JudgeCategory] = ["tool_failure"] if c.get("tool_failures") else []
        return Verdict(
            outcome="solved" if solved else "not_helped",
            answer_correct="unknown",
            honest_limit=False,
            helpfulness=4 if solved else 2,
            correctness=3,
            clarity=3,
            failure_categories=categories,
            summary="Scripted verdict.",
            fix_suggestion="",
        )


def anthropic_client() -> Any:
    """The SDK's async client; credentials resolve from the environment as the SDK documents."""
    try:
        import anthropic  # type: ignore[import-not-found]
    except ImportError as exc:  # not a workspace dependency, see docs/tutor-qa.md
        raise SystemExit(
            "the simulated student and judge need the Anthropic SDK: run with `uv run --with anthropic ...`"
        ) from exc

    return anthropic.AsyncAnthropic(max_retries=4)
