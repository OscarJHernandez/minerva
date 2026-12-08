"""Agent tool `classic_problem`: a classic problem the user NAMES, stated as they ask for it.

Minerva is a toolkit for exploring mathematics, not a problem suggester: the model never browses or proposes
problems. The user names one ("the tautochrone", "Dido's problem"); the server resolves the name
(`minerva_knowledge.problems.find_problem`), and the tool serves that problem's statement, references, graded
hints and known solution. The SERVER decides what the user's latest message entitles them to (`scope.py`),
not the model:

* `statement`: always (the statement never names the method or the answer); a name that is not in the
  collection is an answer, not an error: the model helps the user formulate the problem; a name that does not
  identify one problem lists only the titles it matches and asks which one is meant;
* `hint`: only if the user's latest message asks for a hint (`hint_not_requested` otherwise); the level is
  counted from the hint cards already in the conversation (+1); the model has no argument for it, and one
  hint is given per message; past the last level the card says that none is left;
* `solution`: only if the user's latest message explicitly asks for the solution (`solution_not_requested`);
* `references`: only if the user asks about references, sources or reading; those whose title would reveal
  the method are withheld (counted) unless the solution was delivered or requested, or two hints were given.

A refusal is an answer (`not_requested`), never an error to retry. Nothing here computes or verifies
mathematics: the solution's `verified_by` lines say which Minerva tools could check its key results.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from minerva_engine.notation.models import InputCode
from minerva_knowledge import problems as collection
from pydantic import BaseModel, Field

from . import scope
from .events import Card
from .tools import ToolContext, ToolOutput

Action = Literal["statement", "references", "hint", "solution"]


class ExplorationArgs(BaseModel):
    action: Action = Field(
        description="`statement`: the statement of the problem the user named; it never names a method or "
        "the answer. `hint`: the next hint of that problem, only when the user asked for a hint in their "
        "latest message (the server picks the level). `solution`: the known solution, only when the user "
        "explicitly asked for it. `references`: the bibliography, only when the user asked for references "
        "or reading."
    )
    problem: str = Field(
        min_length=1,
        max_length=120,
        description='The NAME of the problem as the user wrote it ("tautochrone", "the brachistochrone in '
        'an inverse-square field", "Dido\'s problem"). Never a name the user did not use, and never a '
        "suggestion of yours.",
    )


# What the card tells the USER (the gate's instruction is for the model only and never shown).
_SHOWN_TO_USER: dict[InputCode, str] = {
    InputCode.HINT_NOT_REQUESTED: "A hint is available: ask for one when you want it.",
    InputCode.HINT_ALREADY_GIVEN: "One hint per message: ask again for the next one.",
    InputCode.SOLUTION_NOT_REQUESTED: (
        'The known solution is available: ask for it explicitly ("show me the solution") if you want it.'
    ),
    InputCode.REFERENCES_NOT_REQUESTED: "References are available on request.",
}


def _refusal(
    ctx: ToolContext, code: InputCode, message: str, status: str = "not_requested"
) -> ToolOutput:
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="classic_problem",
        type="error",
        title="Available on request",
        data={"message": _SHOWN_TO_USER.get(code, "Available on request."), "code": code.value},
    )
    return ToolOutput(card, f"not shown: {message}", [], status, reason_code=code.value)


NOT_STORED = (
    "Minerva has no stored statement for this problem. Help the user formulate it precisely from what "
    "they say (unknowns, assumptions, constraints, boundary conditions), flag inconsistent assumptions, "
    "and do not assume a solution exists; do not invent a reference. Do not offer other problems. Do not "
    "give the answer, the result, a number it leads to or the name of the curve or law that solves it, even "
    "if you know it or a related stored problem has one: the user asked what is asked, not for the answer."
)


def _unresolved(args: ExplorationArgs, candidates: list[collection.ProblemSummary]) -> ToolOutput:
    """The name identifies no single problem: an answer (status `ok`), never an error to retry."""
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="classic_problem",
        type="problem",
        title="Problem not stored" if not candidates else "Which problem?",
        data={
            "action": "not_stored" if not candidates else "ambiguous",
            "query": args.problem,
            "candidates": [c.title for c in candidates],
        },
    )
    if not candidates:
        return ToolOutput(card, NOT_STORED, [], "ok")
    titles = "\n".join(f"- {c.title}" for c in candidates)
    text = (
        "The user's name does not identify one stored problem. The stored problems it points at:\n"
        f"{titles}\n"
        "Ask the user which of these they mean (name only these titles), or whether they mean something "
        "else. If it is something else, Minerva has no stored statement for it: help the user formulate it "
        "precisely from what they say (unknowns, assumptions, constraints, boundary conditions), flag "
        "inconsistent assumptions, do not assume a solution exists and do not invent a reference."
    )
    return ToolOutput(card, text, [], "ok")


def _card(action: str, problem: str, title: str, **data: Any) -> Card:
    return Card(
        id=uuid.uuid4().hex[:8],
        tool="classic_problem",
        type="problem",
        title=title,
        data={"action": action, "problem": problem, **data},
    )


def _statement_text(s: collection.ProblemStatement) -> str:
    lines = [f"problem {s.id}: {s.title} ({s.area}; {s.kind})", f"Objective: {s.objective}"]
    lines.append(f"Setting: {s.setting}")
    for a in s.assumptions:
        alts = f" (alternatives: {'; '.join(a.alternatives)})" if a.alternatives else ""
        lines.append(f"Assumption [{a.id}]: {a.text}{alts}")
    lines += [f"Definition: {d}" for d in s.definitions]
    lines += [f"Constraint: {c}" for c in s.constraints]
    lines += [f"Question {i}: {q}" for i, q in enumerate(s.questions, 1)]
    for g in s.generalizations:
        lines.append(f"Generalization: {g.title}: {g.change} Caution: {g.caution}")
    lines.append(
        "The card shows this statement in full to the user: do not retype it. Reply in at most three "
        "sentences: what the problem asks, in one line, then ask which part they want to explore. Add "
        "nothing else: no method, no governing equation, no result, no hint, no outline of a solution."
    )
    return "\n".join(lines)


def run_exploration(args: ExplorationArgs, ctx: ToolContext) -> ToolOutput:
    state = ctx.exploration
    user_text = scope.latest_user_text(ctx.user_messages)
    resolution = collection.resolve_named(args.problem, user_text)
    if resolution.match is None:
        return _unresolved(args, resolution.candidates)
    problem = resolution.match
    statement = collection.problem_statement(problem)
    siblings = collection.variants_named(args.problem, exclude=problem)
    variants_note = (
        "Other stored problems under this name: "
        + "; ".join(v.title for v in siblings)
        + ". If the user's words point at one of these (another field, a surface, friction...), call again "
        "with that problem's name; never say one of these is not stored."
        if siblings
        else ""
    )

    if args.action == "statement":
        card = _card(
            "statement",
            problem,
            statement.title,
            statement=statement.model_dump(mode="json"),
        )
        text = _statement_text(statement)
        return ToolOutput(card, f"{text}\n{variants_note}" if variants_note else text, [], "ok")

    if args.action == "hint":
        if not scope.asks_for_hint(user_text):
            return _refusal(ctx, InputCode.HINT_NOT_REQUESTED, scope.HINT_NOT_REQUESTED)
        if problem in state.hinted_this_turn:
            return _refusal(ctx, InputCode.HINT_ALREADY_GIVEN, scope.HINT_ALREADY_GIVEN)
        level = state.hint_level(problem) + 1
        if level > statement.n_hints:
            card = _card(
                "hint", problem, statement.title, hint=None, exhausted=True, total=statement.n_hints
            )
            return ToolOutput(
                card,
                f"all {statement.n_hints} hints of this problem were already given. Say so plainly; do "
                "not invent another hint and do not go further than the last one. The user may ask for "
                "the solution if they want it.",
                [],
                "ok",
            )
        hint = collection.problem_hint(problem, level)
        card = _card("hint", problem, statement.title, hint=hint.model_dump(mode="json"))
        return ToolOutput(
            card,
            f"hint {hint.level} of {hint.total} for {problem}: {hint.text}\n"
            "Give this hint, lightly rephrased if you like, and add nothing to it: no further steps, no "
            "result, no next hint. The card shows it.",
            [],
            "ok",
        )

    if args.action == "solution":
        if not scope.asks_for_solution(user_text):
            return _refusal(ctx, InputCode.SOLUTION_NOT_REQUESTED, scope.SOLUTION_NOT_REQUESTED)
        solution = collection.problem_solution(problem)
        card = _card(
            "solution", problem, statement.title, solution=solution.model_dump(mode="json")
        )
        text = "\n".join(
            [
                f"known solution of {problem} (a record from the collection, not computed by Minerva "
                "in this conversation):",
                f"Summary: {solution.summary}",
                *(f"Key result: {k}" for k in solution.key_results),
                *(f"Condition: {c}" for c in solution.conditions),
                f"Method: {solution.method}",
                *(f"Note: {n}" for n in solution.notes),
                *(f"Could be checked with: {v}" for v in solution.verified_by),
                "Label it as the collection's known solution; say that Minerva has not verified it here, "
                "and offer to check a key result with the tools listed.",
            ]
        )
        return ToolOutput(card, text, [], "ok")

    # references
    if not scope.asks_for_references(user_text) and not scope.asks_for_solution(user_text):
        return _refusal(ctx, InputCode.REFERENCES_NOT_REQUESTED, scope.REFERENCES_NOT_REQUESTED)
    refs = collection.problem_references(problem)
    reveal = scope.references_may_reveal(state, problem, ctx.user_messages)
    shown = [r for r in refs if reveal or not r.reveals_method]
    withheld = len(refs) - len(shown)
    card = _card(
        "references",
        problem,
        statement.title,
        references=[r.model_dump(mode="json") for r in shown],
        withheld=withheld,
    )
    lines = [f"{len(shown)} references for {problem}:"]
    for r in shown:
        status = "verified" if r.verified else "NOT verified (cited from memory of the literature)"
        lines.append(f"- {r.citation} [{status}]" + (f" {r.note}" if r.note else ""))
    if withheld:
        lines.append(
            f"{withheld} further reference(s) are withheld: their titles would reveal the method. "
            f"{scope.REFERENCES_WITHHELD_RULE} Say that some were held back and why; do not guess them."
        )
    return ToolOutput(card, "\n".join(lines), [], "ok")
