"""Agent tool `exploration_problem`: the exploration problem collection, shown as the user asks for it.

Minerva is an instrument for exploring mathematics; the user stays responsible for the reasoning. The tool
serves a problem's statement, its references, graded hints and its known solution, and the SERVER decides
what the user's latest message entitles them to (`scope.py`), not the model:

* `list` and `statement`: always (the statement never names the method or the answer);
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

Action = Literal["list", "statement", "references", "hint", "solution"]


class ExplorationArgs(BaseModel):
    action: Action = Field(
        description="`list`: the problems of the collection (ids, titles, one-line summaries). `statement`: "
        "the statement of one problem; it never names a method or the answer. `hint`: the next hint of a "
        "problem, only when the user asked for a hint in their latest message (the server picks the level). "
        "`solution`: the known solution, only when the user explicitly asked for it. `references`: the "
        "bibliography, only when the user asked for references or reading."
    )
    problem: str | None = Field(
        default=None,
        max_length=80,
        description="The problem id (from `list`), for every action except `list`.",
    )


def _refusal(
    ctx: ToolContext, code: InputCode, message: str, status: str = "not_requested"
) -> ToolOutput:
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="exploration_problem",
        type="error",
        title="Not shown",
        data={"message": message, "code": code.value},
    )
    return ToolOutput(card, f"not shown: {message}", [], status, reason_code=code.value)


def _unknown(problem: str | None) -> ToolOutput:
    known = ", ".join(p.id for p in collection.list_problems())
    shown = "no problem id" if not problem else "that problem id"
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="exploration_problem",
        type="error",
        title="Could not run",
        data={"message": f"{shown} is not in the collection"},
    )
    return ToolOutput(
        card,
        f"error: {shown} is not in the collection. Call `list` and use one of its ids: {known}.",
        [],
        "error",
        arguments_valid=False,
        error_category="invalid_arguments",
    )


def _card(action: str, problem: str, title: str, **data: Any) -> Card:
    return Card(
        id=uuid.uuid4().hex[:8],
        tool="exploration_problem",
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
        "The card shows this statement in full. Present the problem as stated, in your own words if you "
        "like, and add nothing: no method, no governing equation, no result, no hint, no outline of a "
        "solution. Stop and let the user choose what to explore."
    )
    return "\n".join(lines)


def run_exploration(args: ExplorationArgs, ctx: ToolContext) -> ToolOutput:
    state = ctx.exploration
    user_text = scope.latest_user_text(ctx.user_messages)
    if args.action == "list":
        items = collection.list_problems()
        card = Card(
            id=uuid.uuid4().hex[:8],
            tool="exploration_problem",
            type="problem",
            title="Exploration problems",
            data={
                "action": "list",
                "problems": [p.model_dump(mode="json") for p in items],
            },
        )
        text = "\n".join(f"- {p.id}: {p.title} ({p.area}): {p.summary}" for p in items)
        return ToolOutput(card, f"{len(items)} exploration problems:\n{text}", [], "ok")

    problem = args.problem or ""
    try:
        statement = collection.problem_statement(problem)
    except (KeyError, ValueError):
        return _unknown(args.problem)

    if args.action == "statement":
        card = _card(
            "statement",
            problem,
            statement.title,
            statement=statement.model_dump(mode="json"),
        )
        return ToolOutput(card, _statement_text(statement), [], "ok")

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
