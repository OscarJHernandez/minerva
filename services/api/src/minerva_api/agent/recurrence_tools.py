"""Agent tool `solve_recurrence`: a linear recurrence with constant or polynomial coefficients in one integer index.

The recurrence, the sequence and index names, the conditions and any relation between parameters are the USER's:
the schema has no default for a condition and the tool text tells the model never to invent one. Without
conditions the answer is the general solution, a family in arbitrary constants C_1, C_2, ..., and it is worded so.
A closed form is shown only when the engine's numerical leg (the recurrence iterated, or its linear system solved,
at sampled parameters) agreed; the symbolic leg is reported apart. Restrictions travel with the result id, and a
relation where the form does not apply (coinciding characteristic roots, `p = q`) is listed with its own checked
answer, never folded into the main formula.
"""

from __future__ import annotations

import uuid

from minerva_engine.recurrence import RecurrenceInput, RecurrenceReport
from pydantic import BaseModel, Field

from .events import Card
from .tools import ToolContext, ToolOutput

FAMILY_NOTE = (
    "This is the GENERAL solution, a family: {constants} are arbitrary constants because the user gave "
    "{given} of the {order} conditions the order needs. Never choose values for them; ask the user for the "
    "conditions if they want one solution."
)


class SolveRecurrenceArgs(BaseModel):
    """Arguments of `solve_recurrence`. Everything comes from the user's message; nothing is remembered."""

    equation: str = Field(
        min_length=1,
        max_length=2_000,
        description="The recurrence as ONE LaTeX equation, each term of the sequence subscripted by the index "
        "plus an integer: `P_{m} = p P_{m+1} + q P_{m-1} + r P_{m}`, `F_{n+2} = F_{n+1} + F_{n}`. LaTeX syntax "
        "only.",
    )
    sequence: str = Field(
        min_length=1,
        max_length=16,
        description="The name of the sequence as written in `equation`: one letter or a Greek letter (`P`).",
    )
    index: str = Field(
        min_length=1,
        max_length=16,
        description="The name of the integer index as written in `equation` (`m`, `n`).",
    )
    conditions: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="The USER's initial or boundary conditions, each a LaTeX equation `P_{0} = 0`, "
        "`P_{N} = 1` (an index that is a number or a symbol other than the index; declare such a symbol "
        "integer in `assumptions`). Never invent one: with none, the tool returns the general solution.",
    )
    given: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Relations between parameters that the USER stated, each a LaTeX equation "
        "`symbol = expression` (`r = 1 - p - q` for p + q + r = 1). They are substituted and named as premises.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of symbols the user stated (e.g. {"p": ["positive"], "q": ["positive"], '
        '"r": ["nonnegative"], "N": ["integer", "positive"]}). The index is an integer by itself. Do not '
        "add assumptions the user did not state.",
    )


def _verdict(report: RecurrenceReport) -> str:
    v = report.verification
    if v is not None and v.symbolic_zero:
        return "Proved symbolically and checked numerically."
    return "NO symbolic proof: say 'checked numerically', never 'proved'."


def run_solve_recurrence(args: SolveRecurrenceArgs, ctx: ToolContext) -> ToolOutput:
    request = RecurrenceInput(**args.model_dump())
    report = ctx.engine.solve_recurrence(request)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="solve_recurrence",
        type="recurrence",
        title="Recurrence",
        data={
            **report.model_dump(mode="json"),
            "request": request.model_dump(mode="json"),
            # the user's relations are premises: a result id carries them (`card_equations.premise_labels`)
            **(
                {"evidence": "conditional", "given": [{"latex": g} for g in report.given_latex]}
                if report.status.value == "ok" and report.given_latex
                else {}
            ),
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = []
    if report.recurrence_latex:
        lines.append(f"recurrence as read: ${report.recurrence_latex}$ (order {report.order})")
    if report.given_latex:
        lines.append(
            "substituted the user's relations (premises, not checked): "
            + ", ".join(f"${g}$" for g in report.given_latex)
            + "; the result holds given them: say so"
        )
    if report.status.value == "ok" and report.result_latex:
        lines.append(f"result: ${report.result_latex}$")
        known.append(report.result_latex)
        if report.conditions_latex:
            lines.append(
                "conditions (the user's): " + ", ".join(f"${c}$" for c in report.conditions_latex)
            )
        if report.kind == "family":
            lines.append(
                FAMILY_NOTE.format(
                    constants=", ".join(f"${c}$" for c in report.constants),
                    given=len(report.conditions_latex),
                    order=report.order,
                )
            )
        if report.valid_from is not None:
            lines.append(
                f"the coefficients depend on the index: the formula holds from index {report.valid_from} on "
                "(earlier terms, if any, are the user's conditions); say so with the result"
            )
        if report.roots_latex:
            lines.append("characteristic roots: " + ", ".join(f"${r}$" for r in report.roots_latex))
        if report.restrictions_latex:
            lines.append(
                "valid only where "
                + ", ".join(f"${r}$" for r in report.restrictions_latex)
                + " (the formula divides by these or its form changes there; say so with the result)"
            )
        if not report.restrictions_complete:
            lines.append("the restrictions could not all be determined: say so")
        for case in report.special_cases:
            if case.status.value == "ok" and case.result_latex:
                lines.append(
                    f"special case ${case.relation_latex}$ (solved and checked the same way): "
                    f"${case.result_latex}$"
                )
                known.append(case.result_latex)  # verified on its own, under its relation
            else:
                lines.append(
                    f"special case ${case.relation_latex}$: not solved ({case.status.value}; {case.message})"
                )
        lines.append(_verdict(report))
        lines.append(
            "the result id names the main formula with its restrictions; a special case has no result id."
        )
    elif report.reason:
        lines.append(f"reason: {report.reason}")
    return ToolOutput(card, "\n".join(lines), known, report.status.value)
