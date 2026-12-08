"""Agent tool `check_equation_step`: is the user's step from one equation to another valid on THEIR domain?

`check_identity` asks whether two expressions agree and deliberately never judges a relation between equations. This
tool asks whether two EQUATIONS have the same solutions on a domain, directionally: squaring both sides keeps every
solution and may add some, dividing by an expression that vanishes somewhere may lose some. It is a separate tool in
the same group (`identity`), so the core prompt grows only by a few words of the router line.

The domain is the user's: the schema has no default for it and the tool text tells the model to ask (`domain_missing`
is the engine's typed answer). The lost or extra solution VALUES are withheld by the engine unless the model sets
`show_witness`, which it may do only when the user asked to see them: without it the result, the model text and the
card say that a solution of the first equation is not a solution of the second, never which one. Nothing is
numbered, has a result id or becomes a verified formula: the two equations are the user's own statement.
"""

from __future__ import annotations

import uuid

from minerva_engine.equation_step import PROVED_VERDICTS, EquationStepResult
from minerva_engine.inequality_check import DomainInterval
from pydantic import BaseModel, Field

from .events import Card
from .inequality_tools import DomainArgs
from .tools import ToolContext, ToolOutput

NOT_PROVED_NOTE = "NO verdict: say the step is not decided and why; never call it valid or invalid."


class CheckEquationStepArgs(BaseModel):
    before: str = Field(
        max_length=2_000,
        description="ONE equation in LaTeX (or plain text), as the user wrote it: `\\sqrt{x+2} = x`.",
    )
    after: str = Field(
        max_length=2_000,
        description="The ONE equation the user got from it, as they wrote it: `x + 2 = x^2`.",
    )
    variable: str = Field(
        min_length=1, max_length=32, description="The one unknown of the step (`x`)."
    )
    domain: str | None = Field(
        default=None,
        description="`real` or `complex`, ONLY if the user said which. If they did not, leave it out and ask: "
        "it is never assumed (x^3 = 1 and x = 1 agree over the reals and not over the complex numbers). "
        "Use `interval` instead for a stated interval.",
    )
    interval: DomainArgs | None = Field(
        default=None,
        description="The interval of the unknown the USER stated (`0 <= x <= 5`), as numbers.",
    )
    parameters: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Other symbols the user declared (`{"a": ["real"]}`; real, positive, negative, nonnegative, '
        "nonpositive, nonzero). At most one. A symbol the user did not declare is not added: ask.",
    )
    multiplicity: bool = Field(
        default=False,
        description="True only if the user says that how many times a root occurs matters (x^2=0 versus x=0).",
    )
    show_witness: bool = Field(
        default=False,
        description="True ONLY if the user asked to see the lost or extra solution. Otherwise leave it false: the "
        "values are then withheld and the user finds them.",
    )


def run_check_equation_step(args: CheckEquationStepArgs, ctx: ToolContext) -> ToolOutput:
    """The user's two equations on the user's domain: the engine's verdict, the reason, the values only on request."""
    interval = DomainInterval(**args.interval.model_dump()) if args.interval else None
    result: EquationStepResult = ctx.engine.check_equation_step(
        args.before,
        args.after,
        args.variable,
        args.domain,
        interval,
        args.parameters,
        args.multiplicity,
        args.show_witness,
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="check_equation_step",
        type="equation_step",
        title="Is the step valid?",
        data={**result.model_dump(mode="json"), "original_request": args.model_dump(mode="json")},
    )
    parts = [f"status={result.status.value}"]
    if result.verdict:
        parts.append(f"verdict={result.verdict}")
    if result.before_latex and result.after_latex:
        parts.append(f"steps as read: ${result.before_latex}$ then ${result.after_latex}$")
    if result.domain is not None:
        parts.append(
            "domain (the user's): "
            + (
                f"${result.domain.variable} \\in {result.domain.interval_latex}$"
                if result.domain.kind == "interval"
                else result.domain.kind
            )
        )
    if result.reason:
        parts.append(f"reason: {result.reason}")
    if result.offending_latex:
        parts.append(f"the user's own factor: ${result.offending_latex}$")
    for case in result.parameter_cases:
        parts.append(f"case ${case.condition_latex}$: {case.verdict}")
    known: list[str] = []
    if result.verdict in PROVED_VERDICTS:
        parts.append(
            "exact symbolic route: this compares solution sets of equations, not equality of expressions"
        )
    else:
        parts.append(NOT_PROVED_NOTE)
    if result.witness is not None:
        if result.witness.lost:
            parts.append(
                f"solution of the first equation that is not a solution of the second: ${result.witness.lost}$"
            )
            known.append(result.witness.lost)
        if result.witness.introduced:
            parts.append(
                f"solution of the second equation that does not solve the first: ${result.witness.introduced}$"
            )
            known.append(result.witness.introduced)
    elif result.solution_lost or result.solution_introduced:
        parts.append(
            "the values are withheld (the user did not ask to see them): do NOT state, hint at or compute "
            "which solution is lost or extra"
        )
    if result.incomplete:
        parts.append("incomplete: cut short by the clock or a size cap; nothing is concluded")
    text = "; ".join(parts) + "; " + result.message
    return ToolOutput(card, text, known, result.status.value)
