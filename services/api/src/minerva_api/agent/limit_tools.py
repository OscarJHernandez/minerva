"""Agent tool `limit`: the limit of an expression at a point, or of a Riemann sum with symbolic size N.

The engine proposes a value (SymPy's `limit`, a leading term of a series, or the integral of a Riemann sum's
limit shape) and shows it only after an independent numerical check of the ORIGINAL expression agrees:
the error at a sequence of points approaching the target shrinks at a measured rate, at two precisions (a
divergent limit must grow monotonically without slowing), or, for a Riemann sum, partial sums at explicit sizes
extrapolate to the value within a measured uncertainty. A two-sided limit is stated only if both sides were
verified and agree; two verified sides that differ mean it does not exist. An oscillating expression is never
verified. Everything is worded "checked numerically", never proved; a value that was not verified is never shown.

A value the user (or the model, quoting the user) claims goes in `claimed`: the card says whether it matches the
verified limit, differs from it, or could not be confirmed. The model never invents a claim.
"""

from __future__ import annotations

import uuid
from typing import Literal

from minerva_engine import LimitInput, LimitResult, SideResult
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from .events import Card
from .mathinput import SyntaxChoice
from .tools import MAX_INPUT, SimplifyArgs, ToolContext, ToolOutput, _as_read, _expr

RESOURCE_HINT = (
    "Do not repeat the call. A smaller expression or an explicit side (direction) may be tried only if the "
    "user asked for it."
)

REASON_TEXT = {
    "no_candidate": "no single value was found (the values may oscillate, or approach different values)",
    "numeric_disagrees": "a candidate was proposed and the numerical check did not confirm it",
    "convergence_not_established": "the numerical check could not establish a limit (too slow or irregular)",
    "one_side_unverified": "one side was verified and the other was not",
    "one_sided_limits_differ": "both one-sided limits were verified and they differ",
    "sum_form_not_supported": "this sum is not a Riemann sum of the supported shape",
    "point_unreadable": "the point is not a finite real number, \\infty or -\\infty",
    "unsupported_form": "this form is not supported",
    "resource_limit": "the computation ran out of time or size",
}


class LimitArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=MAX_INPUT,
        description="ONLY the expression whose limit is wanted, in LaTeX, with no \\lim: e.g. "
        "\\frac{\\sin x}{x}, or a Riemann sum \\frac{1}{N}\\sum_{k=1}^{N} f(k/N). The variable and the point "
        "are separate arguments.",
    )
    variable: str = Field(
        min_length=1,
        max_length=32,
        description="The variable that tends to the point (for a sum: its size, e.g. N or n).",
    )
    point: str = Field(
        default="0",
        max_length=64,
        description="Where it tends: a finite real number (0, 1, 1/2, pi, \\frac{\\pi}{2}), \\infty or "
        "-\\infty. Never a symbol.",
    )
    direction: Literal["both", "+", "-"] = Field(
        default="both",
        description="Finite point only: `both` (default, the two-sided limit: each side is checked, and "
        "if they differ it does not exist), `+` (from the right) or `-` (from the left). Ignored at infinity.",
    )
    claimed: str | None = Field(
        default=None,
        max_length=400,
        description="A limit value the USER stated and wants checked (a number, \\infty or -\\infty), in the "
        "same syntax as the expression. Never invent one: leave it out unless the user gave it.",
    )


def _side_line(side: SideResult) -> str:
    label = {"right": "from the right", "left": "from the left", "infinity": "at infinity"}[
        side.side
    ]
    if side.status.value == "ok":
        check = side.check
        if check is None:
            return f"- {label}: ${side.limit_latex}$"
        measured = (
            f"error ~ distance^{check.rate} (spread {check.rate_spread}), {check.closest_error} at "
            f"{check.closest_scale}"
            if check.rate
            else f"{check.verdict}: {check.closest_error} at {check.closest_scale}"
            if check.closest_scale
            else str(check.verdict)
        )
        return (
            f"- {label}: ${side.limit_latex}$ ({check.method}; {measured}; {check.samples} points)"
        )
    reason = REASON_TEXT.get(side.reason or "", side.reason or "not verified")
    return f"- {label}: not verified ({reason})"


def _claim_line(result: LimitResult) -> str | None:
    if result.claim_verdict is None or result.claimed_latex is None:
        return None
    claimed = f"${result.claimed_latex}$"
    if result.claim_verdict == "confirmed":
        return f"claimed value {claimed}: CONFIRMED by the same numerical check"
    if result.claim_verdict == "differs":
        shown = (
            f"the verified limit is ${result.limit_latex}$"
            if result.limit_latex
            else "the verified one-sided limits differ from it"
        )
        return f"claimed value {claimed}: DOES NOT MATCH ({shown}). Say so; the claimed value is not the limit"
    return (
        f"claimed value {claimed}: NOT CONFIRMED (no value was verified). Say it is unconfirmed, "
        "not that it is wrong"
    )


def _lines(result: LimitResult) -> list[str]:
    where = f"{result.variable} -> ${result.point_latex}$"
    if (
        result.direction
        and result.direction != "both"
        and result.point_latex not in ("\\infty", "-\\infty")
    ):
        where += f" ({'from the right' if result.direction == '+' else 'from the left'})"
    head = f"status={result.status.value}; {_as_read(result.input_latex)}{where}"
    lines: list[str] = []
    if result.status.value == "ok" and result.limit_latex is not None:
        kind = {
            "finite": "limit",
            "plus_infinity": "tends to +infinity",
            "minus_infinity": "tends to -infinity",
        }[result.kind or "finite"]
        lines.append(
            f"{head}; {kind} = ${result.limit_latex}$; checked numerically (evidence, not a proof)"
        )
        lines.append(
            "Word it as 'checked numerically': the original expression was evaluated at points approaching "
            f"{'the target' if result.method == 'sequence' else 'infinity'} at two precisions"
            + (
                " (partial sums at explicit sizes, extrapolated)"
                if result.method == "partial_sums"
                else ""
            )
            + ". The measured rate and the error at the closest scale are measurements, not bounds."
        )
    elif result.existence == "does_not_exist":
        lines.append(
            f"{head}; the two-sided limit does NOT exist: the one-sided limits were each verified and differ"
        )
    else:
        reason = REASON_TEXT.get(result.reason or "", result.reason or result.status.value)
        lines.append(
            f"{head}; result=none ({reason}); {result.message} Nothing was verified for this call; "
            "do not state a limit yourself"
        )
    lines.extend(_side_line(s) for s in result.sides)
    claim = _claim_line(result)
    if claim:
        lines.append(claim)
    lines.extend(f"note: {n}" for n in result.notes)
    return lines


def run_limit(args: LimitArgs, ctx: ToolContext) -> ToolOutput:
    request = LimitInput(
        expression=_expr(args),
        variable=args.variable,
        point=args.point,
        direction=args.direction,
        claimed=args.claimed,
    )
    result: LimitResult = ctx.engine.limit(request)
    status = result.status.value
    data = {**result.model_dump(mode="json"), "original_request": args.model_dump(mode="json")}
    if status == "ok" and result.limit_text:
        data["result_text"] = result.limit_text  # what an evaluation case compares (never numbered)
    card = Card(id=uuid.uuid4().hex[:8], tool="limit", type="limit", title="Limit", data=data)
    text = "\n".join(_lines(result))
    if status == "resource_limit":
        text += f"\n{RESOURCE_HINT}"
    known: list[str] = []
    if status == "ok" and result.limit_latex:
        known.append(result.limit_latex)
    known.extend(s.limit_latex for s in result.sides if s.limit_latex and s.status.value == "ok")
    if result.input_latex:
        known.append(result.input_latex)  # the input as read: quoted, never verified
    return ToolOutput(card, text, known, status)
