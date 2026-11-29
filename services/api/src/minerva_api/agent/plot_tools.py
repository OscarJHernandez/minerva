"""Agent tool `plot`: curves of the USER's expressions and probability families, sampled by the engine.

A plot shows samples; it is never a proof and no formula of it is ever marked verified: `known_latex` and
`quoted_latex` are always empty (a picture is not an equation). The window, the numbers of a family and the
value of every symbol other than the variable are the user's: the schema has no default for any of them and
the engine refuses a missing one with a reason the model must turn into a question. The engine chooses a
window only for a probability family and then reports the probability it leaves out (`tail_mass`).

Provenance (`assumed_values`): a window end or a parameter that no message of the user wrote is labelled
"assumed by the assistant" on the card and in the tool text. A label, never a refusal and never an input.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any, Literal

from minerva_engine import PlotCurveIn, PlotInput, PlotResult, PlotWindow
from minerva_engine.claims import mentions_name
from pydantic import BaseModel, Field, field_validator

from .choice import delegation_active, numbers_in
from .events import Card
from .mvn_tools import _segments, _written
from .tools import ToolContext, ToolOutput, _error

ASSUMED_LABEL = "window or numbers assumed by the assistant"
DELEGATED_LABEL = "window or numbers chosen by the assistant at the user's request"
NOT_A_PROOF = "a plot shows samples; it is not a proof and says nothing beyond them"
MAX_LISTED = 12  # excluded points named in the tool text; the card lists them all

# What the model must do for each refusal the user can answer.
_ASK = {
    "window_missing": "Ask the user for the lower and upper end of the window; do not choose one",
    "window_invalid": "Tell the user what the window must be (lower below upper, both finite numbers) and ask",
    "not_numeric": "Ask the user for the value of each symbol the message names; do not choose one",
    "parameter_missing": "Ask the user for the missing parameter; do not choose one",
    "parameter_invalid": "Tell the user which parameter is invalid and ask for another; do not repair it",
}


def _text(value: Any) -> Any:
    """A number where the schema wants text (`lower: 0`) is the same thing written differently."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return value


class PlotWindowArgs(BaseModel):
    lower: str = Field(
        min_length=1, max_length=64, description="Left end, a number or `pi`-like constant."
    )
    upper: str = Field(min_length=1, max_length=64, description="Right end, a number.")

    _coerce = field_validator("lower", "upper", mode="before")(_text)


class PlotCurveArgs(BaseModel):
    """One curve: an expression of ONE variable, or a probability family with numeric parameters."""

    expression: str | None = Field(
        default=None,
        max_length=2_000,
        description="An expression of one variable in text syntax (`sin(x)`, `x**2 - 1`; `format` latex reads "
        "LaTeX instead), e.g. the right side of the user's equation. Every symbol other than `variable` must "
        "have a number the USER gave, written into the expression; ask for any that is missing. Send the "
        "expression itself: a `@rN`/`@eN` reference is not read in this field.",
    )
    variable: str | None = Field(
        default=None,
        max_length=32,
        description="The name of the variable of `expression`, as the user wrote it (`x`).",
    )
    format: Literal["latex", "text"] = Field(
        default="text",
        description="`text` (default) reads `sin(x)`, `x**2`; `latex` reads LaTeX.",
    )
    family: str | None = Field(
        default=None,
        max_length=32,
        description="A probability family to draw as a density (or mass points if discrete): `normal`, `gamma`, "
        "`beta`, `poisson`, `binomial`... Use it instead of `expression` for 'plot the density of a ...'. Never "
        "write a density formula as an expression: it would be a function, not a density.",
    )
    parametrization: str | None = Field(
        default=None,
        max_length=16,
        description="Which parametrization of the family, only if the user named one (`sd` or `variance` of "
        "the normal).",
    )
    parameters: dict[str, str] = Field(
        default_factory=dict,
        max_length=8,
        description='The family\'s parameters as NUMBERS the USER gave, e.g. {"mu": "0", "sigma": "1"}. Never '
        "invent one: ask. To plot a density from an earlier statistics or multivariate_normal result, send "
        "the family and the same numeric parameters that result used.",
    )
    label: str | None = Field(
        default=None, max_length=80, description="A short legend text, optional."
    )

    @field_validator("parameters", mode="before")
    @classmethod
    def _numbers_as_text(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _text(v) for k, v in value.items()}
        return value


class PlotArgs(BaseModel):
    """Arguments of `plot`. Everything the user did not give stays empty."""

    curves: list[PlotCurveArgs] = Field(
        min_length=1,
        max_length=4,
        description="One to four curves, each an expression or a family.",
    )
    window: PlotWindowArgs | None = Field(
        default=None,
        description="The interval to draw, ONLY as the USER gave it. REQUIRED for an expression: if the user "
        "named none, ask; never choose one. For a family it may be omitted and Minerva proposes one, which it "
        "reports together with the probability left outside.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        max_length=32,
        description='Properties of symbols in the expressions, e.g. {"x": ["real"]}.',
    )


# ---------------------------------------------------------------------------------- provenance


def _in_words(entry: str, texts: list[str]) -> bool:
    """The entry, spaces removed, written as a word of the user's text (spaces kept as boundaries)."""
    needle = re.sub(r"\s+", "", entry)
    if not needle:
        return True
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(needle)}(?![A-Za-z0-9_])")
    return any(pattern.search(t) for t in texts)


def provenance(args: PlotArgs, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and the window ends and parameters that no message of
    the user wrote. Outside a chat turn (`user_messages is None`) the values are the caller's own."""
    messages: Sequence[str] | None = ctx.user_messages
    if messages is None:
        return "user", []
    entries = [
        *((args.window.lower, args.window.upper) if args.window else ()),
        *(v for c in args.curves for v in c.parameters.values()),
    ]
    if delegation_active(messages):
        return "assistant_delegated", entries
    segments = _segments(messages)
    numbers = [n for m in messages for n in numbers_in(m)]
    # every entry, numeric or not (pi, 2*pi, 1e1): text no user message wrote is the assistant's
    spaced = [re.sub(r"[${}\\]", " ", m) for m in messages]  # words kept apart: "from -pi to pi"
    mine = [
        e
        for e in dict.fromkeys(entries)
        if not _written(e, segments, numbers) and not _in_words(e, spaced)
    ]
    # a number inside an expression ("sin(a x)" sent as sin(3*x)) is a value too; errs towards "assumed"
    for curve in args.curves:
        for value in numbers_in(curve.expression or ""):
            if not any(abs(value - n) <= 1e-12 * max(1.0, abs(n)) for n in numbers):
                mine.append(f"{value:g} (in {(curve.expression or '')[:40]})")
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


# ---------------------------------------------------------------------------------- the tool


def _g(x: float) -> str:
    return f"{x:.6g}"


def _curve_lines(index: int, curve: Any) -> list[str]:
    count = len(curve.segments)
    head = (
        f"curve {index}: {curve.kind} of {curve.variable} on [{_g(curve.lower)}, {_g(curve.upper)}], "
        f"label {curve.label!r}: "
    )
    if curve.kind == "mass":
        head += f"{len(curve.mass)} mass points"
    else:
        head += f"{count} segment{'s' if count != 1 else ''} from {curve.points} samples"
    lines = [head]
    if curve.excluded:
        shown = ", ".join(f"x={_g(e.x)} ({e.reason})" for e in curve.excluded[:MAX_LISTED])
        more = len(curve.excluded) - MAX_LISTED
        lines.append(
            f"  points the curve does not pass through: {shown}"
            + (f" and {more} more" if more > 0 else "")
        )
    if curve.window_chosen_by_engine:
        tail = "not reported" if curve.tail_mass is None else f"{curve.tail_mass:.3g}"
        lines.append(f"  window chosen by Minerva, not by the user; probability outside it: {tail}")
    if not curve.refinement_complete:
        lines.append(
            "  refinement stopped at its limits: fine detail may be missing between samples"
        )
    if curve.premises:
        lines.append("  holds only given: " + "; ".join(curve.premises))
    return lines


def run_plot(args: PlotArgs, ctx: ToolContext) -> ToolOutput:
    declared = sorted(
        n
        for n in ctx.matrices
        if any(c.expression and mentions_name(c.expression, {n}) for c in args.curves)
        or any(c.variable == n for c in args.curves)
    )
    if declared:
        return _error(
            "plot",
            f"{', '.join(declared)} was declared as a matrix or vector in this conversation; `plot` samples "
            "symbols as real numbers and would draw a picture of another object. Say that this is not "
            "supported; do not plot it.",
            "unsupported",
        )
    request = PlotInput(
        curves=[PlotCurveIn(**c.model_dump()) for c in args.curves],
        window=PlotWindow(**args.window.model_dump()) if args.window else None,
        assumptions=args.assumptions,
    )
    result: PlotResult = ctx.engine.plot(request)
    who, values = provenance(args, ctx)
    label = {"assistant": ASSUMED_LABEL, "assistant_delegated": DELEGATED_LABEL}.get(who)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="plot",
        type="plot",
        title="Plot",
        data={
            "result": result.model_dump(mode="json"),
            "request": request.model_dump(mode="json"),
            "provenance": {"who": who, "values": values, "label": label},
        },
    )
    status = result.status.value
    lines: list[str] = []
    if status == "ok":
        head = f"status=ok; curves={len(result.curves)}"
        for i, curve in enumerate(result.curves, 1):
            lines.extend(_curve_lines(i, curve))
        lines.append(
            NOT_A_PROOF
            + ". Describe only what the picture and these numbers show; no formula of a plot is verified"
        )
    else:
        head = f"status={status}; result=none (reason={result.reason or status}); {result.message}. No picture is made for this call"
        ask = _ASK.get(result.reason or "")
        if ask:
            head += f". {ask}"
    if label is not None and status == "ok":
        lines.append(
            f"{label}: {', '.join(values[:12])}. The card says so. Tell the user these were not theirs "
            "and ask them to confirm or change them."
        )
    # A picture is not an equation: nothing here is ever offered as a verified or quoted formula.
    return ToolOutput(card, "\n".join([head, *lines]), [], status, quoted_latex=[])
