"""Agent tool `curve_motion`: a point mass released from rest on a frictionless curve the USER proposes.

The curve, the conservative potential, the metric, the endpoints, the start values and every number are the
user's: nothing is defaulted and the model may not choose one (without a metric the coordinates are Cartesian and
Euclidean, and the card says so). Actions: `arc_length`, `time_integral` (a FORMULATION, never evaluated),
`time` (shown only if quadrature of the formulation and the integrated equation of motion agree), `isochrony`
(descent times from several user-given starts to one end: "consistent with isochrony on these starts" is
evidence, never a proof; a clear spread is a counterexample for that curve) and `compare` (a ranking of the
candidates the user gave, never "optimal"). The tool knows no named curve and never proposes one.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from minerva_engine import CurveMotionInput, CurveMotionResult, CurveSpec
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from .events import Card
from .mathinput import SyntaxChoice, resolve_syntax
from .tools import MAX_INPUT, ToolContext, ToolOutput

RESOURCE_HINT = "Do not repeat the call. A smaller request (fewer starts or curves) may be tried only if the user asked for it."

REASON_TEXT = {
    "value_missing": "a symbol has no value: the numbers are the user's to give",
    "input_incomplete": "something the user must give is missing",
    "curve_incomplete": "the curve must give every coordinate and only the declared coordinates",
    "unreadable_input": "an input could not be read",
    "unsupported_form": "this form is not supported",
    "too_many_coordinates": "at most 3 coordinates are supported",
    "start_is_equilibrium": "the start is an equilibrium of the motion along the curve: the mass would not move",
    "energy_not_sufficient": "released from rest the mass cannot reach the end (or an interior point) of the curve",
    "curve_misses_endpoint": "the curve does not pass through the given endpoint",
    "curves_do_not_share_endpoints": "the candidate curves must join the same two points",
    "metric_not_symmetric": "the metric is not symmetric",
    "metric_degenerate": "the metric is degenerate",
    "metric_not_positive_on_curve": "the metric is not positive on the curve",
    "speed_not_real": "the speed is not real somewhere on the curve",
    "quadrature_failed": "the quadrature did not converge",
    "legs_disagree": "the two independent legs of the time disagree: nothing is shown",
    "form_check_failed": "the formulation did not match a numerical reading of the original input",
    "time_diverges": "the mass approaches a point of the curve without ever reaching it: the time is infinite",
    "length_infinite": "the length of the curve between these values is infinite",
    "path_not_continuous": "the curve jumps between two of its pieces",
    "path_not_defined": "no piece of the curve covers a part of the interval",
    "end_not_reached": "the integrated motion did not reach the end",
    "resource_limit": "the computation ran out of time or size",
}


class CurveCandidate(BaseModel):
    label: str = Field(max_length=60, description="A short name the user gave this candidate.")
    parameter: str | None = Field(
        default=None, max_length=40, description="Its parameter, if not the shared one."
    )
    curve: dict[str, str] = Field(
        description="Each coordinate as an expression in the parameter. The USER's."
    )
    start: str = Field(max_length=200, description="Parameter value at the start. The USER's.")
    end: str = Field(max_length=200, description="Parameter value at the end. The USER's.")


class CurveMotionArgs(BaseModel):
    format: SkipJsonSchema[SyntaxChoice] = "auto"
    action: Literal["arc_length", "time_integral", "time", "isochrony", "compare"] = Field(
        description="arc_length: length of the curve between start and end; time_integral: the descent-time "
        "integral FORMULATED, not evaluated (the default for 'set up the travel time'); time: the verified "
        "descent time from rest (only if the user asks for the time or a number); isochrony: descent times from "
        "several starts to one end; compare: up to four candidate curves with shared endpoints."
    )
    coordinates: list[str] = Field(
        min_length=1,
        max_length=3,
        description='The coordinate names the user uses, e.g. ["x", "y"]. The USER\'s.',
    )
    metric: list[list[str]] | None = Field(
        default=None,
        description="The metric g_ij as a square list of expressions, ONLY if the user gave one. Leave it out "
        "otherwise: Cartesian coordinates with the Euclidean metric are then assumed and the result says so. "
        "Never invent a metric.",
    )
    potential: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="The potential V(coordinates) of the force the user states (gravity: V = g*y with y "
        "upward). The USER's: never invent, never default; ask. Needed by every action except arc_length.",
    )
    parameter: str | None = Field(
        default=None,
        max_length=40,
        description="The curve's parameter name, as the user writes it. May be left out only when exactly one "
        "symbol of the curve can be it (not a coordinate, a given value, or a symbol of the potential or metric): "
        "it is then read as the parameter and the result says so; otherwise it is refused.",
    )
    curve: dict[str, str] | None = Field(
        default=None,
        description="The curve the USER proposes: each coordinate as an expression in the parameter, e.g. "
        '{"x": "u", "y": "-u**2"}. Pieces: "Piecewise((-u, u < 1), (-1, True))" or LaTeX cases; abs, Min, Max '
        "too. Never propose, suggest or complete a curve yourself.",
    )
    start: str | None = Field(
        default=None,
        max_length=200,
        description="The parameter value where the mass is released from rest. The USER's.",
    )
    end: str | None = Field(
        default=None, max_length=200, description="The parameter value of the end. The USER's."
    )
    starts: list[str] = Field(
        default_factory=list,
        max_length=12,
        description="isochrony: the start values the USER named (parameter values). Never choose them.",
    )
    start_range: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="isochrony: [low, high] of the start values, with `count`, only if the USER gave a range.",
    )
    count: int | None = Field(
        default=None, ge=2, le=12, description="isochrony: how many starts in the range."
    )
    curves: list[CurveCandidate] = Field(
        default_factory=list,
        max_length=4,
        description="compare: the candidate curves the USER gave (2 to 4), all joining the same two points.",
    )
    start_point: dict[str, str] | None = Field(
        default=None,
        description="Optional: the coordinates the curve must have at the start (the user's endpoint), as numbers.",
    )
    end_point: dict[str, str] | None = Field(
        default=None,
        description="Optional: the coordinates the curve must have at the end, as numbers.",
    )
    values: dict[str, str | int | float] = Field(
        default_factory=dict,
        max_length=32,
        description='Numbers for the remaining symbols of a numeric action, e.g. {"g": 1}. The USER\'s; a '
        "symbol without a value is refused, never defaulted.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Only explicit properties of symbolic parameters. For a supplied numerical "
        "value use values alone. Omit assumptions when unstated.",
    )


def _texts(args: CurveMotionArgs) -> str:
    parts: list[str] = [
        args.potential or "",
        *(args.curve or {}).values(),
        args.start or "",
        args.end or "",
    ]
    parts += [e for row in args.metric or [] for e in row]
    parts += [v for c in args.curves for v in (*c.curve.values(), c.start, c.end)]
    parts += list(args.starts) + list(args.start_range)
    return " ".join(p for p in parts if p)


def _lines(result: CurveMotionResult) -> list[str]:
    head = f"status={result.status.value}; action={result.action or 'none'}"
    lines: list[str] = []
    if result.status.value != "ok":
        reason = REASON_TEXT.get(result.reason or "", result.reason or result.status.value)
        lines.append(
            f"{head}; result=none ({reason}); {result.message} Nothing was verified for this call; do not give a number yourself"
        )
        lines.extend(f"- condition: {c}" for c in result.conditions)
        return lines
    if result.action == "time_integral":
        lines.append(
            f"{head}; the time integral is FORMULATED, not evaluated: ${result.representation_latex}$. Do not "
            "evaluate it or quote a time unless the user asks for the time (action `time`). "
            "The card checks the formulation and admissibility conditions only. "
            "Quote the integral and those conditions without claiming quadrature or a computed time."
        )
    elif result.action == "arc_length":
        if result.result_kind == "closed_form" and result.result_latex:
            lines.append(
                f"{head}; ${result.result_latex}$; total length {result.length} (checked numerically)"
            )
        else:
            lines.append(
                f"{head}; no closed form was verified, the length is given unevaluated: "
                f"${result.representation_latex}$"
                + (f"; total length {result.length} (checked numerically)" if result.length else "")
            )
    elif result.action == "time":
        entry = result.times[0] if result.times else None
        lines.append(
            f"{head}; descent time from rest {result.result_latex or ''} "
            f"(value {entry.value if entry else '?'}); checked numerically by two independent legs "
            "(quadrature of the formulation and the integrated equation of motion), a fact about THIS curve only"
        )
    elif result.action == "isochrony":
        lines.append(
            f"{head}; verdict={result.verdict}; relative spread of the times {result.spread_relative}. "
            "Evidence on these sampled starts only, never a proof of isochrony for other starts"
        )
        lines.extend(f"- start ${t.start}$: T = {t.value}" for t in result.times)
    elif result.action == "compare":
        lines.append(
            f"{head}; ranking of the GIVEN candidates only (fastest first). Never call a curve optimal, the "
            "fastest curve or the answer to a minimisation problem"
        )
        lines.extend(f"- {t.label}: T = {t.value}" for t in result.times)
    lines.append(f"metric: {result.metric_note}")
    lines.extend(f"note: {n}" for n in result.notes)
    lines.extend(f"- condition: {c}" for c in result.conditions)
    lines.extend(
        f"- check {c.name}: {'passed' if c.passed else 'not run' if c.passed is None else 'FAILED'}"
        for c in result.checks
    )
    return lines


def run_curve_motion(args: CurveMotionArgs, ctx: ToolContext) -> ToolOutput:
    syntax = resolve_syntax(_texts(args), args.format)
    payload: dict[str, Any] = args.model_dump()
    payload["format"] = syntax
    payload["curves"] = [CurveSpec(**c).model_dump() for c in payload["curves"]]
    result = ctx.engine.curve_motion(CurveMotionInput(**payload))
    status = result.status.value
    data = {**result.model_dump(mode="json"), "original_request": args.model_dump(mode="json")}
    # Only a verified closed form is a result a number may name; a time (numeric), a formulation and a verdict
    # keep their text under `value_latex` and have no `result_latex`.
    data["value_latex"] = data.get("result_latex")
    if result.result_kind != "closed_form" or status != "ok":
        data["result_latex"] = None
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="curve_motion",
        type="curve_motion",
        title="Motion along a curve",
        data=data,
    )
    text = "\n".join(_lines(result))
    if status == "resource_limit":
        text += f"\n{RESOURCE_HINT}"
    known: list[str] = []
    if status == "ok" and result.result_kind == "closed_form" and result.result_latex:
        known.append(result.result_latex)
    return ToolOutput(card, text, known, status)
