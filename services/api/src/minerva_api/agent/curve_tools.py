"""Agent tool `curve_motion`: a point mass on a frictionless curve the USER proposes, from rest or a stated speed.

The curve, the conservative potential, the metric, the endpoints, the start values and every number are the
user's: nothing is defaulted and the model may not choose one (without a metric the coordinates are Cartesian and
Euclidean, and the card says so). Actions: `arc_length`, `time_integral` (a FORMULATION, never evaluated),
`time` (shown only if quadrature of the formulation and the integrated equation of motion agree), `isochrony`
(descent times from several user-given starts to one end: "consistent with isochrony on these starts" is
evidence, never a proof; a clear spread is a counterexample for that curve) and `compare` (a ranking of the
candidates the user gave, never "optimal"). The tool knows no named curve and never proposes one.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Literal

from minerva_engine import CurveMotionInput, CurveMotionResult, CurveSpec
from minerva_engine.curve_motion import MAX_CURVES, argument_hint
from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from .arguments import ARGUMENT_REFUSED
from .choice import delegation_active
from .events import Card
from .mathinput import SyntaxChoice, curve_syntax
from .stated_math import reads_user_curve, states_formula, states_number, uniform_gravity
from .tools import MAX_INPUT, ToolContext, ToolOutput, _provenance_note
from .variation_paths import provenance_label

RESOURCE_HINT = "Do not repeat the call. A smaller request (fewer starts or curves) may be tried only if the user asked for it."

REASON_TEXT = {
    "value_missing": "a symbol has no value: the numbers are the user's to give",
    "input_incomplete": "something the user must give is missing",
    "curve_incomplete": "the curve must give every coordinate and only the declared coordinates",
    "unreadable_input": "an input could not be read",
    "unsupported_form": "this form is not supported",
    "too_many_coordinates": "at most 3 coordinates are supported",
    "start_is_equilibrium": "from rest at the start the motion is not determined: the start is an equilibrium, or the mass may stay there",
    "energy_not_sufficient": "released from rest the mass cannot reach the end (or an interior point) of the curve",
    "curve_misses_endpoint": "the curve does not pass through the given endpoint",
    "curves_do_not_share_endpoints": "the candidate curves must join the same two points",
    "metric_not_symmetric": "the metric is not symmetric",
    "metric_degenerate": "the metric is degenerate",
    "metric_not_positive_on_curve": "the metric is not positive on the curve",
    "speed_not_real": "the speed is not real somewhere on the curve",
    "quadrature_failed": "the quadrature did not resolve the integrand, so no value was established",
    "legs_disagree": "the two independent legs of the time disagree: nothing is shown",
    "form_check_failed": "the formulation did not match a numerical reading of the original input",
    "time_diverges": "the mass approaches a point of the curve without ever reaching it: the time is infinite",
    "length_infinite": "the length of the curve between these values is infinite",
    "path_not_continuous": "the curve jumps, or has no finite value, inside the interval",
    "path_not_defined": "no piece of the curve covers a part of the interval",
    "end_not_reached": "the integrated motion did not reach the end",
    "value_unused": "a number was given that nothing in the call uses, so it would have been left out silently",
    "resource_limit": "the computation ran out of time or size",
}


class CurveCandidate(BaseModel):
    label: str = Field(
        default="", max_length=60, description="A short name the user gave this candidate."
    )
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
        "several starts to one end; compare: up to six candidate curves with shared endpoints."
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
    mass: str | None = Field(
        default=None,
        max_length=200,
        description="The mass (m, or a number), when the user's V is a potential energy that contains it, "
        "V = m*g*y. Without it V is read per unit mass.",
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
    start_speed: str | None = Field(
        default=None,
        max_length=200,
        description="Speed at the start along the curve, ONLY if the USER gave one. Left out: from rest.",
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
        max_length=MAX_CURVES,
        description="compare: the candidate curves the USER gave (2 to 6), all joining the same two points.",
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

    @model_validator(mode="before")
    @classmethod
    def _nothing_is_dropped(cls, data: Any) -> Any:
        """A condition sent under a name this tool does not have (a friction, an initial speed) is refused by name:
        dropped, the time would be that of another problem."""
        if not isinstance(data, dict):
            return data
        extra = [str(k) for k in data if k not in cls.model_fields]
        for item in data.get("curves") or [] if isinstance(data.get("curves"), list) else []:
            if isinstance(item, dict):
                extra += [str(k) for k in item if k not in CurveCandidate.model_fields]
        if extra:
            raise ValueError(
                f"nothing was computed, {ARGUMENT_REFUSED}: {argument_hint(dict.fromkeys(extra))}"
            )
        return data


CARTESIAN = {"x", "y", "z"}


def _gravity_note(args: CurveMotionArgs, ctx: ToolContext) -> str | None:
    """The one line about a potential the user did not write but plainly speaks of, or None."""
    if not args.potential or not ctx.user_messages:
        return None
    up = uniform_gravity(
        args.potential, args.mass, args.coordinates, args.values, ctx.user_messages
    )
    if up is None or states_formula(args.potential, ctx.user_messages):
        return None
    return f"V = {args.potential}, {up} upward: the uniform gravity the user speaks of"


def curve_provenance(args: CurveMotionArgs, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and what no message of the user states: the curve, the
    potential, the metric, the ends and the values. A label, never a refusal."""
    messages = ctx.user_messages
    if messages is None:  # outside a chat turn the values are the caller's own
        return "user", []
    numbers = [(f"{k} = {v}", str(v)) for k, v in args.values.items()]
    if args.start_speed:
        numbers.append((f"starting speed = {args.start_speed}", args.start_speed))
    if args.mass and any(c.isdigit() for c in args.mass):
        numbers.append((f"mass = {args.mass}", args.mass))
    numbers += [(f"start = {v}", v) for v in args.starts]
    numbers += [(f"range of starts: {v}", v) for v in args.start_range]
    for side, point in (("start", args.start_point), ("end", args.end_point)):
        numbers += [(f"{k} = {v} at the {side}", v) for k, v in (point or {}).items()]
    formulas = (
        [(f"V = {args.potential}", [args.potential])]
        if args.potential and _gravity_note(args, ctx) is None
        else []
    )
    formulas += [
        (f"metric entry {e}", [e])
        for row in args.metric or []
        for e in row
        if e.strip() not in ("0", "1")
    ]
    curves = [("", args.curve or {}, args.parameter, (args.start, args.end))]
    for c in args.curves:
        curves.append((f"{c.label}: ", c.curve, c.parameter or args.parameter, (c.start, c.end)))
    for prefix, curve, parameter, ends in curves:
        reading = reads_user_curve(curve, parameter, ends, args.coordinates, args.values, messages)
        numbers += [
            (f"{prefix}{side} = {v}", v)
            for side, v, known in zip(("start", "end"), ends, reading.ends, strict=True)
            if v and not known  # the curve is there at a point the user wrote
        ]
        if reading.theirs:
            continue
        for name, expr in curve.items():
            if expr.strip() in (name, parameter):
                continue  # a coordinate used as the parameter states nothing about the curve
            formulas.append(
                (f"{prefix}{name} = {expr}", [expr, *_as_graph(expr, curve, parameter)])
            )
    if delegation_active(messages):
        return "assistant_delegated", list(dict.fromkeys(s for s, _ in [*numbers, *formulas]))
    mine = [shown for shown, text in numbers if not states_number(text, messages)]
    mine += [
        shown for shown, forms in formulas if not any(states_formula(f, messages) for f in forms)
    ]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


def _as_graph(expr: str, curve: dict[str, str], parameter: str | None) -> list[str]:
    """`y = -u^2` with `x = u` is the graph `y = -x^2` the user may have written."""
    if parameter is None:
        return []
    names = [name for name, other in curve.items() if other.strip() == parameter]
    word = re.compile(rf"(?<![A-Za-z\\]){re.escape(parameter)}(?![A-Za-z0-9])")
    return [word.sub(lambda _, n=name: n, expr) for name in names]  # type: ignore[misc]


_CALLED_THE_MASS = re.compile(
    r"\bmass(?:es)?\s*(?:is|of|=|:|,|\()?\s*\$?\s*m\b(?!\s*/)|(?<![A-Za-z\\])m\$?\s+(?:is|be|for|denotes)\s+(?:the|its|a)\s+"
    r"(?:\w+\s+)?mass\b|\bm\s*\(\s*(?:the\s+)?mass\s*\)",
)


def _with_the_users_mass(
    args: CurveMotionArgs, ctx: ToolContext
) -> tuple[CurveMotionArgs, str | None]:
    """`mass = m` when V contains m and the user calls m the mass in words; otherwise the engine asks."""
    contains = args.potential and re.search(r"(?<![A-Za-z\\_])m(?![A-Za-z_])", args.potential)
    if args.mass or not contains or args.action == "arc_length":
        return args, None
    if not any(_CALLED_THE_MASS.search(m) for m in ctx.user_messages or []):
        return args, None
    return args.model_copy(update={"mass": "m"}), "m is the mass, as the user says"


SYMBOLIC = {
    "zero": "found, and its derivative by the start is a symbolic zero",
    "not_decided": "nothing decided within its time limit, which says nothing either way",
    "not_run": "not run",
}


def _lines(
    result: CurveMotionResult, metric_note: str | None = None, speed: bool = False
) -> list[str]:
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
            f"{head}; {'travel time with the given starting speed' if speed else 'descent time from rest'} "
            f"{result.result_latex or ''} "
            f"(value {entry.value if entry else '?'}); checked numerically by two independent legs "
            "(quadrature of the formulation and the integrated equation of motion), a fact about THIS curve only"
        )
    elif result.action == "isochrony":
        lines.append(
            f"{head}; verdict={result.verdict}; relative spread of the times {result.spread_relative}. "
            f"{result.message} Evidence on these sampled starts only, never a proof of isochrony for other starts"
        )
        if result.symbolic_leg:
            lines.append(
                f"closed form of T(start), a separate symbolic attempt: {SYMBOLIC[result.symbolic_leg]}"
            )
        lines.extend(f"- start ${t.start}$: T = {t.value}" for t in result.times)
    elif result.action == "compare":
        order = {
            "equal_within_the_check": "the leading times are EQUAL to the accuracy of the check, so do not name a "
            "fastest candidate",
            "undecided": "the order is undecided, so do not name a fastest candidate",
        }.get(result.verdict or "", "ranking of the GIVEN candidates only (fastest first)")
        lines.append(
            f"{head}; {order}. {result.message} Never call a curve optimal, the fastest curve or the answer to a "
            "minimisation problem"
        )
        lines.extend(f"- {t.label}: T = {t.value}" for t in result.times)
    lines.append(f"metric: {metric_note or result.metric_note}")
    lines.extend(f"note: {n}" for n in result.notes)
    lines.extend(f"- condition: {c}" for c in result.conditions)
    lines.extend(
        f"- check {c.name}: {'passed' if c.passed else 'not run' if c.passed is None else 'FAILED'}"
        for c in result.checks
    )
    return lines


def run_curve_motion(args: CurveMotionArgs, ctx: ToolContext) -> ToolOutput:
    args, mass_note = _with_the_users_mass(args, ctx)
    syntax = curve_syntax(args.model_dump())
    payload: dict[str, Any] = args.model_dump()
    payload["format"] = syntax
    payload["curves"] = [CurveSpec(**c).model_dump() for c in payload["curves"]]
    result = ctx.engine.curve_motion(CurveMotionInput(**payload))
    status = result.status.value
    # x and y without a metric are Cartesian by what the names mean; other names are said to be read that way.
    plain = args.metric is None and set(args.coordinates) <= CARTESIAN
    lines = _lines(
        result, "Euclidean (Cartesian coordinates)" if plain else None, args.start_speed is not None
    )
    if mass_note:
        result.notes.append(mass_note)
        lines.append(f"note: {mass_note}")
    who, mine = curve_provenance(args, ctx)
    if (gravity := _gravity_note(args, ctx)) and status == "ok":
        result.notes.append(gravity)
        lines.append(f"note: {gravity}")
    if label := provenance_label(who, mine):
        result.notes.insert(0, label)
    data = {**result.model_dump(mode="json"), "original_request": args.model_dump(mode="json")}
    if label:
        data |= {"values_chosen_by": who, "assistant_values": mine}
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
    if note := _provenance_note(who, mine):
        lines.insert(1, note)
    text = "\n".join(lines)
    if status == "resource_limit":
        text += f"\n{RESOURCE_HINT}"
    known: list[str] = []
    if status == "ok" and result.result_kind == "closed_form" and result.result_latex:
        known.append(result.result_latex)
    return ToolOutput(card, text, known, status)
