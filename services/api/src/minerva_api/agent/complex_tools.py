"""Agent tool `complex_plane`: a picture of f(z), contours, contour integrals and residues (issue #306).

The picture is samples and never evidence. A contour integral is shown only when the engine's two routes agree
(quadrature of the path against 2 pi i times the winding-weighted residues); it is a result a number may name
only when every residue was exact. The window, the contour and every number are the USER's: the schema has no
default for any of them, the engine refuses a missing one with a reason the model must turn into a question,
and a value no message of the user wrote is labelled "assumed by the assistant" on the card (a label, never a
refusal and never an input). The model never computes: the contour is a typed shape (a circle, a keyhole, ...)
that the engine builds and whose winding numbers it measures.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any, Literal

from minerva_engine import ComplexPlaneInput, ComplexPlaneResult, ComplexWindow, ContourSpec
from minerva_engine.claims import mentions_name
from minerva_engine.complex_plane.residues import tidy
from pydantic import BaseModel, Field, field_validator

from .choice import delegation_active, numbers_in
from .events import Card
from .tools import ToolContext, ToolOutput, _error

ASSUMED_LABEL = "window, contour or numbers assumed by the assistant"
DELEGATED_LABEL = "window, contour or numbers chosen by the assistant at the user's request"
NOT_EVIDENCE = "a picture shows samples: it is not a proof and says nothing beyond them"

_ASK = {
    "window_missing": "Ask the user for the real and imaginary range of the window; do not choose one",
    "window_invalid": "Tell the user the window must have low below high, both finite, and ask",
    "not_numeric": "Ask the user for the value of each symbol the message names; do not choose one",
    "contour_missing": "Ask the user which contour (a circle, a rectangle, a keyhole ...) and its numbers; "
    "do not choose one",
    "contour_invalid": "Tell the user which number of the contour is missing or invalid and ask; do not fill it in",
    "point_missing": "Ask the user at which point the residue is wanted",
    "point_invalid": "Tell the user the point must be a number and ask again",
    "contour_through_pole": "Tell the user the contour passes through a singular point, so the integral is "
    "not defined, and ask for another contour; do not move it yourself",
    "too_close": "Tell the user the contour comes very close to a singular point and ask for another",
    "crosses_branch_cut": "Tell the user the contour crosses a branch cut, where f is not continuous, and "
    "ask for another contour or for the branch they want (`branch_cuts`); do not choose one",
    "multivalued_function": "Tell the user the function is multivalued and ask which branch they want",
    "not_analytic": "Tell the user the function is not analytic (conjugates, |z|, real and imaginary "
    "parts), so a contour integral cannot be evaluated by residues here",
    "essential_singularity_inside": "Tell the user an essential singularity lies inside the contour",
    "singularities_unresolved": "Tell the user the singular points could not all be located, so no value "
    "is shown",
    "routes_disagree": "Tell the user the two routes disagreed, so no value is shown; do not retry with "
    "the same input",
    "branch_cut_invalid": "Tell the user branch_cuts takes log, sqrt and pow with an angle and ask",
}


def _text(value: Any) -> Any:
    """A number where the schema wants text is the same thing written differently."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return value


class ComplexPlaneArgs(BaseModel):
    """Arguments of `complex_plane`. Everything the user did not give stays empty."""

    action: Literal["picture", "contour", "integrate", "residue"] = Field(
        description="`picture`: domain colouring of f on a window, with the zeros, poles, essential "
        "singularities, branch points and cuts the engine CONFIRMED. `contour`: build and draw a contour and "
        "report the winding number about points. `integrate`: the integral of f along a contour (a value only "
        "when two routes agree). `residue`: the residue of f at a point, with its order and Laurent terms."
    )
    expression: str | None = Field(
        default=None,
        max_length=2_000,
        description="f(z) in text syntax (`1/(z**2+1)`, `exp(z)/z**3`; `format` latex reads LaTeX). Every "
        "symbol other than `variable` needs a number from the USER, given in `parameters`. Required for every "
        "action but `contour`. Send the expression itself: a `@rN`/`@eN` reference is not read in this field.",
    )
    variable: str = Field(
        default="z",
        max_length=32,
        description="The complex variable, `z` unless the user said otherwise.",
    )
    format: Literal["latex", "text"] = Field(
        default="text", description="`text` (default) reads `sin(z)`, `z**2`; `latex` reads LaTeX."
    )
    parameters: dict[str, str] = Field(
        default_factory=dict,
        max_length=16,
        description='Numbers for the symbols of f other than the variable, as the USER gave them, e.g. {"a": "2"}. '
        "Never invent one: ask.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        max_length=32,
        description='Properties of symbols, e.g. {"a": ["real", "positive"]}.',
    )
    window: ComplexWindow | None = Field(
        default=None,
        description="The part of the plane to draw, ONLY as the USER gave it: `{re: [lo, hi], im: [lo, hi]}`. "
        "Required for `picture`; if the user named none, ask. Never choose one.",
    )
    resolution: int = Field(
        default=160, ge=32, le=320, description="Grid cells per side of a picture."
    )
    branch_cuts: dict[str, str] = Field(
        default_factory=dict,
        max_length=3,
        description='The branch the USER wants for `log`, `sqrt` or `pow`: the angle A (e.g. "2*pi") so that the '
        "argument is taken in (A - 2 pi, A]. Default is the principal branch (A = pi). Never choose one for them.",
    )
    contour: ContourSpec | None = Field(
        default=None,
        description="The contour, ONLY as the USER described it, as a typed shape: `circle` (center, radius), "
        "`arc`, `rectangle` (re_lo, re_hi, im_lo, im_hi), `polygon` (points, closed), `semicircle` (center, "
        "radius, half upper|lower), `indented_semicircle` (+ indents [{at, eps}], side over|under), `keyhole` "
        "(radius, eps, gap, cut_angle), `wedge` (radius, angle), `dogbone` (a, b, eps, gap), `bromwich` (c, close "
        "left|right|none, height or radius), `hankel` (eps, length, cut_angle), `parametric` (z_of_t, t_lo, "
        "t_hi). `orientation` is ccw unless the user said clockwise. Every number is the user's: ask for a "
        "missing one, never fill it in. Required for `contour` and `integrate`.",
    )
    winding_points: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Points the USER named, for which the winding number of the contour is reported.",
    )
    point: str | None = Field(
        default=None,
        max_length=200,
        description="The point of a `residue` (text, e.g. `I`, `pi/2`, `1+2*I`), as the user gave it.",
    )
    laurent_order: int = Field(
        default=0,
        ge=0,
        le=6,
        description="How many negative-power Laurent terms to list for a residue (0 for none).",
    )

    @field_validator("parameters", "branch_cuts", mode="before")
    @classmethod
    def _numbers_as_text(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _text(v) for k, v in value.items()}
        return value

    @field_validator("point", mode="before")
    @classmethod
    def _point_text(cls, value: Any) -> Any:
        if isinstance(value, list) and len(value) == 2:
            re_, im = (_text(v) for v in value)
            return f"({re_}) + ({im})*I"
        return _text(value)


# ---------------------------------------------------------------------------------- provenance


def _contour_entries(contour: ContourSpec | None) -> list[str]:
    if contour is None:
        return []
    out: list[str] = []
    for name, value in contour.model_dump(exclude_none=True).items():
        if name in ("kind", "orientation", "half", "side", "close", "closed", "z_of_t"):
            continue
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict):
                    out.extend(str(v) for v in item.values())
    return out


def provenance(args: ComplexPlaneArgs, ctx: ToolContext) -> tuple[str, list[str]]:
    """`user`, `assistant` or `assistant_delegated`, and the window ends, contour numbers, parameters and points
    that no message of the user wrote. Outside a chat turn (`user_messages is None`) they are the caller's own."""
    from .mvn_tools import _segments, _written
    from .plot_tools import _in_words

    messages: Sequence[str] | None = ctx.user_messages
    if messages is None:
        return "user", []
    entries = [
        *(args.window.re if args.window else ()),
        *(args.window.im if args.window else ()),
        *args.parameters.values(),
        *args.branch_cuts.values(),
        *args.winding_points,
        *([args.point] if args.point else []),
        *_contour_entries(args.contour),
    ]
    if delegation_active(messages):
        return "assistant_delegated", [e for e in entries if isinstance(e, str)]
    segments = _segments(messages)
    numbers = [n for m in messages for n in numbers_in(m)]
    spaced = [re.sub(r"[${}\\]", " ", m) for m in messages]
    mine = [
        e
        for e in dict.fromkeys(e for e in entries if isinstance(e, str))
        if not _written(e, segments, numbers) and not _in_words(e, spaced)
    ]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


# ---------------------------------------------------------------------------------- the tool


def _g(x: float) -> str:
    return f"{x:.6g}"


def _c(re: float, im: float) -> str:
    """A complex value for the model: a component that is round-off (below 1e-25 of the value) is 0."""
    re, im = tidy(re, im)
    return f"{_g(re)}{'+' if im >= 0 else '-'}{_g(abs(im))}i"


def _lines(result: ComplexPlaneResult) -> list[str]:
    lines: list[str] = []
    if result.expression_latex:
        lines.append(f"f(z) as read: {result.expression_latex}")
    if result.action == "picture" and result.grid is not None:
        lines.append(f"grid {result.grid.width} x {result.grid.height}; {NOT_EVIDENCE}")
    for p in result.points:
        order = f" of order {p.order}" if p.order else ""
        lines.append(
            f"- {p.kind.replace('_', ' ')}{order} at {_g(p.re)}{p.im:+.6g}i: {p.confirmed_by}"
        )
    for c in result.cuts:
        lines.append(f"- branch cut of {c.function_latex} from {c.from_} to {c.to}")
    if result.winding:
        lines.append(
            "winding numbers: " + ", ".join(f"point {w.point_index}: {w.n}" for w in result.winding)
        )
    for f in result.flags:
        lines.append(f"- {f.kind.replace('_', ' ')}: {f.message}")
    if result.quadrature is not None:
        q = result.quadrature
        lines.append(
            f"integral by quadrature: {_c(q.value_re, q.value_im)} (error estimate {q.error_estimate:.2g})"
        )
    if result.residue_sum is not None:
        s = result.residue_sum
        lines.append(f"2 pi i times the winding-weighted residues: {_c(s.value_re, s.value_im)}")
    if result.action == "integrate" and result.status.value == "ok":
        lines.append(
            f"evidence: {result.evidence}; agree: {result.agree}"
            + (
                f"; exact value {result.result_latex}"
                if result.result_latex
                else "; no exact value"
            )
        )
    if result.truncation is not None:
        lines.append(
            f"truncation measured at radius {_g(result.truncation.radius)}: a measurement, never a bound"
        )
    if result.action == "residue" and result.status.value == "ok":
        lines.append(
            f"order: {result.order}; residue {result.residue_latex or _c(result.residue_re or 0.0, result.residue_im or 0.0)}"
            + (f"; {result.check.message}" if result.check else "")
        )
        lines.extend(f"- c_{t.power} = {t.coefficient_latex}" for t in result.laurent)
    lines.extend(f"note: {n}" for n in result.notes[:6])
    return lines


def run_complex_plane(args: ComplexPlaneArgs, ctx: ToolContext) -> ToolOutput:
    declared = sorted(
        n for n in ctx.matrices if args.expression and mentions_name(args.expression, {n})
    )
    if declared:
        return _error(
            "complex_plane",
            f"{', '.join(declared)} was declared as a matrix or vector in this conversation; `complex_plane` "
            "treats every symbol as a complex number and would work on another object. Say that this is not "
            "supported.",
            "unsupported",
        )
    payload = args.model_dump(exclude_none=True)
    payload["winding_points"] = list(args.winding_points)
    if not (args.expression or "").strip():
        payload.pop("expression", None)
    request = ComplexPlaneInput.model_validate(payload)
    result: ComplexPlaneResult = ctx.engine.complex_plane(request)
    who, values = provenance(args, ctx)
    label = {"assistant": ASSUMED_LABEL, "assistant_delegated": DELEGATED_LABEL}.get(who)
    status = result.status.value
    exact = (
        result.result_latex
        if status == "ok"
        and result.action == "integrate"
        and result.evidence == "symbolic_residues"
        else None
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="complex_plane",
        type="complex_plane",
        title="Complex plane",
        data={
            "result": result.model_dump(mode="json", by_alias=True),
            "request": args.model_dump(mode="json", exclude_none=True),
            "provenance": {"who": who, "values": values, "label": label},
            # a number may name only an integral both routes proved with exact residues
            "result_latex": exact,
        },
    )
    if status == "ok":
        head = f"status=ok; action={result.action}"
        lines = _lines(result)
        if result.action in ("picture", "contour"):
            lines.append(NOT_EVIDENCE + ". Describe only what the card and these lines report")
    else:
        head = (
            f"status={status}; result=none (reason={result.reason or status}); {result.message}. "
            "No value is shown for this call"
        )
        ask = _ASK.get(result.reason or "")
        if ask:
            head += f". {ask}"
        lines = _lines(result)
    if label is not None and status == "ok":
        lines.append(
            f"{label}: {', '.join(values[:12])}. The card says so. Tell the user these were not theirs "
            "and ask them to confirm or change them."
        )
    return ToolOutput(
        card, "\n".join([head, *lines]), [exact] if exact else [], status, quoted_latex=[]
    )
