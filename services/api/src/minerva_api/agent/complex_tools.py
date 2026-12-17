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
from .complex_values import parse_complex, same_value, values_in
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
    "point_missing": "Ask the user at which point the residue or the value is wanted",
    "value_undefined": "Tell the user f has no value at that point (a pole, a branch point or a cut) and why; "
    "do not move the point",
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
    "annulus_missing": "Ask the user for the centre, the inner and outer radius (oo for none) and the range "
    "of powers; do not choose them",
    "annulus_invalid": "Tell the user the radii must satisfy 0 <= inner < outer and ask",
    "index_range_invalid": "Tell the user the range of powers must be n_min <= n_max (at most 64 wide) and ask",
    "singularity_in_annulus": "Tell the user which singular point lies inside the annulus, so f has no Laurent "
    "series there, and ask for another annulus; do not move it",
    "branch_cut_invalid": "Tell the user branch_cuts takes log, sqrt and pow with an angle and ask",
}


def _text(value: Any) -> Any:
    """A number where the schema wants text is the same thing written differently."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return value


class ComplexPlaneArgs(BaseModel):
    """Arguments of `complex_plane`. Everything the user did not give stays empty."""

    action: Literal["picture", "contour", "integrate", "residue", "value", "laurent"] = Field(
        description="`picture`: domain colouring of f on a window, with the zeros, poles, essential "
        "singularities, branch points and cuts the engine CONFIRMED. `contour`: build and draw a contour and "
        "report the winding number about points. `integrate`: the integral of f along a contour (a value only "
        "when two routes agree). `residue`: the residue of f at a point, with its order and Laurent terms. "
        "`value`: f at one point the USER gave, evaluated numerically at 30 and 60 digits (shown only when they "
        "agree; a pole, a branch point or a point on a cut has no value). `laurent`: coefficients a_n of f in the "
        "annulus r_inner < |z - center| < r_outer for n_min..n_max (all the USER's; exact when a route finds "
        "them, else labelled numerical; a singular point inside the annulus is refused). Besides rational and elementary "
        "functions, f may use `zeta(z)` (Riemann), `zeta(s, a)` (Hurwitz), `dirichlet_eta`, `polylog(s, z)`, "
        "`digamma`, `polygamma(k, z)`, `gamma`, `erf`, `airyai`, `airybi` and `lambertw` (LaTeX: "
        "`\\operatorname{zeta}(z)`; a lone `\\zeta(z)` also, unless `\\zeta` is used as a letter in the same formula)."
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
        "radius, half upper|lower), `indented_semicircle` (+ indents [{at, eps}], one per point on the real axis, each with its own eps and no "
        "top-level eps; side over|under), `keyhole` "
        "(radius, eps, gap, cut_angle; `gap` is the distance of EACH straight segment from the cut, half the width "
        "between the two segments, with 0 < gap < eps < radius), `wedge` (radius, angle), `dogbone` (a, b, eps, gap), `bromwich` (c, close "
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
        description="The point of a `residue` or a `value` (text, e.g. `I`, `pi/2`, `1+2*I`), as the user gave it.",
    )
    laurent_order: int = Field(
        default=0,
        ge=0,
        le=6,
        description="How many negative-power Laurent terms to list for a residue (0 for none).",
    )

    center: str | None = Field(
        default=None, max_length=200, description="`laurent`: centre c, as the user gave it."
    )
    r_inner: str | None = Field(
        default=None, max_length=64, description="`laurent`: inner radius (0 allowed), the user's."
    )
    r_outer: str | None = Field(
        default=None,
        max_length=64,
        description="`laurent`: outer radius, `oo` for none, the user's.",
    )
    n_min: int | None = Field(
        default=None, ge=-200, le=200, description="`laurent`: lowest power wanted."
    )
    n_max: int | None = Field(
        default=None, ge=-200, le=200, description="`laurent`: highest power wanted."
    )

    @field_validator("parameters", "branch_cuts", "center", "r_inner", "r_outer", mode="before")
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


def _point_entry(value: Any) -> str | None:
    """One point as one entry: `[re, im]` is the number `re + im*I`, so the centre `i` of `|z - i| = 1` is compared
    as `i`, never as its parts 0 and 1."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return f"({value[0]})+({value[1]})*I"
    return None


def _contour_entries(contour: ContourSpec | None) -> list[str]:
    if contour is None:
        return []
    out: list[str] = []
    for name, value in contour.model_dump(exclude_none=True).items():
        if name in ("kind", "orientation", "half", "side", "close", "closed", "z_of_t"):
            continue
        if name == "center":
            entry = _point_entry(value)
            if entry is not None:
                out.append(entry)
        elif isinstance(value, str):
            out.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    out.extend(str(v) for v in item.values())
                else:
                    entry = _point_entry(item)
                    if entry is not None:
                        out.append(entry)
    return out


_DIRECTION = re.compile(
    r"\b(?:anti-?clockwise|counter-?clockwise|clockwise|ccw|cw|positively|negatively|"
    r"(?:positive|negative)(?:ly)?\s+(?:orient\w*|sense|direction))\b",
    re.IGNORECASE,
)
_ORIENTED = ("arc", "polygon", "parametric")


def default_orientation(args: ComplexPlaneArgs, ctx: ToolContext) -> str | None:
    """The direction a closed preset is traversed when no message of the user named one: `ccw`, the tool's
    default, or `cw` if the assistant chose it. None when the user named a direction, when the shape's own
    numbers fix it (an arc, a polygon, a parametric path) or outside a chat turn."""
    c = args.contour
    if c is None or c.kind in _ORIENTED or ctx.user_messages is None:
        return None
    if any(_DIRECTION.search(m) for m in ctx.user_messages):
        return None
    return c.orientation or "ccw"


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
        *(_point_entry(p) for p in args.winding_points),
        *([_point_entry(args.point)] if args.point else []),
        *(e for e in (args.center, args.r_inner, args.r_outer) if e),
        *_contour_entries(args.contour),
    ]
    if delegation_active(messages):
        return "assistant_delegated", [e for e in entries if isinstance(e, str)]
    segments = _segments(messages)
    numbers = [n for m in messages for n in numbers_in(m)]
    spaced = [re.sub(r"[${}\\]", " ", m) for m in messages]
    given = values_in(messages)

    def written(entry: str) -> bool:
        # by value first (`2+2*I` is `2+2i`, the centre of `|z-i|=1` is `i`), then by spelling
        value = parse_complex(entry)
        if value is not None:
            return any(same_value(value, v) for v in given)
        return _written(entry, segments, numbers) or _in_words(entry, spaced)

    mine = [e for e in dict.fromkeys(e for e in entries if isinstance(e, str)) if not written(e)]
    return ("assistant" if mine else "user"), list(dict.fromkeys(mine))


# ---------------------------------------------------------------------------------- what the card keeps


_NUMERIC_TEXT = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _as_number(value: Any) -> Any:
    """`"-3"` is -3 and `"3"` is 3 (a stored engine request keeps every number as text); `"pi/2"` and names stay text."""
    if isinstance(value, str) and _NUMERIC_TEXT.fullmatch(value.strip()):
        number = float(value)
        return (
            int(number)
            if number.is_integer() and "." not in value and "e" not in value.lower()
            else number
        )
    if isinstance(value, list):
        return [_as_number(v) for v in value]
    if isinstance(value, dict):
        return {k: _as_number(v) for k, v in value.items()}
    return value


def numeric_request(request: dict[str, Any]) -> dict[str, Any]:
    """The request as the card draws it: the window, the contour's numbers and the branch angles as numbers.
    Parameters, the expression, `z_of_t` and anything that is not a plain number stay as the user's text."""
    out = dict(request)
    for key in ("window", "branch_cuts"):
        if key in out:
            out[key] = _as_number(out[key])
    contour = out.get("contour")
    if isinstance(contour, dict):
        contour = dict(contour)
        if "center" in contour:
            contour["center"] = _as_pair(contour["center"])
        if isinstance(contour.get("points"), list):
            contour["points"] = [_as_pair(p) for p in contour["points"]]
        out["contour"] = {
            k: (
                v
                if k in ("z_of_t", "kind", "orientation", "half", "side", "close")
                else _as_number(v)
            )
            for k, v in contour.items()
        }
    return out


def _as_pair(value: Any) -> Any:
    """A point the model sent as one number or text (`"center": 0`, `"2+i"`) as the `[re, im]` pair the card draws;
    a text that does not read as one number is left as it was (the card then draws no handle for it)."""
    if isinstance(value, list):
        return value
    at = _complex_of(value)
    return value if at is None else [repr(at.real), repr(at.imag)]


def _complex_of(value: Any) -> complex | None:
    if isinstance(value, list) and len(value) == 2:
        re_, im = _complex_of(value[0]), _complex_of(value[1])
        return None if re_ is None or im is None else complex(re_.real, im.real)
    return parse_complex(str(value)) if isinstance(value, str | int | float) else None


def named_places(args: ComplexPlaneArgs, result: ComplexPlaneResult) -> dict[str, Any] | None:
    """The places this verified call named (`PointEvidence`): the points the engine confirmed or the user listed,
    the point of a residue and the centre and radius of a circle. They are parameters of the call: the claim check
    must not learn `z = 0` from the prose about them as a definition of `z`."""
    points = [[p.re, p.im] for p in result.points]
    if args.point:
        at = _complex_of(args.point)
        if at is not None:
            points.append([at.real, at.imag])
    circles: list[list[float]] = []
    if args.contour is not None:
        c = args.contour
        centre = _complex_of(c.center) if c.center is not None else None
        radius = _complex_of(c.radius) if c.radius is not None else None
        if centre is not None and radius is not None and c.kind in ("circle", "arc"):
            circles.append([centre.real, centre.imag, radius.real])
    if not points and not circles:
        return None
    return {"variable": args.variable, "points": points[:64], "circles": circles}


def _known_latex(result: ComplexPlaneResult, exact: str | None) -> list[str]:
    """What a reply may call verified: an integral both routes proved with exact residues, and an exact residue with
    its Laurent coefficients (each passed the small-circle check). Plain values and `c_{-k} = value`, never `Res`."""
    out: list[str] = [exact] if exact else []
    if result.status.value != "ok":
        return out
    if result.action == "residue" and result.check is not None and result.check.agree:
        out.append(result.residue_latex or "")
        out.extend(f"c_{{{t.power}}} = {t.coefficient_latex}" for t in result.laurent)
    if result.action == "laurent":
        # an exact coefficient is named only when the circle integrals, the reconstruction and the residue agreed
        out.extend(
            f"a_{{{t.power}}} = {t.coefficient_latex}" for t in result.laurent if t.kind == "exact"
        )
    # a bare integer (`1`) would mark every `$1$` of the reply as verified: only values with some form, and equations
    return list(dict.fromkeys(e for e in out if e and not re.fullmatch(r"-?\s*\d+", e)))


# ---------------------------------------------------------------------------------- the tool


def _g(x: float) -> str:
    return f"{x:.6g}"


def _c(re: float, im: float) -> str:
    """A complex value for the model, to 12 significant digits (as the card's residue decimals), so a number
    derived from it (zeta'(2) = integral / 2 pi i) is not limited to 6; a component that is round-off (below
    1e-25 of the value) is 0."""
    re, im = tidy(re, im)
    return f"{re:.12g}{'+' if im >= 0 else '-'}{abs(im):.12g}i"


_PAIR_TEXT = re.compile(r"^\((.+)\) \+ \((.+)\)\*I$")


def written_point(point: str | None) -> str | None:
    """The point as the call wrote it (`0.5+14.134725141734693790i`), so the model is never handed a rounded
    label for a point the engine read to every digit; None when there is none."""
    if not point:
        return None
    pair = _PAIR_TEXT.match(point.strip())
    if pair:
        re_, im = pair.group(1).strip(), pair.group(2).strip()
        sign = "" if im.startswith("-") else "+"
        return f"{re_}{sign}{im}i"
    return re.sub(r"\bI\b", "i", re.sub(r"\s*\*\s*I\b", "i", point.strip()))


def _lines(result: ComplexPlaneResult, point: str | None = None) -> list[str]:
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
        lines.append(
            f"2 pi i times the winding-weighted residues: {_c(s.value_re, s.value_im)} "
            "(the factor 2 pi i is already in this number)"
        )
    if result.action == "integrate" and result.status.value == "ok" and result.agree:
        v = result.residue_sum or result.quadrature
        shown = result.result_latex or (_c(v.value_re, v.value_im) if v is not None else "")
        lines.append(
            f"VALUE: the contour integral \\oint f dz IS {shown}. 2 pi i is already included in it: "
            "report this value as the integral and do not multiply it by 2 pi i (or divide by it) again"
        )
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
    if result.action == "laurent" and result.status.value == "ok":
        for t in result.laurent:
            tag = "exact, checked numerically" if t.kind == "exact" else "numerical"
            lines.append(f"- a_{t.power} = {t.coefficient_latex} ({tag})")
        lines.extend(
            f"check {c.name}: "
            + ("not run" if c.passed is None else "passed" if c.passed else "FAILED")
            for c in result.laurent_checks
        )
    if result.action == "value" and result.status.value == "ok":
        at = result.value_at or (0.0, 0.0)
        lines.append(
            f"f({point or _c(*at)}) evaluated numerically = {result.value_latex} "
            f"(|f| = {_g(result.value_modulus or 0.0)}, arg f = {_g(result.value_argument or 0.0)} rad); "
            + (result.check.message if result.check else "")
            + ". A number evaluated numerically, not a proof and not an exact value"
        )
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
    # An integral, a winding count or a residue asked for on a window: the card draws the domain colouring of
    # that window beside the answer, as a second engine call. It is samples, never evidence, and a refusal of it
    # (a window too small, a time limit) leaves the answer as it is.
    beside: ComplexPlaneResult | None = None
    if args.action != "picture" and args.window is not None and result.status.value == "ok":
        shown = ComplexPlaneInput.model_validate(
            {
                k: v
                for k, v in payload.items()
                if k not in ("contour", "point", "laurent_order", "winding_points")
            }
            | {"action": "picture"}
        )
        drawn = ctx.engine.complex_plane(shown)
        if drawn.status.value == "ok" and drawn.grid is not None:
            beside = drawn
    who, values = provenance(args, ctx)
    label = {"assistant": ASSUMED_LABEL, "assistant_delegated": DELEGATED_LABEL}.get(who)
    unnamed = default_orientation(args, ctx)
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
            **(
                {"picture": beside.model_dump(mode="json", by_alias=True)}
                if beside is not None
                else {}
            ),
            "request": numeric_request(args.model_dump(mode="json", exclude_none=True)),
            "provenance": {"who": who, "values": values, "label": label},
            **({"orientation_default": unnamed} if unnamed is not None else {}),
            # a number may name only an integral both routes proved with exact residues
            "result_latex": exact,
        },
    )
    if status == "ok":
        head = f"status=ok; action={result.action}"
        lines = _lines(result, written_point(args.point))
        if result.action in ("picture", "contour"):
            lines.append(NOT_EVIDENCE + ". Describe only what the card and these lines report")
        if beside is not None:
            lines.append(
                f"the card also draws the domain colouring of f on the user's window; {NOT_EVIDENCE}"
            )
    else:
        head = (
            f"status={status}; result=none (reason={result.reason or status}); {result.message}. "
            "No value is shown for this call"
        )
        ask = _ASK.get(result.reason or "")
        if ask:
            head += f". {ask}"
        lines = _lines(result)
    if unnamed is not None and status == "ok":
        lines.append(
            "the user named no direction: the contour is traversed "
            + (
                "anticlockwise, the default"
                if unnamed == "ccw"
                else "clockwise, chosen by the assistant"
            )
            + ". The card says so; say it in one sentence and that reversing it changes the sign"
        )
    if label is not None and status == "ok":
        lines.append(
            f"{label}: {', '.join(values[:12])}. The card says so. Tell the user these were not theirs "
            "and ask them to confirm or change them."
        )
    return ToolOutput(
        card,
        "\n".join([head, *lines]),
        _known_latex(result, exact),
        status,
        quoted_latex=[],
        places=named_places(args, result) if status == "ok" else None,
    )
