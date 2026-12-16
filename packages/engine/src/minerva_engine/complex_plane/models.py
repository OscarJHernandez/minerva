"""Request and result of the `complex_plane` operation (issue #306, `docs/complex-plane.md` is the contract)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field

from ..models import Status

ComplexReason = Literal[
    "window_missing",
    "window_invalid",
    "parse_error",
    "not_numeric",
    "not_analytic",
    "multivalued_function",
    "contour_missing",
    "contour_invalid",
    "point_missing",
    "point_invalid",
    "branch_cut_invalid",
    "contour_through_pole",
    "too_close",
    "crosses_branch_cut",
    "not_closed",
    "essential_singularity_inside",
    "singularities_unresolved",
    "routes_disagree",
    "quadrature_unreliable",
    "residue_unverified",
    "value_undefined",
    "annulus_missing",
    "annulus_invalid",
    "singularity_in_annulus",
    "index_range_invalid",
    "verification_failed",
    "resource_limit",
]


def _text(value: Any) -> Any:
    """A number where text is wanted is the same thing written differently; a pair is [re, im]."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, list | tuple):
        return [_text(v) for v in value]
    return value


Num = Annotated[str, BeforeValidator(_text)]
Pt = Annotated[str | list[str], BeforeValidator(_text)]


class ComplexWindow(BaseModel):
    re: list[Num] = Field(min_length=2, max_length=2)
    im: list[Num] = Field(min_length=2, max_length=2)


class Indent(BaseModel):
    at: Num
    eps: Num


class ContourSpec(BaseModel):
    """A contour. `kind` picks the fields that are read; every number is the user's (typed or dragged)."""

    kind: Literal[
        "circle",
        "arc",
        "rectangle",
        "polygon",
        "semicircle",
        "indented_semicircle",
        "keyhole",
        "wedge",
        "dogbone",
        "bromwich",
        "hankel",
        "parametric",
    ]
    orientation: Literal["ccw", "cw"] = "ccw"
    center: Pt | None = None
    radius: Num | None = None
    theta_start: Num | None = None
    theta_end: Num | None = None
    re_lo: Num | None = None
    re_hi: Num | None = None
    im_lo: Num | None = None
    im_hi: Num | None = None
    points: list[Pt] | None = Field(default=None, max_length=400)
    closed: bool | None = None
    center_re: Num | None = None
    half: Literal["upper", "lower"] | None = None
    side: Literal["over", "under"] | None = None
    indents: list[Indent] | None = Field(default=None, max_length=8)
    eps: Num | None = None
    cut_angle: Num | None = None
    gap: Num | None = None
    angle: Num | None = None
    a: Num | None = None
    b: Num | None = None
    c: Num | None = None
    height: Num | None = None
    close: Literal["none", "left", "right"] | None = None
    length: Num | None = None
    z_of_t: str | None = Field(default=None, max_length=1_000)
    t_lo: Num | None = None
    t_hi: Num | None = None


class ComplexPlaneInput(BaseModel):
    action: Literal["picture", "contour", "integrate", "residue", "value", "laurent"]
    expression: str | None = Field(default=None, max_length=2_000)
    variable: str = Field(default="z", min_length=1, max_length=32)
    format: Literal["latex", "text"] = "text"
    parameters: dict[str, Num] = Field(default_factory=dict, max_length=16)
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)
    window: ComplexWindow | None = None
    resolution: int = Field(default=160, ge=32, le=320)
    branch_cuts: dict[str, Num] = Field(default_factory=dict, max_length=3)
    contour: ContourSpec | None = None
    winding_points: list[Pt] = Field(default_factory=list, max_length=16)
    point: Pt | None = None  # the point of `residue` and of `value`
    laurent_order: int = Field(default=0, ge=0, le=6)
    # action `laurent`: the user's centre, annulus r_inner < |z - centre| < r_outer ("oo" for no outer circle) and indices
    center: Pt | None = None
    r_inner: Num | None = None
    r_outer: Num | None = None
    n_min: int | None = Field(default=None, ge=-200, le=200)
    n_max: int | None = Field(default=None, ge=-200, le=200)


MAGNITUDE_RULE = "byte = round(255 * (2/pi) * atan(log1p(|f|) / 2)); 0 is f = 0, 255 is infinite"


class Grid(BaseModel):
    width: int
    height: int
    re: tuple[float, float]
    im: tuple[float, float]
    phase_b64: str
    magnitude_b64: str
    undefined_b64: str
    magnitude_rule: str = MAGNITUDE_RULE


class SingularPoint(BaseModel):
    kind: Literal["pole", "zero", "essential", "branch_point", "given"]
    re: float
    im: float
    order: int | None = None
    latex: str = ""
    confirmed_by: str = ""


class Cut(BaseModel):
    from_: tuple[float, float] = Field(alias="from", serialization_alias="from")
    to: tuple[float, float]
    function_latex: str = ""

    model_config = {"populate_by_name": True}


class Piece(BaseModel):
    name: str
    start: int
    end: int


class Arrow(BaseModel):
    at: tuple[float, float]
    dir: tuple[float, float]


class Winding(BaseModel):
    point_index: int
    n: int


class Flag(BaseModel):
    kind: Literal["passes_through_pole", "too_close", "crosses_cut"]
    point_index: int | None = None
    cut_index: int | None = None
    message: str = ""


class TailEntry(BaseModel):
    radius: float
    value: float


class Truncation(BaseModel):
    radius: float
    measured_tail: list[TailEntry] = Field(default_factory=list)
    parameter: str = "radius"
    note: str = "a measurement at these sizes, never a bound"


class Quadrature(BaseModel):
    value_re: float
    value_im: float
    error_estimate: float
    digits: int = 30


class ResidueTerm(BaseModel):
    point_index: int
    n: int
    residue_latex: str = ""
    residue_re: float
    residue_im: float


class ResidueSum(BaseModel):
    value_re: float
    value_im: float
    latex: str | None = None
    terms: list[ResidueTerm] = Field(default_factory=list)


class LaurentTerm(BaseModel):
    power: int
    coefficient_latex: str
    kind: Literal["exact", "numerical"] = "exact"
    agreement: float | None = (
        None  # `laurent`: worst disagreement of the quadratures that confirmed it
    )


class LaurentCheck(BaseModel):
    name: str
    passed: bool | None  # None: not run, with the reason in `name`


class ResidueCheck(BaseModel):
    agree: bool | None = None
    error: float | None = None
    message: str = ""


class ComplexPlaneResult(BaseModel):
    status: Status
    reason: ComplexReason | None = None
    message: str = ""
    action: str | None = None
    expression_latex: str = ""
    grid: Grid | None = None
    points: list[SingularPoint] = Field(default_factory=list)
    cuts: list[Cut] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    path: list[tuple[float, float]] = Field(default_factory=list)
    pieces: list[Piece] = Field(default_factory=list)
    arrows: list[Arrow] = Field(default_factory=list)
    closed: bool | None = None
    winding: list[Winding] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    truncation: Truncation | None = None
    quadrature: Quadrature | None = None
    residue_sum: ResidueSum | None = None
    agree: bool | None = None
    evidence: Literal["checked_numerically", "symbolic_residues", "numerical_estimate"] | None = (
        None
    )
    result_latex: str | None = None
    order: int | Literal["essential", "regular"] | None = None
    residue_latex: str | None = None
    residue_re: float | None = None
    residue_im: float | None = None
    laurent: list[LaurentTerm] = Field(default_factory=list)
    laurent_checks: list[LaurentCheck] = Field(default_factory=list)
    check: ResidueCheck | None = None
    # action `value`: f at the user's point, evaluated numerically (never numbered, no result id)
    value_at: tuple[float, float] | None = None
    value_re: float | None = None
    value_im: float | None = None
    value_latex: str | None = None
    value_modulus: float | None = None
    value_argument: float | None = None
    value_digits: tuple[int, int] | None = None
    duration_ms: float = 0.0
