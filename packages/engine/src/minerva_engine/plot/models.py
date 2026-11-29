"""Request and result of the plot operation (`plot/sample.py`, issue #235)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..distributions.models import Condition
from ..models import Status

PlotReason = Literal[
    "window_missing",
    "window_invalid",
    "not_numeric",
    "parse_error",
    "unsupported_family",
    "parameter_invalid",
    "parameter_missing",
    "too_many_curves",
    "too_many_contours",
    "probability_missing",
    "probability_invalid",
    "dimension_unsupported",
    "not_symmetric",
    "not_positive_definite",
    "singular_covariance",
    "verification_failed",
    "nothing_to_plot",
    "resource_limit",
]
# where a curve's formula came from: the caller says (the chat route reads it off the card it plots)
Source = Literal["input", "verified_result", "conditional_result", "approximation"]


class PlotWindow(BaseModel):
    lower: str = Field(min_length=1, max_length=64)
    upper: str = Field(min_length=1, max_length=64)


class PlotCurveIn(BaseModel):
    """One curve: an expression of one variable, or a probability family with numeric parameters."""

    expression: str | None = Field(default=None, max_length=2_000)
    variable: str | None = Field(default=None, max_length=32)
    format: Literal["latex", "text"] = "text"
    family: str | None = Field(default=None, max_length=32)
    parametrization: str | None = Field(default=None, max_length=16)
    parameters: dict[str, str] = Field(default_factory=dict, max_length=8)
    label: str | None = Field(default=None, max_length=80)
    source: Source = "input"


class ContourWindow(BaseModel):
    x: PlotWindow
    y: PlotWindow


class PlotContourIn(BaseModel):
    """Contours of a bivariate Normal distribution (numbers only): the ellipses that enclose the probabilities
    the caller names. The probabilities have no default and the window is the engine's only when none is given."""

    mean: list[str] = Field(min_length=1, max_length=8)
    covariance: list[list[str]] = Field(min_length=1, max_length=8)
    probabilities: list[str] = Field(default_factory=list, max_length=32)
    window: ContourWindow | None = None
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)


class PlotInput(BaseModel):
    """What to draw and over which interval. A window is required for an expression; for a family the engine
    proposes one (and reports the probability it leaves out) unless the caller gives it. A request has curves
    or one `contour`, never both."""

    curves: list[PlotCurveIn] = Field(default_factory=list, max_length=8)
    window: PlotWindow | None = None
    contour: PlotContourIn | None = None
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)

    @model_validator(mode="after")
    def _curves_or_contour(self) -> PlotInput:
        if bool(self.curves) == (self.contour is not None):
            raise ValueError("a plot request has curves or one contour, not both and not neither")
        return self


class Excluded(BaseModel):
    """A point the curve does not pass through: a pole, a point where it is undefined, or a non-real value."""

    x: float
    reason: Literal["pole", "undefined", "non_real", "evaluators_disagree"]


class PlotCurveOut(BaseModel):
    label: str
    # function: an arbitrary expression, never normalised; density / mass: a registry family only
    kind: Literal["function", "density", "mass"]
    source: Source
    variable: str
    lower: float
    upper: float
    segments: list[list[tuple[float, float]]] = Field(default_factory=list)
    mass: list[tuple[float, float]] = Field(
        default_factory=list
    )  # (k, P(X = k)) of a discrete family
    excluded: list[Excluded] = Field(default_factory=list)
    refinement_complete: bool = True
    points: int = 0
    # density / mass with a window the engine chose: the probability outside it (quadrature or summation)
    tail_mass: float | None = None
    window_chosen_by_engine: bool = False
    conditions: list[Condition] = Field(default_factory=list)
    premises: list[str] = Field(default_factory=list)
    latex: str = ""


class ContourAxis(BaseModel):
    """One axis of an ellipse: a unit eigenvector of the covariance and the half-length sqrt(c lambda)."""

    direction: tuple[float, float]
    half_length: float


class ContourOut(BaseModel):
    """The ellipse Q(x) = c that encloses probability p: c = -2 ln(1 - p), density level (1 - p) / (2 pi sqrt det)."""

    probability: float
    probability_text: str
    c: float
    level: float
    polyline: list[tuple[float, float]]  # closed: the last point is the first
    axes: list[ContourAxis]  # major axis first


class ContourGrid(BaseModel):
    x: list[float]
    y: list[float]
    values: list[list[float]]  # values[j][i] is the density at (x[i], y[j])
    max_value: float


class ContourCheck(BaseModel):
    kind: Literal["vertices", "enclosed_probability", "grid"]
    method: str
    passed: bool
    worst: float = 0.0  # the largest deviation measured, in the unit of the tolerance's comparison
    tolerance: float = 0.0
    note: str = ""


class ContourView(BaseModel):
    mean: tuple[float, float]
    covariance: tuple[tuple[float, float], tuple[float, float]]
    mean_text: list[str]
    covariance_text: list[list[str]]
    x_lower: float
    x_upper: float
    y_lower: float
    y_upper: float
    window_chosen_by_engine: bool
    grid: ContourGrid
    checks: list[ContourCheck]


class PlotResult(BaseModel):
    status: Status
    reason: PlotReason | None = None
    message: str = ""
    curves: list[PlotCurveOut] = Field(default_factory=list)
    contours: list[ContourOut] = Field(default_factory=list)
    contour_view: ContourView | None = None
    duration_ms: float = 0.0
