"""Request and result of the plot operation (`plot/sample.py`, issue #235)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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


class PlotInput(BaseModel):
    """What to draw and over which interval. A window is required for an expression; for a family the engine
    proposes one (and reports the probability it leaves out) unless the caller gives it."""

    curves: list[PlotCurveIn] = Field(min_length=1, max_length=8)
    window: PlotWindow | None = None
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)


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


class PlotResult(BaseModel):
    status: Status
    reason: PlotReason | None = None
    message: str = ""
    curves: list[PlotCurveOut] = Field(default_factory=list)
    duration_ms: float = 0.0
