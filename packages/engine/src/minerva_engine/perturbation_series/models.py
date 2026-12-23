"""Input of `perturbation_series`. Nothing that shapes the answer has a default except the plain expansion."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import SYMBOL_DECLARATIONS, SYMBOL_NAME_MAX

MAX_UNKNOWNS = 3
MAX_SERIES_ORDER = 6


class SeriesCompare(BaseModel):
    """Numbers the user chose for a comparison with a numerical integration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    parameters: dict[str, float] = Field(
        max_length=16, description="A value for every symbol, the small parameter included"
    )
    t_end: float = Field(gt=0, le=1000, description="End of the time span")


class PerturbationSeriesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    action: Literal["equations", "solve", "check"] = Field(
        description="equations: the equation of each order, unsolved. solve: solve them one after another. "
        "check: test the user's own terms `proposed`, order by order, without revealing the right ones."
    )
    equations: list[str] = Field(
        default_factory=list,
        max_length=MAX_UNKNOWNS,
        description="The equations of motion as the user wrote them, `left = right` (x'' or \\ddot x). "
        "Leave empty when a Lagrangian is given.",
    )
    lagrangian: str | None = Field(
        default=None,
        max_length=8000,
        description="L = T - U as an expression in LaTeX or text, instead of equations",
    )
    coordinates: list[str] = Field(
        default_factory=list,
        max_length=MAX_UNKNOWNS,
        description="The coordinates of the Lagrangian, or the unknowns of the equations",
    )
    time: str = Field(default="t", max_length=SYMBOL_NAME_MAX)
    format: Literal["latex", "text"] = "latex"
    small_parameter: str | None = Field(
        default=None,
        max_length=SYMBOL_NAME_MAX,
        description="The small parameter the USER named; ask, never guess it",
    )
    order: int | None = Field(
        default=None,
        ge=0,
        le=MAX_SERIES_ORDER,
        description="Highest order (the user's choice); not needed for check",
    )
    conditions: list[str] = Field(
        default_factory=list,
        max_length=2 * MAX_UNKNOWNS,
        description="Initial conditions the user stated, `x(0) = A`; they may contain the small parameter. "
        "Never invent them: without any, the constants stay general",
    )
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)
    method: Literal["regular", "lindstedt"] = Field(
        default="regular",
        description="lindstedt: also expand the frequency (periodic motion of one oscillator, limit cycles)",
    )
    proposed: list[str | dict[str, str]] = Field(
        default_factory=list,
        max_length=MAX_SERIES_ORDER + 1,
        description="check: the user's x_0, x_1, ... in order, as functions of t (of tau for lindstedt); for "
        "several unknowns an object per order, {coordinate: expression}",
    )
    frequencies: list[str] = Field(
        default_factory=list,
        max_length=MAX_SERIES_ORDER + 1,
        description="check with lindstedt: the user's omega_0, omega_1, ...",
    )
    compare: SeriesCompare | None = Field(
        default=None,
        description="solve: compare with a numerical integration; only with numbers the user gave",
    )

    @field_validator("equations", "conditions", "frequencies")
    @classmethod
    def _texts(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or len(item) > 8000 for item in value):
            raise ValueError("an item is empty or too long")
        return value

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for items in value.values():
            if set(items) - SYMBOL_DECLARATIONS or "noncommutative" in items:
                raise ValueError("unknown or unsupported assumption")
        return value
