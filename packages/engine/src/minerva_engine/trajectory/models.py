"""Input of `check_trajectory`. The system, the paths, the interval and every number are the user's."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import SYMBOL_DECLARATIONS, SYMBOL_NAME_MAX

MAX_COORDINATES = 4
MAX_PATHS = 6

Name = Annotated[str, Field(min_length=1, max_length=SYMBOL_NAME_MAX)]
Formula = Annotated[str, Field(min_length=1, max_length=2000)]
Number = Annotated[str, Field(min_length=1, max_length=200)]


class UserPath(BaseModel):
    """One path as the user wrote it."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(default="", max_length=60)
    q: dict[Name, Formula] = Field(
        min_length=1,
        max_length=MAX_COORDINATES,
        description="Every coordinate as the USER's function of time, {x: A cos(w t)}; Piecewise for pieces",
    )
    p: dict[Name, Formula] = Field(
        default_factory=dict,
        max_length=MAX_COORDINATES,
        description="Hamiltonian: every momentum as the user gave it. Leave out what they did not give: p then "
        "follows from q_dot = dH/dp, and the result says so",
    )


class TrajectoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lagrangian: str | None = Field(
        default=None,
        max_length=8000,
        description="L as an expression (velocity \\dot{x}, text x_dot). Either this or hamiltonian",
    )
    hamiltonian: str | None = Field(
        default=None,
        max_length=8000,
        description="H(q, p, t) as an expression, in the syntax of format",
    )
    coordinates: list[Name] = Field(min_length=1, max_length=MAX_COORDINATES)
    momenta: list[Name] = Field(
        default_factory=list,
        max_length=MAX_COORDINATES,
        description="Hamiltonian: the momentum of each coordinate, same order, as named in H",
    )
    time: Name = "t"
    paths: list[UserPath] = Field(
        min_length=1, max_length=MAX_PATHS, description="The user's paths; never one of your own"
    )
    lower: Number | None = Field(
        default=None, description="Start time the user gave; both ends are needed for the action"
    )
    upper: Number | None = Field(default=None, description="End time the user gave")
    values: dict[Name, Number] = Field(
        default_factory=dict,
        max_length=24,
        description="Numbers the user gave, {m: 1, k: 4}; never your own",
    )
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)
    reference: bool = Field(
        default=False,
        description="Only when the user asks to compare with the true path: solve for a motion between the "
        "same ends numerically (needs the interval and all numbers)",
    )
    format: Literal["auto", "latex", "text"] = Field(
        default="auto",
        description="Syntax of the formulas; auto reads each one by its own notation",
    )

    @field_validator("values", "lower", "upper", mode="before")
    @classmethod
    def _numbers(cls, value: Any) -> Any:
        """A JSON number is the number it spells."""

        def text(v: Any) -> Any:
            return str(v) if isinstance(v, int | float) and not isinstance(v, bool) else v

        return {k: text(v) for k, v in value.items()} if isinstance(value, dict) else text(value)

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for items in value.values():
            if set(items) - SYMBOL_DECLARATIONS or "noncommutative" in items:
                raise ValueError("unknown or unsupported assumption")
        return value
