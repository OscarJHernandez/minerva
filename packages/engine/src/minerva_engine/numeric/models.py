"""Request and result of the `numeric` operation: exact evaluation at the user's numbers and small data summaries.

Everything here is a numerical fact about numbers the USER gave (an expression at given values, a list, points, the
counts of a confusion matrix). Nothing is an identity. The sizes are bounded by the schema, so a request can never
make the engine sum a million numbers or read a thousand-digit literal.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..models import Status

MAX_DATA = 500  # numbers in one list
MAX_POINTS = 50  # points for distances (1225 pairs at most)
MAX_CENTERS = 20
MAX_DIMENSION = 16
MAX_NUMBER_CHARS = 40  # one number as text, sign, point, exponent and fraction bar included
MAX_EXPONENT = 50  # |e| in 1.5e-50
MAX_COUNT = 10**12  # one cell of a confusion matrix
MAX_DIGITS = 50  # significant digits of a decimal
MAX_VALUES = 32  # symbols given a value

NumericAction = Literal["evaluate", "summary", "distances", "classification"]
VarianceKind = Literal["population", "sample", "both"]

NumericReason = Literal[
    "parse_error",  # the expression could not be read
    "invalid_number",  # a value is not an integer, a decimal or a fraction, or is too large
    "missing_value",  # a symbol of the expression has no value
    "value_violates_assumption",  # e.g. x declared positive and given -1
    "undefined_at_values",  # division by zero, log 0, ... at the given values
    "nothing_to_compute",  # the action's input is missing
    "dimension_mismatch",  # points of different lengths
    "too_few_data",  # e.g. fewer than two points for distances
    "routes_disagree",  # the exact route and the independent route did not agree: nothing is shown
    "resource_limit",
]


class Counts(BaseModel):
    """A binary confusion matrix as the USER gave it. `tn` is optional: without it accuracy is not computed."""

    tp: int = Field(ge=0, le=MAX_COUNT)
    fp: int = Field(ge=0, le=MAX_COUNT)
    fn: int = Field(ge=0, le=MAX_COUNT)
    tn: int | None = Field(default=None, ge=0, le=MAX_COUNT)


def _short(value: str) -> str:
    if len(value.strip()) > MAX_NUMBER_CHARS:
        raise ValueError(f"a number may have at most {MAX_NUMBER_CHARS} characters")
    return value.strip()


class NumericInput(BaseModel):
    action: NumericAction
    # evaluate
    expression: str | None = Field(default=None, max_length=2_000)
    format: Literal["latex", "text"] = "latex"
    values: dict[str, str] = Field(default_factory=dict, max_length=MAX_VALUES)
    assumptions: dict[str, list[str]] = Field(default_factory=dict, max_length=32)
    digits: int = Field(default=15, ge=1, le=MAX_DIGITS)
    # summary
    data: list[str] = Field(default_factory=list, max_length=MAX_DATA)
    variance: VarianceKind = "both"
    # distances
    points: list[list[str]] = Field(default_factory=list, max_length=MAX_POINTS)
    centers: list[list[str]] = Field(default_factory=list, max_length=MAX_CENTERS)
    # classification
    counts: Counts | None = None

    @field_validator("values")
    @classmethod
    def _values(cls, value: dict[str, str]) -> dict[str, str]:
        for name, number in value.items():
            if not name.strip() or len(name) > 32:
                raise ValueError("invalid symbol name in values")
            _short(number)
        return value

    @field_validator("data")
    @classmethod
    def _data(cls, value: list[str]) -> list[str]:
        return [_short(v) for v in value]

    @field_validator("points", "centers")
    @classmethod
    def _points(cls, value: list[list[str]]) -> list[list[str]]:
        for point in value:
            if not 1 <= len(point) <= MAX_DIMENSION:
                raise ValueError(f"a point has 1 to {MAX_DIMENSION} coordinates")
            for c in point:
                _short(c)
        return value


class NumericValue(BaseModel):
    """One computed quantity: exact where it is defined, with a decimal; or the reason it is not defined."""

    key: str  # fixed vocabulary (`value`, `mean`, `sample_variance`, `precision`) or `d:i:j`, `dc:i:k`
    label: str  # how the card names it: "sample variance (divides by n - 1)", "d(p1, p2)"
    exact_latex: str | None = None
    exact_text: str | None = None
    decimal: str | None = None
    rational: bool | None = None
    undefined: str | None = (
        None  # a fixed sentence when the quantity is not defined for these numbers
    )


class Assignment(BaseModel):
    """The nearest center(s) of one point by exact comparison of squared distances; ties are all listed."""

    point: int  # 1-based
    nearest: list[int]  # 1-based center indices, more than one on a tie


class NumericCheck(BaseModel):
    """The independent route and how far it was from the exact one, over every value compared."""

    route: str  # fixed text naming the second implementation
    compared: int = 0
    agreed: int = 0
    max_relative_difference: float | None = None
    passed: bool = False


class NumericResult(BaseModel):
    status: Status
    action: NumericAction
    reason: NumericReason | None = None
    message: str = ""
    input_latex: str | None = None  # the expression as read (evaluate)
    values_read: dict[str, str] = Field(
        default_factory=dict
    )  # symbol -> exact value as read (evaluate)
    values: list[NumericValue] = Field(default_factory=list)
    assignments: list[Assignment] = Field(default_factory=list)
    digits: int = 15
    notes: list[str] = Field(default_factory=list)
    check: NumericCheck | None = None
    duration_ms: float = 0.0
