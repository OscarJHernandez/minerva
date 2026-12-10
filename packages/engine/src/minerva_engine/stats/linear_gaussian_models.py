"""Finite discrete-time Gaussian prediction and conditioning inputs and reports."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolReport
from .finite_numeric import Grid, Vector

Action = Literal["predict", "condition"]
Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "independence_not_declared",
    "not_symmetric",
    "not_positive_definite",
    "not_positive_semidefinite",
    "verification_failed",
    "resource_limit",
]


class LinearGaussianInput(BaseModel):
    """X is Gaussian with the given mean and covariance; Y = matrix X + offset + independent noise."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    mean: Vector = Field(
        description="Prior mean entries in plain text syntax: integers, decimals or fractions."
    )
    covariance: Grid = Field(
        description="Prior covariance, symmetric and positive definite, as rows of plain text numbers."
    )
    matrix: Grid = Field(
        description="Affine map (or observation/design matrix), rows of plain text numbers."
    )
    offset: Vector = Field(
        description="One plain text number per output row; use zero only if the stated model has no offset."
    )
    noise_covariance: Grid = Field(
        description="Covariance of zero-mean Gaussian noise: positive semidefinite for prediction, positive definite for conditioning. Rows of plain text numbers."
    )
    observation: Vector | None = Field(
        default=None,
        description="For condition, the observed output as plain text numbers. Omit for predict.",
    )
    independent_noise: bool | None = Field(
        default=None,
        description="Set true only when the user states that the Gaussian noise is independent of the prior state.",
    )


class LinearGaussianResult(FieldToolReport):
    action: Action
    reason: Reason | None = None
    mean_text: list[str] = Field(default_factory=list)
    covariance_text: list[list[str]] = Field(default_factory=list)
    innovation_text: list[str] = Field(default_factory=list)
    innovation_covariance_text: list[list[str]] = Field(default_factory=list)
    gain_text: list[list[str]] = Field(default_factory=list)
