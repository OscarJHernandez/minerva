"""Finite binary logistic log likelihood and score inputs and reports."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolReport
from .finite_numeric import Grid

Coefficient = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,31}$")]
Binary = Annotated[int, Field(strict=True, ge=0, le=1)]


class LogisticRegressionInput(BaseModel):
    """Fixed logistic link, with one supplied design row per Bernoulli observation."""

    model_config = ConfigDict(extra="forbid")

    design: Grid = Field(
        description="Numeric design rows (integers, decimals or fractions), one row per outcome. Include an intercept column only if the user specified one."
    )
    outcomes: list[Binary] = Field(
        min_length=1,
        max_length=8,
        description="Observed binary outcomes as integers 0 or 1, in design-row order.",
    )
    coefficients: list[Coefficient] = Field(
        min_length=1,
        max_length=8,
        description="Distinct names of real coefficients, one per design column in the same order.",
    )
    independent_observations: bool | None = Field(
        default=None,
        description="For multiple observations, set true only if the user stated independence.",
    )


class LogisticRegressionResult(FieldToolReport):
    reason: (
        Literal[
            "parse_error",
            "shape_mismatch",
            "independence_not_declared",
            "verification_failed",
            "resource_limit",
        ]
        | None
    ) = None
    coefficients: list[str] = Field(default_factory=list)
    log_likelihood_text: str = ""
    log_likelihood_latex: str = ""
    score_text: list[str] = Field(default_factory=list)
    score_latex: list[str] = Field(default_factory=list)
