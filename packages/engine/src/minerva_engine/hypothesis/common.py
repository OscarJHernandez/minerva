"""Bounded input and evidence shared by the classical hypothesis tests."""

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolReport

TestName = Literal[
    "z_test",
    "student_t",
    "welch_t",
    "paired_t",
    "f_test",
    "chi_squared",
    "anova",
    "ancova",
    "mann_whitney",
    "wilcoxon",
    "kruskal_wallis",
    "friedman",
    "fisher_exact",
    "mcnemar",
    "binomial",
    "shapiro_wilk",
    "kolmogorov_smirnov",
    "anderson_darling",
    "levene",
    "bartlett",
    "pearson",
    "spearman",
    "likelihood_ratio",
    "wald",
    "permutation",
    "breusch_pagan",
    "ljung_box",
]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e100, le=1e100)]
Count = Annotated[int, Field(strict=True, ge=0, le=1000000)]
Row = Annotated[list[Number], Field(max_length=128)]
CountRow = Annotated[list[Count], Field(max_length=16)]
Calibration = Literal["exact", "asymptotic", "statistic_only"]


class HypothesisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    test: TestName
    samples: list[Row] = Field(
        default_factory=list,
        max_length=64,
        description="One numeric row per sample or group; paired tests take aligned rows and Friedman takes rows of complete blocks.",
    )
    table: list[CountRow] = Field(
        default_factory=list,
        max_length=16,
        description="Contingency table with nonnegative integer cell counts.",
    )
    covariates: list[Row] = Field(
        default_factory=list,
        max_length=128,
        description="ANCOVA: covariate values grouped like the response. Breusch-Pagan: one row of variance predictors per supplied residual, without intercept.",
    )
    probabilities: list[Number] = Field(
        default_factory=list,
        max_length=128,
        description="Prespecified null category probabilities for a chi-squared goodness-of-fit test.",
    )
    null_value: Number | None = Field(
        default=None,
        description="Explicit null mean, difference, variance ratio or Bernoulli probability, according to the test.",
    )
    known_sd: Number | None = Field(
        default=None,
        description="Known positive population standard deviation for the one-mean Z test.",
    )
    successes: Count | None = None
    trials: Count | None = None
    null_distribution: Literal["uniform", "normal"] | None = Field(
        default=None, description="Fully specified Uniform(0,1) or standard Normal(0,1) CDF."
    )
    lags: Annotated[int, Field(strict=True, ge=1, le=127)] | None = None
    fitted_parameters: Annotated[int, Field(strict=True, ge=0, le=126)] | None = Field(
        default=None,
        description="Number of fitted AR/MA coefficients for the Ljung-Box degrees of freedom; supply zero for raw observations.",
    )
    assumptions_confirmed: bool | None = Field(
        default=None,
        strict=True,
        description="True only if the user confirms the sampling premises listed for this test. To read a general derivation without data or presumed conditions, use its test.<name> handbook entry.",
    )


class HypothesisResult(FieldToolReport):
    test: TestName
    reason: str | None = None
    statistic: float | None = None
    p_value: float | None = None
    law: str | None = None
    calibration: Calibration | None = None
    degrees_of_freedom: list[float] = Field(default_factory=list)


@dataclass
class Calculation:
    statistic: float
    p_value: float | None
    reference_statistic: float
    reference_p_value: float | None
    derivation: list[tuple[str, str]]
    law: str
    calibration: Calibration
    degrees_of_freedom: list[float] = field(default_factory=list)


class InvalidCase(ValueError):
    """The declared finite-test variant has no valid calculation on these inputs."""
