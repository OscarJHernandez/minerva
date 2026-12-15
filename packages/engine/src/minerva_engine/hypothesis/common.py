"""Bounded input and evidence shared by the classical hypothesis tests."""

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
HypothesisAction = Literal[
    "test", "multiple_testing", "power", "sample_size", "confidence_interval"
]
Exact = Annotated[str, Field(max_length=40)]  # a decimal or fraction as text, read exactly


class HypothesisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: HypothesisAction = Field(
        default="test",
        description="test: a finite classical test of `test` on the data (the default). multiple_testing: "
        "Holm or Benjamini-Hochberg on the user's p-values and alpha. power: the power of a z- or t-test "
        "for the user's effect size, alpha and n. sample_size: the smallest n reaching the user's power. "
        "confidence_interval: an interval for a mean (z, t) or a proportion (Wilson, Clopper-Pearson) at "
        "the user's level. Everything an action needs is the user's: there are no defaults.",
    )
    test: TestName | None = Field(default=None, description="Required when action is test.")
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
    # multiple_testing: the user's p-values and error level, read exactly (decimals or fractions)
    p_values: list[Exact] = Field(default_factory=list, max_length=64)
    alpha: Exact | None = Field(
        default=None, description="Significance level (multiple_testing, power, sample_size)."
    )
    method: Literal["holm", "benjamini_hochberg"] | None = None
    # power and sample_size
    family: Literal["z", "t"] | None = Field(
        default=None,
        description="z: known standard deviation; t: unknown, estimated (pooled for two samples).",
    )
    design: Literal["one_sample", "two_sample"] | None = Field(
        default=None,
        description="one_sample: n observations against a null mean; two_sample: n per group, equal "
        "sizes and a common standard deviation.",
    )
    tails: Literal["one_sided", "two_sided"] | None = Field(
        default=None,
        description="One-sided means the alternative lies in the direction of the effect.",
    )
    effect_size: Exact | None = Field(
        default=None,
        description="Standardised effect: (mean - null mean) / sd for one sample, (mean1 - mean2) / sd "
        "for two. The user's number.",
    )
    sample_size: Annotated[int, Field(strict=True, ge=1, le=1000000)] | None = Field(
        default=None, description="Observations per group (power)."
    )
    target_power: Exact | None = Field(default=None, description="Wanted power (sample_size).")
    # confidence_interval
    interval: Literal["mean_z", "mean_t", "wilson", "clopper_pearson"] | None = None
    level: Exact | None = Field(
        default=None, description="Confidence level of the interval, e.g. 0.95. The user's choice."
    )
    assumptions_confirmed: bool | None = Field(
        default=None,
        strict=True,
        description="True only if the user confirms the sampling premises listed for this test. To read a general derivation without data or presumed conditions, use its test.<name> handbook entry.",
    )

    @model_validator(mode="after")
    def _test_named(self) -> "HypothesisInput":
        if self.action == "test" and self.test is None:
            raise ValueError("name the test (test) for action 'test'")
        return self


class HypothesisResult(FieldToolReport):
    action: HypothesisAction = "test"
    test: TestName | None = None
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
