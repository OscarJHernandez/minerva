"""Models shared by the sum, expectation and statistics operations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..differentiate import DerivativeVerification
from ..distributions.models import Condition
from ..models import ExpressionInput, Status
from ..notation.models import InputAware


class InstanceVerification(BaseModel):
    """Evidence for an identity between expressions with sums and indexed data.

    Both sides are expanded explicitly at several sizes (a sum over 1..n becomes n terms, each x[k] a
    symbol of its own) and the ordinary checks run on every instance. Agreement at several sizes with
    independent data is evidence, not a proof for every n: `general_symbolic_zero` stays None unless a
    symbolic zero for symbolic n was established.
    """

    method: str = (
        "explicit expansion at several sizes with independent data per element, then the sampled "
        "numeric check and the symbolic zero test on every instance"
    )
    sizes: list[dict[str, int]] = Field(default_factory=list)
    instances_checked: int = 0
    instances_agreed: int = 0
    exact_zero_instances: int = 0
    general_symbolic_zero: bool | None = None
    passed: bool = False
    note: str = ""

    def describe(self) -> str:
        if not self.sizes or not self.sizes[0]:
            return "checked on explicit instances"
        names = sorted(self.sizes[0])
        shown = "; ".join(", ".join(f"{k} = {s[k]}" for k in names) for s in self.sizes)
        return f"checked for {shown} (explicit expansion), not proved for every size"


SumAction = Literal[
    "expand",
    "evaluate_constant",
    "factor",
    "log_of_product",
    "differentiate",
    "check",
    "combine_exponentials",
]
SumReason = Literal[
    "parse_error",
    "range_not_provable",
    "conditions_unmet",
    "unsupported_form",
    "verification_failed",
    "missing_candidate",
    "resource_limit",
]


class SumsInput(BaseModel):
    expression: ExpressionInput
    action: SumAction = "expand"
    variable: str | None = None  # differentiate
    # Names of data whose `\\bar{x}` is the sample mean of x over the range of the sums over x (`indexed.means`);
    # a `\\bar{x}` of a name not listed stays a plain symbol.
    sample_means: list[str] = Field(default_factory=list, max_length=8)
    # Exact numbers put in for free symbols after reading (never a summation index): `evaluate_numeric` on a sum. None:
    # the sum stays symbolic; with a dictionary, also an empty one, every free symbol needs its number.
    values: dict[str, str] | None = Field(default=None, max_length=32)
    digits: int = Field(default=15, ge=1, le=50)  # significant digits of a decimal
    # `check`: the answer to be checked, keyed like the benchmark outputs ({"result": "..."})
    candidate: dict[str, str] | None = None
    # Private context only: a trusted, prior likelihood formula supplied by the caller, never the model.
    comparison_latex: str | None = Field(default=None, max_length=20_000)


class SumStep(BaseModel):
    title: str
    before_latex: str
    after_latex: str
    after_text: str
    evidence: Literal["identity", "conditional"] = "identity"


class SumsResult(InputAware):
    status: Status
    action: SumAction
    reason: SumReason | None = None
    input_latex: str | None = None
    result_latex: str | None = None
    result_text: str | None = None
    steps: list[SumStep] = Field(default_factory=list)
    verification: InstanceVerification | None = None
    derivative_verification: DerivativeVerification | None = None
    conditions: list[Condition] = Field(default_factory=list)
    # The value when there was nothing to rewrite and no symbol is left (`3/4` is `0.75`).
    decimal: str | None = None
    message: str = ""
    sign_comparison: Literal["not_provided", "same", "opposite", "incomparable"] = "not_provided"
    corrected_result_latex: str | None = None
    corrected_verification: InstanceVerification | None = None
    duration_ms: float = 0.0
