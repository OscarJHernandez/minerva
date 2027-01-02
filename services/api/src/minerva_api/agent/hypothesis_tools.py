"""Finite-case results include the sampling premises and the calibration used."""

from minerva_engine import HypothesisInput

from .field_tools import _output
from .hypothesis_names import TEST_TITLES
from .tools import ToolContext, ToolOutput

ACTION_TITLES = {
    "multiple_testing": "Multiple testing",
    "power": "Power of a test",
    "sample_size": "Sample size for a power",
    "confidence_interval": "Confidence interval",
}


# A refusal the model took for the end of the question ("I can't run your test. Which do you want?").
PREMISES_NOT_MET = (
    "If the user's own description breaks a premise (pairs, clusters, repeated measurements), do not ask them to confirm "
    "it: say that the test does not apply and why, work out the variance of the statistic under the setup they described, "
    "evaluate the corrected statistic and its p-value with `evaluate_numeric`, and give the verdict they asked for."
)


def run_hypothesis_test(args: HypothesisInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.hypothesis_test(args)
    title = (
        TEST_TITLES[args.test] if args.test else ACTION_TITLES.get(args.action, "Hypothesis test")
    )
    out = _output("hypothesis_test", title, report)
    if report.calibration:
        out.for_model += f"\nReference calibration: {report.calibration}."
    if args.test:
        out.for_model += f"\nGeneral derivation: handbook test.{args.test}."
    if report.status == "conditions_not_satisfied":
        out.for_model += f"\n{PREMISES_NOT_MET}"
    return out
