"""Finite-case results include the sampling premises and the calibration used."""

from minerva_engine import HypothesisInput

from .field_tools import _output
from .hypothesis_names import TEST_TITLES
from .tools import ToolContext, ToolOutput


def run_hypothesis_test(args: HypothesisInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.hypothesis_test(args)
    out = _output("hypothesis_test", TEST_TITLES[args.test], report)
    if report.calibration:
        out.for_model += f"\nReference calibration: {report.calibration}."
    out.for_model += f"\nGeneral derivation: handbook test.{args.test}."
    return out
