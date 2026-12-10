"""Chat adapter for the checked finite binary logistic likelihood and score."""

from __future__ import annotations

from minerva_engine import LogisticRegressionInput, Status

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def run_logistic_regression(args: LogisticRegressionInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.logistic_regression(args)
    output = _output("logistic_regression", "Logistic likelihood and score", result)
    if result.status is Status.OK:
        output.known_latex = [
            result.log_likelihood_latex,
            *result.score_latex,
            *(row.latex for row in result.rows),
        ]
    elif result.reason:
        output.for_model += f"\nreason={result.reason}"
    return output
