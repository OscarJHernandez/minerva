"""Chat adapter for finite Kalman and Bayesian linear-regression calculations."""

from __future__ import annotations

import json

from minerva_engine import LinearGaussianInput, Status

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def run_linear_gaussian(args: LinearGaussianInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.linear_gaussian(args)
    title = "Gaussian prediction" if args.action == "predict" else "Gaussian conditioning"
    output = _output("linear_gaussian", title, result)
    if result.status is Status.OK:
        state = {"mean": result.mean_text, "covariance": result.covariance_text}
        output.for_model += "\nGaussian state (reuse exactly for the next step): " + json.dumps(
            state
        )
    elif result.reason:
        output.for_model += f"\nreason={result.reason}"
    return output
