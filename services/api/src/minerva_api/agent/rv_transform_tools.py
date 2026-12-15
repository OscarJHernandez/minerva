"""Chat adapter for the checked density of a transformed random variable."""

from __future__ import annotations

from minerva_engine import TransformInput

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def run_random_variable_transform(args: TransformInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.random_variable_transform(args)
    return _output("random_variable_transform", "Transformed random variable", report)
