"""Chat access to Minerva's checked Lie algebra irreps and tensor products."""

from __future__ import annotations

from minerva_engine.lie import LieAlgebraInput

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def run_lie_algebra(args: LieAlgebraInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.lie_algebra(args)
    return _output("lie_algebra", "Lie algebra representations", report)
