"""Chat access to spin multiplet counting, exact finite probability and simultaneous conditions."""

from __future__ import annotations

from minerva_engine import Status
from minerva_engine.field_report import FieldToolReport
from minerva_engine.finite_probability import FiniteProbabilityInput
from minerva_engine.solve_conditions import SolveConditionsInput
from minerva_engine.spin_multiplets import SpinMultipletsInput

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def _established(report: FieldToolReport, labels: tuple[str, ...] | None = None) -> list[str]:
    """The equations a passed result established, one per part, so the reply can restate them as checked.
    Only when the status is ok and every check passed; rejected solutions and certificates are never listed."""
    if report.status is not Status.OK or not report.checks:
        return []
    if not all(not isinstance(c, str) and c.passed is True for c in report.checks):
        return []
    out: list[str] = []
    for row in report.rows:
        if row.label.startswith(("Rejected", "Certificate")):
            continue
        if labels and not row.label.startswith(labels):
            continue
        if row.condition and "holds only where" in row.condition:
            continue
        out.extend(part for part in row.latex.split(", \\quad ") if "=" in part)
    return out


def run_spin_multiplets(args: SpinMultipletsInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.spin_multiplets(args)
    output = _output("spin_multiplets", "Total-spin multiplets", report)
    output.known_latex = _established(report)
    return output


def run_finite_probability(args: FiniteProbabilityInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.finite_probability(args)
    output = _output("finite_probability", "Finite probability", report)
    output.known_latex = _established(report)
    return output


def run_solve_conditions(args: SolveConditionsInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.solve_conditions(args)
    output = _output("solve_conditions", "Simultaneous conditions", report)
    output.known_latex = _established(report, ("Solution",))
    return output
