"""Chat access to the perturbation series of equations of motion (`perturbation_series`).

The small parameter, the order, the initial conditions and the numbers of a comparison are the USER's; the engine
refuses a missing one. A `check` result says which order of the user's own terms fails and never what the right term
is, so nothing of it becomes a formula the reply may restate as verified.
"""

from __future__ import annotations

from minerva_engine import Status
from minerva_engine.field_report import FieldToolReport
from minerva_engine.perturbation_series.models import PerturbationSeriesInput

from .field_tools import _output
from .tools import ToolContext, ToolOutput

TITLES = {
    "equations": "Perturbation series: the equation of each order",
    "solve": "Perturbation series, order by order",
    "check": "Check of your perturbation terms",
}


# Rows that restate what the user gave or how the series is written: quoted, never marked verified.
_QUOTED = ("Expansion", "Strained time", "Equation of motion")


def _known_latex(args: PerturbationSeriesInput, report: FieldToolReport) -> list[str]:
    """The equations of an accepted expansion. A failed or missing check, or the user's own proposal, gives none; a
    measured difference is a number of one run, not a formula."""
    if args.action == "check" or report.status is not Status.OK:
        return []
    # A plain string is a note about the comparison with a numerical run, not a verdict on the series.
    verdicts = [c.passed for c in report.checks if not isinstance(c, str)]
    if not verdicts or not all(verdicts):
        return []
    return [
        row.latex
        for row in report.rows
        if "=" in row.latex and not row.label.startswith((*_QUOTED, "Largest difference"))
    ]


def run_perturbation_series(args: PerturbationSeriesInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.perturbation_series(args)
    output = _output("perturbation_series", TITLES[args.action], report)
    output.known_latex = _known_latex(args, report)
    output.quoted_latex = [
        (r.latex, "the user's equation or the form of the series, not a verified result")
        for r in report.rows
        if r.label.startswith(_QUOTED)
    ]
    if args.action == "check" and report.checks:
        output.for_model += (
            "\nTell the user which order passed or failed. Do not state the correct term yourself: offer the "
            "equation of that order (action=equations), or the solution if they ask for it."
        )
    return output
