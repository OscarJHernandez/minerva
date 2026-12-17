"""Chat access to Minerva's checked Lie algebra irreps and tensor products."""

from __future__ import annotations

from minerva_engine import Status
from minerva_engine.field_report import FieldToolReport
from minerva_engine.lie import LieAlgebraInput

from .field_tools import _output
from .tools import ToolContext, ToolOutput

# Rows whose latex is a value of the irrep named in the "Irrep" row: (row label, how it is written).
_IRREP_VALUES = {
    "Dimension (Weyl formula)": r"\dim {name}",
    "Quadratic Casimir C2": r"C_2({name})",
    "Dynkin index T": r"T({name})",
}


def _lie_known_latex(report: FieldToolReport) -> list[str]:
    """The equations a passed Lie algebra result established (a decomposition, a dimension check, the dimension,
    Casimir and index of the named irrep), so the reply can restate them as checked (QA 2026-12-16). Only when
    the status is ok and every check passed; a bare multiplicity or an input is never listed."""
    if report.status is not Status.OK or not report.checks:
        return []
    if not all(not isinstance(c, str) and c.passed is True for c in report.checks):
        return []
    out: list[str] = []
    name = next((r.latex for r in report.rows if r.label == "Irrep"), None)
    for row in report.rows:
        if row.label in ("Decomposition", "Dimension check") and "=" in row.latex:
            out.append(row.latex)
        elif name and row.label in _IRREP_VALUES:
            out.append(f"{_IRREP_VALUES[row.label].format(name=name)} = {row.latex}")
    return out


def run_lie_algebra(args: LieAlgebraInput, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.lie_algebra(args)
    output = _output("lie_algebra", "Lie algebra representations", report)
    output.known_latex = _lie_known_latex(report)
    output.formula_roles = {
        eq: "lie_quantity" for eq in output.known_latex if eq.startswith(("C_2(", "T("))
    }
    return output
