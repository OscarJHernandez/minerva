"""Agent tool `minimal_polynomial`: the minimal polynomial of an exact algebraic number, or the expanded
`prod (x - a_k)` of several, with exact coefficients and whether they are rational or integer.

The engine proposes (SymPy's exact algebra) and shows a polynomial only after three checks that do not use that
route (a 120-digit mpmath evaluation of the number itself, an independent irreducibility test and, where it
runs, a second algorithm). The vanishing is numerical evidence and is worded so; nothing is "proved". A number
Minerva cannot read as algebraic is `unsupported` and a product too large is `resource_limit`, each with a
reason: the model must never answer "these numbers are roots of an integer polynomial" itself.
"""

from __future__ import annotations

import uuid
from typing import Literal

from minerva_engine import AlgebraicReport
from pydantic import BaseModel, Field

from .events import Card
from .tools import MAX_INPUT, ToolContext, ToolOutput


class MinimalPolynomialArgs(BaseModel):
    action: Literal["minimal_polynomial", "product"] = Field(
        default="minimal_polynomial",
        description="`minimal_polynomial`: the minimal polynomial over the rationals of the number `latex`. "
        "`product`: the expanded polynomial prod (x - a) over the numbers in `roots`, with exact "
        "coefficients, saying whether each is rational or an integer.",
    )
    latex: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="For `minimal_polynomial`: ONE exact algebraic number in LaTeX, with no symbol: integers, "
        "fractions, \\sqrt, roots, sums and products of those, and \\cos, \\sin, \\tan of a rational "
        "multiple of \\pi, e.g. \\cos(\\pi/20) or \\sqrt{2}+\\sqrt{3}. Not an equation.",
    )
    roots: list[str] = Field(
        default_factory=list,
        max_length=12,
        description="For `product`: up to 12 numbers in LaTeX, each as in `latex`, e.g. "
        "['\\cos(\\pi/20)', '\\cos(3\\pi/20)'].",
    )
    variable: str = Field(
        default="x", max_length=16, description="The name of the polynomial's variable."
    )


def _lines(report: AlgebraicReport) -> list[str]:
    lines = [f"status={report.status.value}; {report.message}"]
    if report.inputs_latex:
        lines.append("numbers as read: " + ", ".join(f"${t}$" for t in report.inputs_latex))
    if report.action == "minimal_polynomial" and report.polynomial_latex:
        lines.append(f"minimal polynomial (integer coefficients): ${report.polynomial_latex}$")
        lines.append(f"monic form: ${report.monic_latex}$; degree {report.degree}")
        check = report.check
        if check is not None:
            lines.append(
                f"checks: vanishes at 60 and 120 digits ({check.vanishes_at_60 and check.vanishes_at_120}), "
                f"irreducible over the rationals ({check.irreducible}), second algorithm "
                f"({check.second_algorithm}); symbolic zero test not run (numerical evidence, not a proof)"
            )
    if report.action == "product" and report.product_coefficients:
        lines.append(
            f"all coefficients rational: {report.all_rational}; all integers: {report.all_integer}"
        )
        for c in report.product_coefficients:
            kind = "integer" if c.integer else "rational" if c.rational else "irrational"
            exact = f"${c.latex}$" if c.latex else "(long exact form on the card)"
            lines.append(
                f"- coefficient of x^{c.power}: {kind}, = {exact}, about {c.value}; minimal polynomial "
                f"(in y) ${c.minimal_polynomial_latex}$"
            )
        if report.product_latex:
            lines.append(f"expanded: ${report.product_latex}$")
    lines.extend(f"note: {n}" for n in report.notes)
    return lines


def run_minimal_polynomial(args: MinimalPolynomialArgs, ctx: ToolContext) -> ToolOutput:
    if args.action == "product":
        report = ctx.engine.algebraic("product", roots=args.roots, variable=args.variable)
    else:
        report = ctx.engine.algebraic(
            "minimal_polynomial", expression=args.latex or "", variable=args.variable
        )
    data = report.model_dump(mode="json")
    ok = report.status.value == "ok"
    if ok and report.action == "minimal_polynomial":
        data["result_latex"] = report.polynomial_latex
    elif ok and report.product_latex and report.all_rational:
        data["result_latex"] = report.product_latex
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="minimal_polynomial",
        type="algebraic",
        title="Minimal polynomial" if report.action == "minimal_polynomial" else "Expanded product",
        data=data,
    )
    known: list[str] = []
    if ok:
        known = [
            t
            for t in (report.polynomial_latex, report.monic_latex, report.product_latex)
            if t is not None
        ]
        known += [c.latex for c in report.product_coefficients if c.latex]
    return ToolOutput(card, "\n".join(_lines(report)), known, report.status.value)
