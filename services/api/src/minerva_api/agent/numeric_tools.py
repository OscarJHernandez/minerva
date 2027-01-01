"""Agent tool `evaluate_numeric`: exact numbers from the user's own numbers (engine operation `numeric`).

Why it exists: with no tool for small numeric work on given data, a model did the arithmetic in its head and got it
wrong (a k-means cluster assignment, a normaliser), although the core prompt forbids computing in the head. This
tool evaluates an expression at given values, summarises a short list, gives distances between points (and the
nearest center), and precision / recall / F1 / accuracy of a binary confusion matrix. Every value is exact and was
confirmed by an independent second implementation (`minerva_engine.numeric.compute`); a value the two routes
disagree on is never shown.

The exact expression and its rounded decimal display have different roles. Neither establishes an identity.
Only the evaluated value of `evaluate` is the card's one result (`result_latex`, numbered
as a name like every single result); the rows of a summary, the distances and the metrics are not numbered
(`card_equations.SINGLE_RESULT`: a card with no `result_latex` lists nothing), and nothing here has a result id
(not in `refs.REFERENCEABLE_TOOLS`).

Provenance: a number that appears in none of the user's messages is listed on the card and in the tool text as
"not found in the user's messages" (a label, never a refusal and never an input), so a number the model made up is
visible. Numbers from an earlier tool result are labelled too; the model then says where they came from.
"""

from __future__ import annotations

import re
import uuid
from fractions import Fraction
from typing import Any, Literal

from minerva_engine import (
    ExpressionInput,
    NumericCounts,
    NumericInput,
    NumericResult,
    SumsInput,
)
from minerva_engine.numeric.models import (
    MAX_CENTERS,
    MAX_COLUMNS,
    MAX_DATA,
    MAX_DIGITS,
    MAX_POINTS,
    MAX_PREDICTORS,
    MAX_ROWS,
    MAX_VALUES,
    DecayOutput,
)
from pydantic import BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from .choice import numbers_in
from .events import Card
from .mathinput import SyntaxChoice
from .stat_tools import SumsArgs, sums_output
from .tools import ToolContext, ToolOutput

NOT_IDENTITY = (
    "independent numerical check on these inputs, not an identity. Distinguish exact expressions "
    "from rounded decimal approximations"
)
NOT_EXACT = (
    "a numerical root found in the user's bracket and confirmed by an independent route; not an exact value and "
    "not an identity"
)
NOT_FROM_USER = "numbers not found in the user's messages"
MAX_LISTED = 40  # values written into the tool text; the card lists them all

# What the model must do for each refusal the user can answer.
_ASK = {
    "invalid_decay": "State the reported kinematic restriction; ask for corrected inputs when appropriate",
    "missing_value": "Ask the user for the value of each symbol named; never choose one",
    "invalid_number": "Ask the user for the number as an integer, a decimal or a fraction; do not round it yourself",
    "nothing_to_compute": "Ask the user for the data this action needs (for regression inference: the confidence level, which has no default)",
    "too_few_data": "Ask the user for the missing points",
    "dimension_mismatch": "Tell the user the points have different numbers of coordinates and ask which is meant",
    "value_violates_assumption": "Tell the user the value contradicts the declared assumption and ask which holds",
    "rank_deficient": (
        "Tell the user the predictors are linearly dependent (a constant or repeated column, or one a "
        "combination of the others), so there is no unique fit; ask which columns to use"
    ),
    "no_sign_change": (
        "Say the function keeps one sign on that bracket, which does not show there is no root; ask the user for "
        "another bracket"
    ),
    "several_roots": (
        "Tell the user the function changes sign several times in the bracket (the card lists where) and ask "
        "which root they want, then call again with a bracket around that one only"
    ),
    "invalid_bracket": "Ask the user for the end points of the bracket in increasing order",
    "undefined_at_values": (
        "Say the expression is not defined at these values (no number exists); do not give a limit or a value "
        "instead unless the user asks for one"
    ),
}


def _text(value: Any) -> Any:
    """A number where the schema wants text (`"x": 2`) is the same thing written differently."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return repr(value) if isinstance(value, float) else str(value)
    return value


class CountsArgs(BaseModel):
    tp: int = Field(ge=0, le=10**12, description="True positives, as the USER gave them.")
    fp: int = Field(ge=0, le=10**12, description="False positives.")
    fn: int = Field(ge=0, le=10**12, description="False negatives.")
    tn: int | None = Field(
        default=None,
        ge=0,
        le=10**12,
        description="True negatives, only if the user gave them (needed for accuracy; never guess it).",
    )


class NumericArgs(BaseModel):
    """Arguments of `evaluate_numeric`. Every number is one the USER gave; nothing is defaulted."""

    action: Literal[
        "evaluate",
        "summary",
        "distances",
        "classification",
        "regression",
        "evaluate_rows",
        "root",
        "two_body_decay",
    ] = Field(
        description="evaluate: an expression at given values; summary: mean, median, min, max, variance and "
        "standard deviation of a list; distances: Euclidean distances between points, or from each point to "
        "each center with the nearest center; classification: precision, recall, F1, accuracy from counts; "
        "regression: least squares of one data column on others (coefficients, RSS, sigma^2 = RSS/(N - p), "
        "R^2); evaluate_rows: one expression for each row of data columns, with their sum or sum of squares; "
        "root: one root of an equation (or of an expression, meaning = 0) in the unknown `variable` inside the "
        "bracket [lower, upper] the user gave, found numerically (never an exact value). "
        "two_body_decay: verified lab energy and momentum ranges and endpoint directions of one daughter."
    )
    latex: str | None = Field(
        default=None,
        max_length=2_000,
        description="evaluate, evaluate_rows: the expression in LaTeX; root: the equation `left = right` (or one "
        "expression, meaning = 0), e.g. \\frac{\\pi r^2}{h} or "
        "y - (a + b x) (not an equation).",
    )
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    variable: str | None = Field(
        default=None,
        max_length=32,
        description="root: the unknown to solve for, e.g. theta (a Greek name may be written `theta`, `\\theta` "
        "or the letter). The user's choice: ask if the equation has several symbols and they did not say.",
    )
    lower: str | None = Field(
        default=None,
        max_length=100,
        description="root: the lower end of the bracket to search in, a number (1, 3/2, 0.5) or a constant such "
        "as 2\\pi, as the USER gave it. Never choose it; ask.",
    )
    upper: str | None = Field(
        default=None,
        max_length=100,
        description="root: the upper end of the bracket (above `lower`), as the USER gave it. Never choose it.",
    )
    values: dict[str, str] = Field(
        default_factory=dict,
        max_length=MAX_VALUES,
        description='evaluate: a number for EVERY symbol, as the user gave it, e.g. {"r": "6/5", "h": "1.5"}. '
        "Integers, decimals (read exactly), fractions p/q or constants like `\\sqrt{3}`. A Greek name may be written `theta`, `\\theta` or "
        "the letter itself: all are the symbol theta. two_body_decay: exactly parent_mass, daughter_mass (the "
        "daughter to report), other_mass, parent_momentum (nonnegative magnitude), all in common c=1 units.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        max_length=32,
        description='evaluate: properties of symbols, e.g. {"x": ["positive"]}; a value must satisfy them.',
    )
    digits: int = Field(
        default=15,
        ge=1,
        le=MAX_DIGITS,
        description="Significant digits of the decimals (1 to 50), if the user asked for a number of digits.",
    )
    data: list[str] = Field(
        default_factory=list,
        max_length=MAX_DATA,
        description=f'summary: the user\'s numbers, at most {MAX_DATA}, e.g. ["2", "4.5", "7/2"].',
    )
    variance: Literal["population", "sample", "both"] | None = Field(
        default=None,
        description="summary: population (divide by n) or sample (divide by n - 1), ONLY if the user said "
        "which; leave it out and both are reported, each labelled.",
    )
    points: list[list[str]] = Field(
        default_factory=list,
        max_length=MAX_POINTS,
        description=f"distances: the points, each a list of coordinates, at most {MAX_POINTS}, e.g. "
        '[["0", "0"], ["3", "4"]].',
    )
    centers: list[list[str]] = Field(
        default_factory=list,
        max_length=MAX_CENTERS,
        description="distances: cluster centers the user gave; then each point's distance to each center and "
        "its nearest center (ties listed) are computed instead of pairwise distances.",
    )
    counts: CountsArgs | None = Field(
        default=None, description="classification: the confusion-matrix counts the user gave."
    )
    columns: dict[str, list[str]] = Field(
        default_factory=dict,
        max_length=MAX_COLUMNS,
        description=f"regression, evaluate_rows: named data columns of equal length (at most {MAX_ROWS} rows), "
        'exactly as the user gave them, e.g. {"x": ["1", "2", "3"], "y": ["2.1", "3.9", "6.2"]}. In '
        "evaluate_rows a column name is the symbol of the expression; a constant goes in `values`. A "
        "Greek column name is read the same way (`theta`, `\\theta`, the letter).",
    )
    response: str | None = Field(
        default=None,
        max_length=32,
        description="regression: the name of the column to explain (y).",
    )
    predictors: list[str] = Field(
        default_factory=list,
        max_length=MAX_PREDICTORS,
        description=f"regression: names of the predictor columns, at most {MAX_PREDICTORS}.",
    )
    intercept: bool = Field(
        default=True,
        description="regression: include a constant term (the standard model; the result says so). False "
        "only if the user asked for a fit through the origin / no intercept.",
    )
    show: list[
        Literal["fitted", "residuals", "xtx_inverse", "rows", "sum", "sum_of_squares", "inference"]
    ] = Field(
        default_factory=list,
        max_length=7,
        description="regression: also list fitted, residuals, xtx_inverse (the matrix (X^T X)^-1) ONLY if the "
        "user asked (coefficients, RSS, sigma^2 = RSS/(N - p) and R^2 always come); inference adds standard "
        "errors, t statistics, two-sided p-values, confidence intervals and the overall F test, and NEEDS "
        "`level`; evaluate_rows: rows "
        "(each row's value; the default), sum, sum_of_squares.",
    )
    level: str | None = Field(
        default=None,
        max_length=40,
        description="regression with show=inference: the confidence level of the intervals as the USER gave "
        "it ('0.95', '95/100'). It has no default: if the user did not say, ask and do not call.",
    )
    decay_outputs: list[DecayOutput] = Field(
        default_factory=list,
        max_length=6,
        description="two_body_decay only: include exactly the extrema the user asks for. For maximum transverse "
        'and maximum longitudinal momentum, use ["transverse_max", "longitudinal_max"]. To check the '
        "longitudinal momentum and lab direction of a daughter emitted directly against the boost, use "
        '["longitudinal_min"]. For a range include both endpoints. Leave empty only for a complete report.',
    )

    @field_validator("values", mode="before")
    @classmethod
    def _value_text(cls, value: Any) -> Any:
        return {k: _text(v) for k, v in value.items()} if isinstance(value, dict) else value

    @field_validator("data", mode="before")
    @classmethod
    def _data_text(cls, value: Any) -> Any:
        return [_text(v) for v in value] if isinstance(value, list) else value

    @field_validator("columns", mode="before")
    @classmethod
    def _column_text(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: [_text(c) for c in v] if isinstance(v, list) else v for k, v in value.items()
            }
        return value

    @field_validator("points", "centers", mode="before")
    @classmethod
    def _point_text(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [[_text(c) for c in p] if isinstance(p, list) else p for p in value]
        return value


def _entries(args: NumericArgs) -> list[str]:
    counts = args.counts
    return [
        *args.values.values(),
        *([e for e in (args.lower, args.upper) if e is not None]),
        *args.data,
        *(c for column in args.columns.values() for c in column),
        *(c for p in (*args.points, *args.centers) for c in p),
        *(
            str(n)
            for n in ((counts.tp, counts.fp, counts.fn, counts.tn) if counts else ())
            if n is not None
        ),
    ]


def provenance(args: NumericArgs, ctx: ToolContext) -> list[str]:
    """The numbers of the call that appear in none of the user's messages (empty outside a chat turn)."""
    if ctx.user_messages is None:
        return []
    written = [n for m in ctx.user_messages for n in numbers_in(m)]
    missing: list[str] = []
    for entry in dict.fromkeys(_entries(args)):
        try:
            value = float(Fraction(entry.strip()))
        except (ValueError, ZeroDivisionError):
            continue  # the engine refuses it with a reason
        if not any(abs(value - n) <= 1e-12 * max(1.0, abs(n)) for n in written):
            missing.append(entry)
    return missing


def _request(args: NumericArgs) -> NumericInput:
    return NumericInput(
        action=args.action,
        expression=args.latex,
        format="text" if args.format == "text" else "latex",
        values=args.values,
        assumptions=args.assumptions,
        digits=args.digits,
        data=args.data,
        variance=args.variance or "both",
        points=args.points,
        centers=args.centers,
        counts=NumericCounts(**args.counts.model_dump()) if args.counts else None,
        columns=args.columns,
        response=args.response,
        predictors=args.predictors,
        intercept=args.intercept,
        show=list(args.show),
        level=args.level,
        variable=args.variable,
        lower=args.lower,
        upper=args.upper,
        decay_outputs=args.decay_outputs,
    )


def _lines(result: NumericResult) -> list[str]:
    lines: list[str] = []
    for v in result.values[:MAX_LISTED]:
        if v.undefined:
            lines.append(f"{v.label}: {v.undefined}")
        else:
            if v.exact_latex:
                line = f"{v.label} = ${v.exact_latex}$"
                if v.decimal and v.decimal != v.exact_latex:
                    line += f" ≈ {v.decimal}"
            else:
                digits = (
                    result.digits if result.action in ("root", "evaluate", "evaluate_rows") else 12
                )
                line = f"{v.label} ≈ {v.decimal} (numerical, {digits} significant digits)"
            direction = result.directions.get(v.key)
            if direction == "zero":
                line += " (daughter at rest in the lab at this collinear endpoint)"
            elif direction is not None:
                line += (
                    f" (daughter moves {direction} relative to the positive longitudinal lab axis)"
                )
            lines.append(line)
    if len(result.values) > MAX_LISTED:
        lines.append(f"... and {len(result.values) - MAX_LISTED} more on the card")
    for a in result.assignments:
        nearest = ", ".join(f"c{k}" for k in a.nearest)
        tie = " (tie)" if len(a.nearest) > 1 else ""
        lines.append(f"nearest center of p{a.point}: {nearest}{tie}")
    return lines


_SUM_OR_PRODUCT = re.compile(r"\\(?:sum|prod)(?![A-Za-z])")


def _evaluate_sum(args: NumericArgs, ctx: ToolContext) -> ToolOutput:
    """`evaluate` of an expression with a finite sum or product: the sums tool's own `evaluate_constant`."""
    latex = args.latex or ""
    assumptions = dict(args.assumptions)
    for name, text in args.values.items():
        # a whole number given for a symbol is an integer: what a bound of a range needs
        if re.fullmatch(r"[+-]?\d+", text.strip()):
            sign = "positive" if int(text) > 0 else "nonpositive"
            assumptions.setdefault(name, ["integer", sign])
    request = SumsInput(
        expression=ExpressionInput(input=latex, format="latex", assumptions=assumptions),
        action="evaluate_constant",
        values=args.values,
        digits=args.digits,
    )
    shown = SumsArgs(latex=latex, assumptions=args.assumptions, action="evaluate_constant")
    output = sums_output(shown, request, ctx.engine.sums(request))
    outside = provenance(args, ctx)
    if outside and output.status in ("ok", "unchanged"):
        output.for_model += f"\n{NOT_FROM_USER}: {', '.join(outside[:12])}"
    return output


def run_evaluate_numeric(args: NumericArgs, ctx: ToolContext) -> ToolOutput:
    if (
        args.action == "evaluate"
        and args.format != "text"
        and _SUM_OR_PRODUCT.search(args.latex or "")
    ):
        return _evaluate_sum(args, ctx)
    request = _request(args)
    result: NumericResult = ctx.engine.numeric(request)
    outside = provenance(args, ctx)
    status = result.status.value
    data: dict[str, Any] = {
        "result": result.model_dump(mode="json"),
        "request": request.model_dump(mode="json"),
        "provenance": {"not_from_user": outside, "label": NOT_FROM_USER if outside else None},
    }
    value = result.values[0] if result.values else None
    if status == "ok" and result.action == "evaluate" and value and value.exact_latex:
        # the one result of an evaluation: numbered as a name (`card_equations.SINGLE_RESULT`), never an identity
        data["result_latex"] = value.exact_latex
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="evaluate_numeric",
        type="numeric",
        title="Two-body decay" if result.action == "two_body_decay" else "Numerical results",
        data=data,
    )
    if status == "ok":
        check = result.check
        route = check.route if check else "second computation"
        what = NOT_EXACT if result.action == "root" else NOT_IDENTITY
        head = f"status=ok; action={result.action}; {what} ({route})"
        lines = _lines(result)
        if result.sign is not None:
            lines[0] += f" (the evaluated value is {result.sign})"
        if result.action == "evaluate" and result.input_latex:
            lines.insert(0, f"input_as_read=${result.input_latex}$")
            if request.expression and request.expression != result.input_latex:
                # A numerical input may already be fully evaluated by the parser. Keep its
                # original factors visible so a diagonal length is not relabelled as a side.
                lines.insert(0, f"Expression submitted ({request.format}): {request.expression!r}")
                lines.append(
                    "The number evaluates that expression. Its physical interpretation needs separate support."
                )
        lines.extend(f"note: {n}" for n in result.notes)
        lines.extend(f"kinematic relation: ${latex}$" for latex in result.derivation_latex)
        if result.action == "regression" and "inference" in request.show:
            lines.append(
                "The p-values, the t quantile and the interval ends are numerical (SciPy, checked against "
                "mpmath's incomplete beta function); the standard errors, t statistics and F are exact. "
                "They hold under the normal-error assumptions, which Minerva did not check. State the "
                "confidence level as the user gave it"
            )
        if result.action == "regression":
            lines.append(
                "State p and N - p as shown, and whether the intercept was included (the default, unless "
                "the user said otherwise)"
            )
        if result.action == "root":
            lines.append(
                "Say 'found numerically in the bracket' (a numerical root to the digits shown, not an exact value); "
                "one sign change was found, so it is a root in the bracket and not necessarily the only one"
            )
        if result.action == "summary" and args.variance is None:
            lines.append(
                "Both variances are shown because the user did not say which; name each as labelled, and "
                "ask which one they mean if it matters"
            )
    else:
        head = (
            f"status={status}; action={result.action}; result=none (reason={result.reason or status}); "
            f"{result.message}. Nothing was computed for this call; do not compute it yourself"
        )
        lines = []
        ask = _ASK.get(result.reason or "")
        if ask:
            head += f". {ask}"
    if outside and status == "ok":
        lines.append(
            f"{NOT_FROM_USER}: {', '.join(outside[:12])}. The card says so. Say where they came from (an "
            "earlier result), or ask the user to confirm them"
        )
    known = (
        [v.exact_latex for v in result.values if v.exact_latex]
        if status == "ok" and result.action != "root"
        else []
    )
    if result.input_latex:
        known.append(result.input_latex)  # the user's input as read: quoted, never verified
    quoted = [
        (formula, "kinematic relation used by the tool") for formula in result.derivation_latex
    ]
    return ToolOutput(card, "\n".join([head, *lines]), known, status, quoted_latex=quoted)
