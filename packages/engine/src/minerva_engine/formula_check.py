"""`check_formula`: is a formula consistent with the stated units and the stated limiting cases?

Two checks that already exist are composed, and nothing new is trusted:

* the dimensional check is `pi_groups.check_units` (both sides, every sum and function argument), with the
  units the user (or the model, labelled) supplied;
* each limiting case goes through the verified numerical `limit` machinery (`limit.py`: scales, decay rate,
  two precisions), on the ORIGINAL formula, never on SymPy's candidate.

A limiting case is `{symbol, point, expected}`: as `symbol` tends to `point` the formula should reduce to
`expected`. If `expected` does not depend on the symbol the case asks for `lim formula = expected`. If it does
(`m c^2 + p^2/(2m)` as `p -> 0`) the case asks that the formula equal `expected` up to a correction that is
negligible against the leading behaviour: with `e0` the limit of `expected` (when finite) the verified limit of
`(formula - expected) / (expected - e0)` must be 0 (or of `(formula - expected) / expected` when `expected` grows
without bound). That is stricter than a ratio tending to 1, which `m c^2 + p^2/m` also passes.

The report never says a formula is correct. It says it is consistent with the stated units and limits, or
names which check failed. A case the limit machinery cannot decide is "not decided", never a pass.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .claims import split_equation
from .errors import MinervaMathError
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexprint import to_latex
from .limit import LimitInput, LimitResult, _read, limit
from .models import ExpressionInput, Limits, Status
from .pi_groups import QuantitySpec, check_units

MAX_CASES = 6
Text = Annotated[str, Field(min_length=1, max_length=400)]


class LimitCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=32, description="The symbol that tends to `point`")
    point: str = Field(
        min_length=1,
        max_length=64,
        description="0, oo, -oo or a finite value, as in the limit tool",
    )
    expected: Text = Field(
        description="LaTeX expression the formula should reduce to there (it may keep the other symbols)"
    )
    direction: Literal["both", "+", "-"] = "both"


class FormulaCheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    formula: Text = Field(
        description="LaTeX equation `lhs = rhs` (the limits are of the right side) or one expression"
    )
    quantities: list[QuantitySpec] = Field(min_length=1, max_length=16)
    limit_cases: list[LimitCase] = Field(min_length=1, max_length=MAX_CASES)
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Declared assumptions on symbols for the limits, e.g. {'m': ['positive']}",
    )


def _read_latex(text: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr:
    return _read(text, "latex", assumptions, limits)


def _limit_of(
    expr: sp.Expr,
    case: LimitCase,
    claimed: str | None,
    assumptions: dict[str, list[str]],
    limits: Limits,
) -> LimitResult:
    return limit(
        LimitInput(
            expression=ExpressionInput(
                input=to_latex(expr), format="latex", assumptions=assumptions
            ),
            variable=case.symbol,
            point=case.point,
            direction=case.direction,
            claimed=claimed,
        ),
        limits,
    )


def _case(
    f: sp.Expr, case: LimitCase, assumptions: dict[str, list[str]], limits: Limits
) -> tuple[str, str]:
    """(`pass` | `fail` | `undecided`, a sentence)."""
    try:
        expected = _read_latex(case.expected, assumptions, limits)
    except MinervaMathError as exc:
        return "undecided", f"the expected expression could not be read: {exc}"
    symbols = {s.name for s in f.free_symbols}
    if case.symbol not in symbols:
        return "undecided", f"{case.symbol} does not appear in the right side of the formula"
    var = next(s for s in expected.free_symbols | f.free_symbols if s.name == case.symbol)
    if not expected.has(var):
        res = _limit_of(f, case, to_latex(expected), assumptions, limits)
        if res.claim_verdict == "confirmed":
            return "pass", "the verified limit equals the expected value"
        if res.claim_verdict == "differs":
            return "fail", f"the verified limit is ${res.limit_latex}$, not the expected value"
        return "undecided", res.message or "the limit could not be verified"
    lead = _limit_of(expected, case, None, assumptions, limits)
    if lead.status is not Status.OK or lead.limit_text is None:
        return (
            "undecided",
            "the leading behaviour of the expected expression could not be established",
        )
    if lead.kind == "finite":
        e0 = _read(lead.limit_text, "text", assumptions, limits)
        scale = sp.simplify(expected - e0)
    else:
        scale = expected
    if scale == 0:
        res = _limit_of(f, case, to_latex(expected), assumptions, limits)
    else:
        ratio = (f - expected) / scale
        res = _limit_of(ratio, case, "0", assumptions, limits)
    if res.claim_verdict == "confirmed":
        return (
            "pass",
            "the formula reduces to the expected expression, the difference being of higher order",
        )
    if res.claim_verdict == "differs":
        shown = (
            f" (the difference is ${res.limit_latex}$ times the leading correction)"
            if res.limit_latex
            else ""
        )
        return "fail", "the formula does not reduce to the expected expression" + shown
    return "undecided", res.message or "the limit could not be verified"


def check_formula(request: FormulaCheckInput, limits: Limits) -> FieldToolReport:
    sides = split_equation(request.formula)
    if sides is not None and len(sides) != 2:
        return FieldToolReport(
            status=Status.UNSUPPORTED, message="Give one equation lhs = rhs, or one expression."
        )
    rhs_text = sides[1] if sides is not None else request.formula
    equation = request.formula if sides is not None else f"{request.formula} = {request.formula}"
    units = check_units(equation, request.quantities, limits)
    if units.status is not Status.OK:
        return FieldToolReport(
            status=units.status, message="Units: " + units.message, diagnostic=units.diagnostic
        )
    try:
        f = _read_latex(rhs_text, request.assumptions, limits)
    except MinervaMathError as exc:
        return FieldToolReport(status=Status.PARSE_ERROR, message=str(exc))

    rows: list[FieldToolRow] = []
    checks: list[FieldToolCheck] = []
    failed: list[str] = []
    undecided: list[str] = []

    unit_ok = bool(units.consistent)
    label = "Units"
    rows.append(
        FieldToolRow(
            label=label,
            latex=(units.sides[0].dimension_latex if units.sides else r"\text{n/a}")
            if unit_ok
            else r"\text{inconsistent}",
            condition=units.message,
        )
    )
    checks.append(FieldToolCheck(name="dimensional consistency of the formula", passed=unit_ok))
    if not unit_ok:
        failed.append("units")

    for index, case in enumerate(request.limit_cases, start=1):
        name = f"limit {index}: {case.symbol} -> {case.point}"
        # the expected expression must have the formula's dimension, else the case is meaningless
        dim_ok = True
        # zero has every dimension: a stated limit of 0 is judged by the limit alone, never by units
        try:
            expected_is_zero = _read_latex(case.expected, request.assumptions, limits) == 0
        except MinervaMathError:
            expected_is_zero = False
        if sides is not None and not expected_is_zero:
            expected_equation = f"{sides[0]} = {case.expected}"
            other = check_units(expected_equation, request.quantities, limits)
            dim_ok = other.status is Status.OK and bool(other.consistent)
        if not dim_ok:
            verdict, why = (
                "fail",
                "the expected expression does not have the dimension of the left side",
            )
        else:
            verdict, why = _case(f, case, request.assumptions, limits)
        rows.append(
            FieldToolRow(
                label=name,
                latex=rf"{to_latex(f)} \;\longrightarrow\; {case.expected}",
                condition={"pass": "consistent", "fail": "FAILED", "undecided": "not decided"}[
                    verdict
                ]
                + f": {why}",
            )
        )
        checks.append(FieldToolCheck(name=f"{name} ({why})", passed=verdict == "pass"))
        if verdict == "fail":
            failed.append(name)
        elif verdict == "undecided":
            undecided.append(name)

    if failed:
        message = (
            "NOT consistent with the stated units and limits. Failed: " + "; ".join(failed) + "."
        )
    elif undecided:
        message = (
            "No check failed, but these were not decided: " + "; ".join(undecided) + ". "
            "Nothing is claimed about them."
        )
    else:
        message = "Consistent with the stated units and limits."
    message += " This does not show that the formula is correct."
    return FieldToolReport(
        status=Status.OK,
        message=message,
        rows=rows,
        checks=checks,
        conditions=[
            "Limits are checked numerically on the formula as written (scales, decay rate, two precisions), not proved.",
            "A matching dimension and matching limits are necessary conditions, not a derivation.",
        ],
    )


def op_check_formula(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = FormulaCheckInput.model_validate(payload["input"])
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the check_formula arguments (formula, quantities, limit_cases).",
        ).model_dump(mode="json")
    return check_formula(request, Limits.model_validate(payload["limits"])).model_dump(mode="json")
