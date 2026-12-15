"""Agent tool `integral_transform`: Abel equations, Riemann-Liouville and Caputo fractional calculus, Laplace
transforms and convolution.

The engine proposes a closed form (SymPy) and shows it only after an independent numerical check of the DEFINING
integral agrees (mpmath quadrature at sampled points); nothing here is a proof. The order, the lower terminal and,
for a non-integer derivative, the kind (Riemann-Liouville or Caputo, which differ) are the USER's: none has a
default and the model may not choose them.

With a `candidate` (the user's own proposed result) the operation only checks it against the defining relation and
answers agrees, disagrees or undecided. It never computes, shows or hints at the correct formula: the model is
told so, the card carries no correct formula and `result_latex` is empty in that mode. The model never supplies
a candidate of its own.
"""

from __future__ import annotations

import uuid
from typing import Literal

from minerva_engine import IntegralTransformInput, IntegralTransformResult
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from .events import Card
from .mathinput import SyntaxChoice
from .tools import MAX_INPUT, ToolContext, ToolOutput, _as_read

RESOURCE_HINT = (
    "Do not repeat the call. A smaller function may be tried only if the user asked for it."
)

REASON_TEXT = {
    "order_missing": "the order is the user's to give",
    "order_not_numeric": "the order must be a number (an integer, a fraction or a decimal)",
    "order_out_of_range": "this order is outside the supported range",
    "lower_missing": "the lower terminal is the user's to give",
    "lower_unreadable": "the lower terminal could not be read",
    "lower_not_real": "a symbolic lower terminal must be declared real",
    "fractional_kind_missing": "for a non-integer order the user must say Riemann-Liouville or Caputo",
    "second_missing": "a convolution needs a second function",
    "variable_clash": "a variable name clashes with a symbol of the input",
    "candidate_unreadable": "the user's candidate could not be read",
    "no_candidate": "no closed form was found by this method (that does not say none exists)",
    "numeric_disagrees": "a proposed closed form failed the independent numerical check",
    "convergence_not_established": "the defining integral did not settle numerically at the sample points",
    "singular_not_integrable": "the kernel singularity is not integrable",
    "too_few_points": "too few sample points could be evaluated",
    "unsupported_form": "this form is not supported",
    "resource_limit": "the computation ran out of time or size",
    "convention_missing": "the Fourier convention is the user's to choose (unitary_angular, non_unitary_angular or ordinary_frequency)",
    "distribution_input": "a delta, a step or a constant is a distribution, not a function with an ordinary Fourier transform",
    "not_absolutely_integrable": "the input does not decay fast enough, so its Fourier transform is not an ordinary function and cannot be checked",
}


class IntegralTransformArgs(BaseModel):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    action: Literal[
        "abel_forward",
        "abel_invert",
        "fractional_integral",
        "fractional_derivative",
        "laplace",
        "inverse_laplace",
        "convolution",
        "fourier",
        "inverse_fourier",
        "fourier_sine",
        "fourier_cosine",
    ] = Field(
        description="abel_forward: y -> integral of f(u)/(y-u)^(1-order) from the lower terminal; abel_invert: "
        "solve that equation for f; fractional_integral / fractional_derivative: of the given function; laplace "
        "and inverse_laplace; convolution of `latex` with `second`; fourier and inverse_fourier of an absolutely "
        "integrable function (needs `convention`); fourier_sine / fourier_cosine: the one-sided transforms of a "
        "function on x > 0 (need `convention`)."
    )
    convention: Literal["unitary_angular", "non_unitary_angular", "ordinary_frequency"] | None = (
        Field(
            default=None,
            description="Fourier actions only. The USER's convention; never pick one, ask. unitary_angular: "
            "F(k) = (2 pi)^(-1/2) int f e^{-ikx} dx (inverse with the same prefactor); non_unitary_angular: "
            "F(k) = int f e^{-ikx} dx (inverse 1/(2 pi) int F e^{ikx} dk); ordinary_frequency: "
            "F(xi) = int f e^{-2 pi i xi x} dx (inverse without prefactor). The result variable is then k or xi.",
        )
    )
    latex: str = Field(
        max_length=MAX_INPUT,
        description="ONLY the function to transform, in LaTeX, as the user wrote it (for abel_invert: the "
        "right-hand side of the Abel equation; for convolution: the first function). No integral sign.",
    )
    second: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="Convolution only: the second function, as the user wrote it.",
    )
    variable: str | None = Field(
        default=None,
        max_length=32,
        description="The variable of `latex`, only if the user named it (else the operation's own).",
    )
    result_variable: str | None = Field(
        default=None,
        max_length=32,
        description="The variable of the result, only if the user named it.",
    )
    order: str | None = Field(
        default=None,
        max_length=64,
        description="The order (alpha, or the exponent of the Abel kernel) as a number: 1/2, 0.5, 2. The USER's; "
        "never invent or default it, ask. Not used by laplace, inverse_laplace or convolution.",
    )
    lower: str | None = Field(
        default=None,
        max_length=64,
        description="The lower terminal a of an Abel or fractional action: a number or a symbol declared real in "
        "`assumptions`. The USER's; never invent or default it, ask.",
    )
    kind: Literal["riemann_liouville", "caputo"] | None = Field(
        default=None,
        description="A fractional derivative of non-integer order: riemann_liouville or caputo (they differ). "
        "The USER's choice; never pick one, ask.",
    )
    candidate: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="A result the USER wrote and wants checked, as they wrote it. Only then: with it the tool "
        "checks that result against the defining relation and never reveals the correct one. Never write, guess "
        "or reuse a candidate yourself.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Properties of symbols: real, positive, nonzero... Only those the user stated "
        '(e.g. {"c": ["positive"]}).',
    )


def _verification_line(result: IntegralTransformResult) -> str | None:
    v = result.verification
    if v is None:
        return None
    return (
        f"check: {v.numeric_points} sample points at {v.parameter_sets} parameter set(s), {v.points_agreed} agreed "
        f"(max relative difference {v.max_rel_error}, tolerance {v.tolerance}; {v.method.replace('_', ' ')}); "
        "numerical evidence, not a proof"
    )


def _lines(result: IntegralTransformResult, has_candidate: bool) -> list[str]:
    head = f"status={result.status.value}; action={result.action or 'none'}; {_as_read(result.input_latex)}".rstrip(
        "; "
    )
    lines: list[str] = []
    if has_candidate:
        if result.verdict == "agrees":
            lines.append(
                f"{head}; candidate verdict: AGREES with the defining relation at the sample points "
                "(checked numerically; evidence, not a proof). Say so. Do not write, restate or improve the "
                "result yourself"
            )
        elif result.verdict == "disagrees":
            first = result.disagreements[0].point if result.disagreements else ""
            lines.append(
                f"{head}; candidate verdict: DISAGREES with the defining relation at "
                f"{len(result.disagreements)} listed point(s)"
                + (f" (first: {first})" if first else "")
                + ". Say so. The correct result is NOT available and must not be given or hinted at; invite the "
                "user to recheck their derivation"
            )
        else:
            reason = REASON_TEXT.get(result.reason or "", result.reason or result.status.value)
            lines.append(
                f"{head}; candidate verdict: UNDECIDED ({reason}). Say it could not be checked, not that it is "
                "wrong. Do not give a result"
            )
    elif result.status.value == "ok" and result.result_latex is not None:
        lines.append(
            f"{head}; result in ${result.result_variable or 'x'}$: ${result.result_latex}$; checked numerically "
            "against the defining integral (evidence, not a proof)"
        )
        lines.extend(f"condition: ${c}$" for c in result.conditions_latex)
    else:
        reason = REASON_TEXT.get(result.reason or "", result.reason or result.status.value)
        lines.append(
            f"{head}; result=none ({reason}); {result.message} Nothing was verified for this call; do not state "
            "a result yourself"
        )
    check = _verification_line(result)
    if check:
        lines.append(check)
    lines.extend(f"note: {n}" for n in result.notes)
    return lines


def run_integral_transform(args: IntegralTransformArgs, ctx: ToolContext) -> ToolOutput:
    candidate = (args.candidate or "").strip() or None
    request = IntegralTransformInput(
        action=args.action,
        expression=args.latex,
        format="text" if args.format == "text" else "latex",
        variable=args.variable,
        result_variable=args.result_variable,
        order=args.order,
        lower=args.lower,
        second=args.second,
        kind=args.kind,
        convention=args.convention,
        assumptions=args.assumptions,
        candidate=candidate,
    )
    result = ctx.engine.integral_transform(request)
    status = result.status.value
    data = {**result.model_dump(mode="json"), "original_request": args.model_dump(mode="json")}
    verification = data.get("verification")
    if isinstance(verification, dict):  # the evidence reader's name for the number of sample points
        verification["points_checked"] = verification.get("numeric_points")
    # A candidate is the user's own work: whatever the engine says, no result formula is on the card
    if candidate is not None:
        data["result_latex"] = None
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="integral_transform",
        type="integral_transform",
        title="Integral transform",
        data=data,
    )
    text = "\n".join(_lines(result, candidate is not None))
    if status == "resource_limit":
        text += f"\n{RESOURCE_HINT}"
    known: list[str] = []
    if status == "ok" and candidate is None and result.result_latex:
        known.append(result.result_latex)
        known.extend(result.conditions_latex)
    if result.input_latex:
        known.append(result.input_latex)  # the input as read: quoted, never verified
    return ToolOutput(card, text, known, status)
