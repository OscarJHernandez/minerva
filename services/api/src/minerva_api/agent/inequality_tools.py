"""Agent tool `check_inequality`: is ONE inequality the user stated true on the domain the user stated?

`check_identity` takes only equations; a sign condition or a bound ("is `r^2 - 1 >= 0` for `r > 1`", "is it positive
for `0 < p < 1`", `log x <= x - 1`) needs a domain, and the domain is the user's: the schema has no default for an
interval and the tool text tells the model to ask. The engine refuses a symbol with no stated interval or sign
(`inequality_domain_missing`) and every bound must be a number. It is a separate tool, not a mode of
`check_identity`: the input (a relation and a domain), the outcomes (proved by a named method, an exact counterexample,
evidence only) and the card differ, and a mode would have made `check_identity`'s one-equation schema carry fields
that mean nothing for an equation. It lives in the same group (`identity`), so the core prompt does not grow.

The result is worded as the engine words it: `proved` only with a symbolic proof whose method is named,
`counterexample` with an exact rational point inside the domain (confirmed at 60 and 120 digits), and
`numerically_supported` as "no violation found; evidence, not proof". A pole or a point where the expression is not
real is skipped, never a counterexample. The model's own prose is not checked for inequalities (the claim checker is
unchanged), and nothing here is numbered or has a result id.
"""

from __future__ import annotations

import uuid

from minerva_engine.certified import describe as describe_certified
from minerva_engine.inequality_check import DomainInterval, InequalityResult
from pydantic import BaseModel, Field

from .events import Card
from .tools import FINITE_DOMAINS_DESCRIPTION, ToolContext, ToolOutput, _enumeration_note

NUMERIC_NOTE = (
    "NO proof: say 'no violation found; evidence, not proof', never 'true' or 'proved'; the domain was the "
    "user's: repeat it."
)


class DomainArgs(BaseModel):
    """The interval one variable ranges over, as the USER stated it."""

    variable: str = Field(
        min_length=1,
        max_length=32,
        description="The symbol, as written in the inequality (`x`, `p`, `r_1`).",
    )
    lower: str | None = Field(
        default=None,
        max_length=200,
        description="The lower end as a NUMBER in LaTeX (`0`, `-1`, `\\frac12`, `\\pi`); omit if unbounded below. "
        "Never an expression in other symbols.",
    )
    upper: str | None = Field(
        default=None,
        max_length=200,
        description="The upper end as a NUMBER in LaTeX; omit if unbounded above.",
    )
    lower_closed: bool = Field(
        default=False, description="True only if the user's lower end is included (`\\le`, `[`)."
    )
    upper_closed: bool = Field(
        default=False, description="True only if the user's upper end is included (`\\le`, `]`)."
    )


class CheckInequalityArgs(BaseModel):
    latex: str = Field(
        max_length=2_000,
        description="One inequality in LaTeX, as the user wrote it, with a single `<`, `\\le`, `>`, `\\ge` or "
        "`\\neq`: `\\log x \\le x - 1`, `p(1-p) \\le \\frac14`. Also accepts one intact equivalence "
        "`A \\iff B` when A and B are each one inequality, such as `p_0 < 0 \\iff -p_0 > 0`; keep the full "
        "statement in `latex` and use the user's stated interval or sign assumptions. Equivalences with "
        "`finite_domains` are unsupported. A chain such as `a < b < c` is two inequalities and is not accepted; "
        "an equation goes to check_identity.",
    )
    domain: list[DomainArgs] = Field(
        default_factory=list,
        max_length=4,
        description="The interval of each variable, from what the USER said (`0 < p < 1`, `x \\ge 2`, "
        "`for all real x`). A variable the user gave no interval and no sign for is not defaulted: ask. For "
        "`x > 0` you may use assumptions instead.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Signs the user stated for symbols: real, positive, negative, nonnegative, nonpositive "
        '(e.g. {"x": ["positive"]}). `real` alone states the whole line. Do not add one the user did not state.',
    )
    finite_domains: dict[str, list[int | str]] = Field(
        default_factory=dict,
        max_length=12,
        description=FINITE_DOMAINS_DESCRIPTION
        + " Here EVERY symbol must be listed (no `domain`, no `assumptions`); a symbol left over is not decided.",
    )


def _domain_text(result: InequalityResult) -> str:
    return ", ".join(
        f"${d.variable} \\in {d.interval_latex}$ ({'stated' if d.source != 'assumption' else 'from the stated sign'})"
        for d in result.domain
    )


def run_check_inequality(args: CheckInequalityArgs, ctx: ToolContext) -> ToolOutput:
    """The user's one inequality on the user's domain: the engine's verdict, with the exact point when it fails."""
    domain = [DomainInterval(**d.model_dump()) for d in args.domain]
    result = ctx.engine.check_inequality(
        args.latex, domain, args.assumptions, finite_domains=args.finite_domains or None
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="check_inequality",
        type="inequality",
        title="Is the inequality true?",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    parts = [f"status={result.status.value}"]
    if result.verdict:
        parts.append(f"verdict={result.verdict}")
    if result.lhs_latex and result.rhs_latex and result.relation:
        parts.append(
            f"inequality as read: ${result.lhs_latex} {result.relation} {result.rhs_latex}$"
        )
    if result.domain:
        parts.append("domain: " + _domain_text(result))
    known: list[str] = []
    if result.verdict == "proved" and result.method:
        parts.append(f"method: {result.method} ({result.method_text})")
        parts.append("symbolic proof: say 'proved' and name the method")
    elif result.verdict == "numerically_supported":
        parts.append(
            f"{result.points_probed} points probed ({', '.join(result.probes)}); " + NUMERIC_NOTE
        )
        if result.points_skipped:
            parts.append(
                f"{result.points_skipped} sampled point(s) skipped: the expression is undefined or not real "
                "there (not counterexamples)"
            )
    cx = result.counterexample
    if cx is not None:
        point = ", ".join(f"${name} = {value}$" for name, value in cx.substitution.items())
        what = (
            "both sides are equal there and the inequality is strict"
            if cx.kind == "equal"
            else "the inequality fails there"
        )
        parts.append(
            f"counterexample at {point}: left side ${cx.lhs_value}$, right side ${cx.rhs_value}$, "
            f"left minus right ${cx.difference}$ ({what}; exact rational point inside the domain, "
            f"confirmed at 60 and 120 digits; found by a {cx.probe} probe)"
        )
        known += [f"{name} = {value}" for name, value in cx.substitution.items()]
        known += [cx.lhs_value, cx.rhs_value, cx.difference]
        if cx.certified is not None and cx.certified.status == "certified":
            parts.append(describe_certified(cx.certified))
    if result.enumeration is not None:
        parts.append(_enumeration_note(result.enumeration))
    if result.incomplete:
        parts.append(
            "incomplete: the probes were cut short by the clock; neither supported nor refuted"
        )
    text = "; ".join(parts) + "; " + result.message
    return ToolOutput(card, text, known, result.status.value)
