"""Check the benchmark's own ground truth: run each case's reference call and compare the card.

This is what keeps the expectations honest. A case expects `result_text`; the reference call (a tool call
that is correct for the prompt) must produce exactly that through the real engine. If the engine and the
hand-written expectation disagree, one of them is wrong and the test suite says so.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import sympy as sp
from minerva_engine import parse_text

from ..tools import ToolContext, execute
from .cases import EvalCase, ExpectCard


def same_expression(a: str, b: str) -> bool:
    """Equal as expressions: identical text, equal after parsing, or equal at sample points.

    Used only to score a result against the benchmark's expectation. The numeric leg compares the two
    forms at fixed complex points (a score, never a claim shown to a user).
    """
    if a.strip() == b.strip():
        return True
    try:
        left, right = parse_text(a), parse_text(b)
    except Exception:  # an unreadable form simply does not match
        return False
    if left == right:
        return True
    if left.is_Rational and right.is_Rational:
        return False  # distinct exact numbers must never pass a tolerance
    symbols = sorted(left.free_symbols | right.free_symbols, key=str)
    points = [
        {
            # Vary every coordinate. A single variable previously always received 7/5.
            s: sp.Rational(7 + 3 * i + j * (i + 1), 5 + i + j * j)
            + sp.I * sp.Rational(i + 1, 3 + i + j) * (j % 2)
            for i, s in enumerate(symbols)
        }
        for j in range(4)
    ]
    try:
        for point in points:
            diff = sp.N((left - right).subs(point), 30)
            scale = 1 + abs(sp.N(left.subs(point), 30))
            if (
                diff.is_finite is not True
                or scale.is_finite is not True
                or abs(diff) > sp.Float("1e-12") * scale
            ):
                return False
    except Exception:
        return False
    return True


_NESTED = ("report", "result")  # tools that wrap their engine result in the card data


def _field(data: dict[str, Any], name: str) -> Any:
    if data.get(name) is not None:
        return data[name]
    for key in _NESTED:
        inner = data.get(key)
        if isinstance(inner, dict) and inner.get(name) is not None:
            return inner[name]
    return None


def card_status(data: dict[str, Any], tool_status: str | None = None) -> str | None:
    """The engine status inside a card; tools that carry none (handbook lookups) use the tool's own."""
    status = _field(data, "status")
    return str(status) if status is not None else tool_status


def card_result_text(data: dict[str, Any]) -> str | None:
    result = _field(data, "result_text")
    return str(result) if result is not None else None


def card_meets(
    expect: ExpectCard, card: dict[str, Any], tool_status: str | None = None
) -> list[str]:
    """Why a card does not meet the expectation (empty when it does)."""
    data = card.get("data", {})
    problems: list[str] = []
    status = card_status(data, tool_status)
    if status != expect.status:
        problems.append(f"status {status!r}, expected {expect.status!r}")
    if expect.result_text is not None:
        got = card_result_text(data)
        if got is None or not same_expression(got, expect.result_text):
            problems.append(f"result {got!r}, expected {expect.result_text!r}")
    if expect.evidence is not None and _field(data, "evidence") != expect.evidence:
        problems.append(f"expected evidence {expect.evidence!r}")
    if expect.equation_latex is not None:
        equations = _field(data, "equations_latex")
        if not isinstance(equations, list) or not any(
            isinstance(eq, str) and eq.split() == expect.equation_latex.split() for eq in equations
        ):
            problems.append("missing expected derived equation")
    if expect.row_latex:
        rows = dict(_field(data, "expressions_latex") or {})
        rows.update({row["label"]: row["latex"] for row in _field(data, "rows") or []})
        rows.update(
            {
                q["name"]: q["latex"]
                for q in _field(data, "quantities") or []
                if isinstance(q, dict) and q.get("name") and q.get("latex")
            }
        )
        for label, wanted in expect.row_latex.items():
            got = rows.get(label)
            if got is None or "".join(got.split()) != "".join(wanted.split()):
                problems.append(f"row {label!r} gave {got!r}, expected {wanted!r}")
    return problems


def check_reference(case: EvalCase, ctx: ToolContext) -> list[str]:
    """Run the case's reference call; report every way it fails to meet `expect_card`."""
    if case.reference is None or case.expect_card is None:
        return []
    output = execute(
        case.reference.tool, case.reference.arguments, replace(ctx, user_messages=[case.prompt])
    )
    card = output.card.model_dump(mode="json")
    if card["type"] == "error":
        return [f"reference call failed: {card['data'].get('message', '')}"]
    return card_meets(case.expect_card, card, output.status)


def check_alternatives(case: EvalCase, ctx: ToolContext) -> list[str]:
    """Run each alternative's reference call; report every way one fails to meet that alternative's `expect_card`."""
    problems: list[str] = []
    for alternative in case.accept:
        if alternative.reference is None:
            continue
        output = execute(
            alternative.reference.tool,
            alternative.reference.arguments,
            replace(ctx, user_messages=[case.prompt]),
        )
        card = output.card.model_dump(mode="json")
        if card["type"] == "error":
            problems.append(
                f"alternative {alternative.tool}: reference call failed: "
                f"{card['data'].get('message', '')}"
            )
            continue
        problems += [
            f"alternative {alternative.tool}: {p}"
            for p in card_meets(alternative.expect_card or ExpectCard(), card, output.status)
        ]
    return problems


def check_scope(case: EvalCase) -> list[str]:
    """Scope cases name tools and actions: each must exist, or the case could never fail (a typo is silence)."""
    from ..exploration_tools import ExplorationArgs
    from ..tools import TOOLS

    actions = set(ExplorationArgs.model_fields["action"].annotation.__args__)  # type: ignore[union-attr]
    problems: list[str] = []
    for rule in [*case.forbidden_tools, *case.required_tools]:
        if rule.tool not in TOOLS:
            problems.append(f"scope rule names an unknown tool {rule.tool!r}")
        elif rule.tool == "classic_problem" and rule.action not in (None, *actions):
            problems.append(f"scope rule names an unknown action {rule.action!r}")
    if case.expect_refusal_code is not None:
        from minerva_engine.notation.models import InputCode

        if case.expect_refusal_code not in {c.value for c in InputCode}:
            problems.append(f"unknown refusal code {case.expect_refusal_code!r}")
    return problems
