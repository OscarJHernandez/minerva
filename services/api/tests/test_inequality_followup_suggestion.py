"""A check_identity refusal can tell the model the exact supported inequality tool call."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest
from minerva_api.agent.inequality_tools import CheckInequalityArgs
from minerva_api.agent.tools import ToolContext, ToolOutput, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def next_call(output: ToolOutput) -> dict[str, object] | None:
    marker = "next-call suggestion (not run):"
    start = output.for_model.find(marker)
    if start < 0:
        return None
    payload_start = output.for_model.find("{", start + len(marker))
    if payload_start < 0:
        return None
    value, _ = json.JSONDecoder().raw_decode(output.for_model[payload_start:])
    return value


@pytest.mark.parametrize(
    ("latex", "expected_verdict"),
    [
        (r"p_0 < 0 \iff -p_0 > 0", "proved"),
        (r"p_0 < 0 \iff -p_0 < 0", "counterexample"),
    ],
)
def test_refusal_suggests_full_equivalence_without_rewriting_or_dropping_constraints(
    ctx: ToolContext, latex: str, expected_verdict: str
) -> None:
    args = {"latex": latex, "assumptions": {"p_0": ["real"]}}
    refused = execute("check_identity", args, ctx)
    assert refused.status == "parse_error"
    suggestion = next_call(refused)
    assert suggestion == {"tool": "check_inequality", "arguments": args}

    call = suggestion["arguments"]
    assert isinstance(call, dict)
    checked = execute("check_inequality", call, ctx)
    assert checked.status == "ok"
    assert checked.card.data["verdict"] == expected_verdict

    if expected_verdict == "proved":
        # Multiplication by -1 reverses the order on the reals: p_0 < 0 iff -p_0 > 0.
        for value in (Fraction(-2), Fraction(-1, 3), Fraction(0), Fraction(5, 2)):
            assert (value < 0) == (-value > 0)
    else:
        # An exact independent witness: at p_0 = 1, the left side is false and the right side is true.
        witness = Fraction(1)
        assert not (witness < 0) and (-witness < 0)


def test_refusal_suggests_one_order_relation_and_preserves_finite_domain(ctx: ToolContext) -> None:
    args = {
        "latex": r"p_0^2 \ge 0",
        "finite_domains": {"p_0": [-1, 0, 1]},
    }
    refused = execute("check_identity", args, ctx)
    suggestion = next_call(refused)
    assert suggestion == {"tool": "check_inequality", "arguments": args}
    assert CheckInequalityArgs.model_validate(suggestion["arguments"])
    checked = execute("check_inequality", suggestion["arguments"], ctx)
    assert checked.status == "ok" and checked.card.data["verdict"] == "holds_on_all"


@pytest.mark.parametrize(
    "args",
    [
        {"latex": r"p_0 < 0 < 1", "assumptions": {"p_0": ["real"]}},
        {"latex": r"p_0 < 0 \iff -p_0 > 0", "finite_domains": {"p_0": [-1, 0, 1]}},
        {"latex": r"p_0 < 0 \iff -p_0 > 0", "assumptions": {"p_0": ["real"]}, "along": {}},
    ],
)
def test_ambiguous_or_backend_unsupported_refusal_has_no_followup(ctx: ToolContext, args) -> None:
    refused = execute("check_identity", args, ctx)
    assert next_call(refused) is None


def test_inequality_tool_schema_documents_intact_equivalence_support() -> None:
    description = CheckInequalityArgs.model_fields["latex"].description or ""
    assert r"\iff" in description
    assert "keep the full statement" in description
    assert "finite_domains" in description and "unsupported" in description
    assert "chain" in description
