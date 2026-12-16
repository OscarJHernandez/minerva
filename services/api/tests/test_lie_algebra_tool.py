"""The `lie_algebra` tool: wiring, what the model is shown, refusals. Mathematics is in packages/engine/tests/test_lie_algebra.py."""

from __future__ import annotations

import pytest
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_wiring() -> None:
    assert "lie_algebra" in GROUP_TOOLS["groups"]
    assert group_of("lie_algebra") == "groups" and "lie_algebra" not in CORE_TOOLS
    assert TOOLS["lie_algebra"].schema()["function"]["parameters"]["required"] == [
        "action",
        "algebra",
        "irreps",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Decompose 8 x 8 in su(3)",
        "What is the Casimir of the adjoint of SU(5)?",
        "Dynkin index of the 10 of so(10)",
        "tensor product of representations 3 and 3bar",
        "Lie algebra weight diagram",
    ],
)
def test_keywords_load_the_group(text: str) -> None:
    assert "groups" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    ["Renormalise the weights of the network", "What is the weight of the moon?", "Su Doku rules"],
)
def test_keywords_do_not_overreach(text: str) -> None:
    assert "groups" not in groups_in_text(text)


def test_tool_card_and_model_text(ctx: ToolContext) -> None:
    out = execute(
        "lie_algebra", {"action": "tensor_product", "algebra": "su(3)", "irreps": ["8", "8"]}, ctx
    )
    assert out.card.type == "field_tool" and out.status == "ok"
    assert "27" in out.for_model and "10" in out.for_model


def test_refusal_is_not_a_result(ctx: ToolContext) -> None:
    out = execute("lie_algebra", {"action": "irrep", "algebra": "su(3)", "irreps": ["15"]}, ctx)
    assert out.status == "parse_error"


def test_verified_rows_are_known_latex(ctx: ToolContext) -> None:
    out = execute(
        "lie_algebra", {"action": "tensor_product", "algebra": "su(3)", "irreps": ["3", "3"]}, ctx
    )
    assert out.status == "ok"
    assert any("\\oplus" in f and "=" in f for f in out.known_latex)
    assert "1" not in out.known_latex  # a bare multiplicity is not a formula
    irrep = execute("lie_algebra", {"action": "irrep", "algebra": "su(3)", "irreps": ["8"]}, ctx)
    assert irrep.status == "ok"
    assert any(f.startswith("C_2(") and f.endswith("= 3") for f in irrep.known_latex)


def test_refused_lie_result_lists_nothing(ctx: ToolContext) -> None:
    out = execute("lie_algebra", {"action": "irrep", "algebra": "su(3)", "irreps": ["15"]}, ctx)
    assert out.status != "ok" and out.known_latex == [] and out.quoted_latex == []
