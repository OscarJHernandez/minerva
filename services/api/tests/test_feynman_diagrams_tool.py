"""The Feynman diagram tool through the chat entry point."""

import re

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

BASE = {
    "fields": {"phi": "real_scalar"},
    "couplings": ["lambda"],
    "interaction": [r"-\frac{\lambda}{4!}\phi^4"],
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def test_discoverable_in_existing_group() -> None:
    assert "feynman_diagrams" in GROUP_TOOLS["quantum_fields"]
    assert re.search(GROUP_KEYWORDS["quantum_fields"], "what are the feynman rules")
    assert "feynman_diagrams" in TOOLS


def test_tool_lists_tree_vertex(ctx: ToolContext) -> None:
    out = execute(
        "feynman_diagrams",
        BASE
        | {
            "action": "diagrams",
            "external": ["phi"] * 4,
            "order": {"lambda": 1},
            "select": "connected",
            "amputated": True,
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.known_latex == []
    assert "contact vertex" in out.for_model and r"- \mathrm{i} \lambda" in out.for_model


def test_missing_choices_are_refused(ctx: ToolContext) -> None:
    out = execute("feynman_diagrams", BASE | {"action": "diagrams"}, ctx)
    assert out.status == "parse_error"
