"""Exercise the wkb tool through the same validated agent-tool entry point as chat."""

import re

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_group_is_discoverable() -> None:
    assert "wkb" in GROUP_TOOLS["quantum"]
    for text in (
        "use the WKB approximation",
        "semiclassical energy levels",
        "Bohr-Sommerfeld quantization condition",
        "the tunneling probability through the barrier",
        "Gamow factor for alpha decay",
        "find the turning points",
    ):
        assert re.search(GROUP_KEYWORDS["quantum"], text, re.IGNORECASE), text
    required = TOOLS["wkb"].schema()["function"]["parameters"]["required"]
    assert required == ["action", "potential"]


def test_oscillator_levels_are_numerically_checked(ctx: ToolContext) -> None:
    out = execute(
        "wkb",
        {
            "action": "quantization",
            "potential": "x^2/2",
            "mass": "1",
            "hbar": "1",
            "hard_walls": 0,
            "levels": [0, 1],
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "numeric"


def test_wavefunction_residual_is_a_symbolic_zero(ctx: ToolContext) -> None:
    out = execute(
        "wkb",
        {
            "action": "wavefunction",
            "potential": "m*omega^2*x^2/2",
            "symbols": ["m", "omega", "En"],
            "mass": "m",
            "hbar": "hbar",
            "energy": "En",
            "region": "allowed",
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.check == "symbolic_zero"


def test_missing_hard_walls_is_a_question_not_a_default(ctx: ToolContext) -> None:
    out = execute(
        "wkb",
        {"action": "quantization", "potential": "x^2/2", "mass": "1", "hbar": "1", "levels": [0]},
        ctx,
    )
    assert out.status != "ok"
