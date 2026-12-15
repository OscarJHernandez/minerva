"""Exercise quantum_operators through the same validated agent-tool entry point as chat."""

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
    assert GROUP_TOOLS["quantum"] == ("quantum_operators", "quantum_perturbation", "wkb")
    for text in (
        "commutator [x, p]",
        "Clebsch-Gordan coefficients of two spins",
        "the spin-1/2 pauli matrices",
        "ladder operator matrix element",
    ):
        assert re.search(GROUP_KEYWORDS["quantum"], text, re.IGNORECASE), text
    assert not re.search(GROUP_KEYWORDS["quantum"], "roll two dice", re.IGNORECASE)
    required = TOOLS["quantum_operators"].schema()["function"]["parameters"]["required"]
    assert required == ["action"]


def test_canonical_commutator_is_exact(ctx: ToolContext) -> None:
    out = execute(
        "quantum_operators",
        {"action": "commutator", "relation": "canonical", "first": "x", "second": "p"},
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "symbolic_zero"
    assert "i" in out.card.data["rows"][0]["latex"]


def test_ladder_element_is_numerical_evidence(ctx: ToolContext) -> None:
    out = execute(
        "quantum_operators",
        {
            "action": "ladder",
            "quantity": "matrix_element",
            "expression": "a^\\dagger",
            "n": "3",
            "m": "4",
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.check != "symbolic_zero"


def test_clebsch_gordan_value(ctx: ToolContext) -> None:
    out = execute(
        "quantum_operators",
        {
            "action": "clebsch_gordan",
            "j1": "1/2",
            "j2": "1/2",
            "total_j": "1",
            "total_m": "0",
            "m1": "1/2",
            "m2": "-1/2",
        },
        ctx,
    )
    assert out.status == "ok"
    assert "\\frac{\\sqrt{2}}{2}" in out.card.data["rows"][0]["latex"]


def test_refusals_carry_a_reason(ctx: ToolContext) -> None:
    triangle = execute(
        "quantum_operators",
        {"action": "clebsch_gordan", "j1": "1", "j2": "1", "total_j": "3"},
        ctx,
    )
    assert triangle.status in {
        "unsupported",
        "conditions_not_satisfied",
        "parse_error",
        "not_verified",
    }
    assert triangle.evidence is None or not triangle.evidence.accepted
    big = execute("quantum_operators", {"action": "angular_momentum", "j": "9"}, ctx)
    assert big.status == "resource_limit"
    no_relation = execute(
        "quantum_operators", {"action": "commutator", "first": "x", "second": "p"}, ctx
    )
    assert no_relation.status != "ok"
