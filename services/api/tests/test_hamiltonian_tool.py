"""Exercise hamiltonian_mechanics through the same validated agent-tool entry point as chat."""

import re

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

OSC = r"\frac{p^2}{2 m} + \frac{k x^2}{2}"
BASE = {"coordinates": ["x"], "momenta": ["p"]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_group_is_discoverable() -> None:
    # its own group (like routh_reduce), so the mechanics group sends the model what it did before
    assert GROUP_TOOLS["hamiltonian"] == ("hamiltonian_mechanics",)
    assert "hamiltonian_mechanics" not in GROUP_TOOLS["mechanics"]
    for text in (
        "compute the Poisson bracket of L_x and L_y",
        "is this a canonical transformation",
        "find the generating function",
        "action-angle variables for the oscillator",
        "write down Hamilton's equations",
        "do the Legendre transform",
    ):
        assert re.search(GROUP_KEYWORDS["hamiltonian"], text, re.IGNORECASE), text
    required = TOOLS["hamiltonian_mechanics"].schema()["function"]["parameters"]["required"]
    assert set(required) == {"action", "coordinates", "momenta"}


def test_exact_canonical_check_is_symbolic_zero_evidence(ctx: ToolContext) -> None:
    out = execute(
        "hamiltonian_mechanics",
        {
            **BASE,
            "action": "canonical_check",
            "new_coordinates_map": ["p"],
            "new_momenta_map": ["-x"],
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "symbolic_zero"
    assert "Jacobian M^T J M check uses finite differences" in out.for_model
    assert "sample points only" in out.for_model


def test_action_angle_is_numerical_evidence_never_proved(ctx: ToolContext) -> None:
    out = execute(
        "hamiltonian_mechanics",
        {
            **BASE,
            "action": "action_angle",
            "hamiltonian": OSC,
            "energy": "E",
            "values": {"m": "1", "k": "4", "E": "3"},
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.evidence is not None and out.evidence.check != "symbolic_zero"
    assert "numerical" in out.for_model.lower()


def test_non_canonical_map_is_not_accepted_as_exact(ctx: ToolContext) -> None:
    out = execute(
        "hamiltonian_mechanics",
        {
            **BASE,
            "action": "canonical_check",
            "new_coordinates_map": ["x"],
            "new_momenta_map": ["2 p"],
        },
        ctx,
    )
    assert out.evidence is None or out.evidence.check != "symbolic_zero"
    assert "[symbolic zero]" not in out.for_model


def test_singular_legendre_reports_the_reason(ctx: ToolContext) -> None:
    out = execute(
        "hamiltonian_mechanics",
        {
            **BASE,
            "action": "legendre",
            "direction": "lagrangian_to_hamiltonian",
            "lagrangian": r"m x \dot{x}",
        },
        ctx,
    )
    assert out.status == "unsupported"
    assert "singular_legendre" in out.for_model
