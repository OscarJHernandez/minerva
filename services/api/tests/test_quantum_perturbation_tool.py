"""Exercise quantum_perturbation through the same validated agent-tool entry point as chat."""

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
    assert "quantum_perturbation" in GROUP_TOOLS["quantum"]
    for text in (
        "second-order energy of the anharmonic oscillator",
        "degenerate perturbation theory",
        "the Stark effect",
        "Zeeman splitting",
        "Fermi golden rule",
        "transition probability",
        "first-order correction",
        "third order wavefunction",
        "delta function perturbation",
    ):
        assert re.search(GROUP_KEYWORDS["quantum"], text, re.IGNORECASE), text
    required = TOOLS["quantum_perturbation"].schema()["function"]["parameters"]["required"]
    assert required == ["action", "basis"]


def test_anharmonic_ground_state(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        {
            "action": "nondegenerate",
            "basis": "oscillator",
            "scalars": ["m", "omega", "g"],
            "level": 0,
            "mass": "m",
            "omega": "omega",
            "potential": "g*x^4",
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check != "symbolic_zero"
    text = str(out.card.data)
    assert "21" in text


def test_degenerate_level_is_refused_by_nondegenerate_action(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        {
            "action": "nondegenerate",
            "basis": "matrix",
            "scalars": ["g"],
            "level": 1,
            "h0": [["1", "0"], ["0", "1"]],
            "v": [["0", "g"], ["g", "0"]],
        },
        ctx,
    )
    assert out.status != "ok"
    assert "degenerate" in str(out.card.data)


def test_degenerate_splitting(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        {
            "action": "degenerate",
            "basis": "matrix",
            "scalars": ["g"],
            "level": 1,
            "h0": [["1", "0"], ["0", "1"]],
            "v": [["0", "g"], ["g", "0"]],
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted


def test_delta_well_third_order(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        dict(
            action="nondegenerate",
            basis="square_well",
            mass="1",
            width="1",
            level=1,
            order=3,
            delta_position="1/2",
            delta_strength="-1",
        ),
        ctx,
    )
    assert out.status == "ok"
    assert out.evidence is not None and out.evidence.accepted
    assert "c_{j}^{(3)}" in out.for_model
    assert "derivative-jump" in out.for_model


def test_well_state_arrays_stay_in_card(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        dict(
            action="nondegenerate",
            basis="square_well",
            mass="1",
            width="1",
            level=1,
            order=3,
            values={"hbar": "1"},
            potential="x",
        ),
        ctx,
    )
    assert out.status == "ok"
    assert "c^{(3)}_{141:150}" in str(out.card.data)
    assert "c^{(3)}_{141:150}" not in out.for_model
    assert "Selected state coefficients, order 3" in out.for_model


def test_expansion_parameter_retry_does_not_invent_a_coupling(ctx: ToolContext) -> None:
    out = execute(
        "quantum_perturbation",
        dict(
            action="nondegenerate",
            basis="square_well",
            mass="1",
            width="1",
            level=1,
            order=3,
            potential="lambda*x",
            scalars=["lambda"],
        ),
        ctx,
    )
    assert out.status == "parse_error" and not out.card.data["rows"]
    assert "If lambda is the expansion parameter" in out.for_model
    assert "Keep all physical coefficients" in out.for_model
