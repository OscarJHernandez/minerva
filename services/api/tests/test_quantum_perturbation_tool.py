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
        "fourth-order perturbation theory",
        "4th order energy",
        "wavefunction correction",
        "the correction to the wavefunction",
        "Rayleigh-Schrödinger series",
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


QUARTIC = {
    "basis": "oscillator",
    "mass": "1",
    "omega": "1",
    "values": {"hbar": "1"},
    "potential": "x^4",
    "level": 0,
}


def test_fourth_order_energy_and_its_terms(ctx: ToolContext) -> None:
    series = execute(
        "quantum_perturbation", {"action": "nondegenerate", "order": 4, **QUARTIC}, ctx
    )
    assert series.status == "ok" and "30885" in series.for_model
    assert any("30885" in latex for latex in series.known_latex)
    terms = execute("quantum_perturbation", {"action": "terms", "order": 4, **QUARTIC}, ctx)
    assert terms.status == "ok" and "normalization term" in terms.for_model


@pytest.mark.parametrize(
    ("claim", "verdict"),
    [("-30885/128", "confirmed"), ("30885/128", "differs"), ("-241.28", "differs")],
)
def test_a_claimed_coefficient_gets_a_verdict_only(
    ctx: ToolContext, claim: str, verdict: str
) -> None:
    out = execute(
        "quantum_perturbation",
        {"action": "nondegenerate", "claims": {"E4": claim}, **QUARTIC},
        ctx,
    )
    assert out.status == "ok" and out.card.data["claim_verdict"] == verdict
    if verdict == "differs":
        shown = out.for_model + str(out.card.data) + str(out.known_latex)
        assert "-30885" not in shown and "- \\frac{30885" not in shown and "241.289" not in shown


def test_a_level_split_at_second_order(ctx: ToolContext) -> None:
    states = [1, -1, 0, 2, -2]
    out = execute(
        "quantum_perturbation",
        {
            "action": "degenerate",
            "basis": "matrix",
            "level": 1,
            "order": 2,
            "h0": [[str(a * a) if a == b else "0" for b in states] for a in states],
            "v": [["1/2" if abs(a - b) == 1 else "0" for b in states] for a in states],
        },
        ctx,
    )
    assert out.status == "ok"
    assert "\\frac{5}{12}" in out.for_model and "\\frac{1}{12}" in out.for_model
