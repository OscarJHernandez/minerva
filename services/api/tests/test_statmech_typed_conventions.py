"""Conventions the user types in words: closed phrases, the user's messages only, the card wins."""

from dataclasses import replace

import pytest
from minerva_api.agent.statmech_conventions import read_conventions
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from .test_statmech_chat import CLASSICAL, TWO_LEVEL


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Use a phase-space cell of h.", "h"),
        ("Take the phase space cell size $h^3$.", "h**3"),
        ("Please divide the phase-space integral by h^{3}.", "h**3"),
        ("Measure the phase-space volume in units of $2\\pi\\hbar$.", "2*pi*hbar"),
        ("phase-space cell = ħ", "hbar"),
    ],
)
def test_cell_phrases(text: str, value: str) -> None:
    got = read_conventions([text])
    assert got["phase_space_cell"] == value
    assert got["sources"]["phase_space_cell"]


@pytest.mark.parametrize(
    "text",
    [
        "The cell is whatever you like.",
        "Divide by h^{3N}.",  # per copy or in total: not read
        "Do not use a phase-space cell of h.",
        "phase-space cell of 2",
        "Let h be Planck's constant.",
    ],
)
def test_cell_not_read(text: str) -> None:
    assert "phase_space_cell" not in read_conventions([text])


def test_cell_contradiction_is_not_read() -> None:
    assert "phase_space_cell" not in read_conventions(
        ["phase-space cell h", "Actually use a phase-space cell of h^3."]
    )


@pytest.mark.parametrize(
    "text",
    [
        "The copies are indistinguishable.",
        "Treat them as identical particles.",
        "Include the Gibbs factor.",
        "Divide the partition function by N!.",
    ],
)
def test_indistinguishable(text: str) -> None:
    assert read_conventions([text])["identical"] is True


@pytest.mark.parametrize(
    "text", ["The copies are distinguishable.", "Consider distinguishable particles."]
)
def test_distinguishable(text: str) -> None:
    assert read_conventions([text])["identical"] is False


@pytest.mark.parametrize(
    "text",
    ["The copies are not indistinguishable.", "The particles aren't distinguishable."],
)
def test_negations_are_refused_as_ambiguous(text: str) -> None:
    assert "identical" not in read_conventions([text])


def test_contradiction_and_nothing() -> None:
    both = read_conventions(
        ["The copies are indistinguishable.", "The copies are distinguishable."]
    )
    assert "identical" not in both
    assert read_conventions(None) == {}
    assert read_conventions(["Compute the heat capacity."]) == {}


def test_end_to_end_user_words_replace_the_question(ctx: ToolContext) -> None:
    asked = execute("statistical_mechanics", CLASSICAL, ctx)
    assert asked.card.data["result"]["reason"] == "convention_unconfirmed"
    said = replace(ctx, user_messages=["Use a phase-space cell of h for the oscillator."])
    out = execute("statistical_mechanics", CLASSICAL, said)
    assert out.status == "ok"
    assert out.card.data["typed_conventions"]["phase_space_cell"].startswith("Use a phase-space")
    assert any("read from your message" in n for n in out.card.data["result"]["notes"])
    assert "read from your message" in out.for_model


def test_end_to_end_copies(ctx: ToolContext) -> None:
    body = {**TWO_LEVEL, "copies_count": "3"}
    said = replace(ctx, user_messages=["Assume the copies are distinguishable."])
    out = execute("statistical_mechanics", body, said)
    assert out.status == "ok"
    assert out.card.data["answers"]["identical"] is False


def test_the_card_wins(ctx: ToolContext) -> None:
    body = {**TWO_LEVEL, "copies_count": "3"}
    both = replace(
        ctx,
        user_messages=["The copies are indistinguishable."],
        statmech_answers={"identical": False},
    )
    out = execute("statistical_mechanics", body, both)
    assert out.card.data["answers"]["identical"] is False
    assert out.card.data["typed_conventions"] == {}
    assert "read from your message" not in out.for_model


def test_a_convention_the_system_does_not_use_is_not_attached(ctx: ToolContext) -> None:
    said = replace(ctx, user_messages=["The copies are indistinguishable."])
    out = execute("statistical_mechanics", TWO_LEVEL, said)
    assert out.card.data["typed_conventions"] == {}
