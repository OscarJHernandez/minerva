"""The nuclear-forces tool through the chat entry point."""

import pytest
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


def test_discoverable_in_the_qft_group() -> None:
    assert "nuclear_forces" in GROUP_TOOLS["qft"]
    # QA 2026-12-16: keywords are matched against the LOWERED message, so an upper-case pattern never fired
    texts = (
        "derive the two-pion exchange potential",
        "the OPE and TPE potentials",
        r"Is $(\sigma_1\cdot q)(\sigma_2\cdot q) = S_{12}(\hat q)$?",
        "the NN potential",
    )
    for text in texts:
        assert "qft" in groups_in_text(text), text
    assert "nuclear_forces" in TOOLS


def test_a_proved_identity_is_known_latex(ctx: ToolContext) -> None:
    identity = r"(\tau_1\cdot\tau_2)^2 = 3 - 2\,\tau_1\cdot\tau_2"
    out = execute("nuclear_forces", {"action": "spin_isospin", "identity": identity}, ctx)
    assert out.status == "ok"
    assert out.card.data["verification"] == {"symbolic_zero": True}
    assert any("3 - 2" in k for k in out.known_latex)


def test_a_false_identity_is_never_known_latex(ctx: ToolContext) -> None:
    identity = r"(\tau_1\cdot\tau_2)^2 = 3 + 2\,\tau_1\cdot\tau_2"
    out = execute("nuclear_forces", {"action": "spin_isospin", "identity": identity}, ctx)
    assert out.status == "ok"
    assert "does NOT hold" in out.for_model
    assert out.known_latex == []


def test_one_pion_exchange_rows_are_checked(ctx: ToolContext) -> None:
    out = execute("nuclear_forces", {"action": "one_pion_exchange"}, ctx)
    assert out.status == "ok"
    assert out.card.data["verification"] == {"symbolic_zero": False}
    assert out.known_latex
    assert "did not pass" not in out.for_model


def test_missing_order_is_a_typed_refusal(ctx: ToolContext) -> None:
    out = execute("nuclear_forces", {"action": "two_pion_exchange"}, ctx)
    assert out.status == "parse_error"
    assert "missing_argument" in out.for_model
