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


@pytest.mark.parametrize(
    "text",
    [
        "Derive two-pion exchange in momentum space.",
        "Derive 2-pion exchange through NNLO in coordinate space.",
        "Derive 2-pion exchange at LO.",
        "Derive the OPE in position space.",
        "Derive the one-pion exchange force with a Gaussian regulator.",
        "Derive the NNLO two-pion exchange force.",
        "Derive the NLO two-pion exchange at NNLO.",
        "Derive the one-pion exchange and the two-pion exchange potentials.",
        "Derive the one-pion exchange potential for the deuteron binding energy.",
    ],
)
def test_unbounded_pion_prompts_remain_open(text):
    from minerva_api.agent.routing import static_pion_exchange

    assert static_pion_exchange(text) is None


@pytest.mark.parametrize(
    ("text", "order", "position"),
    [
        ("Derive the one-pion exchange potential in momentum space.", None, False),
        ("Derive the 1-pion exchange force from the chiral Lagrangian.", None, True),
        ("Derive NLO two-pion exchange in momentum space.", "NLO", False),
        ("Derive 2-pion exchange at NLO in coordinate space.", "NLO", True),
        ("Derive the NNLO two-pion exchange in momentum space.", "NNLO", False),
        ("Derive the NNLO two-pion exchange in both momentum and coordinate space.", "NNLO", True),
    ],
)
def test_exchange_requests_close_from_checked_cards(ctx, text, order, position):
    import asyncio

    from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
    from minerva_api.agent.replay import ReplayLLM
    from minerva_api.agent.routing import RouteContext, static_pion_exchange

    route = static_pion_exchange(text)
    assert route and route.arguments.get("order") == order
    assert bool(route.arguments.get("coordinate_space")) is position
    assert static_pion_exchange(text, RouteContext(user_messages=["use a regulator", text])) is None

    async def events():
        return [
            e
            async for e in run_agent(
                ReplayLLM([]),
                [{"role": "user", "content": text}],
                ctx,
                AgentLimits(max_seconds=90),
                info=TurnInfo(routing=True),
            )
        ]

    final = next(e["data"] for e in asyncio.run(events()) if e["event"] == "message")
    assert final["stop_reason"] == "completed"
    assert final["debug"]["closing"] == "server_summary"
    assert len(final["trace"]) == 1
    step = final["trace"][0]
    assert step["routed"] and step["name"] == "nuclear_forces" and step["status"] == "ok"
    assert step["evidence"]["accepted"]
    assert (
        bool(
            "coordinate space," in step["for_model"]
            or "one-pion exchange, coordinate space" in step["for_model"]
        )
        is position
    )
