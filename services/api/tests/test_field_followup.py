from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from minerva_api.agent import loop
from minerva_api.agent.evaluation.cases import NO_TOOL, EvalCase
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.field_followup import earlier_field_card
from minerva_api.agent.llm import Chunk
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_knowledge import KnowledgeBase

_ASK = "Restate the displaced radial law from the card and derive its consequence."
_RADIAL = {"label": "heat_kernel_displaced_radial_density", "latex": "f(R)", "condition": "R > 0"}
_GENERAL = {"label": "heat_kernel_mean_square_displacement", "latex": "6 D t"}


def _previous() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    blocks = [
        {
            "kind": "card",
            "card": {
                "id": "previous",
                "tool": "stochastic_process",
                "type": "field_tool",
                "title": "Stochastic process",
                "data": {
                    "status": "ok",
                    "message": "Exact heat kernel",
                    "rows": [_GENERAL, _RADIAL],
                    "conditions": ["D > 0"],
                    "checks": [{"name": "angular_integral", "passed": True}],
                },
            },
        }
    ]
    trace = [
        {
            "id": "previous",
            "name": "stochastic_process",
            "status": "ok",
            "repeated": False,
            "arguments": {},
            "for_model": "Exact heat kernel",
        }
    ]
    return blocks, trace


def test_recovery_requires_reference_matching_row_and_successful_trace() -> None:
    blocks, trace = _previous()
    assert earlier_field_card("What is the displaced radial law?", blocks, trace) is None
    assert earlier_field_card("Explain the density on the card.", blocks, trace) is None
    assert earlier_field_card(_ASK, blocks, []) is None
    assert earlier_field_card(_ASK, blocks, [{**trace[0], "status": "unsupported"}]) is None
    selected = earlier_field_card(_ASK, blocks, trace)
    assert selected is not None
    assert selected.data["rows"] == [_RADIAL]
    assert selected.data["conditions"] == ["D > 0"]
    full = earlier_field_card("Show me the previous card.", blocks, trace)
    assert full is not None
    assert [row["label"] for row in full.data["rows"]] == [_GENERAL["label"], _RADIAL["label"]]


def test_timeout_redisplays_only_earlier_rows_with_no_new_trace(monkeypatch) -> None:
    blocks, trace = _previous()
    stored = [
        SimpleNamespace(role="user", content={"text": "Compute the isotropic heat kernel."}),
        SimpleNamespace(role="assistant", content={"blocks": blocks, "trace": trace, "text": ""}),
    ]

    class SlowModel:
        name = "fixture"
        provider = "scripted"

        async def chat(self, messages, tools):
            if tools:
                await asyncio.sleep(10)
            yield Chunk(text=r"$p = 1$")

    monkeypatch.setattr(loop, "MIN_WRAP_UP_SECONDS", 0.001)
    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load())
    case = EvalCase(
        id="fixture", category="symbolic", prompt=_ASK, expected_tool=NO_TOOL, source="fixture"
    )
    obs = asyncio.run(observe(SlowModel(), case, ctx, AgentLimits(max_seconds=0.07), stored=stored))
    assert obs.final is not None, obs.error
    assert obs.final["stop_reason"] == "time_limit"
    assert obs.final["trace"] == []
    assert obs.final["debug"]["closing"] == "server_summary"
    assert "follow-up calculation remains open" in obs.final["text"]
    assert "p = 1" not in obs.final["text"]
    cards = [block["card"] for block in obs.final["blocks"] if block["kind"] == "card"]
    assert len(cards) == 1
    assert cards[0]["id"] != "previous"
    assert cards[0]["data"]["rows"] == [_RADIAL]
    assert cards[0]["data"]["conditions"] == ["D > 0"]


def test_explicit_restatement_redisplays_full_card_without_model() -> None:
    blocks, trace = _previous()
    stored = [
        SimpleNamespace(role="user", content={"text": "Compute the isotropic heat kernel."}),
        SimpleNamespace(role="assistant", content={"blocks": blocks, "trace": trace, "text": ""}),
    ]

    class UnexpectedModel:
        name = "fixture"
        provider = "scripted"

        def chat(self, messages, tools):
            raise AssertionError("restating a stored card requires no model")

    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load())
    case = EvalCase(
        id="fixture",
        category="symbolic",
        prompt="Show the previous card.",
        expected_tool=NO_TOOL,
        source="fixture",
    )
    obs = asyncio.run(observe(UnexpectedModel(), case, ctx, AgentLimits(), stored=stored))
    assert obs.final is not None, obs.error
    assert obs.final["stop_reason"] == "completed"
    assert obs.final["trace"] == []
    assert obs.final["debug"]["llm_calls"] == []
    cards = [block["card"] for block in obs.final["blocks"] if block["kind"] == "card"]
    assert len(cards) == 1
    assert [row["label"] for row in cards[0]["data"]["rows"]] == [
        _GENERAL["label"],
        _RADIAL["label"],
    ]


def test_stopped_restatement_keeps_arrived_card_without_new_trace(authed) -> None:
    import uuid

    from minerva_api.agent.events import Card
    from minerva_api.agent.loop import TurnInfo, run_agent
    from minerva_api.routers_chat import _store_stopped

    from .conftest import begin_turn

    blocks, trace = _previous()
    text = "Show the previous card."
    selected = earlier_field_card(text, blocks, trace)
    assert selected is not None
    ctx = ToolContext(engine=Engine(), kb=KnowledgeBase.load(), earlier_field_card=selected)
    info = TurnInfo()

    async def leave_after_card() -> Card:
        model = SimpleNamespace(name="fixture", provider="scripted")
        stream = run_agent(model, [{"role": "user", "content": text}], ctx, info=info)
        try:
            event = await anext(stream)
            assert event["event"] == "card"
            assert info.snapshot.debug is not None
            return Card.model_validate(event["data"])
        finally:
            await stream.aclose()

    card = asyncio.run(leave_after_card())
    cid = authed.post("/v1/chat/conversations", json={}).json()["id"]
    _store_stopped(
        authed.app.state.session_factory,
        uuid.UUID(cid),
        [card],
        snapshot=info.snapshot,
        trace_id=begin_turn(authed, cid),
    )
    content = authed.get(f"/v1/chat/conversations/{cid}").json()["messages"][0]["content"]
    assert content["stop_reason"] == "stopped"
    assert content["trace"] == []
    assert content["blocks"][0]["card"]["data"]["rows"] == card.data["rows"]
