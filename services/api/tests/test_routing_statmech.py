"""Checked canonical rows can close only the complete bounded request."""

import copy

import pytest
from minerva_api.agent.events import Card
from minerva_api.agent.replay import ReplayLLM, say
from minerva_api.agent.routing import RouteContext, plan_route
from minerva_api.agent.statmech_route import bounded_statmech_close
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

QUESTION = (
    "Consider a two-level system with inverse temperature beta. "
    "The ground level has energy 1 with degeneracy 2, and the excited level has energy 3 with degeneracy 5. "
    "In the canonical ensemble, compute the partition function and the probability of occupying the "
    "excited level with the statistical mechanics tool. Stop after these two results."
)
TABLE = (
    "Canonical ensemble at inverse temperature beta. Energies: [3, 1, 6]; "
    "degeneracies: [5, 2, 1]. Only report the partition function and the probability of each level."
)


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


@pytest.mark.parametrize(
    "query",
    [
        QUESTION.replace("Stop after these two results.", ""),
        QUESTION + " Also derive the low-temperature limit.",
        QUESTION.replace("canonical", "microcanonical"),
        QUESTION.replace("degeneracy 5", "degeneracy 5 or 6"),
        QUESTION.replace("energy 3", "energy 1/0"),
        QUESTION.replace("energy 3", "energy 0"),
        QUESTION.replace("inverse temperature beta", "temperature T"),
        QUESTION.replace("The ground level", "If the ground level"),
        QUESTION.replace("energy 3", "energy 3 eV"),
        QUESTION.replace("energy 3", "energy 3 for each of five copies"),
        TABLE.replace("[3, 1, 6]", "[3, 1, 3]"),
        TABLE.replace("[3, 1, 6]", "[3, 1]"),
        TABLE.replace("temperature beta", "temperature beta=2"),
        TABLE.replace("Only report", "Report"),
    ],
)
def test_other_requests_remain_with_the_model(query: str) -> None:
    assert plan_route(query) is None


def test_a_different_spectrum_cannot_close_a_request(ctx: ToolContext) -> None:
    route = plan_route(QUESTION)
    assert route is not None
    assert route.reason == "bounded_canonical_levels"
    assert (
        plan_route(QUESTION, RouteContext(user_messages=("Use a different energy.", QUESTION)))
        is None
    )
    accepted = execute(route.tool, route.arguments, ctx)
    assert accepted.status == "ok"
    assert "degeneracy $5$" in bounded_statmech_close(accepted.card, QUESTION)
    assert "Level 2, energy $3$, degeneracy $5$" in accepted.for_model
    wrong = copy.deepcopy(route.arguments)
    wrong["system"] = {
        "kind": "levels",
        "levels": [{"energy": "1", "degeneracy": "2"}, {"energy": "3", "degeneracy": "4"}],
    }
    out = execute(route.tool, wrong, ctx)
    assert out.status == "ok" and not bounded_statmech_close(out.card, QUESTION)
    unverified = Card.model_validate(accepted.card.model_dump())
    unverified.data["result"]["verification"]["passed"] = False
    assert not bounded_statmech_close(unverified, QUESTION)


def test_tabulated_spectrum_uses_every_level_in_supplied_order(ctx: ToolContext) -> None:
    route = plan_route(TABLE)
    assert route is not None
    result = execute(route.tool, route.arguments, ctx)
    reply = bounded_statmech_close(result.card, TABLE)
    assert "Probability of level 1**" in reply and "for energy $3$ and degeneracy $5$" in reply
    assert "Probability of level 2**" in reply and "for energy $1$ and degeneracy $2$" in reply
    assert "Probability of level 3**" in reply and "for energy $6$ and degeneracy $1$" in reply


def test_scoped_chat_stores_only_the_checked_result(ctx: ToolContext) -> None:
    import asyncio

    from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent

    llm = ReplayLLM([say("The high-temperature probability tends to one.")])

    async def collect():
        return [
            event
            async for event in run_agent(
                llm,
                [{"role": "user", "content": QUESTION}],
                ctx,
                AgentLimits(),
                info=TurnInfo(routing=True),
            )
        ]

    events = asyncio.run(collect())
    streamed = "".join(event["data"]["delta"] for event in events if event["event"] == "text")
    final = next(event["data"] for event in events if event["event"] == "message")
    assert not llm.seen and final["stop_reason"] == "completed"
    assert final["debug"]["closing"] == "server_summary"
    assert final["text"] == streamed
    assert "degeneracy $5$" in streamed and "high-temperature" not in streamed
    assert "Probability of the ground" not in streamed
    (step,) = final["trace"]
    assert step["routed"] and step["evidence"]["accepted"]


def test_model_cannot_change_degeneracy_before_verification(ctx: ToolContext) -> None:
    from minerva_api.agent.loop import TurnInfo
    from minerva_api.agent.replay import call

    from .test_agent_reliability import final, play

    wrong = plan_route(QUESTION.replace("degeneracy 5", "degeneracy 4"))
    assert wrong is not None
    llm = ReplayLLM([call(wrong.tool, wrong.arguments), say("Please confirm the spectrum.")])
    msg = final(play(llm, ctx, QUESTION, info=TurnInfo(routing=False)))
    (step,) = msg["trace"]
    assert step["status"] == "error" and not step["evidence"]["accepted"]
    assert "degeneracies" in step["for_model"]
