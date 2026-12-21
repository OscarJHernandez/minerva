"""Only a self-contained, engine-checked decay request gets a direct close."""

import asyncio

import pytest
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
from minerva_api.agent.replay import ReplayLLM, say
from minerva_api.agent.routing import RouteContext, plan_route
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

MAXIMA = (
    "In c=1 units, a two-body decay has parent rest mass 10 GeV and lab momentum 0 GeV. "
    "Both daughters have mass 3 GeV. Find the maximum transverse and longitudinal lab momenta. "
    "Which angles give these in the parent rest frame?"
)
REVERSAL = (
    "Use c=1. A parent of mass 5 GeV and lab momentum 8/3 GeV along +z decays into daughters "
    "with masses 3 GeV and 0 GeV. For the first daughter emitted directly opposite the boost "
    "in the parent rest frame, what is the sign of its longitudinal momentum and which way will "
    "it travel in the lab?"
)


def test_scopes_and_selected_daughter() -> None:
    maxima = plan_route(MAXIMA)
    assert maxima is not None
    assert maxima.reason == "two_body_decay"
    assert maxima.arguments["decay_outputs"] == ["transverse_max", "longitudinal_max"]

    reversal = plan_route(REVERSAL)
    assert reversal is not None
    assert reversal.arguments == {
        "action": "two_body_decay",
        "values": {
            "parent_mass": "5",
            "daughter_mass": "3",
            "other_mass": "0",
            "parent_momentum": "8/3",
        },
        "decay_outputs": ["longitudinal_min"],
    }
    assert plan_route(MAXIMA, RouteContext(user_messages=("Use a different axis.", MAXIMA))) is None


@pytest.mark.parametrize(
    "text",
    [
        MAXIMA.replace("10 GeV", "10 MeV"),
        MAXIMA.replace("10 GeV", "10 kg"),
        MAXIMA.replace("10 GeV", "10.0.0 GeV"),
        MAXIMA.replace("0 GeV", "8/00 GeV"),
        MAXIMA.replace("c=1", "c=10"),
        MAXIMA.replace("Both daughters have mass 3 GeV.", ""),
        MAXIMA + " Does it travel forward in the lab?",
        MAXIMA + " Find the lifetime.",
        MAXIMA.replace("a two-body", "if a two-body"),
        REVERSAL.replace("For the first daughter", "For a daughter"),
        REVERSAL.replace("along +z", "along -z"),
        MAXIMA.replace(
            "maximum transverse and longitudinal lab momenta",
            "minimum longitudinal lab momentum magnitude",
        ),
    ],
)
def test_incomplete_or_conflicting_requests_do_not_close(text: str) -> None:
    assert plan_route(text) is None


@pytest.mark.parametrize(
    ("text", "expected", "omitted", "keys"),
    [
        (
            MAXIMA,
            ["is $4$ GeV", "angle of 0 degrees", "angle of 90 degrees"],
            "minimum signed longitudinal",
            {"transverse_max", "longitudinal_max"},
        ),
        (
            REVERSAL,
            ["is $0$ GeV", "daughter is at rest in the lab", "angle of 180 degrees"],
            "maximum signed longitudinal",
            {"longitudinal_min"},
        ),
    ],
)
def test_decay_close_is_streamed_and_stored_without_a_model_wrap_up(
    text: str, expected: list[str], omitted: str, keys: set[str]
) -> None:
    llm = ReplayLLM([say("The daughter must be moving opposite the signed momentum.")])
    context = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())

    async def collect():
        return [
            event
            async for event in run_agent(
                llm,
                [{"role": "user", "content": text}],
                context,
                AgentLimits(),
                info=TurnInfo(routing=True),
            )
        ]

    events = asyncio.run(collect())
    streamed = "".join(event["data"]["delta"] for event in events if event["event"] == "text")
    final = next(event["data"] for event in events if event["event"] == "message")
    card = next(event["data"] for event in events if event["event"] == "card")
    assert llm.seen == []
    assert final["stop_reason"] == "completed" and final["debug"]["closing"] == "server_summary"
    assert all(phrase in streamed and phrase in final["text"] for phrase in expected)
    assert "must be moving" not in str(events) and omitted not in streamed
    assert keys == {
        row["key"]
        for row in card["data"]["result"]["values"]
        if row["key"].endswith(("_min", "_max"))
    }
    (step,) = final["trace"]
    assert step["routed"] and step["status"] == "ok" and step["evidence"]["accepted"]


def test_si_prefix_and_frame_are_part_of_the_question() -> None:
    text = MAXIMA.replace("GeV", "MeV")
    assert plan_route(text.replace("3 MeV", "3 meV")) is None
    assert plan_route(text.replace("MeV", "meV")) is not None
    assert plan_route(REVERSAL.replace("parent rest frame", "lab frame")) is None


@pytest.mark.parametrize(
    ("constraint", "expected"),
    [
        ("directly opposite the boost", "parent rest frame or in the lab"),
        ("directly opposite the boost in the parent rest frame", "3.590169"),
    ],
)
def test_backward_energy_never_returns_forward_endpoint(constraint, expected):
    from .test_agent_reliability import final, play

    text = (
        "In c=1 units, a two-body decay has parent rest mass 10 MeV and lab momentum 5 MeV. "
        f"Both daughters have mass 3 MeV. Find the maximum lab energy for a daughter emitted {constraint}."
    )
    llm = ReplayLLM([say("The maximum is 7.590169 MeV.")])
    ctx = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    events = play(llm, ctx, text, limits=AgentLimits(), info=TurnInfo(routing=True))
    stream = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    assert expected in stream and "7.590169" not in stream
    assert stream == final(events)["text"] and not llm.seen


def test_model_cannot_swap_daughter_masses() -> None:
    from minerva_api.agent.replay import call

    from .test_agent_reliability import final, play

    ctx_for_decay = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    wrong = plan_route(REVERSAL.replace("first daughter", "second daughter"))
    assert wrong is not None
    llm = ReplayLLM([call(wrong.tool, wrong.arguments), say("Please confirm which daughter.")])
    msg = final(play(llm, ctx_for_decay, REVERSAL, info=TurnInfo(routing=False)))
    (step,) = msg["trace"]
    assert step["status"] == "error" and not step["evidence"]["accepted"]
    assert "selected daughter" in step["for_model"]
