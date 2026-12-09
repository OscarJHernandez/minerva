"""Conservative first-call routing for explicit free-field kernels."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent import loop
from minerva_api.agent.evaluation.cases import NO_TOOL, EvalCase
from minerva_api.agent.evaluation.runner import observe
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.routing import RouteContext, plan_route
from minerva_api.agent.tools import ToolContext, _error
from minerva_api.agent.turn_context import turn_context
from minerva_api.tutorqa.minerva import parse_sse
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

SCALAR = (
    "Consider a massless, free, real scalar field in four-dimensional Minkowski vacuum. "
    "Use canonical normalization, metric (+,-,-,-), and hbar=c=1. "
    "Calculate the retarded kernel in coordinate space."
)
PHOTON = (
    "Use covariant quantization in Feynman gauge for the free photon field, signature (+,-,-,-). "
    "Define the massless scalar commutator [phi(u),phi(v)]=i D(u-v). "
    "Compute [A^{alpha}(u),A^{beta}(v)] in terms of D."
)


@pytest.mark.parametrize(
    ("text", "reason", "arguments"),
    [
        (
            SCALAR,
            "free_scalar_position_kernel",
            {
                "field": "scalar",
                "observable": "retarded",
                "mass": "0",
                "representation": "position_integral",
            },
        ),
        (
            SCALAR.replace("retarded kernel", "time-ordered propagator"),
            "free_scalar_position_kernel",
            {
                "field": "scalar",
                "observable": "time_ordered",
                "mass": "0",
                "representation": "position_integral",
            },
        ),
        (
            PHOTON,
            "photon_scalar_commutator",
            {
                "field": "photon",
                "observable": "commutator",
                "mass": "0",
                "gauge_parameter": "1",
                "representation": "relative_to_scalar",
            },
        ),
    ],
)
def test_independently_worded_free_kernel_requests(
    text: str, reason: str, arguments: dict[str, str]
) -> None:
    route = plan_route(text)
    assert route is not None
    assert route.reason == reason and route.arguments == arguments


@pytest.mark.parametrize(
    "text",
    [
        SCALAR.replace("Calculate", "Do not calculate"),
        SCALAR.replace("Calculate", "I will calculate"),
        SCALAR.replace("Consider a", "If the state is a")
        .replace("vacuum.", "vacuum, calculate the retarded kernel in coordinate space.")
        .replace("Calculate the retarded kernel in coordinate space.", ""),
        SCALAR + " If the state is Minkowski vacuum.",
        SCALAR.replace("retarded kernel", "retarded or advanced kernel"),
        SCALAR.replace("real scalar", "interacting scalar"),
        SCALAR.replace("metric (+,-,-,-)", "metric (-,+,+,+)"),
        SCALAR.replace("four-dimensional", "2+1-dimensional"),
        SCALAR.replace("canonical normalization, ", ""),
        SCALAR.replace("hbar=c=1", "hbar=c=2"),
        SCALAR.replace("Minkowski vacuum", "Minkowski thermal state"),
        SCALAR.replace(" in coordinate space", ""),
        f'"{SCALAR}"',
        SCALAR + " Use a reflecting mirror at z=0.",
        SCALAR + " Use periodic spatial directions.",
        SCALAR + " The volume is finite.",
        SCALAR + " Use a displaced vacuum instead.",
        SCALAR + " The canonical normalization is shifted.",
        SCALAR + " The mass is also m=1.",
        SCALAR + " Use field=normalized field.",
        PHOTON.replace("Feynman gauge", "Lorenz gauge"),
        PHOTON.replace("Feynman gauge", "Feynman gauge or Lorenz gauge"),
        PHOTON.replace("covariant quantization", "noncovariant quantization"),
        PHOTON.replace("free photon", "interacting photon"),
        PHOTON.replace("(+,-,-,-)", "(-,+,+,+)"),
        PHOTON.replace("=i D", "=-i D"),
        PHOTON.replace("commutator [phi", "commutator 2*[phi"),
        PHOTON.replace("D(u-v)", "D(v-u)"),
        PHOTON.replace("terms of D", "terms of C"),
        PHOTON.replace("terms of D", "terms of D+D"),
        PHOTON.replace("A^{alpha}", "A_{alpha}"),
        PHOTON.replace("A^{beta}", "A^{alpha}"),
        PHOTON.replace("Compute", "Don't compute"),
        PHOTON.replace("Compute", "If the state is vacuum, compute"),
        PHOTON.replace(" in terms of D", ""),
        PHOTON + " Compare the advanced response.",
        PHOTON + " Also derive the time-ordered propagator.",
        PHOTON + " The spatial direction is periodic.",
        PHOTON + " Use a mirror at z=0.",
        PHOTON + " The kernel has an extra normalization.",
        f'"{PHOTON}"',
    ],
)
def test_declines_missing_conflicting_or_additional_physics(text: str) -> None:
    assert plan_route(text) is None


@pytest.mark.parametrize("text", [SCALAR, PHOTON])
def test_kernel_rules_leave_conversation_context_to_the_model(text: str) -> None:
    assert plan_route(text, RouteContext(user_messages=("Use a different state.", text))) is None
    assert plan_route(text, RouteContext(previous_calls=(("previous", {}),))) is None


@pytest.mark.parametrize("text", [SCALAR, PHOTON])
def test_route_emits_the_checked_kernel_before_the_model_writes(text: str) -> None:
    llm = ReplayLLM([say("The exact result and its conventions are in the calculation card.")])
    context = ToolContext(engine=Engine(Limits(timeout_seconds=10)), kb=KnowledgeBase.load())
    case = EvalCase(
        id="free-kernel", category="symbolic", prompt=text, expected_tool=NO_TOOL, source="fixture"
    )
    observation = asyncio.run(observe(llm, case, context, AgentLimits(), routing=True))
    assert observation.final is not None, observation.error
    assert observation.final["stop_reason"] == "completed"
    assert not observation.final["debug"]["closing"]
    assert "The exact result and its conventions" in observation.final["text"]
    (step,) = observation.final["trace"]
    assert step["routed"] is True and step["name"] == "free_field_kernel" and step["status"] == "ok"
    (card,) = observation.cards.values()
    labels = {row["label"] for row in card["data"]["rows"]}
    if text == PHOTON:
        assert "Upper-index photon commutator relative to the scalar commutator" in labels
    else:
        assert any("Position-space Fourier integral" in label for label in labels)
    assert llm.seen and "status=ok" in llm.seen[0][-1]["content"]


def test_closing_limit_uses_checked_field_card_instead_of_wrong_wrap_up() -> None:
    prompt = SCALAR.replace("retarded kernel", "anticommutator")
    wrong = (
        r"Wrong sign: $1/(t^2-r^2)$. The shell weight is odd: $\operatorname{sgn}(k^0)\delta(k^2)$."
    )
    llm = ReplayLLM(
        [call("differentiate", {"latex": "t^3", "variables": [{"name": "t"}]}), say(wrong)]
    )
    context = ToolContext(engine=Engine(Limits(timeout_seconds=10)), kb=KnowledgeBase.load())
    info = TurnInfo(routing=True)

    async def collect():
        return [
            event
            async for event in run_agent(
                llm,
                [{"role": "user", "content": prompt}],
                context,
                AgentLimits(max_steps=2),
                info=info,
            )
        ]

    events = asyncio.run(collect())
    final = next(event["data"] for event in events if event["event"] == "message")
    streamed = "".join(event["data"]["delta"] for event in events if event["event"] == "text")
    assert len(llm.seen) == 1
    assert final["stop_reason"] == "step_limit"
    assert final["debug"]["closing"] == "verified_route_summary"
    assert [entry["purpose"] for entry in final["debug"]["llm_calls"]] == ["step"]
    stopped = next(event for event in final["debug"]["events"] if event["event"] == "agent.stopped")
    assert stopped["closing"] == "verified_route_summary"
    assert "normalized principal-value" in streamed and "zero contact term" in streamed
    assert "mass shell" in streamed and "homogeneous wave equation" in final["text"]
    assert "Wrong sign" not in streamed and "Wrong sign" not in str(final["blocks"])
    assert "shell weight is odd" not in streamed and "shell weight is odd" not in final["text"]

    cards = [event["data"] for event in events if event["event"] == "card"]
    assert [card["tool"] for card in cards] == ["free_field_kernel", "differentiate"]
    assert [card["id"] for card in cards] == [step["id"] for step in final["trace"]]
    result = final["trace"][1]["result_id"]
    assert result and info.snapshot.result_ids[cards[1]["id"]] == result
    assert (
        info.snapshot.debug is not None and info.snapshot.debug.closing == "verified_route_summary"
    )
    later = turn_context(
        [
            SimpleNamespace(role="user", content={"text": prompt}),
            SimpleNamespace(role="assistant", content=final),
        ],
        f"Differentiate @{result} again.",
    )
    assert result in later.prior_results
    assert "@r" in later.history[-1]["content"]


@pytest.mark.parametrize("refusal", [True, False])
def test_refused_or_incomplete_free_field_route_keeps_ordinary_closing(
    refusal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = SCALAR if refusal else SCALAR + " Use a reflecting wall."
    if refusal:
        execute = loop.execute

        def decline(name, arguments, context):
            if name == "free_field_kernel":
                return _error(name, "No supported kernel was established.", "unsupported")
            return execute(name, arguments, context)

        monkeypatch.setattr(loop, "execute", decline)
    context = ToolContext(engine=Engine(Limits(timeout_seconds=10)), kb=KnowledgeBase.load())
    llm = ReplayLLM(
        [
            call("differentiate", {"latex": "t^3", "variables": [{"name": "t"}]}),
            say("The derivative check is shown in its calculation card."),
        ]
    )
    case = EvalCase(
        id="free-kernel",
        category="symbolic",
        prompt=prompt,
        expected_tool=NO_TOOL,
        source="fixture",
    )
    observation = asyncio.run(observe(llm, case, context, AgentLimits(max_steps=1), routing=True))
    assert observation.final is not None, observation.error
    assert observation.final["stop_reason"] == "step_limit"
    assert observation.final["debug"]["closing"] == "model_wrap_up"
    assert [step["name"] for step in observation.final["trace"]] == ["differentiate"]
    assert len(llm.seen) == 2


def test_verified_route_closing_streams_and_persists_through_chat(
    authed: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assistant = ReplayLLM(
        [
            call("differentiate", {"latex": "t^3", "variables": [{"name": "t"}]}),
            say(r"Wrong: $1/(t^2-r^2)$ and $\operatorname{sgn}(k^0)\delta(k^2)$."),
        ]
    )
    settings = authed.app.state.settings
    monkeypatch.setattr(settings, "llm_mode", "scripted")
    monkeypatch.setattr(settings, "agent_routing", True)
    monkeypatch.setattr(settings, "agent_max_steps", 2)
    monkeypatch.setattr(authed.app.state, "local_llm", assistant)
    cid = authed.post("/v1/chat/conversations", json={}).json()["id"]
    path = f"/v1/chat/conversations/{cid}"
    response = authed.post(
        f"{path}/messages", json={"content": SCALAR.replace("retarded kernel", "anticommutator")}
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[-1][0] == "done"
    message = next(data for kind, data in events if kind == "message")
    streamed = "".join(data["delta"] for kind, data in events if kind == "text")
    assert message["debug"]["closing"] == "verified_route_summary"
    assert "normalized principal-value" in streamed and "Wrong:" not in response.text
    stored = authed.get(path).json()["messages"]
    assert [row["role"] for row in stored] == ["user", "assistant"]
    assert stored[-1]["content"]["blocks"] == message["blocks"]
    assert stored[-1]["content"]["trace"] == message["trace"]
    assert len(assistant.seen) == 1
