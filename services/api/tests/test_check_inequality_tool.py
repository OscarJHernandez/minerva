"""`check_inequality` in the chat: the verdict the model reads, the domain that is never invented, the direct route."""

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.llm import Chunk, ToolCall
from minerva_api.agent.loop import AgentLimits, run_agent
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.replay import ReplayLLM
from minerva_api.agent.tools import SCALAR_TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FAST = AgentLimits(retry_delay_seconds=0)
LOG_X = {"latex": r"\log x \le x - 1", "domain": [{"variable": "x", "lower": "0"}]}
SQUARE = {"latex": r"x^2 - 2x + 1 > 0", "domain": [{"variable": "x"}]}
GUESS = {"latex": r"\exp(x) \ge 1 + x", "domain": [{"variable": "x"}]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def marks(ctx: ToolContext, call: dict[str, Any], reply: str) -> dict[str, str]:
    llm = ReplayLLM([[Chunk(tool_calls=[ToolCall("check_inequality", call)])], [Chunk(text=reply)]])

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": "is it true?"}]
        return [e async for e in run_agent(llm, history, ctx, FAST)]

    message = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    return {
        s["value"]: s["status"]
        for b in message["blocks"]
        if b["kind"] == "text"
        for s in b["segments"]
        if s["type"] != "text"
    }


def test_a_proved_inequality_names_its_method_and_is_symbolic_evidence(ctx: ToolContext) -> None:
    out = execute("check_inequality", LOG_X, ctx)
    assert out.status == "ok" and out.arguments_valid and out.card.type == "inequality"
    assert "verdict=proved" in out.for_model and "method: monotone_pieces" in out.for_model
    assert (
        out.evidence is not None and out.evidence.accepted and out.evidence.check == "symbolic_zero"
    )
    assert out.card.data["domain"][0]["interval_latex"] == r"(0, \infty)"
    assert (
        out.known_latex == []
    )  # nothing is registered as a verified formula: the inequality is the user's


def test_a_counterexample_reaches_the_model_with_its_exact_point(ctx: ToolContext) -> None:
    out = execute("check_inequality", SQUARE, ctx)
    assert (
        "verdict=counterexample" in out.for_model and "counterexample at $x = 1$" in out.for_model
    )
    assert "both sides are equal there and the inequality is strict" in out.for_model
    assert out.card.data["counterexample"]["substitution"] == {"x": "1"}
    assert out.evidence is not None and out.evidence.check == "numeric"
    said = marks(ctx, SQUARE, r"It fails: at $x = 1$ the two sides are equal, not $7$.")
    assert said["x = 1"] == "from_tool" and said["7"] != "from_tool"


def test_numerical_support_is_worded_as_evidence_never_proof(ctx: ToolContext) -> None:
    out = execute("check_inequality", GUESS, ctx)
    assert "verdict=numerically_supported" in out.for_model
    assert "evidence, not proof" in out.for_model and "NO proof" in out.for_model
    assert out.evidence is not None and out.evidence.check == "numeric"


def test_a_missing_domain_is_a_typed_question_never_a_verdict(ctx: ToolContext) -> None:
    out = execute("check_inequality", {"latex": r"x^2 + y > 0", "domain": [{"variable": "x"}]}, ctx)
    assert out.status == "not_verified"
    assert out.reason_code == "inequality_domain_missing"
    assert '"code":"inequality_domain_missing"' in out.for_model and '"y"' in out.for_model
    assert "verdict=" not in out.for_model
    # a sign the user stated is a domain
    stated = execute(
        "check_inequality",
        {"latex": r"x^2 + y > 0", "assumptions": {"x": ["positive"], "y": ["positive"]}},
        ctx,
    )
    assert "verdict=proved" in stated.for_model


def test_an_equation_and_a_matrix_are_refused(ctx: ToolContext) -> None:
    out = execute("check_inequality", {"latex": "x = 1", "domain": [{"variable": "x"}]}, ctx)
    assert out.status == "parse_error" and "check_identity" in out.for_model
    ctx_matrix = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    refused = execute(
        "check_inequality", {"latex": r"A > 0", "domain": [{"variable": "A"}]}, ctx_matrix
    )
    assert refused.status != "ok" and "verdict=" not in refused.for_model


def test_the_tool_is_scalar_and_lives_in_the_identity_group_not_the_core() -> None:
    assert "check_inequality" in SCALAR_TOOLS
    assert "check_inequality" in GROUP_TOOLS["identity"]
    assert "identity" in groups_in_text(
        "Is it positive for 0 < p < 1? Is p(1-p) \\le 1/4 a valid bound?"
    )
    assert "identity" in groups_in_text("Does this inequality hold for all x > 0?")
    assert "identity" not in groups_in_text("Differentiate x^2 with respect to x.")


def test_the_direct_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/inequality", json={**LOG_X})
    assert response.status_code == 200, response.text
    data = response.json()
    assert (
        data["status"] == "ok"
        and data["verdict"] == "proved"
        and data["method"] == "monotone_pieces"
    )
    wrong = authed.post("/v1/compute/inequality", json={**SQUARE}).json()
    assert wrong["verdict"] == "counterexample" and wrong["counterexample"]["substitution"] == {
        "x": "1"
    }
    question = authed.post("/v1/compute/inequality", json={"latex": r"x > 0"}).json()
    assert (
        question["status"] == "not_verified"
        and question["diagnostic"]["code"] == "inequality_domain_missing"
    )


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/inequality", json=LOG_X).status_code == 401
