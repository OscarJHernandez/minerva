"""Constrained re-emission of an unusable tool call's arguments (issue #285).

A fake Ollama-like client scripts what the model host sends; the constrained request is the one made by
`with_schema`. Nothing here calls a model host.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest
from minerva_api.agent.llm import Chunk, OllamaClient, ToolCall
from minerva_api.agent.tools import TOOLS, ToolContext
from minerva_api.agent.tracing import RetryReason
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import final, play

SIMPLIFY = {"latex": r"\frac{x^2-1}{x-1}"}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


class Constrained:
    """What `OllamaClient.with_schema` returns, scripted."""

    name = "fake"
    provider = "ollama"
    think = False

    def __init__(self, reply: str, log: list[Any]) -> None:
        self.reply, self.log = reply, log

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        self.log.append(("constrained", list(messages), list(tools)))
        yield Chunk(text=self.reply)


class Fake:
    name = "fake"
    provider = "ollama"
    think = False

    def __init__(self, script: list[Chunk], reply: str = "{}", enabled: bool = True) -> None:
        self.script, self.reply = list(script), reply
        self.constrained_tools = enabled
        self.log: list[Any] = []
        self.schemas: list[dict[str, Any]] = []

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        self.log.append(("chat", list(messages), list(tools)))
        yield self.script.pop(0) if self.script else Chunk(text="Done.")

    def with_schema(self, schema: dict[str, Any]) -> Constrained:
        self.schemas.append(schema)
        return Constrained(self.reply, self.log)

    def constrained_requests(self) -> int:
        return sum(1 for entry in self.log if entry[0] == "constrained")


def bad_call() -> Chunk:
    return Chunk(
        tool_calls=[ToolCall(name="simplify", arguments={}, malformed="arguments_not_json")]
    )


def retries(msg: dict[str, Any]) -> list[str]:
    return [e["reason"] for e in msg["debug"]["events"] if e["event"] == "agent.retry"]


def test_a_valid_call_is_untouched(ctx: ToolContext) -> None:
    llm = Fake(
        [Chunk(tool_calls=[ToolCall(name="simplify", arguments=SIMPLIFY)]), Chunk(text="ok")]
    )
    msg = final(play(llm, ctx))
    assert llm.constrained_requests() == 0
    assert [t["name"] for t in msg["trace"]] == ["simplify"]
    assert RetryReason.CONSTRAINED_ARGUMENTS.value not in retries(msg)


def test_malformed_arguments_are_recovered_by_the_constrained_call(ctx: ToolContext) -> None:
    llm = Fake([bad_call(), Chunk(text="Simplified.")], reply=json.dumps(SIMPLIFY))
    msg = final(play(llm, ctx))
    assert llm.constrained_requests() == 1
    _kind, messages, tools = next(e for e in llm.log if e[0] == "constrained")
    assert tools == []  # a constrained reply is content, never a tool call
    assert "simplify" in messages[-1]["content"] and "schema" in messages[-1]["content"]
    assert llm.schemas == [TOOLS["simplify"].schema()["function"]["parameters"]]
    # the recovered call went through the normal pipeline: it ran and got a card
    assert [t["name"] for t in msg["trace"]] == ["simplify"]
    assert msg["trace"][0]["status"] in {"ok", "unchanged"}
    assert retries(msg).count(RetryReason.CONSTRAINED_ARGUMENTS.value) == 1
    assert any(c["purpose"] == "constrained_arguments" for c in msg["debug"]["llm_calls"])


def test_a_tool_call_written_as_prose_is_recovered(ctx: ToolContext) -> None:
    prose = json.dumps({"name": "simplify", "arguments": SIMPLIFY})
    llm = Fake([Chunk(text=prose), Chunk(text="Simplified.")], reply=json.dumps(SIMPLIFY))
    msg = final(play(llm, ctx))
    assert llm.constrained_requests() == 1
    assert [t["name"] for t in msg["trace"]] == ["simplify"]


def test_the_tool_is_never_changed(ctx: ToolContext) -> None:
    # the reply is arguments only: whatever it holds is run as the tool the model named
    llm = Fake([bad_call(), Chunk(text="x")], reply=json.dumps({"name": "series", "latex": "x"}))
    msg = final(play(llm, ctx))
    assert all(t["name"] == "simplify" for t in msg["trace"])


def test_an_unusable_constrained_reply_leaves_existing_behaviour_and_does_not_loop(
    ctx: ToolContext,
) -> None:
    llm = Fake([bad_call(), bad_call(), bad_call()], reply="not json at all")
    msg = final(play(llm, ctx))
    assert msg["stop_reason"] == "malformed_output"  # as without the setting
    assert llm.constrained_requests() <= 2  # the per-turn cap, one per call


def test_a_constrained_reply_that_is_not_an_object_is_ignored(ctx: ToolContext) -> None:
    llm = Fake([bad_call(), Chunk(text="Sorry.")], reply="[1, 2]")
    msg = final(play(llm, ctx))
    assert llm.constrained_requests() == 1
    assert msg["trace"][0]["status"] != "ok"  # still the typed refusal


def test_the_setting_off_is_exactly_todays_behaviour(ctx: ToolContext) -> None:
    on = Fake([bad_call(), Chunk(text="Sorry.")], reply=json.dumps(SIMPLIFY), enabled=False)
    msg = final(play(on, ctx))
    assert on.constrained_requests() == 0
    assert RetryReason.CONSTRAINED_ARGUMENTS.value not in retries(msg)
    assert msg["trace"][0]["status"] != "ok"


def test_a_client_without_the_feature_is_unchanged(ctx: ToolContext) -> None:
    """The OpenRouter client has neither attribute: the loop must not ask it."""

    class Plain:
        name = "plain"
        provider = "openrouter"

        def __init__(self) -> None:
            self.script = [bad_call(), Chunk(text="Sorry.")]

        async def chat(
            self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
        ) -> AsyncIterator[Chunk]:
            yield self.script.pop(0)

    msg = final(play(Plain(), ctx))
    assert RetryReason.CONSTRAINED_ARGUMENTS.value not in retries(msg)


def test_events_carry_no_content(ctx: ToolContext) -> None:
    secret = r"\frac{secret_marker_9}{secret_marker_9}"
    llm = Fake([bad_call(), Chunk(text="ok")], reply=json.dumps({"latex": secret}))
    msg = final(play(llm, ctx))
    assert "secret_marker_9" not in json.dumps(msg["debug"]["events"])


def test_openrouter_cannot_be_constrained() -> None:
    from minerva_api.agent.openrouter import OpenRouterClient

    assert not hasattr(OpenRouterClient, "with_schema")


# -- the Ollama request ---------------------------------------------------------------------------------


def test_with_schema_sends_format_without_tools_and_without_thinking() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = json.dumps({"message": {"role": "assistant", "content": "{}"}, "done": True})
        return httpx.Response(200, content=(body + "\n").encode())

    base = OllamaClient(
        "http://model.test:11434",
        "m",
        think=True,
        constrained_tools=True,
        transport=httpx.MockTransport(handler),
    )
    schema = {"type": "object", "properties": {"latex": {"type": "string"}}}

    async def run() -> None:
        async for _ in base.with_schema(schema).chat(
            [{"role": "user", "content": "q"}], [{"x": 1}]
        ):
            pass
        async for _ in base.chat([{"role": "user", "content": "q"}], [{"x": 1}]):
            pass

    asyncio.run(run())
    constrained, plain = seen
    assert constrained["format"] == schema
    assert "tools" not in constrained and constrained["think"] is False
    assert "format" not in plain and plain["tools"] == [{"x": 1}]
    assert base.with_schema(schema).constrained_tools is True
