"""The chat stream keeps an idle connection alive while the model thinks, and a thinking turn gets more time."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from minerva_api.routers_chat import KEEPALIVE, _with_keepalive
from minerva_api.settings import Settings


async def _slow_events() -> AsyncIterator[dict[str, Any]]:
    yield {"event": "text"}
    await asyncio.sleep(0.25)  # a long model call: nothing arrives for a while
    yield {"event": "message"}


def test_a_quiet_stretch_yields_keepalives_without_interrupting_the_model() -> None:
    async def go() -> list[Any]:
        return [e async for e in _with_keepalive(_slow_events(), seconds=0.05)]

    out = asyncio.run(go())
    events = [e for e in out if e is not None]
    assert [e["event"] for e in events] == [
        "text",
        "message",
    ]  # the slow call finished, not cancelled
    assert out.count(None) >= 3  # about one per 0.05 s of silence


def test_keepalive_is_an_sse_comment() -> None:
    assert KEEPALIVE.startswith(":") and KEEPALIVE.endswith("\n\n")


def test_a_thinking_turn_gets_its_own_time_limit() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.agent_max_seconds_thinking > settings.agent_max_seconds
