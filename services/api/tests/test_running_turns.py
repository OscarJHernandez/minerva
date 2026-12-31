"""A turn runs to its end whoever reads it (`running_turns.py`).

Real requests against the real app, with a replayed model that waits at a gate, all in one event loop: leaving is
cancelling the request, exactly what a closed tab does.
"""

import asyncio
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from minerva_api import routers_chat, running_turns
from minerva_api.agent.replay import ReplayLLM, say
from minerva_api.db import ChatMessage, Conversation, RunningTurn, utcnow
from sqlalchemy import func, select, update

from .conftest import PASSWORD, build_app

QUESTION = {"content": "What is a group?"}
ANSWER = "A group is a set with an associative operation, an identity and inverses."


class _Gated(ReplayLLM):
    """Streams its first words, then waits until the test opens the gate."""

    def __init__(self) -> None:
        super().__init__([say(ANSWER)], repeat_last=True)
        self.started = asyncio.Event()
        self.gate = asyncio.Event()

    async def chat(self, messages: Any, tools: Any) -> AsyncIterator[Any]:
        first = True
        async for chunk in super().chat(messages, tools):
            yield chunk
            if first:
                first = False
                self.started.set()
                await self.gate.wait()


class _World:
    def __init__(self, app: FastAPI, http: httpx.AsyncClient, llm: _Gated) -> None:
        self.app, self.http, self.llm = app, http, llm

    async def conversation(self) -> str:
        return str((await self.http.post("/v1/chat/conversations", json={})).json()["id"])

    def ask(self, cid: str, **body: Any) -> asyncio.Task[httpx.Response]:
        return asyncio.create_task(
            self.http.post(f"/v1/chat/conversations/{cid}/messages", json={**QUESTION, **body})
        )

    async def ask_and_leave(self, cid: str, **body: Any) -> None:
        request = self.ask(cid, **body)
        await asyncio.wait_for(self.llm.started.wait(), 30)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    async def detail(self, cid: str) -> dict[str, Any]:
        return dict((await self.http.get(f"/v1/chat/conversations/{cid}")).json())

    async def answering(self, cid: str) -> int | None:
        r = await self.http.get(f"/v1/chat/conversations/{cid}/answering")
        assert r.status_code == 200
        return r.json()["seconds"]  # type: ignore[no-any-return]

    async def finished(self, cid: str) -> None:
        async with asyncio.timeout(30):
            while await self.answering(cid) is not None:
                await asyncio.sleep(0.02)

    def rows(self, table: Any) -> int:
        with self.app.state.session_factory() as db:
            return int(db.scalar(select(func.count()).select_from(table)))


def world(test: Callable[[_World], Awaitable[None]], **settings: Any) -> None:
    async def go() -> None:
        app = build_app(llm_mode="scripted", **settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
                body = {"email": "ada@example.com", "password": PASSWORD}
                assert (await http.post("/v1/auth/register", json=body)).status_code == 201
                llm = _Gated()
                app.state.local_llm = llm
                await test(_World(app, http, llm))

    asyncio.run(go())


def test_leaving_does_not_stop_the_answer() -> None:
    async def leave(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        during = await w.detail(cid)
        assert during["answering_seconds"] is not None
        assert [m["role"] for m in during["messages"]] == ["user"]
        assert await w.answering(cid) is not None
        w.llm.gate.set()
        await w.finished(cid)
        after = await w.detail(cid)
        assert after["answering_seconds"] is None
        assert [m["role"] for m in after["messages"]] == ["user", "assistant"]
        reply = after["messages"][1]["content"]
        assert reply["stop_reason"] == "completed" and reply["text"] == ANSWER
        assert w.rows(RunningTurn) == 0 and len(w.app.state.turns) == 0

    world(leave)


def test_a_client_that_reads_to_the_end_can_send_again_at_once() -> None:
    async def twice(w: _World) -> None:
        w.llm.gate.set()
        cid = await w.conversation()
        for _ in range(3):
            assert (await w.ask(cid)).status_code == 200
        assert w.rows(ChatMessage) == 6

    world(twice)


def test_stop_ends_the_turn_and_keeps_what_had_arrived() -> None:
    async def stop(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        assert (await w.http.post(f"/v1/chat/conversations/{cid}/stop")).status_code == 204
        # the route answers once the turn is over: no waiting here
        after = await w.detail(cid)
        assert after["answering_seconds"] is None
        assert after["messages"][1]["content"]["stop_reason"] == "stopped"
        assert w.rows(RunningTurn) == 0
        # nothing is running: nothing to do, and nothing is written
        assert (await w.http.post(f"/v1/chat/conversations/{cid}/stop")).status_code == 204
        assert w.rows(ChatMessage) == 2

    world(stop)


@pytest.mark.parametrize("mode", ["new", "retry", "edit"])
def test_a_conversation_has_one_turn_at_a_time(mode: str) -> None:
    async def second(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        refused = await w.ask(cid, mode=mode)
        assert refused.status_code == 409 and "still answering" in refused.json()["detail"]
        assert w.rows(ChatMessage) == 1  # the refused request changed nothing
        w.llm.gate.set()
        await w.finished(cid)
        assert (await w.ask(cid, mode=mode)).status_code == 200

    world(second)


def test_the_claim_itself_refuses_a_second_turn() -> None:
    """Two requests that both saw a free conversation: the table decides, not the check before it."""

    async def race(w: _World) -> None:
        cid = uuid.UUID(await w.conversation())
        with w.app.state.session_factory() as db:
            running_turns.claim(db, cid, "a" * 32)
            db.commit()
        with (
            w.app.state.session_factory() as db,
            pytest.raises(running_turns.TurnRunning),
        ):
            running_turns.claim(db, cid, "b" * 32)

    world(race)


def test_a_card_form_waits_for_the_running_turn() -> None:
    async def form(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        url = f"/v1/chat/conversations/{cid}/tools/geometry"
        body = {
            "coordinates": ["x", "y"],
            "metric": [["1", "0"], ["0", "1"]],
            "quantities": ["christoffel"],
        }
        assert (await w.http.post(url, json=body)).status_code == 409
        w.llm.gate.set()
        await w.finished(cid)

    world(form)


def test_a_card_form_does_not_answer_a_question_asked_while_it_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def form(w: _World) -> None:
        cid = await w.conversation()
        real = routers_chat.execute

        def slow(*args: Any, **kwargs: Any) -> Any:
            with w.app.state.session_factory() as db:  # a turn begins in the meantime
                running_turns.claim(db, uuid.UUID(cid), "e" * 32)
                db.commit()
            return real(*args, **kwargs)

        monkeypatch.setattr(routers_chat, "execute", slow)
        body = {"coordinates": ["x"], "metric": [["1"]], "quantities": ["christoffel"]}
        r = await w.http.post(f"/v1/chat/conversations/{cid}/tools/geometry", json=body)
        assert r.status_code == 409
        assert w.rows(ChatMessage) == 0 and w.rows(RunningTurn) == 1

    world(form)


def test_a_retry_reads_the_conversation_after_the_host_was_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short turn that came and went meanwhile left a question of its own: that is the last one."""

    async def late(w: _World) -> None:
        w.llm.gate.set()
        cid = await w.conversation()
        assert (await w.ask(cid)).status_code == 200
        real = routers_chat.choose_host

        async def slow(*args: Any, **kwargs: Any) -> Any:
            with w.app.state.session_factory() as db:
                for role, text in (("user", "And a ring?"), ("assistant", "Two operations.")):
                    db.add(
                        ChatMessage(
                            conversation_id=uuid.UUID(cid), role=role, content={"text": text}
                        )
                    )
                    db.commit()
            return await real(*args, **kwargs)

        monkeypatch.setattr(routers_chat, "choose_host", slow)
        assert (await w.ask(cid, mode="retry")).status_code == 200
        texts = [m["content"]["text"] for m in (await w.detail(cid))["messages"]]
        assert texts == [QUESTION["content"], ANSWER, "And a ring?", ANSWER]

    world(late)


def test_deleting_the_conversation_ends_its_turn_and_nothing_is_written() -> None:
    async def remove(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        assert (await w.http.delete(f"/v1/chat/conversations/{cid}")).status_code == 204
        async with asyncio.timeout(30):
            while len(w.app.state.turns):
                await asyncio.sleep(0.02)
        assert w.rows(ChatMessage) == 0 and w.rows(RunningTurn) == 0

    world(remove)


def test_one_account_cannot_have_many_turns_running() -> None:
    async def many(w: _World) -> None:
        for _ in range(running_turns.MAX_TURNS_PER_USER):
            w.llm.started.clear()
            await w.ask_and_leave(await w.conversation())
        extra = await w.conversation()
        assert (await w.ask(extra)).status_code == 429
        w.llm.gate.set()

    world(many)


def test_the_claim_counts_the_turns_of_the_account() -> None:
    """Requests that all saw a free place: the count is taken again with the claim."""

    async def count(w: _World) -> None:
        ids = [
            uuid.UUID(await w.conversation()) for _ in range(running_turns.MAX_TURNS_PER_USER + 1)
        ]
        with w.app.state.session_factory() as db:
            owner = db.scalar(select(Conversation.user_id))
            for i, cid in enumerate(ids[:-1]):
                running_turns.claim(db, cid, f"{i:032x}", user_id=owner)
                db.commit()
            with pytest.raises(running_turns.TooManyTurns):
                running_turns.claim(db, ids[-1], "f" * 32, user_id=owner)
        assert w.rows(RunningTurn) == running_turns.MAX_TURNS_PER_USER

    world(count)


@pytest.mark.skipif(
    not os.environ.get("MINERVA_TEST_DATABASE_URL"),
    reason="needs PostgreSQL: SQLite in memory is one connection",
)
def test_two_claims_at_the_limit_do_not_both_pass() -> None:
    async def together(w: _World) -> None:
        ids = [
            uuid.UUID(await w.conversation()) for _ in range(running_turns.MAX_TURNS_PER_USER + 1)
        ]
        sessions = w.app.state.session_factory
        with sessions() as db:
            owner = db.scalar(select(Conversation.user_id))
            for i, cid in enumerate(ids[:-2]):
                running_turns.claim(db, cid, f"{i:032x}", user_id=owner)
                db.commit()
        line = threading.Barrier(2)

        def claim(cid: uuid.UUID) -> bool:
            with sessions() as db:
                line.wait(10)
                try:
                    running_turns.claim(db, cid, cid.hex, user_id=owner)
                except running_turns.TooManyTurns:
                    return False
                time.sleep(0.2)  # not committed yet: the other claim must wait for it
                db.commit()
                return True

        passed = await asyncio.gather(*(asyncio.to_thread(claim, cid) for cid in ids[-2:]))
        assert sorted(passed) == [False, True]

    world(together)


def test_a_turn_whose_server_died_blocks_nothing() -> None:
    async def stale(w: _World) -> None:
        cid = await w.conversation()
        old = utcnow() - timedelta(seconds=running_turns.STALE_SECONDS + 5)
        with w.app.state.session_factory() as db:
            db.add(
                RunningTurn(
                    conversation_id=uuid.UUID(cid),
                    trace_id="0" * 32,
                    started_at=old,
                    heartbeat_at=old,
                )
            )
            db.commit()
        assert await w.answering(cid) is None
        w.llm.gate.set()
        assert (await w.ask(cid)).status_code == 200

    world(stale)


def test_a_turn_that_was_taken_over_stores_nothing() -> None:
    """Its server was only cut off for a while: it comes back to find another turn in its conversation."""

    async def back_again(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        with w.app.state.session_factory() as db:
            old = utcnow() - timedelta(seconds=running_turns.STALE_SECONDS + 5)
            db.execute(update(RunningTurn).values(heartbeat_at=old))
            db.commit()
        w.llm.started.clear()
        await w.ask_and_leave(cid, content="And a ring?")
        assert len(w.app.state.turns) == 2  # both are known here, neither replaced the other
        w.llm.gate.set()
        async with asyncio.timeout(30):
            while len(w.app.state.turns):
                await asyncio.sleep(0.02)
        messages = (await w.detail(cid))["messages"]
        assert [m["role"] for m in messages] == ["user", "user", "assistant"]
        assert messages[2]["content"]["stop_reason"] == "completed"
        assert w.rows(RunningTurn) == 0

    world(back_again)


def test_a_turn_that_lost_its_row_ends_and_leaves_the_new_one_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(running_turns, "HEARTBEAT_SECONDS", 0.05)

    async def lost(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        with w.app.state.session_factory() as db:  # another process has the conversation now
            db.execute(update(RunningTurn).values(trace_id="f" * 32))
            db.commit()
        async with asyncio.timeout(30):
            while len(w.app.state.turns):
                await asyncio.sleep(0.02)
        assert await w.answering(cid) is not None
        assert w.rows(ChatMessage) == 1  # the question: the cut reply is not the new turn's

    world(lost)


def test_a_stop_from_another_process_is_seen_at_the_next_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(running_turns, "HEARTBEAT_SECONDS", 0.05)

    async def other(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        other_process = running_turns.TurnRunner(w.app.state.session_factory)
        await other_process.stop(uuid.UUID(cid))
        after = await w.detail(cid)
        assert after["answering_seconds"] is None
        assert after["messages"][1]["content"]["stop_reason"] == "stopped"

    world(other)


def test_the_heartbeat_keeps_a_long_turn_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(running_turns, "HEARTBEAT_SECONDS", 0.05)

    async def beat(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)

        def stamp() -> Any:
            with w.app.state.session_factory() as db:
                return db.scalar(select(RunningTurn.heartbeat_at))

        first = stamp()
        async with asyncio.timeout(30):
            while stamp() == first:
                await asyncio.sleep(0.02)
        w.llm.gate.set()
        await w.finished(cid)

    world(beat)


def test_a_server_that_stops_lets_the_answer_finish() -> None:
    kept: list[str] = []

    async def go() -> None:
        app = build_app(llm_mode="scripted", shutdown_grace_seconds=30)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
                body = {"email": "ada@example.com", "password": PASSWORD}
                await http.post("/v1/auth/register", json=body)
                llm = _Gated()
                app.state.local_llm = llm
                w = _World(app, http, llm)
                await w.ask_and_leave(await w.conversation())
                drain = asyncio.create_task(app.state.turns.drain(30))
                await asyncio.sleep(0.05)
                assert not drain.done()  # it waits for the answer
                llm.gate.set()
                await drain
                with app.state.session_factory() as db:
                    kept.extend(m.content["text"] for m in db.scalars(select(ChatMessage)))

    asyncio.run(go())
    assert ANSWER in kept


def test_a_real_server_cuts_the_reader_and_still_finishes_the_answer(tmp_path: Path) -> None:
    """uvicorn waits for open requests before the app is told to stop, and a page reading an answer is one: without
    the limit the image sets, the drain would never begin."""
    kept: list[str] = []
    # A stopped app closes its connections, and with them a database in memory.
    database = (
        {}
        if os.environ.get("MINERVA_TEST_DATABASE_URL")
        else {"database_url": f"sqlite+pysqlite:///{tmp_path / 'turns.sqlite'}"}
    )

    async def go() -> None:
        app = build_app(llm_mode="scripted", shutdown_grace_seconds=30, **database)
        config = uvicorn.Config(
            app, port=0, log_level="error", timeout_graceful_shutdown=1, lifespan="on"
        )
        server = uvicorn.Server(config)
        serving = asyncio.create_task(server.serve())
        async with asyncio.timeout(30):
            while not server.started:
                await asyncio.sleep(0.02)
        app.state.local_llm = llm = _Gated()
        port = server.servers[0].sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=url, timeout=30, trust_env=False) as http:
            body = {"email": "ada@example.com", "password": PASSWORD}
            assert (await http.post("/v1/auth/register", json=body)).status_code == 201
            reading = _World(app, http, llm)
            request = reading.ask(await reading.conversation())
            await asyncio.wait_for(llm.started.wait(), 30)
            server.should_exit = True  # what SIGTERM sets
            await asyncio.wait({request}, timeout=30)
            assert request.done() and not serving.done()  # the reader is gone, the answer is not
            request.exception()
            llm.gate.set()
            await asyncio.wait_for(serving, 30)
        with app.state.session_factory() as db:
            kept.extend(m.content["text"] for m in db.scalars(select(ChatMessage)))

    asyncio.run(go())
    assert ANSWER in kept


def test_a_server_that_can_wait_no_longer_stores_what_had_arrived() -> None:
    async def short(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        await w.app.state.turns.drain(0.01)
        after = await w.detail(cid)
        assert after["messages"][1]["content"]["stop_reason"] == "stopped"

    world(short)


def test_another_account_can_neither_see_nor_stop_a_turn() -> None:
    async def stranger(w: _World) -> None:
        cid = await w.conversation()
        await w.ask_and_leave(cid)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=w.app), base_url="http://testserver"
        ) as other:
            body = {"email": "bob@example.com", "password": PASSWORD}
            await other.post("/v1/auth/register", json=body)
            url = f"/v1/chat/conversations/{cid}"
            assert (await other.post(f"{url}/stop")).status_code == 404
            assert (await other.get(f"{url}/answering")).status_code == 404
        assert await w.answering(cid) is not None
        w.llm.gate.set()
        await w.finished(cid)

    world(stranger)
