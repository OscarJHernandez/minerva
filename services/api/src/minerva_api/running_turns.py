"""Turns that are being answered right now, and what may happen to them.

A turn does not belong to the request that started it. It runs in its own task and the HTTP response only reads
what it writes, so a closed tab, another conversation or a lost connection ends the reading and not the answer:
the reply is stored when it is finished, exactly as if somebody had watched. Only three things end a turn early:
the user's Stop, deleting its conversation, and a server that has to stop before the turn is done.

One row per turn (`RunningTurn`) says that a conversation is being answered. The row is a lock (one turn per
conversation, across processes: during a rollout the old pod finishes its turns while the new one takes requests)
and how another process sees the turn or asks it to stop. The process that runs the turn renews `heartbeat_at`;
a row that was not renewed for `STALE_SECONDS` belongs to a process that died and counts for nothing.

The row and the log line hold ids, times and counters only, never content.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from .db import Conversation, RunningTurn, utcnow
from .logging import error_fields, get_logger

log = get_logger()

HEARTBEAT_SECONDS = 5.0  # also how long a Stop that reached another process may take to be seen
STALE_SECONDS = 60.0
MAX_TURNS_PER_USER = 4  # conversations of one account that may be answered at the same time
STOP_WAIT_SECONDS = 15.0  # how long the stop route waits for the turn to store what it has


class TurnRunning(Exception):
    """The conversation is already being answered."""


def _fresh_since() -> datetime:
    return utcnow() - timedelta(seconds=STALE_SECONDS)


def answering_since(db: Session, conversation_id: uuid.UUID) -> datetime | None:
    """When the turn that is running in this conversation began, or None if there is none."""
    started = db.scalar(
        select(RunningTurn.started_at).where(
            RunningTurn.conversation_id == conversation_id,
            RunningTurn.heartbeat_at >= _fresh_since(),
        )
    )
    if started is None:
        return None
    return started if started.tzinfo else started.replace(tzinfo=UTC)  # SQLite drops the zone


def answering_seconds(db: Session, conversation_id: uuid.UUID) -> int | None:
    started = answering_since(db, conversation_id)
    return None if started is None else max(0, int((utcnow() - started).total_seconds()))


def running_for_user(db: Session, user_id: uuid.UUID) -> int:
    count = db.scalar(
        select(func.count())
        .select_from(RunningTurn)
        .join(Conversation, Conversation.id == RunningTurn.conversation_id)
        .where(Conversation.user_id == user_id, RunningTurn.heartbeat_at >= _fresh_since())
    )
    return int(count or 0)


def claim(db: Session, conversation_id: uuid.UUID, trace_id: str) -> None:
    """Take the conversation for one turn, in the caller's transaction (which it commits at once, with the user's
    message). Raises `TurnRunning`, with the transaction rolled back, if another turn has it."""
    db.execute(
        delete(RunningTurn).where(
            RunningTurn.conversation_id == conversation_id,
            RunningTurn.heartbeat_at < _fresh_since(),
        )
    )
    now = utcnow()
    db.add(
        RunningTurn(
            conversation_id=conversation_id, trace_id=trace_id, started_at=now, heartbeat_at=now
        )
    )
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise TurnRunning from exc


@dataclass
class _Running:
    trace_id: str
    task: asyncio.Task[None]


class TurnRunner:
    """The turns this process is running."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory
        self._turns: dict[uuid.UUID, _Running] = {}

    def __len__(self) -> int:
        return len(self._turns)

    def start(
        self, conversation_id: uuid.UUID, trace_id: str, chunks: AsyncGenerator[str]
    ) -> AsyncIterator[str]:
        """Run a claimed turn to its end, whoever listens; returns what the HTTP response reads.

        The row is given back before the reader is told that the turn is over, so a client that waited for the end
        of the stream can send its next message at once.
        """
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        listening = True

        async def run() -> None:
            watch = asyncio.create_task(self._watch(conversation_id, trace_id))
            try:
                async for chunk in chunks:
                    if listening:
                        queue.put_nowait(chunk)
            finally:
                watch.cancel()

        def ended(task: asyncio.Task[None]) -> None:
            self._turns.pop(conversation_id, None)
            if not task.cancelled() and (exc := task.exception()) is not None:
                log.error("chat_turn_failed", trace_id=trace_id, **error_fields(exc))
            try:
                self._release(conversation_id, trace_id)
            except Exception as exc:  # the row goes stale by itself
                log.error("chat_turn_release_failed", trace_id=trace_id, **error_fields(exc))
            queue.put_nowait(None)

        task = asyncio.create_task(run())
        self._turns[conversation_id] = _Running(trace_id, task)
        task.add_done_callback(ended)

        async def read() -> AsyncIterator[str]:
            nonlocal listening
            try:
                while (chunk := await queue.get()) is not None:
                    yield chunk
            finally:
                listening = False

        return read()

    async def _watch(self, conversation_id: uuid.UUID, trace_id: str) -> None:
        """Renew the row; stop the turn when another process asked for it or the row is gone."""
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            try:
                go_on = await asyncio.to_thread(self._beat, conversation_id, trace_id)
            except Exception as exc:  # a database that is away for a moment does not end an answer
                log.error("chat_turn_heartbeat_failed", trace_id=trace_id, **error_fields(exc))
                continue
            if not go_on:
                self.cancel(conversation_id)
                return

    def _beat(self, conversation_id: uuid.UUID, trace_id: str) -> bool:
        mine = (
            RunningTurn.conversation_id == conversation_id,
            RunningTurn.trace_id == trace_id,
        )
        with self._sessions() as db:
            renewed = db.execute(update(RunningTurn).where(*mine).values(heartbeat_at=utcnow()))
            stop = db.scalar(select(RunningTurn.stop_requested).where(*mine))
            db.commit()
        assert isinstance(renewed, CursorResult)  # noqa: S101 - what an UPDATE returns
        return renewed.rowcount == 1 and not stop

    def _release(self, conversation_id: uuid.UUID, trace_id: str) -> None:
        with self._sessions() as db:
            db.execute(
                delete(RunningTurn).where(
                    RunningTurn.conversation_id == conversation_id,
                    RunningTurn.trace_id == trace_id,
                )
            )
            db.commit()

    def cancel(self, conversation_id: uuid.UUID) -> asyncio.Task[None] | None:
        """End the turn if this process runs it. What it had finished is stored by the turn itself."""
        turn = self._turns.get(conversation_id)
        if turn is None:
            return None
        turn.task.cancel()
        return turn.task

    def cancel_from_thread(self, conversation_id: uuid.UUID) -> None:
        """`cancel` for a synchronous route, which runs outside the event loop."""
        turn = self._turns.get(conversation_id)
        if turn is not None:
            turn.task.get_loop().call_soon_threadsafe(turn.task.cancel)

    async def stop(self, conversation_id: uuid.UUID) -> None:
        """The user's Stop. Returns once the turn has stored what it had, or after `STOP_WAIT_SECONDS`."""
        task = self.cancel(conversation_id)
        if task is not None:
            await asyncio.wait({task}, timeout=STOP_WAIT_SECONDS)
            return
        with self._sessions() as db:  # another process may run it: its next heartbeat sees this
            db.execute(
                update(RunningTurn)
                .where(RunningTurn.conversation_id == conversation_id)
                .values(stop_requested=True)
            )
            db.commit()
        deadline = time.monotonic() + STOP_WAIT_SECONDS
        while time.monotonic() < deadline:
            with self._sessions() as db:
                if answering_since(db, conversation_id) is None:
                    return
            await asyncio.sleep(0.5)

    async def drain(self, seconds: float) -> None:
        """Before the process ends: let running turns finish for up to `seconds`, then stop the others, which
        store what they had."""
        tasks = {t.task for t in self._turns.values()}
        if not tasks:
            return
        log.info("chat_turns_draining", steps=len(tasks))
        _, left = await asyncio.wait(tasks, timeout=seconds)
        for task in left:
            task.cancel()
        if left:
            with contextlib.suppress(Exception):
                await asyncio.wait(left, timeout=STOP_WAIT_SECONDS)
