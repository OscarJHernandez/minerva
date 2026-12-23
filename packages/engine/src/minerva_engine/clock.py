"""Interrupt a block of SymPy work at a deadline, so a stage can be abandoned and the rest reported.

The sandbox's wall-clock limit kills the whole child and the user gets nothing; an analysis whose first
stages are done can stop the stage in flight instead and return what is established. Unix main thread only:
elsewhere the block runs to completion and the sandbox limit still applies.
"""

from __future__ import annotations

import contextlib
import signal
import threading
import time
from collections.abc import Iterator

from sympy.integrals import meijerint

# Python discards an exception raised while a finaliser or a garbage-collection callback runs. A timer that fires
# once can be lost that way, and the block then runs on without a limit, so every timer fires again until its block
# has ended.
REPEAT = 0.5  # seconds

# SymPy fills its table of Meijer G-functions in place on first use. A timer that fires meanwhile leaves a partial
# table behind for good, and every later integral of the process that needs a missing row reports "no closed form".
# Every module with a timer imports this one, so the table is whole before the first of them can fire (0.1 s).
if not meijerint._lookup_table:
    _table: dict[object, object] = {}
    meijerint._create_lookup_table(_table)
    meijerint._lookup_table = _table


class TimeUp(Exception):
    """The deadline passed inside the block."""


@contextlib.contextmanager
def stop_at(deadline: float | None) -> Iterator[None]:
    """Raise `TimeUp` inside the block once `time.monotonic()` reaches `deadline` (None: no limit)."""
    if deadline is None:
        yield
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeUp
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        yield
        return

    def expire(signum: int, frame: object) -> None:
        raise TimeUp

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, remaining), REPEAT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@contextlib.contextmanager
def stop_after(seconds: float) -> Iterator[None]:
    """Raise `TimeUp` inside the block after `seconds`; an outer timer that was running goes on afterwards.

    For an optional step (a hint worth a second, not the whole budget) that may run inside another timed block.
    """
    handler = signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
    left = signal.getitimer(signal.ITIMER_REAL)[0] if hasattr(signal, "getitimer") else 0.0
    started = time.monotonic()
    try:
        with stop_at(started + (min(seconds, left) if left > 0 else seconds)):
            yield
    finally:
        if left > 0 and signal.getsignal(signal.SIGALRM) is handler:
            again = max(0.01, left - (time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, again, REPEAT)
