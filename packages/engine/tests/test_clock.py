"""Python discards an exception raised inside a finaliser, so a time limit must survive losing one signal."""

import contextlib
import time
from types import SimpleNamespace

import pytest
from minerva_engine import clock, integrate
from minerva_engine.approx import quadnodes
from minerva_engine.matrix import methods
from minerva_engine.ode import symbolic
from minerva_engine.vector import integrals

SECONDS = 0.05

LIMITS = {
    "stop_at": lambda: clock.stop_at(time.monotonic() + SECONDS),
    "integrate": lambda: integrate._share_of_budget(SECONDS),
    "ode": lambda: symbolic.deadline(SECONDS),
    "vector": lambda: integrals._alarm(SECONDS),
    "matrix": lambda: methods.symbolic_budget(SimpleNamespace(deadline=0.0)),  # type: ignore[arg-type]
    "quadnodes": lambda: quadnodes.time_limit(SECONDS),
}


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.parametrize("name", LIMITS)
def test_a_signal_lost_in_a_finaliser_does_not_remove_the_limit(name):  # type: ignore[no-untyped-def]
    lost = []

    class Finaliser:
        def __del__(self) -> None:
            try:
                while True:  # the first signal always lands here
                    time.sleep(0.01)
            finally:
                lost.append(True)

    ended = False
    with contextlib.suppress(Exception, integrate._DirectTimeout), LIMITS[name]():
        Finaliser()  # collected at once
        for _ in range(2000):  # 20 s: far past any limit
            time.sleep(0.01)
        ended = True
    assert lost == [True] and not ended


def test_no_signal_arrives_after_the_block() -> None:
    with clock.stop_at(time.monotonic() + 30):
        pass
    with contextlib.suppress(clock.TimeUp), clock.stop_at(time.monotonic() + 0.02):
        time.sleep(5)
    time.sleep(1.2 * clock.REPEAT)
