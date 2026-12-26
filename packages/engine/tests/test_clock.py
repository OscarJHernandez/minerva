"""Python discards an exception raised inside a finaliser, so a time limit must survive losing one signal."""

import contextlib
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from minerva_engine import clock, integrate
from minerva_engine.approx import quadnodes
from minerva_engine.clock import TimeUp, stop_after, stop_at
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


INTERRUPTED = """
import sympy as sp
from minerva_engine import clock
from sympy.integrals import meijerint

def interrupted(table):  # what a timer does when it fires while SymPy fills the table
    table[None] = []
    raise clock.TimeUp

meijerint._create_lookup_table = interrupted
x, k = sp.symbols("x k", real=True)
try:
    sp.integrate(sp.exp(-(x**2) / 4) * sp.exp(sp.I * k * x), (x, -sp.oo, sp.oo))
except clock.TimeUp:
    pass
print(sp.integrate(sp.exp(-(x**2) / 4) * sp.exp(sp.I * k * x), (x, -sp.oo, sp.oo)).has(sp.Integral))
"""


def test_an_interrupted_integral_does_not_spoil_the_later_ones() -> None:
    """A fresh process: SymPy keeps its table of G-functions for the life of the process."""
    ran = subprocess.run([sys.executable, "-c", INTERRUPTED], capture_output=True, text=True)  # noqa: S603
    assert ran.returncode == 0 and ran.stdout.strip() == "False", ran.stderr


def _busy(until: float) -> None:
    """Work until `until`, in a function of its own.

    CPython 3.13 leaves the last jump of a loop written directly in a `with` body out of its exception table, so a
    signal that lands on that jump escapes the `with` (`pytest.raises` never sees it). From a call it cannot.
    """
    while time.monotonic() < until:
        pass


def test_a_step_with_its_own_time_leaves_the_outer_limit_running() -> None:
    started = time.monotonic()
    with pytest.raises(TimeUp), stop_at(started + 0.6):
        with pytest.raises(TimeUp), stop_after(0.1):
            _busy(started + 20)
        _busy(started + 20)
    assert time.monotonic() - started < 15
