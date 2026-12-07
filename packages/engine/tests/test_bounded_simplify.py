"""`derive_expr` bounds each SymPy `simplify`: a stall in polynomial factorisation falls back to `cancel`.

The Reissner-Nordstrom geodesic Lagrangian derived in 4 s for half of the hash seeds and never finished for the
others (SymPy's Wang Hensel lifting, reached from `trigsimp` inside `simplify`); CI shards hung on it. The fallback is
an exact rational normal form, so nothing established changes: the equations are still checked by `check_equations`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import sympy as sp
from minerva_engine import lagrangian
from minerva_engine.lagrangian import _bounded_simplify, check_equations, derive_expr

ROOT = Path(__file__).resolve().parents[3]

x, y = sp.symbols("x y")


def test_a_simplify_that_runs_out_of_time_returns_an_equal_cancelled_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lagrangian, "SIMPLIFY_SECONDS", 0.0)
    e = (x**2 - y**2) / (x - y) + sp.sin(x) ** 2 + sp.cos(x) ** 2
    out = _bounded_simplify(e)
    assert sp.simplify(out - e) == 0  # equal to the input, whatever its form


def test_a_fast_simplify_is_unchanged() -> None:
    e = sp.sin(x) ** 2 + sp.cos(x) ** 2
    assert _bounded_simplify(e) == 1


def test_the_derivation_is_still_verified_when_every_simplify_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lagrangian, "SIMPLIFY_SECONDS", 0.0)
    q, qd, k, m = sp.symbols("q q_dot k m", positive=True)
    d = derive_expr(m * qd**2 / 2 - k * q**2 / 2, ["q"], "t")
    assert all(v.passed for v in check_equations(d))
    assert d.solution is not None
    assert sp.simplify(next(iter(d.solution.values())) + k * q / m) == 0


@pytest.mark.parametrize(
    "seed", ["0", "7"]
)  # two of the seeds that never finished before the bound
def test_the_reissner_nordstrom_effective_potential_finishes_for_seeds_that_used_to_hang(
    seed: str,
) -> None:
    test = (
        "packages/engine/tests/test_effective_potential.py::test_a_general_static_spherical_metric"
    )
    # the child runs exactly this test: no shard or gate selection inherited from the CI job
    env = {k: v for k, v in os.environ.items() if not k.startswith("MINERVA_TEST_")}
    env["PYTHONHASHSEED"] = seed
    run = subprocess.run(  # noqa: S603 (a fixed pytest invocation of this repository's own test)
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", test],
        cwd=ROOT,
        env=env,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert run.returncode == 0, run.stdout.decode()[-2000:]
