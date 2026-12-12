"""The offline orchestration suite (agent/evaluation/offline.py) against its stored reports.

`docs/benchmarks/orchestration-offline.json` is the current deterministic result; the `-baseline` file is the
same trajectories run on the code before the reliability work. A change that moves a deterministic field
(calls, estimated tokens, marks, correctness) fails here until the report is regenerated and the diff
reviewed: `uv run python scripts/eval_offline.py --json-out docs/benchmarks/orchestration-offline.json
--out docs/benchmarks/orchestration-offline.md`. Timings are never compared.
"""

import json
import os
from pathlib import Path

import pytest
from minerva_api.agent.evaluation import offline
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

DOCS = Path(__file__).resolve().parents[3] / "docs" / "benchmarks"


@pytest.fixture(scope="module")
def report() -> dict:  # type: ignore[type-arg]
    ctx = ToolContext(
        engine=Engine(Limits(timeout_seconds=120, max_concurrency=2)), kb=KnowledgeBase.load()
    )
    return offline.run_suite(ctx)


def test_the_stored_report_is_current(report: dict) -> None:  # type: ignore[type-arg]
    if os.getenv("GITHUB_EVENT_NAME") == "pull_request" and (
        path := os.getenv("GITHUB_STEP_SUMMARY")
    ):
        from scripts.reliability_summary import comparison

        with Path(path).open("a") as summary:
            summary.write(comparison(DOCS, report))
    stored = json.loads((DOCS / "orchestration-offline.json").read_text())
    assert offline.deterministic_view(report) == offline.deterministic_view(stored)


def test_every_trajectory_ends_mathematically_correct(report: dict) -> None:  # type: ignore[type-arg]
    wrong = [
        r["id"] for r in report["results"] if not r["deterministic"]["math_ok"] and not r["pending"]
    ]
    assert wrong == []


# The recorded failure replayed on the code before the work (first baseline, 56b1ea4).
ORIGINAL_FAILURE_TOKENS = 63_933


def test_a_pending_trajectory_still_fails_and_says_why(report: dict) -> None:  # type: ignore[type-arg]
    """Strict: a trajectory marked pending that now ends correct must have its marker removed."""
    passing = [r["id"] for r in report["results"] if r["pending"] and r["deterministic"]["math_ok"]]
    assert passing == []


def test_nothing_got_worse_than_the_baseline(report: dict) -> None:  # type: ignore[type-arg]
    baseline = json.loads((DOCS / "orchestration-offline-baseline.json").read_text())
    regressions = [
        line for line in offline.compare(baseline, report) if line.startswith("REGRESSION")
    ]
    assert regressions == []


def test_the_recorded_failure_now_costs_at_most_half_the_input_tokens(report: dict) -> None:  # type: ignore[type-arg]
    """The supplied example: 58 009 input tokens over 4 model calls, 0 of the equations backed.

    Its replay on the code before this work (56b1ea4, the first baseline, in the git history of
    orchestration-offline-baseline.json) estimated 63 933 input tokens with 0% of the equations backed. The
    baseline file has since been refreshed to a later main, so those two numbers are fixed here.
    """
    after = next(r for r in report["results"] if r["id"] == "pendulum-routed-latex")
    assert after["deterministic"]["model_calls"] == 1 and after["deterministic"]["tool_calls"] == 1
    assert after["deterministic"]["est_tokens_in"] <= ORIGINAL_FAILURE_TOKENS / 2
    assert after["deterministic"]["evidence_pct"] == 100.0
