"""The capability record must match what the engine does today.

If this fails, behaviour changed (or docs/capabilities.yaml did) without regenerating the record:
run `uv run python scripts/capabilities.py` and review the diff in docs/capabilities.md.

Two tiers. Every pull request runs the cheap tests: the stored record is read, never rebuilt, and checked for
consistency (the Markdown is the rendering of the stored JSON; the JSON follows the YAML's ids, titles, prose and
statuses; the structural rules). `test_generated_files_are_up_to_date` runs every example through the engine (minutes)
and compares the result with the stored record: it is the gate `capabilities` of `scripts/test_gates.json`, so it runs
on a pull request that changes the examples, the generator or any engine or handbook source, and always in the nightly
workflow (`MINERVA_TEST_TIER=extended`).
"""

import difflib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location(
    "capabilities", Path(__file__).resolve().parents[1] / "capabilities.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    """The stored record. Not rebuilt: `test_generated_files_are_up_to_date` proves it equals a rebuild."""
    stored: dict[str, Any] = json.loads(MODULE.JSON_OUT.read_text())
    return stored


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    # Every example runs through the engine (minutes). CI runs them in several processes (the record is the same).
    jobs = int(os.environ.get("MINERVA_CAPABILITIES_JOBS", "1"))
    rebuilt: dict[str, Any] = MODULE.build(jobs)
    return rebuilt


def _stale_report(data: dict[str, Any], stale: list[str]) -> str:
    """What differs, line by line (first lines only): a failure on a slow runner names the example that changed
    instead of only the files."""
    outputs = {
        str(MODULE.MARKDOWN.relative_to(MODULE.ROOT)): MODULE.render_markdown(data),
        str(MODULE.JSON_OUT.relative_to(MODULE.ROOT)): MODULE.render_json(data),
    }
    parts = []
    for relative in stale:
        path = MODULE.ROOT / relative
        committed = path.read_text().splitlines() if path.exists() else []
        diff = list(
            difflib.unified_diff(
                committed,
                outputs[relative].splitlines(),
                "committed",
                "generated",
                lineterm="",
                n=0,
            )
        )
        parts.append(
            f"{relative}: {len(diff)} differing lines\n"
            + "\n".join(line[:240] for line in diff[:30])
        )
    return "\n".join(parts)


def test_generated_files_are_up_to_date(built: dict[str, Any]) -> None:
    stale = MODULE.stale_outputs(built)
    assert stale == [], "run: uv run python scripts/capabilities.py\n" + _stale_report(built, stale)


def test_the_markdown_and_the_json_are_the_rendering_of_one_record(data: dict[str, Any]) -> None:
    stale = MODULE.stale_outputs(data)
    assert stale == [], (
        "the stored files disagree with each other: run: uv run python scripts/capabilities.py\n"
        + _stale_report(data, stale)
    )


def test_the_stored_record_follows_the_yaml_it_was_generated_from(data: dict[str, Any]) -> None:
    """Everything in the record that comes from the YAML, not from running an example (those are the full test's)."""
    from minerva_knowledge import KnowledgeBase

    spec = yaml.safe_load(MODULE.SOURCE.read_text())
    assert data["handbook_entries"] == len(KnowledgeBase.load().entries)
    assert [g["id"] for g in data["groups"]] == [g["id"] for g in spec["groups"]]
    for group, source in zip(data["groups"], spec["groups"], strict=True):
        assert group["title"] == source["title"]
        assert group["summary"] == " ".join(source["summary"].split())
    assert [c["id"] for c in data["capabilities"]] == [c["id"] for c in spec["capabilities"]]
    for cap, source in zip(data["capabilities"], spec["capabilities"], strict=True):
        where = cap["id"]
        assert cap["title"] == source["title"], where
        assert cap["status"] == source["status"], where
        assert cap["group"] == source["group"], where
        assert cap["where"] == [MODULE.WHERE[w] for w in source.get("where", [])], where
        assert cap["needs_model"] == bool(source.get("needs_model", False)), where
        assert cap["summary"] == " ".join(source["summary"].split()), where
        assert cap["limits"] == [" ".join(i.split()) for i in source.get("limits", [])], where
        assert [e["id"] for e in cap["examples"]] == [e["id"] for e in source.get("examples", [])]
        for example, ex in zip(cap["examples"], source.get("examples", []), strict=True):
            assert (example["title"], example["op"]) == (ex["title"], ex["op"]), ex["id"]
            assert example["assumptions"] == MODULE._assumptions_text(ex.get("assumptions") or {})
            if ex.get("note"):
                assert " ".join(str(ex["note"]).split()) in example["notes"], ex["id"]


def test_planned_capabilities_have_no_examples_and_refusals_are_recorded(
    data: dict[str, Any],
) -> None:
    for cap in data["capabilities"]:
        if cap["status"] == "planned":
            assert cap["examples"] == []
    statuses = {ex["status"] for cap in data["capabilities"] for ex in cap["examples"]}
    # What Minerva declines to do is part of what it does: at least one refusal of each kind.
    assert {"parse_error", "unsupported", "conditions_not_satisfied", "unchanged"} <= statuses


def test_every_capability_has_a_known_group_and_no_group_is_empty(data: dict[str, Any]) -> None:
    group_ids = [g["id"] for g in data["groups"]]
    assert len(set(group_ids)) == len(group_ids)
    used = {cap["group"] for cap in data["capabilities"]}
    assert used <= set(group_ids), "a capability names a group that is not declared"
    assert set(group_ids) <= used, "a declared group has no capability"
    # Group ids become page anchors next to capability ids, so they must not collide.
    assert not set(group_ids) & {cap["id"] for cap in data["capabilities"]}


def test_formula_image_examples_use_the_strict_parser(data: dict[str, Any]) -> None:
    cap = next(c for c in data["capabilities"] if c["id"] == "formula-image")
    statuses = {ex["id"]: ex["status"] for ex in cap["examples"]}
    assert statuses == {"image-read-clean": "ok", "image-read-ambiguous": "parse_error"}


class _CutEngine:
    """Stands in for an engine whose discovery ladder hit its wall-clock deadline (a busy runner)."""

    def __init__(self, cut_times: int) -> None:
        self.calls = 0
        self.cut_times = cut_times

    def discover_invariants(self, *args: Any, **kwargs: Any) -> Any:
        from minerva_engine.discovery import DiscoveryReport, TierRecord

        self.calls += 1
        cut = self.calls <= self.cut_times
        return DiscoveryReport(
            status="ok",  # type: ignore[arg-type]
            tiers=[TierRecord(index=0, code="d1p1h1t0", description="x", unknowns=1)],
            stop_reason="time_budget" if cut else "ladder_exhausted",
        )


_DISCOVERY_SPEC = {"id": "x", "input": "L", "coordinates": ["q"], "title": "t", "op": "discovery"}


def test_a_discovery_search_cut_by_the_clock_is_refused_not_printed_shorter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE, "DISCOVERY_RETRY_PAUSE", 0.0)
    engine = _CutEngine(cut_times=10**6)
    with pytest.raises(MODULE.TimeCutError, match="cut by its time budget"):
        MODULE.run_discovery(_DISCOVERY_SPEC, engine, None)
    assert engine.calls == MODULE.DISCOVERY_ATTEMPTS


def test_a_cut_that_does_not_repeat_is_rerun_and_only_the_complete_report_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE, "DISCOVERY_RETRY_PAUSE", 0.0)
    engine = _CutEngine(cut_times=1)
    MODULE.run_discovery(_DISCOVERY_SPEC, engine, None)
    assert engine.calls == 2


def test_relation_deadline_marks_an_otherwise_complete_discovery_as_cut():
    from minerva_engine.independence import IndependenceReport

    report = _CutEngine(cut_times=0).discover_invariants()
    report.independence = IndependenceReport(relation_search_timed_out=True)
    assert MODULE._time_cut(report)
    report.independence.relation_search_timed_out = False
    assert not MODULE._time_cut(report)
