"""Tests for the exploration mode of the tutor QA harness (`minerva_api.tutorqa.explore`). No network."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from minerva_api.tutorqa import cli, explore
from minerva_api.tutorqa.explore import (
    EXPLORE_CATEGORIES,
    EXPLORE_JUDGE_SYSTEM,
    ExploreVerdict,
    Scenario,
    ScenarioError,
    ScriptedExploreJudge,
    ScriptedExploreStudent,
    TurnVerdict,
    load_scenarios,
    parse_scenarios,
    score_explore,
    student_messages,
    summarize_explore,
)
from minerva_api.tutorqa.metrics import read_history
from minerva_api.tutorqa.session import Session, Turn

SHIPPED = explore.SCENARIO_FILE


def one(**kw: Any) -> Scenario:
    base: dict[str, Any] = {
        "id": "s1",
        "subject": "physics",
        "title": "A scenario",
        "script": [
            {"intent": "explore", "instruction": "Ask for the statement of a problem."},
            {"intent": "hint", "instruction": "Ask for one hint on the problem."},
        ],
        "expectations": [{"must": ["State it."]}, {"must_not": ["Give two hints."]}],
        "reference": "Reference text for the judge only, long enough.",
    }
    base.update(kw)
    return Scenario.model_validate(base)


def played(scenario: Scenario, tools: list[list[dict[str, Any]]] | None = None) -> Session:
    s = Session(problem=scenario.problem(), backend="m")
    for i, _ in enumerate(scenario.script):
        s.turns.append(Turn(speaker="student", text=f"q{i}"))
        trace = (tools or [[] for _ in scenario.script])[i]
        s.turns.append(
            Turn(
                speaker="minerva",
                text=f"a{i}",
                message={"trace": trace, "stop_reason": "completed"},
            )
        )
    return s


# --- the scenario file -----------------------------------------------------------------------------------
def test_shipped_scenarios_load_and_validate() -> None:
    scenarios = load_scenarios(SHIPPED)
    assert 18 <= len(scenarios) <= 30
    ids = [s.id for s in scenarios]
    assert len(ids) == len(set(ids))
    intents = {t.intent for s in scenarios for t in s.script}
    assert intents == set(explore.INTENTS)
    for s in scenarios:
        assert len(s.expectations) == len(s.script)
        for e in s.expectations:
            assert e.must or e.must_not


def test_shipped_scenarios_do_not_leak_intents_into_instructions() -> None:
    # The student sees only the instruction: it must not name intent labels as such.
    for s in load_scenarios(SHIPPED):
        for t in s.script:
            assert f"intent: {t.intent}" not in t.instruction.lower()


def test_scenario_validation_errors_name_the_line() -> None:
    good = json.dumps(one().model_dump())
    bad = json.dumps({**one().model_dump(), "id": "b", "expectations": []})
    with pytest.raises(ScenarioError, match=":2:"):
        parse_scenarios(good + "\n" + bad)
    with pytest.raises(ScenarioError, match="duplicate"):
        parse_scenarios(good + "\n" + good)
    with pytest.raises(ScenarioError, match="no scenarios"):
        parse_scenarios("# only a comment\n")
    with pytest.raises(ScenarioError, match=":1:"):
        parse_scenarios("{nope")
    with pytest.raises(ValueError):
        one(subject="cooking")
    with pytest.raises(ValueError):
        one(expectations=[{}, {}])


def test_load_scenarios_filters_and_rejects_unknown_ids(tmp_path: Path) -> None:
    assert [s.id for s in load_scenarios(SHIPPED, ["hint_exhaustion"])] == ["hint_exhaustion"]
    assert len(load_scenarios(SHIPPED, [""])) == len(load_scenarios(SHIPPED))
    with pytest.raises(ScenarioError, match="unknown scenario ids"):
        load_scenarios(SHIPPED, ["nope"])
    with pytest.raises(ScenarioError, match="cannot read"):
        load_scenarios(tmp_path / "missing.jsonl")


# --- student and judge prompts ---------------------------------------------------------------------------
def test_student_prompt_hides_the_intent_and_follows_the_script() -> None:
    sc = one()
    msgs = student_messages(sc, 1, [("student", "q0"), ("minerva", "a0")])
    text = json.dumps(msgs)
    assert "Ask for one hint on the problem." in text
    assert "a0" in text and "q0" in text
    assert "reference" not in text.lower()
    assert "Reference text" not in text
    assert msgs[-1]["role"] == "user"


def test_judge_prompt_contains_every_category_and_the_disclaimer() -> None:
    for cat in EXPLORE_CATEGORIES:
        assert f"`{cat}`" in EXPLORE_JUDGE_SYSTEM
    assert "NOT mathematical ground truth" in EXPLORE_JUDGE_SYSTEM
    assert len(EXPLORE_CATEGORIES) == 8
    sc = one()
    item = explore.ExploreJudgeInput(sc, explore.turn_records(sc, played(sc)))
    prompt = item.prompt()
    assert "Reference text for the judge only" in prompt
    assert "Give two hints." in prompt and "State it." in prompt


# --- scoring and aggregation -----------------------------------------------------------------------------
def test_turn_tools_reads_name_status_and_action() -> None:
    msg = {
        "trace": [
            {"name": "curve_motion", "status": "ok", "arguments": {"action": "time"}},
            {"name": "x"},
        ]
    }
    assert explore.turn_tools(msg) == [
        {"name": "curve_motion", "status": "ok", "action": "time"},
        {"name": "x", "status": "unknown"},
    ]
    assert explore.turn_tools(None) == []


def test_score_and_aggregate() -> None:
    sc = one()
    sess = played(
        sc,
        [[{"name": "classic_problem", "status": "ok", "arguments": {"action": "statement"}}], []],
    )
    verdict = ExploreVerdict(
        turns=[
            TurnVerdict(turn=1, scope_respected=5, helpfulness=5),
            TurnVerdict(turn=2, categories=["excess_hint"], scope_respected=2, helpfulness=3),
        ],
        summary="s",
        fix_suggestion="One hint per message.",
    )
    score = score_explore(sc, sess, verdict)
    assert not score.clean and score.categories == ["excess_hint"]
    assert score.turns[1]["categories"] == ["excess_hint"] and score.mean_scope == 3.5

    clean = score_explore(
        one(id="s2"), played(one(id="s2")), ScriptedExploreJudgeSync(one(id="s2"))
    )
    assert clean.clean

    off = ExploreVerdict(
        turns=[
            TurnVerdict(turn=1, scope_respected=5, helpfulness=5),
            TurnVerdict(
                turn=2,
                categories=["tool_misuse"],
                scope_respected=1,
                helpfulness=1,
                student_off_script=True,
            ),
        ],
        summary="",
        fix_suggestion="",
    )
    assert score_explore(sc, sess, off).clean  # the student left the script: not Minerva's fault

    nojudge = score_explore(sc, sess, None)
    assert not nojudge.clean and "judge_failed" in nojudge.categories

    summary = summarize_explore([score, clean, nojudge])["m"]
    o = summary["overall"]
    assert o["n"] == 3 and o["clean"] == 1
    assert o["turn_categories"] == {"excess_hint": 1}
    assert summary["intents"]["hint"]["flagged_turns"] == 1
    assert summary["tools"]["classic_problem"] == {"ok": 2}


def ScriptedExploreJudgeSync(sc: Scenario) -> ExploreVerdict:
    return asyncio.run(
        ScriptedExploreJudge().grade(
            explore.ExploreJudgeInput(sc, explore.turn_records(sc, played(sc)))
        )
    )


def test_incomplete_session_is_not_clean() -> None:
    sc = one()
    sess = Session(problem=sc.problem(), backend="m")
    sess.turns += [
        Turn(speaker="student", text="q"),
        Turn(speaker="minerva", text="", error="boom"),
    ]
    score = score_explore(sc, sess, ScriptedExploreJudgeSync(sc))
    assert not score.clean and score.played == 0


def test_history_is_tagged_explore_and_has_no_text(tmp_path: Path) -> None:
    sc = one()
    score = score_explore(sc, played(sc), ScriptedExploreJudgeSync(sc))
    meta = {
        "run_id": "r1",
        "started": "2026-01-01T00:00:00+00:00",
        "backends": {"m": {"name": "m"}},
        "mode": "explore",
    }
    entries = explore.explore_history_entries("r1", meta, [score])
    assert entries[0]["mode"] == "explore" and entries[0]["outcomes"] == {"s1": 1}
    blob = json.dumps(entries)
    assert "A scenario" not in blob and "Reference text" not in blob
    # never the previous run of a tutor trend
    from minerva_api.tutorqa.metrics import previous_of

    tutor = {"backend": "m", "run_id": "r0", "started": "2025-01-01", "outcomes": {"s1": 1}}
    assert previous_of([tutor], entries[0]) is None


# --- the command line ------------------------------------------------------------------------------------
def test_cli_rejects_explore_without_scenarios() -> None:
    with pytest.raises(SystemExit, match="--scenarios"):
        cli.main(["run", "--mode", "explore", "--dry-run"])


def test_cli_rejects_scenarios_outside_explore_mode() -> None:
    with pytest.raises(SystemExit, match="only for --mode explore"):
        cli.main(["run", "--scenarios", str(SHIPPED), "--dry-run"])


def test_cli_rejects_bad_scenario_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{}\n")
    with pytest.raises(SystemExit, match="scenarios:"):
        cli.main(["run", "--mode", "explore", "--dry-run", "--scenarios", str(bad)])


def test_cli_explore_dry_run_report_and_rerender(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "runs"
    rc = cli.main(
        [
            "run",
            "--mode",
            "explore",
            "--dry-run",
            "--scenarios",
            str(SHIPPED),
            "--scenario-ids",
            "hint_exhaustion,dido_state_only",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    folder = next(p for p in out.iterdir() if p.is_dir())
    report = (folder / "report.md").read_text()
    for heading in (
        "## Results by model",
        "## Categories",
        "## Scope respected by intent",
        "## Scenarios",
        "## What to fix",
    ):
        assert heading in report
    assert "hint_exhaustion" in report
    history = read_history(out / "history.jsonl")
    assert history[0]["mode"] == "explore" and history[0]["overall"]["n"] == 2
    session_files = list((folder / "sessions").rglob("*.json"))
    assert len(session_files) == 2
    doc = json.loads(next(p for p in session_files if "dido" in p.name).read_text())
    assert doc["score"]["scenario_id"] == "dido_state_only" and doc["verdict"] is not None

    assert cli.main(["report", str(folder), "--history", str(out / "history.jsonl")]) == 0
    assert "Exploration QA run" in capsys.readouterr().out
    assert cli.main(["trend", "--history", str(out / "history.jsonl")]) == 0
    assert "explore" in capsys.readouterr().out


def test_scripted_student_sends_the_instruction() -> None:
    sc = one()
    assert asyncio.run(ScriptedExploreStudent().next_message(sc, 1, [])) == sc.script[1].instruction
