import json
from pathlib import Path

from scripts import agent_health, reliability_summary


def test_summary_joins_only_chat_turns_and_never_renders_content() -> None:
    turn = dict(
        event="chat_turn",
        trace_id="private",
        model="<test>",
        user_id="personal",
        status="ok",
        stop_reason="completed",
        cost_usd=0.05,
    )
    agent = dict(
        event="agent.completed",
        trace_id="private",
        tools_called=["simplify"],
        failed_tools=["simplify"],
        llm_ms=51,
        formulas=3,
        formulas_with_evidence=2,
    )
    result = agent_health.summarize(
        [
            "bad json",
            "[]",
            json.dumps(turn),
            json.dumps(agent),
            json.dumps(turn),
            json.dumps({**agent, "trace_id": "direct", "tools_called": ["other"]}),
        ]
    )
    assert "private" not in result and "personal" not in result and "other" not in result
    assert "&lt;test&gt;" in result and "$0.05000 (1)" in result
    assert "2/3 (66.7%)" in result and "simplify</td><td>1</td><td>1/1" in result
    assert "51</td>" in result
    assert "No chat turns" in agent_health.summarize([])


def test_comparison_uses_live_replay_counts() -> None:
    docs = Path(__file__).resolve().parents[2] / "docs/benchmarks"
    report = json.loads((docs / "orchestration-offline-baseline.json").read_text())
    report["summary"]["invalid_calls"] += 1
    row = next(
        line
        for line in reliability_summary.comparison(docs, report).splitlines()
        if "Invalid tool calls" in line
    )
    assert row.endswith("| +1 |")
