"""Refuse incomplete or contaminated paired measurements."""

import copy
from pathlib import Path

import pytest
from minerva_api.agent.evaluation.cases import load_suite


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import report_hybrid

    return report_hybrid


def test_paired_report_requires_complete_matched_arms(report):
    cases = load_suite("hybrid_probes")
    case = cases[0]
    scores = dict(offered=True, reached=True, arguments=True, card=True, verification_language=True)
    replay = {
        c.id: dict(
            changed=c == case,
            equal_requests=c != case,
            equal_evidence=True,
            auto=scores,
            hybrid=scores,
        )
        for c in cases
    }
    result = dict(
        case_id=case.id,
        expected_tool=case.expected_tool,
        turn_checks=[scores],
        passed=True,
        completed=True,
        tools=[case.expected_tool],
        stop_reason="completed",
        seconds=1,
        llm_calls=2,
        tokens_in=None,
        tokens_out=10,
    )
    row = dict(
        case=case.id,
        changed=True,
        hybrid=False,
        seed=299,
        model="test",
        params={},
        plan="one",
        result=result,
        observation={
            "final": {"text": "ok", "trace": [{"name": case.expected_tool, "status": "ok"}]}
        },
    )
    other = copy.deepcopy(row)
    other["hybrid"] = True
    other["result"]["passed"] = False

    def measure(*rows):
        return report.compare_suite("hybrid_probes", replay, rows)["live"]

    summary = measure(row, other)
    assert summary["passed"]["losses"] == 1 and summary["passed"]["exact_two_sided_p"] == 1
    assert "tokens_in" not in summary
    for bad in (
        {"seed": 7},
        {"params": {"think": True}},
        {"model": "other"},
        {"plan": "stale"},
        {"changed": False},
        {"hybrid": False},
        {"case": "missing"},
        {"result": result | {"expected_tool": "wrong"}},
    ):
        with pytest.raises(ValueError):
            measure(row, other | bad)
    with pytest.raises(ValueError, match="missing"):
        measure(other)
    replay[case.id]["equal_evidence"] = False
    with pytest.raises(ValueError, match="parity"):
        measure(row, other)


def test_shared_controls_are_never_counted_as_paired_answers(report, monkeypatch):
    cases = load_suite("hybrid_probes")
    monkeypatch.setattr(report, "load_suite", lambda suite: cases[:2])
    monkeypatch.setattr(
        report,
        "extract",
        lambda row: dict.fromkeys(
            (
                "offered",
                "reached",
                "arguments",
                "card",
                "completed",
                "passed",
                "completed_with_ok_tool",
            ),
            False,
        ),
    )
    paired = {"details": [{"case": cases[0].id}], "plan": "v1"}
    control = {"case": cases[1].id, "hybrid": False, "changed": False, "plan": "v1"}

    def run(rows):
        return report.shared_controls("hybrid_probes", paired, rows)

    assert run([control])["cases"] == 1
    for invalid in (
        [],
        [control, control],
        [control | {"case": cases[0].id}],
        [control | {"hybrid": True}],
        [control | {"changed": True}],
        [control | {"plan": "v2"}],
    ):
        with pytest.raises(ValueError):
            run(invalid)
