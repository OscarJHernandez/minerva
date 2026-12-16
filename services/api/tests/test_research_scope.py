"""A revision must not silently recycle old evidence in chat, evaluation or replay."""

from types import SimpleNamespace

import pytest
from minerva_api.agent.refs import ResultStore
from minerva_api.agent.turn_context import turn_context


def user(text):
    return SimpleNamespace(role="user", content={"text": text})


def previous():
    return [
        user("Target: mean\nAssumptions: independent samples"),
        SimpleNamespace(
            role="assistant",
            content={
                "text": "Earlier result",
                "trace": [
                    {
                        "name": "simplify",
                        "id": "a",
                        "arguments": {"assumptions": {"x": ["positive"]}},
                        "for_model": "ok",
                        "verified_latex": ["x"],
                        "result_id": "r7",
                        "status": "ok",
                    }
                ],
                "blocks": [
                    {
                        "kind": "card",
                        "card": {
                            "id": "a",
                            "number": 8,
                            "type": "simplify",
                            "data": {"result_latex": "x"},
                        },
                    }
                ],
            },
        ),
    ]


@pytest.mark.parametrize(
    "replacement",
    ["dependent observations", "a nonabelian group", "a zero bias network", "a dielectric medium"],
)
def test_explicit_revision_expires_evidence_and_reserves_numbers(replacement):
    old = previous()
    before = turn_context(old, "Explain the result")
    assert before.prior_assumptions and before.prior_known and before.prior_evidence
    text = "Replace assumptions: " + replacement + "\nTarget: revised result"
    for turn in (turn_context(old, text), turn_context([*old, user(text)], "Continue")):
        assert not turn.prior_known and not turn.prior_assumptions and not turn.prior_evidence
        assert turn.retired_results == 7 and not turn.prior_results
        assert "independent samples" not in str(turn.history)
        assert replacement in turn.history[-1]["content"]
        store = ResultStore.from_prior(
            turn.prior_results, equations=turn.equations.items, retired_results=turn.retired_results
        )
        assert store.resolve({"latex": "@r7"}).error and store.resolve({"latex": "@e8"}).error
        assert store._next == 8


def test_scope_survives_trimming_and_does_not_read_assistant_labels():
    old = previous()
    old[-1].content["text"] = "Target: second moment"
    turn = turn_context(old, "Stop after: likelihood", max_messages=1)
    assert "target: mean" in turn.history[-1]["content"]
    assert "second moment" not in turn.history[-1]["content"]
    assert "stop after: likelihood" in turn.history[-1]["content"]
    assert turn.prior_known and turn.retired_results == 0
    assert turn_context(old, "Do not replace assumptions: x").prior_known


@pytest.mark.parametrize("line", ["Replace assumptions: dependent", "Assumptions: dependent"])
def test_changed_premises_keep_non_assumption_labels_without_old_evidence(line):
    old = previous()
    text = "Frame: lab\n" + line
    for turn in (turn_context(old, text), turn_context([*old, user(text)], "Continue")):
        note = turn.history[-1]["content"]
        assert "target: mean" in note and "frame: lab" in note
        assert "assumptions: dependent" in note and "independent samples" not in note
        assert not turn.prior_evidence and not turn.prior_results
        assert turn.retired_results == 7
    assert turn_context(old, "Assumptions: independent samples").prior_evidence
