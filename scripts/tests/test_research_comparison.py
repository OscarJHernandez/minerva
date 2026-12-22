"""Freeze transfer requests and reject incomplete or confounded before-and-after comparisons."""

from pathlib import Path

import pytest
from minerva_api.agent.evaluation.cases import cases_digest, load_suite
from minerva_api.agent.toolsets import GROUPS, group_of


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import report_research

    return report_research


def test_transfer_inputs_are_frozen_and_distinct():
    cases = load_suite("research_transfer")
    assert cases_digest(cases) == "dfa6fcf7097b"
    assert len({c.prompt for c in cases}) == len(cases) == 40
    # the study is frozen; these groups were added after it
    added_later = {"motion_series", "trajectory"}
    assert {group_of(c.expected_tool) for c in cases} == (set(GROUPS) - added_later) | {None}
    old = {c.prompt for s in ("hybrid_probes", "registry") for c in load_suite(s)}
    for c in cases:
        assert c.prompt not in old
        assert c.reference and c.args and c.expect_card and c.source
        assert c.args.equals == c.reference.arguments


def test_revision_pairing_checks_order_and_fingerprints(comparison):
    cases = load_suite("research_transfer")[:2]
    seeds = [401, 402]
    schedule = list(comparison.schedule(cases, seeds))
    assert [arm for _, _, arm in schedule] == [
        "before",
        "after",
        "after",
        "before",
        "after",
        "before",
        "before",
        "after",
    ]
    rows = [
        dict(
            case=c.id,
            seed=seed,
            arm=arm,
            plan="plan",
            digest="weights",
            model=comparison.MODEL,
            suite=cases_digest(cases),
            params=comparison.SETTINGS.model_dump(),
            result=dict(case_id=c.id, expected_tool=c.expected_tool),
        )
        for c, seed, arm in schedule
    ]
    assert comparison.matched(cases, seeds, rows) == schedule
    for change in (
        dict(seed=400),
        dict(plan="other"),
        dict(digest="other"),
        dict(arm="after"),
        dict(suite="old"),
        dict(params={}),
        dict(model="other"),
    ):
        with pytest.raises(ValueError):
            comparison.matched(cases, seeds, [rows[0] | change, *rows[1:]])
    with pytest.raises(ValueError):
        comparison.matched(cases, seeds, rows[:-1])
    with pytest.raises(ValueError):
        list(comparison.schedule(cases, [401, 401]))


def test_do_not_treat_repeats_as_independent(comparison):
    arm = dict.fromkeys(comparison.METRICS, False) | {"seconds": 1.0}
    pair = {"seed": 401, "before": arm, "after": arm | {"passed": True}}
    assert comparison.summarize([pair])["passed"]["exact_two_sided_p"] == 1
    assert comparison.summarize([pair, pair | {"seed": 402}])["passed"] == dict(
        before=0, after=2, wins=2, losses=0
    )


def test_output_match_requires_completed_reply_and_last_matching_tool(comparison):
    case = next(c for c in load_suite("research_transfer") if c.expected_tool == "limit")
    expected = {"formulas": ["3"]}
    call = dict(status="ok", name="limit", id="a", verified_latex=["3"])
    final = dict(stop_reason="completed", text="See the limit.", trace=[call])
    cards = {"a": dict(tool="limit", data={})}
    check = comparison.output_matches
    assert check(case, expected, dict(final=final, cards=cards))
    for other in (
        {"stop_reason": "timeout"},
        {"text": ""},
        {"trace": [call, call | {"verified_latex": ["-3"]}]},
        {"trace": [call | {"status": "not_verified"}]},
        {"trace": [call | {"name": "simplify"}]},
    ):
        assert not check(case, expected, dict(final=final | other, cards=cards))
    assert not check(case, expected, dict(final=final, cards={}))


def test_output_signature_keeps_variance_and_reduction_scope(comparison):
    from research_outputs import signature

    def contraction(text):
        return signature(
            "tensor_canonicalize", {"data": {"input_text": text, "result_text": "0"}}, ["0"]
        )

    assert contraction("B(i,j)*H(-i,-j)") != contraction("B(-i,-j)*H(i,j)")
    data = dict(
        lagrangian_latex="L",
        coordinates=["x", "y"],
        cyclic=["y"],
        time="t",
        result_latex="R",
        held_fixed=["p_y"],
        reconstruction=[],
        restrictions_latex=["m>0"],
        restrictions_complete=True,
    )
    ref = signature("routh_reduce", {"data": data}, [])
    assert (
        ref
        and signature("routh_reduce", {"data": data | {"reading": {"format": "text"}}}, []) == ref
    )
    for change in (
        {"cyclic": ["x"]},
        {"time": "s"},
        {"result_latex": "-R"},
        {"restrictions_latex": []},
    ):
        assert signature("routh_reduce", {"data": data | change}, []) != ref


def test_original_selection_remains_replayable_as_registry_grows(comparison):
    cases = comparison.requests(True)
    assert len(cases) == 15
    assert cases_digest(cases) == "d443e6b4adb2"
