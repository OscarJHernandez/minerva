"""The retrieval metrics against values worked out by hand."""

from __future__ import annotations

import math

import pytest
from minerva_knowledge.retrieval_eval import (
    QueryRecord,
    abstention,
    compare_runs,
    dcg,
    latency_summary,
    ndcg_at_k,
    per_query_metrics,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    slice_table,
    success_at_k,
    time_calls,
    unjudged_share,
)

GRADES = {"a": 3, "b": 2, "c": 1}


def test_recall_counts_only_grade_two_and_up() -> None:
    assert recall_at_k(["x", "a", "c"], GRADES, 3) == 0.5  # a found, b missing, c is not "relevant"
    assert recall_at_k(["a", "b"], GRADES, 1) == 0.5
    assert recall_at_k(["a", "b"], GRADES, 2) == 1.0


def test_no_relevant_entry_means_no_value() -> None:
    assert recall_at_k(["a"], {"a": 1}, 5) is None
    assert reciprocal_rank(["a"], {}) is None
    assert ndcg_at_k(["a"], {}, 5) is None
    assert success_at_k(["a"], {}, 5) is None
    assert precision_at_k(["a"], {}, 5) is None


def test_empty_result_list() -> None:
    assert recall_at_k([], GRADES, 10) == 0.0
    assert reciprocal_rank([], GRADES) == 0.0
    assert ndcg_at_k([], GRADES, 10) == 0.0
    assert precision_at_k([], GRADES, 3) == 0.0
    assert unjudged_share([], GRADES, 10) is None


def test_reciprocal_rank_is_the_first_relevant_position() -> None:
    assert reciprocal_rank(["x", "y", "b"], GRADES) == pytest.approx(1 / 3)
    assert reciprocal_rank(["c", "a"], GRADES) == 0.5  # c is only grade 1


def test_ndcg_by_hand() -> None:
    # gains: a=7, b=3, c=1. Ideal order a, b, c.
    ideal = 7 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    got = 3 / math.log2(2) + 7 / math.log2(3)  # ranked b, a
    assert ndcg_at_k(["b", "a"], GRADES, 3) == pytest.approx(got / ideal)
    assert ndcg_at_k(["a", "b", "c"], GRADES, 3) == pytest.approx(1.0)
    assert dcg(["a"], GRADES, 5) == 7.0


def test_ndcg_cut_off_uses_the_ideal_of_the_same_length() -> None:
    assert ndcg_at_k(["a"], GRADES, 1) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], GRADES, 1) == 0.0


def test_unjudged_share_is_about_pairs_with_no_judgement() -> None:
    assert unjudged_share(["a", "x", "y", "c"], GRADES, 4) == 0.5


def test_precision_counts_positions_not_hits() -> None:
    assert precision_at_k(["a"], GRADES, 3) == pytest.approx(1 / 3)


def _rec(qid: str, ranked: tuple[str, ...], grades: dict[str, int], kind: str = "k") -> QueryRecord:
    return QueryRecord(qid, ranked, grades, negative=not grades, slices={"kind": kind})


def test_abstention_precision_and_recall() -> None:
    records = [
        _rec("n1", (), {}),  # right: nothing for a negative
        _rec("n2", ("a",), {}),  # wrong: answered a negative
        _rec("p1", (), {"a": 3}),  # wrong: nothing for a positive
        _rec("p2", ("a",), {"a": 3}),
    ]
    ab = abstention(records)
    assert (ab.negatives, ab.positives) == (2, 2)
    assert ab.precision is not None and ab.precision.value == 0.5  # 1 of the 2 empty answers
    assert ab.recall is not None and ab.recall.value == 0.5  # 1 of the 2 negatives
    assert ab.false_abstention is not None and ab.false_abstention.value == 0.5


def test_abstention_with_no_empty_answer_has_no_precision() -> None:
    ab = abstention([_rec("n", ("a",), {}), _rec("p", ("a",), {"a": 3})])
    assert ab.precision is None
    assert ab.recall is not None and ab.recall.value == 0.0


def test_negative_queries_do_not_enter_the_means() -> None:
    metrics = per_query_metrics(_rec("p", ("a",), {"a": 3}))
    assert metrics["mrr"] == 1.0 and metrics["recall@1"] == 1.0 and metrics["unjudged@10"] == 0.0


def test_slice_table_groups_and_counts() -> None:
    records = [
        _rec("a", ("a",), {"a": 3}, "kw"),
        _rec("b", ("x",), {"a": 3}, "kw"),
        _rec("c", (), {}, "neg"),
    ]
    table = slice_table(records, "kind")
    assert table["kw"]["queries"] == 2 and table["kw"]["positives"] == 2
    assert table["kw"]["success@1"]["value"] == 0.5  # type: ignore[index]
    assert table["neg"]["negatives"] == 1 and table["neg"]["abstention_recall"]["value"] == 1.0  # type: ignore[index]


def test_compare_runs_is_paired_and_counts_decision_changes() -> None:
    base = [_rec(f"p{i}", ("x",), {"a": 3}) for i in range(12)] + [_rec("n", ("a",), {})]
    new = [_rec(f"p{i}", ("a",), {"a": 3}) for i in range(12)] + [_rec("n", (), {})]
    out = compare_runs(base, new)
    assert out["shared_queries"] == 13
    mrr = out["metrics"]["mrr"]  # type: ignore[index]
    assert mrr["base"] == 0.0 and mrr["new"] == 1.0 and mrr["verdict"] == "better"
    decisions = out["decision_accuracy"]  # type: ignore[index]
    assert decisions["gained"] == 1 and decisions["lost"] == 0


def test_compare_runs_ignores_queries_only_one_run_answered() -> None:
    base = [_rec("p1", ("a",), {"a": 3})]
    new = [_rec("p1", ("a",), {"a": 3}), _rec("p2", ("a",), {"a": 3})]
    assert compare_runs(base, new)["shared_queries"] == 1


def test_percentile_interpolates() -> None:
    assert percentile([], 0.5) == 0.0
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.95) == pytest.approx(4.8)


def test_latency_summary_and_injected_clock() -> None:
    ticks = iter([0.0, 0.010, 0.010, 0.040])
    samples = time_calls(lambda _t: None, ["a", "b"], lambda: next(ticks))
    assert samples == pytest.approx([10.0, 30.0])
    assert latency_summary(samples)["p50_ms"] == 20.0
    assert latency_summary([])["calls"] == 0
