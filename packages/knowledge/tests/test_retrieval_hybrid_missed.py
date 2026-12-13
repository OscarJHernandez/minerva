"""The missed-recall breakdown of a hybrid retriever: closed causes, no false misses, the sums add up."""

from __future__ import annotations

import pytest
from minerva_knowledge.dense import HybridConfig, HybridRetriever, HybridTrace
from minerva_knowledge.kb import Hit, SearchQuery
from minerva_knowledge.retrieval_benchmark import (
    HYBRID_CAUSES,
    RESULT_LIMIT,
    STORED_RANK,
    Dataset,
    Query,
    diagnose_hybrid_miss,
    hybrid_missed_recall,
)


def hit(i: str) -> Hit:
    return Hit(entry_id=i, score=-0.5)


class FakeLexical:
    def __init__(self, answers: dict[str, list[str]]) -> None:
        self.answers = answers

    def search(self, q: SearchQuery) -> list[Hit]:
        return [hit(i) for i in self.answers.get(q.text, [])][: q.limit]


class FakeDense:
    ready = True
    min_cosine = 0.0

    def __init__(self, answers: dict[str, list[tuple[str, float]]]) -> None:
        self.answers = answers

    def search(self, q: SearchQuery) -> list[Hit]:
        return [Hit(entry_id=i, score=-c) for i, c in self.answers.get(q.text, [])][: q.limit]


def make(lex, den, **cfg):  # type: ignore[no-untyped-def]
    return HybridRetriever(FakeLexical(lex), FakeDense(den), HybridConfig(**cfg))  # type: ignore[arg-type]


def test_trace_hits_are_the_search_answer() -> None:
    h = make({"q": ["a", "b"]}, {"q": [("b", 0.9), ("c", 0.8)]})
    q = SearchQuery(text="q", limit=RESULT_LIMIT)
    assert h.trace(q).hits == h.search(q)
    assert h.trace(q).path == "fused"


def test_every_path_maps_to_a_cause_in_the_closed_list() -> None:
    cases = {
        "vetoed": make({"q": ["a"]}, {"q": [("b", 0.2)]}, veto_cosine=0.5),
        "abstained": make({}, {"q": [("b", 0.2)]}, rescue_cosine=0.9),
        "lexical_refusal_no_dense": make({}, {}, min_cosine=0.3),
        "rescued": make({}, {"q": [("b", 0.9), ("c", 0.8)]}, rescue_cosine=0.5, rescue_limit=1),
        "fused": make({"q": ["a"]}, {"q": [("b", 0.9)]}),
    }
    for path, h in cases.items():
        t = h.trace(SearchQuery(text="q", limit=RESULT_LIMIT))
        assert t.path == path
        for entry in ("a", "b", "c", "zzz"):
            assert diagnose_hybrid_miss(t, entry) in HYBRID_CAUSES


def test_causes_follow_the_route() -> None:
    q = SearchQuery(text="q", limit=RESULT_LIMIT)
    rescue = make({}, {"q": [("b", 0.9), ("c", 0.8)]}, rescue_cosine=0.5, rescue_limit=1)
    t = rescue.trace(q)
    assert diagnose_hybrid_miss(t, "c") == HYBRID_CAUSES[4]
    assert diagnose_hybrid_miss(t, "zzz") == HYBRID_CAUSES[6]
    floor = make({"q": ["a"]}, {"q": [("b", 0.9), ("c", 0.1)]}, min_cosine=0.5)
    assert diagnose_hybrid_miss(floor.trace(q), "c") == HYBRID_CAUSES[5]
    veto = make({"q": ["a"]}, {"q": [("b", 0.2)]}, veto_cosine=0.5)
    assert diagnose_hybrid_miss(veto.trace(q), "b") == HYBRID_CAUSES[1]
    assert diagnose_hybrid_miss(HybridTrace("lexical_only", [], []), "a") == HYBRID_CAUSES[0]


def dataset(rel: dict[str, dict[str, int]]) -> Dataset:
    qs = [Query(id=q, text=q, kind="paraphrase", chapter="c", source="s", split="dev") for q in rel]
    return Dataset(queries=tuple(qs), qrels=rel)


def test_recovered_plus_still_missed_is_the_baseline_missed_and_no_returned_pair_is_listed() -> (
    None
):
    data = dataset({"q1": {"a": 3, "b": 2}, "q2": {"c": 2}, "q3": {"d": 3}})
    base = {"q1": ("a",), "q2": (), "q3": ("d",)}
    # the hybrid finds b for q1, still misses c for q2, and loses d for q3
    h = make({}, {})
    answers = {"q1": ("a", "b"), "q2": (), "q3": ()}
    h.trace = lambda q: HybridTrace("fused", [], [hit("zz")])  # type: ignore[method-assign]
    out = hybrid_missed_recall(h, base, answers, data, "dev")
    assert out["recovered"] == {"pairs": 1, "queries": ["q1"]}
    assert out["still_missed"] == {"pairs": 1, "queries": ["q2"]}
    assert out["newly_lost"]["pairs"] == 1 and out["newly_lost"]["queries"] == ["q3"]
    assert out["recovered"]["pairs"] + out["still_missed"]["pairs"] == out["baseline_missed_pairs"]
    assert out["missed_pairs"] == sum(out["by_cause"].values()) == 2
    assert set(out["by_cause"]) == set(HYBRID_CAUSES)
    listed = {(e["query"], e["entry"]) for v in out["examples"].values() for e in v}
    assert ("q1", "b") not in listed and (
        "q1",
        "a",
    ) not in listed  # returned pairs are never missed
    assert listed == {("q2", "c"), ("q3", "d")}
    assert sum(out["newly_lost"]["by_cause"].values()) == out["newly_lost"]["pairs"]


def test_a_grade_one_pair_is_not_a_miss() -> None:
    data = dataset({"q1": {"a": 1}})
    h = make({}, {})
    h.trace = lambda q: HybridTrace("fused", [], [])  # type: ignore[method-assign]
    out = hybrid_missed_recall(h, {"q1": ()}, {"q1": ()}, data, "dev")
    assert out["relevant_pairs"] == 0 and out["missed_pairs"] == 0


def test_committed_report_adds_up() -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "docs/benchmarks/retrieval.json"
    doc = json.loads(path.read_text())
    assert STORED_RANK
    for per_split in doc["hybrid_missed_recall"].values():
        for hm in per_split.values():
            assert set(hm["by_cause"]) == set(HYBRID_CAUSES)
            assert sum(hm["by_cause"].values()) == hm["missed_pairs"]
            assert (
                hm["recovered"]["pairs"] + hm["still_missed"]["pairs"]
                == hm["baseline_missed_pairs"]
            )
            assert hm["still_missed"]["pairs"] + hm["newly_lost"]["pairs"] == hm["missed_pairs"]


@pytest.mark.parametrize("name", ["hybrid-hashing"])
def test_chosen_hybrid_is_in_the_report(name: str) -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "docs/benchmarks/retrieval.json"
    doc = json.loads(path.read_text())
    assert set(doc["hybrid_missed_recall"][name]) == {"dev", "heldout"}
