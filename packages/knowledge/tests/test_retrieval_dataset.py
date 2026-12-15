"""The retrieval ground truth is consistent, covers the handbook, and the held-out split stays the benchmark's."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pytest
from minerva_knowledge import retrieval_benchmark as rb
from minerva_knowledge.benchmark import load_search_cases
from minerva_knowledge.kb import Fts5Retriever, KnowledgeBase
from minerva_knowledge.loader import load_entries

SRC = Path(rb.__file__).parent
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


@pytest.fixture(scope="module")
def data(kb: KnowledgeBase) -> rb.Dataset:
    return rb.load_full_dataset([e.id for e in kb.entries])


def test_dataset_is_consistent_and_large_enough(data: rb.Dataset) -> None:
    assert len(data.queries) >= 300
    negatives = [q for q in data.queries if q.kind == "negative"]
    assert len(negatives) >= 60
    assert all(not data.qrels.get(q.id) for q in negatives)
    assert {q.split for q in data.queries} == {"dev", "heldout"}
    # a query is in one split and its text is unique
    assert len({q.id for q in data.queries}) == len(data.queries)
    assert len({q.text.strip().lower() for q in data.queries}) == len(data.queries)


def test_every_kind_and_both_splits_are_populated(data: rb.Dataset) -> None:
    by = Counter((q.kind, q.split) for q in data.queries)
    for kind in ("keyword", "question", "paraphrase", "notation", "negative"):
        assert by[(kind, "dev")] >= 10 and by[(kind, "heldout")] >= 10, kind


def test_every_chapter_with_entries_is_covered(data: rb.Dataset) -> None:
    chapters = {e.chapter for e in load_entries()}
    covered = {q.chapter for q in data.queries if q.chapter != "none"}
    assert chapters <= covered, sorted(chapters - covered)


def test_qrels_name_real_entries_and_grades(data: rb.Dataset, kb: KnowledgeBase) -> None:
    known = {e.id for e in kb.entries}
    for grades in data.qrels.values():
        assert grades and set(grades) <= known and set(grades.values()) <= {1, 2, 3}
        assert max(grades.values()) >= 2, "a positive query needs one answer at grade 2 or 3"


def test_existing_search_cases_are_in_the_set_and_in_dev(data: rb.Dataset) -> None:
    texts = {q.text: q for q in data.queries}
    cases = load_search_cases()
    present = [c for c in cases if c.query in texts]
    assert len(present) >= 30
    assert all(
        texts[c.query].split == "dev" and texts[c.query].source == "search-case" for c in present
    )


def test_dev_loader_refuses_the_held_out_split() -> None:
    with pytest.raises(rb.DatasetError):
        rb.load_dataset(splits=("dev", "heldout"))
    only_dev = rb.load_dataset(splits=("dev",))
    assert {q.split for q in only_dev.queries} == {"dev"}


def test_only_the_benchmark_may_read_the_held_out_split() -> None:
    """Tuning code must not touch the held-out split: it may not import the loader of both splits or name it."""
    allowed = {"retrieval_benchmark.py", "__main__.py"}
    offenders = []
    for path in SRC.glob("*.py"):
        if path.name in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            imports_both = (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.endswith("retrieval_benchmark")
                and any(a.name == "load_full_dataset" for a in node.names)
            )
            if imports_both:
                offenders.append(path.name)
            if isinstance(node, ast.Constant) and node.value == "heldout":
                offenders.append(f"{path.name}: names the held-out split")
    assert not offenders, offenders


def test_calibration_reads_dev_only() -> None:
    source = (SRC / "retrieval_study.py").read_text(encoding="utf-8")
    calibrate = source[source.index("def calibrate(") : source.index("def _dense_with_floor")]
    assert "heldout" not in calibrate and "load_full_dataset" not in calibrate
    assert 'splits=("dev",)' in calibrate


def test_fts5_dev_run_matches_the_committed_report(data: rb.Dataset, kb: KnowledgeBase) -> None:
    """The committed report's FTS5 answers are what the retriever says now (the behaviour did not change)."""
    committed = json.loads((REPO / rb.JSON_PATH).read_text(encoding="utf-8"))
    assert committed["dataset"]["digest"] == data.digest()
    entries = committed["entries"]
    retriever = Fts5Retriever(kb.entries)
    stored = committed["runs"]["fts5"]["per_query"]
    queries = data.subset("dev")[::5]
    for q in queries:
        got = rb.ranked_ids(retriever, q.text)[: rb.STORED_RANK]
        want = tuple(entries[int(i)] for i in stored[q.id].split(",")) if stored[q.id] else ()
        assert got == want, q.id


def test_committed_markdown_is_the_one_the_json_makes() -> None:
    committed = json.loads((REPO / rb.JSON_PATH).read_text(encoding="utf-8"))
    assert (REPO / rb.MD_PATH).read_text(encoding="utf-8") == rb.format_markdown(committed)


def test_report_metrics_recompute_from_the_stored_answers(data: rb.Dataset) -> None:
    committed = json.loads((REPO / rb.JSON_PATH).read_text(encoding="utf-8"))
    entries = committed["entries"]
    for name, run in committed["runs"].items():
        answers = {
            q: tuple(entries[int(i)] for i in ids.split(",")) if ids else ()
            for q, ids in run["per_query"].items()
        }
        records = rb.records_for(data, answers, data.subset("heldout"))
        block = rb.split_block(records)
        assert block["metrics"]["mrr"] == run["splits"]["heldout"]["metrics"]["mrr"], name
        assert block["abstention"] == run["splits"]["heldout"]["abstention"], name
