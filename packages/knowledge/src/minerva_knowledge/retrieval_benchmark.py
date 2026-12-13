"""The retrieval benchmark: a graded query set, one harness for every retriever, and the missed-recall report.

Data (model-written, to be spot-checked: `data/benchmark/retrieval/README.md`):

* `queries.yaml`: id, text, kind, chapter, source, split (`dev` / `heldout`), optional `near_miss`.
* `qrels.yaml`: query -> {entry: grade 1-3}. A pair that is not listed is *unjudged*. A query with no line is
  a *negative* query: the handbook does not cover it and the right answer is an empty result.

Nothing here tunes anything. Code that chooses a parameter (fusion weights, abstention thresholds) must call
`load_dataset(splits=("dev",))`: `load_dataset` refuses to hand out the held-out split to anything but the
benchmark itself (`HELDOUT_READERS`), and a test fails if another module imports it.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .dense import DenseRetriever, Embedder, HybridRetriever
from .kb import Fts5Retriever, KnowledgeBase, Retriever, SearchQuery
from .loader import DATA_DIR
from .models import Entry
from .render import search_text
from .retrieval_eval import (
    DEFAULT_KS,
    QueryRecord,
    abstention,
    compare_runs,
    latency_summary,
    metric_intervals,
    slice_table,
    time_calls,
)

RETRIEVAL_DIR = "benchmark/retrieval"
FORMAT = 1
RESULT_LIMIT = (
    20  # results asked of a retriever (the chat tool asks for fewer; recall@10 is reported)
)
STORED_RANK = (
    10  # ranked ids kept per query in the committed report (enough to recompute every metric)
)
SPLITS = ("dev", "heldout")
# The only modules allowed to read the held-out split. A tuning script must not be one of them.
HELDOUT_READERS = frozenset({"retrieval_benchmark", "__main__"})


class DatasetError(Exception):
    """The query set is inconsistent (an unknown entry, a query in two splits ...)."""


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    kind: str
    chapter: str
    source: str
    split: str
    near_miss: bool = False


@dataclass(frozen=True)
class Dataset:
    queries: tuple[Query, ...]
    qrels: Mapping[str, Mapping[str, int]]

    def negative(self, qid: str) -> bool:
        return qid not in self.qrels

    def subset(self, split: str) -> list[Query]:
        return [q for q in self.queries if split == "all" or q.split == split]

    def digest(self) -> str:
        blob = json.dumps(
            [
                [q.__dict__ for q in self.queries],
                {k: dict(v) for k, v in sorted(self.qrels.items())},
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _read(name: str, data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / RETRIEVAL_DIR / name
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise DatasetError(f"{name} must hold a list")
    return raw


def load_dataset(
    entry_ids: Collection[str] | None = None,
    *,
    splits: Sequence[str] = ("dev",),
    data_dir: Path = DATA_DIR,
    _caller: str | None = None,
) -> Dataset:
    """The query set restricted to `splits`. Asking for `heldout` is allowed only for the benchmark."""
    if "heldout" in splits and (_caller or "") not in HELDOUT_READERS:
        raise DatasetError("the held-out split is read by the benchmark only (tuning uses `dev`)")
    queries = tuple(
        Query(
            id=r["id"],
            text=r["text"],
            kind=r["kind"],
            chapter=r["chapter"],
            source=r["source"],
            split=r["split"],
            near_miss=bool(r.get("near_miss", False)),
        )
        for r in _read("queries.yaml", data_dir)
        if r["split"] in splits
    )
    keep = {q.id for q in queries}
    qrels = {
        r["query"]: dict(r["grades"]) for r in _read("qrels.yaml", data_dir) if r["query"] in keep
    }
    data = Dataset(queries, qrels)
    if entry_ids is not None:
        validate(data, entry_ids)
    return data


def load_full_dataset(entry_ids: Collection[str] | None = None) -> Dataset:
    """Both splits, for the benchmark and for the validation tests."""
    return load_dataset(entry_ids, splits=SPLITS, _caller="retrieval_benchmark")


def validate(data: Dataset, entry_ids: Collection[str]) -> None:
    ids = [q.id for q in data.queries]
    if len(ids) != len(set(ids)):
        raise DatasetError("duplicate query ids")
    texts = Counter(q.text.strip().lower() for q in data.queries)
    dup = [t for t, n in texts.items() if n > 1]
    if dup:
        raise DatasetError(f"{len(dup)} query text(s) appear twice")
    known = set(entry_ids)
    for qid, grades in data.qrels.items():
        if qid not in set(ids):
            raise DatasetError(f"qrels name an unknown query {qid}")
        for entry, grade in grades.items():
            if entry not in known:
                raise DatasetError(f"{qid}: qrel names a missing entry {entry}")
            if grade not in (1, 2, 3):
                raise DatasetError(f"{qid}: grade {grade} is not 1-3")
    for q in data.queries:
        if q.split not in SPLITS:
            raise DatasetError(f"{q.id}: unknown split {q.split}")
        if q.kind == "negative" and q.id in data.qrels:
            raise DatasetError(f"{q.id}: a negative query has judgements")
        if q.kind != "negative" and q.id not in data.qrels:
            raise DatasetError(f"{q.id}: a positive query has no judgements")


# -- running a retriever -------------------------------------------------------------------------
def ranked_ids(retriever: Retriever, text: str, limit: int = RESULT_LIMIT) -> tuple[str, ...]:
    return tuple(h.entry_id for h in retriever.search(SearchQuery(text=text, limit=limit)))


def records_for(
    data: Dataset, answers: Mapping[str, Sequence[str]], queries: Sequence[Query] | None = None
) -> list[QueryRecord]:
    out: list[QueryRecord] = []
    for q in queries if queries is not None else data.queries:
        out.append(
            QueryRecord(
                id=q.id,
                ranked=tuple(answers.get(q.id, ())),
                grades=data.qrels.get(q.id, {}),
                negative=data.negative(q.id),
                slices={"kind": q.kind, "chapter": q.chapter, "source": q.source, "split": q.split},
            )
        )
    return out


def answer_all(retriever: Retriever, queries: Sequence[Query]) -> dict[str, tuple[str, ...]]:
    return {q.id: ranked_ids(retriever, q.text) for q in queries}


def split_block(records: Sequence[QueryRecord]) -> dict[str, Any]:
    absent = abstention(records)
    intervals = metric_intervals(records, DEFAULT_KS)
    return {
        "queries": len(records),
        "positive_queries": absent.positives,
        "metrics": {n: iv.to_json() for n, iv in sorted(intervals.items())},
        "abstention": absent.to_json(),
        "slices": {
            "kind": slice_table(records, "kind"),
            "source": slice_table(records, "source"),
        },
    }


def measure_latency(
    retriever: Retriever,
    queries: Sequence[Query],
    clock: Callable[[], float] = time.perf_counter,
    warm_passes: int = 3,
) -> dict[str, Any]:
    """Cold: the first call of each query. Warm: the same queries again (word-lookup caches filled).
    A measurement on this machine, not a property of the code."""
    texts = [q.text for q in queries]

    def call(text: str) -> object:
        return retriever.search(SearchQuery(text=text, limit=RESULT_LIMIT))

    cold = time_calls(call, texts, clock)
    warm: list[float] = []
    for _ in range(warm_passes):
        warm += time_calls(call, texts, clock)
    return {"cold": latency_summary(cold), "warm": latency_summary(warm)}


def run_retriever(
    name: str,
    retriever: Retriever,
    data: Dataset,
    *,
    splits: Sequence[str] = SPLITS,
    latency: bool = True,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    # Every metric reads the first STORED_RANK results (so MRR is MRR@10), which is also what is committed.
    answers = {q: ids[:STORED_RANK] for q, ids in answer_all(retriever, data.subset("all")).items()}
    blocks: dict[str, Any] = {}
    for split in splits:
        blocks[split] = split_block(records_for(data, answers, data.subset(split)))
    run: dict[str, Any] = {
        "retriever": name,
        "result_limit": RESULT_LIMIT,
        "splits": blocks,
        "per_query": {qid: list(ids[:STORED_RANK]) for qid, ids in sorted(answers.items())},
    }
    if latency:
        run["latency"] = {
            "note": "measured on the machine that ran the benchmark; not compared by --check",
            **measure_latency(retriever, data.subset("all"), clock),
        }
    return run


def run_records(run: Mapping[str, Any], data: Dataset, split: str) -> list[QueryRecord]:
    answers = {q: tuple(ids) for q, ids in run["per_query"].items()}
    return records_for(data, answers, data.subset(split))


def compare(
    base: Mapping[str, Any], new: Mapping[str, Any], data: Dataset, split: str = "heldout"
) -> dict[str, Any]:
    return compare_runs(run_records(base, data, split), run_records(new, data, split))


# -- the missed-recall report --------------------------------------------------------------------
CAUSES = (
    "filler-word filter",
    "enough_words threshold",
    "stemming (word form not conflated)",
    "vocabulary mismatch",
    "notation only (no searchable words)",
    "ranked below the result limit",
)


def _entry_words(kb: KnowledgeBase, entry_id: str) -> set[str]:
    import re

    e = kb.get(entry_id)
    if e is None:
        return set()
    text = " ".join([e.title, *e.keywords, *e.tags, search_text(e)])
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)}


def diagnose_miss(fts: Fts5Retriever, kb: KnowledgeBase, text: str, entry_id: str) -> str:
    """Why the lexical retriever did not return a relevant entry, by the first cause that applies.

    A diagnosis of the retriever's own rules, from its internals (`_content_words`, `_word_ids`); it never
    changes what the retriever returns."""
    import re

    tokens = list(dict.fromkeys(w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)))[:12]
    if not any(len(t) >= 3 and t.isalpha() for t in tokens):
        return CAUSES[4]
    kept = fts._content_words(text)
    kept_plain = {w.lstrip("=") for w in kept}
    matched_all = [t for t in tokens if entry_id in fts._word_ids(t)[0]]
    if not matched_all:
        entry_words = _entry_words(kb, entry_id)
        for t in tokens:
            if len(t) >= 5 and any(len(w) >= 5 and w[:5] == t[:5] and w != t for w in entry_words):
                return CAUSES[2]
        return CAUSES[3]
    matched_kept = [t for t in matched_all if t in kept_plain]
    if not matched_kept:
        return CAUSES[0]
    # Some kept word matched: either too few of them, or the entry was found and cut by the limit.
    from .kb import enough_words

    strong = any(entry_id in fts._word_ids(w)[1] for w in kept)
    matched = sum(1 for w in kept if entry_id in fts._word_ids(w)[0])
    if not enough_words(len(kept), matched, strong):
        return CAUSES[1]
    return CAUSES[5]


def missed_recall(
    kb: KnowledgeBase,
    fts: Fts5Retriever,
    answers: Mapping[str, Sequence[str]],
    data: Dataset,
    split: str,
) -> dict[str, Any]:
    """Relevant (grade >= 2) entries a retriever did not return, grouped by cause (lexical diagnosis)."""
    causes: Counter[str] = Counter()
    by_kind: dict[str, Counter[str]] = {}
    examples: dict[str, list[dict[str, str]]] = {}
    relevant_total = 0
    missed_total = 0
    queries_missing = 0
    for q in data.subset(split):
        grades = data.qrels.get(q.id)
        if not grades:
            continue
        relevant = [e for e, g in grades.items() if g >= 2]
        got = set(answers.get(q.id, ()))
        relevant_total += len(relevant)
        lost = [e for e in relevant if e not in got]
        missed_total += len(lost)
        queries_missing += 1 if lost else 0
        for e in lost:
            cause = diagnose_miss(fts, kb, q.text, e)
            causes[cause] += 1
            by_kind.setdefault(q.kind, Counter())[cause] += 1
            bucket = examples.setdefault(cause, [])
            if len(bucket) < 4:
                bucket.append({"query": q.id, "entry": e, "grade": str(grades[e])})
    return {
        "split": split,
        "relevant_pairs": relevant_total,
        "missed_pairs": missed_total,
        "queries_with_a_miss": queries_missing,
        "by_cause": {c: causes.get(c, 0) for c in CAUSES},
        "by_kind": {k: {c: v.get(c, 0) for c in CAUSES} for k, v in sorted(by_kind.items())},
        "examples": {c: examples.get(c, []) for c in CAUSES if c in examples},
    }


# -- the document and its report -----------------------------------------------------------------
def dataset_summary(data: Dataset) -> dict[str, Any]:
    out: dict[str, Any] = {"digest": data.digest(), "queries": len(data.queries)}
    for split in SPLITS:
        qs = data.subset(split)
        out[split] = {
            "queries": len(qs),
            "negative": sum(1 for q in qs if q.kind == "negative"),
            "kinds": dict(sorted(Counter(q.kind for q in qs).items())),
        }
    out["chapters"] = len({q.chapter for q in data.queries if q.chapter != "none"})
    out["judgements"] = sum(len(v) for v in data.qrels.values())
    return out


DETERMINISTIC_EXCLUDE = ("latency",)


def deterministic_part(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The document without wall-clock measurements: what `--check` compares byte for byte."""
    out = json.loads(json.dumps(doc))
    for run in out.get("runs", {}).values():
        for key in DETERMINISTIC_EXCLUDE:
            run.pop(key, None)
    return out  # type: ignore[no-any-return]


def dumps(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _fmt(iv: Mapping[str, Any] | None) -> str:
    if not iv:
        return "-"
    return f"{iv['value']:.3f} [{iv['low']:.3f}, {iv['high']:.3f}]"


def format_markdown(doc: Mapping[str, Any]) -> str:
    ds = doc["dataset"]
    lines = [
        "# Retrieval benchmark report",
        "",
        "Generated by `python -m minerva_knowledge retrieval-benchmark --write`; do not edit. "
        "How to read it: [retrieval-benchmark.md](../retrieval-benchmark.md). Intervals are 95% "
        "(bootstrap over queries for means, Wilson for proportions). The query set and the relevance "
        "judgements are model-written and not yet spot-checked by the maintainer.",
        "",
        f"Query set `{ds['digest']}`: {ds['queries']} queries ({ds['dev']['queries']} dev, "
        f"{ds['heldout']['queries']} heldout), {ds['judgements']} judged pairs, {ds['chapters']} chapters, "
        f"{ds['dev']['negative'] + ds['heldout']['negative']} negative queries.",
        "",
    ]
    # The committed JSON is key-sorted; the report always reads the baseline first, then the others by name.
    runs = dict(sorted(doc["runs"].items(), key=lambda kv: (kv[0] != BASELINE, kv[0])))
    for split in ("heldout", "dev"):
        lines += [f"## Headline, {split} split", ""]
        head = ["retriever", "recall@1", "recall@5", "recall@10", "MRR", "nDCG@10", "success@1"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, run in runs.items():
            m = run["splits"][split]["metrics"]
            lines.append(
                f"| {name} | "
                + " | ".join(
                    _fmt(m.get(k))
                    for k in ("recall@1", "recall@5", "recall@10", "mrr", "ndcg@10", "success@1")
                )
                + " |"
            )
        lines += ["", f"### Abstention on negative queries, {split}", ""]
        lines += [
            "| retriever | abstention precision | abstention recall | false abstention (positive queries answered with nothing) |",
            "|---|---|---|---|",
        ]
        for name, run in runs.items():
            a = run["splits"][split]["abstention"]
            lines.append(
                f"| {name} | {_fmt(a['precision'])} | {_fmt(a['recall'])} | {_fmt(a['false_abstention_rate'])} |"
            )
        lines.append("")
    if doc.get("comparisons"):
        lines += ["## Paired comparisons (heldout)", ""]
        for c in doc["comparisons"]:
            lines += [f"### {c['new']} against {c['base']}", ""]
            lines += [
                "| metric | base | new | difference [95% CI] | verdict |",
                "|---|---|---|---|---|",
            ]
            for metric in ("success@1", "mrr", "ndcg@10", "recall@10"):
                v = c["result"]["metrics"].get(metric)
                if v:
                    lines.append(
                        f"| {metric} | {v['base']:.3f} | {v['new']:.3f} | {v['difference']:+.3f} "
                        f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['verdict']} |"
                    )
            d = c["result"]["decision_accuracy"]
            lines += [
                "",
                f"Abstention decision (empty on a negative query, non-empty on a positive one): "
                f"{d['base']:.3f} -> {d['new']:.3f}, gained {d['gained']}, lost {d['lost']}, "
                f"exact McNemar p = {d['p_value']:.3f} ({d['verdict']}).",
                "",
            ]
    for split in ("heldout",):
        lines += [f"## nDCG@10 and recall@10 by kind of query, {split}", ""]
        names = list(runs)
        lines += [
            "| kind | queries | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        first = runs[names[0]]["splits"][split]["slices"]["kind"]
        for value, row in first.items():
            if row["positives"] == 0:
                continue
            cells = []
            for name in names:
                r = runs[name]["splits"][split]["slices"]["kind"][value]
                cells.append(f"{r['ndcg@10']['value']:.3f} / {r['recall@10']['value']:.3f}")
            lines.append(f"| {value} | {row['positives']} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += [
            "Abstention recall by kind of query is the negative row of the abstention table above.",
            "",
        ]
        lines += [f"## Share of the top 10 that has no judgement (unjudged@10), {split}", ""]
        lines += ["| retriever | unjudged@10 |", "|---|---|"]
        for name in names:
            lines.append(
                f"| {name} | {_fmt(runs[name]['splits'][split]['metrics'].get('unjudged@10'))} |"
            )
        lines.append("")
    if any("latency" in r for r in runs.values()):
        lines += ["## Latency (a measurement on the machine that ran the benchmark)", ""]
        lines += [
            "| retriever | pass | calls | p50 ms | p95 ms | p99 ms |",
            "|---|---|---|---|---|---|",
        ]
        for name, run in runs.items():
            for phase in ("cold", "warm"):
                t = run.get("latency", {}).get(phase)
                if t:
                    lines.append(
                        f"| {name} | {phase} | {t['calls']} | {t['p50_ms']} | {t['p95_ms']} | {t['p99_ms']} |"
                    )
        lines.append("")
    for rname, mr in doc.get("missed_recall", {}).items():
        lines += [
            f"## Missed recall, {rname}, {mr['split']} split",
            "",
            f"{mr['missed_pairs']} of {mr['relevant_pairs']} relevant (grade >= 2) query/entry pairs were not "
            f"returned, in {mr['queries_with_a_miss']} queries. Cause = the first rule of the lexical retriever "
            "that explains it (a diagnosis, not a change of behaviour).",
            "",
            "| cause | missed pairs |",
            "|---|---|",
        ]
        for cause in CAUSES:
            lines.append(f"| {cause} | {mr['by_cause'].get(cause, 0)} |")
        lines.append("")
    for study in doc.get("studies", []):
        lines += [f"## {study['title']}", "", study["body"], ""]
    return "\n".join(lines).rstrip() + "\n"


# -- the whole report ----------------------------------------------------------------------------
BASELINE = "fts5"
COMPARED = (
    "hybrid-hashing",
    "hybrid-hashing-no-notation",
    "hybrid-hashing-weighted-breaks-a-pin",
    "dense-hashing",
    "dense-lsa",
)
JSON_PATH = "docs/benchmarks/retrieval.json"
MD_PATH = "docs/benchmarks/retrieval.md"


def build_document(kb: KnowledgeBase, *, latency: bool = True) -> dict[str, Any]:
    """Run every retriever of the study over the whole query set. Offline, seeded, about a minute."""
    from .retrieval_study import CHOSEN, build_runs

    data = load_full_dataset([e.id for e in kb.entries])
    lexical = Fts5Retriever(kb.entries)
    retrievers = build_runs(kb.entries, lexical, data)
    runs = {name: run_retriever(name, r, data, latency=False) for name, r in retrievers.items()}
    if latency:
        from .retrieval_study import latency_retrievers

        for name, r in latency_retrievers(kb.entries, lexical).items():
            runs[name]["latency"] = {
                "note": "measured on the machine that ran the benchmark, nothing memoised; not compared by --check",
                **measure_latency(r, data.subset("all")),
            }
    base_answers = {q: tuple(v) for q, v in runs[BASELINE]["per_query"].items()}
    doc: dict[str, Any] = {
        "format": FORMAT,
        "dataset": dataset_summary(data),
        "model_written": True,
        "embedders": {
            "hashing": "HashingEmbedder(512): signed hashing of words, pairs and 4-grams; not a neural model",
            "lsa": "LsaEmbedder(96): TF-IDF + truncated SVD fitted on the handbook; not a neural model",
        },
        "chosen_on_dev": {k: c.__dict__ for k, c in CHOSEN.items()},
        "runs": runs,
        "comparisons": [
            {
                "base": BASELINE,
                "new": name,
                "result": compare(runs[BASELINE], runs[name], data, "heldout"),
            }
            for name in COMPARED
        ],
        "missed_recall": {
            "fts5": missed_recall(kb, lexical, base_answers, data, "all"),
        },
    }
    return doc


def encode(doc: Mapping[str, Any], entry_ids: Sequence[str]) -> dict[str, Any]:
    """The document as committed: each query's top ids as a string of indexes into `entries`."""
    index = {e: i for i, e in enumerate(entry_ids)}
    out = json.loads(json.dumps(doc))
    out["entries"] = list(entry_ids)
    for run in out["runs"].values():
        run["per_query"] = {
            q: ",".join(str(index[e]) for e in ids) for q, ids in run["per_query"].items()
        }
    return out  # type: ignore[no-any-return]


def check_document(committed: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    """Differences between the committed report and a fresh run, ignoring latency."""
    a, b = deterministic_part(committed), deterministic_part(fresh)
    problems = []
    for key in sorted(set(a) | set(b)):
        if a.get(key) != b.get(key):
            problems.append(key)
    for name in sorted(set(a.get("runs", {})) | set(b.get("runs", {}))):
        if a.get("runs", {}).get(name) != b.get("runs", {}).get(name):
            problems.append(f"runs.{name}")
    return problems


def embedder_study(
    kb_entries: Sequence[Entry], lexical: Retriever, embedder: Embedder
) -> dict[str, Any]:
    """Calibrate on dev, then report the chosen hybrid and the dense retriever on both splits against FTS5.
    For a real embedding model (`OllamaEmbedder`): run it on the host that has the model."""
    from .retrieval_study import Candidate, MemoEmbedder, MemoRetriever, calibrate

    data = load_full_dataset([e.id for e in kb_entries])
    found = calibrate(
        kb_entries,
        embedder,
        lexical,
        data=load_dataset({e.id for e in kb_entries}, splits=("dev",)),
    )
    chosen = found["chosen"]
    memo = MemoRetriever(lexical)
    texts = [q.text for q in data.queries]
    memo.prime(texts, 20)
    memo.prime(texts, 60)
    dense = DenseRetriever(kb_entries, MemoEmbedder(embedder))
    dense.warm()
    runs = {
        "fts5": run_retriever("fts5", memo, data, latency=False),
        "dense": run_retriever("dense", dense, data, latency=False),
    }
    if chosen:
        hybrid = HybridRetriever(memo, dense, Candidate(**chosen).config())
        runs["hybrid"] = run_retriever("hybrid", hybrid, data, latency=False)
        found["heldout_comparison"] = compare(runs["fts5"], runs["hybrid"], data, "heldout")
    found["runs"] = {n: {s: r["splits"][s] for s in ("dev", "heldout")} for n, r in runs.items()}
    return found
