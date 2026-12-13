"""The offline study behind issue #265: which retriever, and with which settings, on the benchmark.

Every parameter is chosen on the *dev* split only (`load_dataset(splits=("dev",))`: this module never asks
for the held-out split, and `test_retrieval_dataset.py` fails if it ever imports the benchmark's loader of
both). The held-out split is read once, by `retrieval_benchmark`, to report the chosen configuration.

The embedders used here need no model download (`HashingEmbedder`, `LsaEmbedder`: deterministic stand-ins).
A neural model runs through the same code: give `embedder_from_ollama` (API package) or any `Embedder`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .dense import (
    DenseRetriever,
    Embedder,
    HashingEmbedder,
    HybridConfig,
    HybridRetriever,
    LsaEmbedder,
    entry_text,
    normalize_notation,
)
from .kb import Hit, Retriever, SearchQuery
from .models import Entry
from .retrieval_benchmark import Dataset, answer_all, load_dataset, records_for
from .retrieval_eval import abstention, metric_intervals


class MemoEmbedder:
    """Remembers what it embedded (the study asks for the same query text many times)."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.name = inner.name
        self._memo: dict[str, list[float]] = {}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if todo:
            for t, v in zip(todo, self._inner.embed(todo), strict=True):
                self._memo[t] = v
        return [self._memo[t] for t in texts]


class MemoRetriever:
    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self._memo: dict[tuple[str, int], list[Hit]] = {}

    def search(self, query: SearchQuery) -> list[Hit]:
        key = (query.text, query.limit)
        if (
            key not in self._memo
            or query.features
            or query.kind
            or query.chapter
            or query.rules_only
        ):
            return self._inner.search(query)
        return list(self._memo[key])

    def prime(self, texts: Sequence[str], limit: int) -> None:
        for t in texts:
            self._memo[(t, limit)] = self._inner.search(SearchQuery(text=t, limit=limit))


def make_embedder(name: str, entries: Sequence[Entry]) -> Embedder:
    if name == "lsa":
        return LsaEmbedder([entry_text(e) for e in entries])
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown offline embedder {name!r}")


@dataclass(frozen=True)
class Candidate:
    method: str
    dense_weight: float
    min_cosine: float
    rescue_cosine: float
    veto_cosine: float = 0.0

    def config(self) -> HybridConfig:
        return HybridConfig(
            method="rrf" if self.method == "rrf" else "weighted",
            dense_weight=self.dense_weight,
            min_cosine=self.min_cosine,
            rescue_cosine=self.rescue_cosine,
            veto_cosine=self.veto_cosine,
        )


GRID = [
    Candidate(m, w, mc, rc, vc)
    for m, w, mc, rc, vc in itertools.product(
        ("rrf", "weighted"),
        (0.5, 1.0, 2.0),
        (0.0, 0.15, 0.3),
        (0.35, 0.5, 0.65, 1.1),
        (0.0, 0.2, 0.3, 0.4),
    )
]


# Queries the lexical retriever answers with nothing on the whole handbook (test_retrieval.py); a chosen
# configuration must keep every one of them, and every query of data/benchmark/search_cases.yaml.
EMPTY_PINS = (
    "zzzzqqqq",
    "flowering of orchids",
    "orchids",
    "of the",
    "'''",
    "Kepler problem Lagrangian",
)


def pins_failed(retriever: Retriever) -> int:
    """Existing search pins the retriever breaks: a search case outside its rank, or an empty pin answered."""
    from .benchmark import load_search_cases

    failed = 0
    for case in load_search_cases():
        ids = [h.entry_id for h in retriever.search(SearchQuery(text=case.query, limit=20))]
        if case.expect not in ids or ids.index(case.expect) + 1 > case.max_rank:
            failed += 1
    return failed + sum(1 for t in EMPTY_PINS if retriever.search(SearchQuery(text=t)))


def _score(data: Dataset, retriever: Retriever) -> dict[str, float]:
    answers = answer_all(retriever, data.subset("dev"))
    records = records_for(data, answers, data.subset("dev"))
    iv = metric_intervals(records, intervals=False)
    ab = abstention(records)
    decisions = sum((not r.ranked) == r.negative for r in records) / len(records)
    return {
        "ndcg@10": iv["ndcg@10"].value,
        "recall@10": iv["recall@10"].value,
        "mrr": iv["mrr"].value,
        "abstention_precision": ab.precision.value if ab.precision else 0.0,
        "abstention_recall": ab.recall.value if ab.recall else 0.0,
        "decision_accuracy": decisions,
        "pins_failed": float(pins_failed(retriever)),
    }


def calibrate(
    entries: Sequence[Entry],
    embedder: Embedder,
    lexical: Retriever,
    *,
    normalizer: Callable[[str], str] | None = normalize_notation,
    data: Dataset | None = None,
    methods: Sequence[str] = ("rrf", "weighted"),
) -> dict[str, Any]:
    """Choose the fusion settings on dev: the best nDCG@10 among settings whose abstention precision, abstention
    recall and decision accuracy are no worse, and which break no more existing search pins, than the lexical retriever's. Returns the choice and the dev scores."""
    data = data or load_dataset({e.id for e in entries}, splits=("dev",))
    memo_lex = MemoRetriever(lexical)
    memo_lex.prime([q.text for q in data.queries], 60)
    memo_lex.prime([q.text for q in data.queries], 20)
    dense = DenseRetriever(entries, MemoEmbedder(embedder), normalizer=normalizer)
    dense.warm()
    base = _score(data, memo_lex)
    best: tuple[float, Candidate, dict[str, float]] | None = None
    tried = 0
    for cand in (c for c in GRID if c.method in methods):
        tried += 1
        s = _score(data, HybridRetriever(memo_lex, dense, cand.config()))
        if s["abstention_precision"] + 1e-9 < base["abstention_precision"]:
            continue
        if s["pins_failed"] > base["pins_failed"]:
            continue
        if s["abstention_recall"] + 1e-9 < base["abstention_recall"]:
            continue
        if s["decision_accuracy"] + 1e-9 < base["decision_accuracy"]:
            continue
        if best is None or s["ndcg@10"] > best[0]:
            best = (s["ndcg@10"], cand, s)
    return {
        "embedder": embedder.name,
        "lexical_dev": {k: round(v, 4) for k, v in base.items()},
        "grid": tried,
        "chosen": asdict(best[1]) if best else None,
        "chosen_dev": {k: round(v, 4) for k, v in best[2].items()} if best else None,
        "dense_dev": {
            k: round(v, 4) for k, v in _score(data, _dense_with_floor(dense, 0.0)).items()
        },
    }


def _dense_with_floor(dense: DenseRetriever, floor: float) -> Retriever:
    dense.min_cosine = floor
    return dense


# The settings `calibrate` chose on dev (python -m minerva_knowledge retrieval-benchmark --calibrate prints
# them again). `--check` re-evaluates these; it does not search again.
CHOSEN: dict[str, Candidate] = {
    # chosen on dev under the constraints of `calibrate` (including every existing search pin)
    "hashing": Candidate("rrf", 0.5, 0.0, 0.35, 0.0),
}
# Not chosen: the best weighted-fusion setting when the pin constraint is dropped (it breaks a search case).
UNCONSTRAINED_WEIGHTED = Candidate("weighted", 2.0, 0.0, 0.35, 0.0)


def build_runs(entries: Sequence[Entry], lexical: Retriever, data: Dataset) -> dict[str, Retriever]:
    """The retrievers the benchmark report compares, all over one memoised lexical leg."""
    memo = MemoRetriever(lexical)
    texts = [q.text for q in data.queries]
    memo.prime(texts, 20)
    memo.prime(texts, 60)
    out: dict[str, Retriever] = {"fts5": memo}
    hashing = MemoEmbedder(make_embedder("hashing", entries))
    lsa = MemoEmbedder(make_embedder("lsa", entries))

    def dense(
        emb: Embedder, normalizer: Callable[[str], str] | None = normalize_notation
    ) -> DenseRetriever:
        d = DenseRetriever(entries, emb, normalizer=normalizer)
        d.warm()
        return d

    d_hash, d_lsa = dense(hashing), dense(lsa)
    out["dense-hashing"] = d_hash
    out["hybrid-hashing"] = HybridRetriever(memo, d_hash, CHOSEN["hashing"].config())
    out["hybrid-hashing-weighted-breaks-a-pin"] = HybridRetriever(
        memo, d_hash, UNCONSTRAINED_WEIGHTED.config()
    )
    out["dense-lsa"] = d_lsa
    out["hybrid-hashing-no-notation"] = HybridRetriever(
        memo, dense(hashing, None), CHOSEN["hashing"].config()
    )
    return out


def latency_retrievers(entries: Sequence[Entry], lexical: Retriever) -> dict[str, Retriever]:
    """Retrievers with nothing memoised, for timing. A stand-in embedder runs in-process; an Ollama embedder's
    cost is a network call and is not in these numbers."""
    dense = DenseRetriever(entries, make_embedder("hashing", entries))
    dense.warm()
    return {
        "fts5": lexical,
        "dense-hashing": dense,
        "hybrid-hashing": HybridRetriever(lexical, dense, CHOSEN["hashing"].config()),
    }
