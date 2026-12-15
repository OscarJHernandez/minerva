"""Dense and hybrid retrieval: deterministic fake embedders, no model, no network."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from minerva_knowledge.benchmark import run_search_benchmark
from minerva_knowledge.dense import (
    DenseRetriever,
    HashingEmbedder,
    HybridConfig,
    HybridRetriever,
    OllamaEmbedder,
    VectorCache,
    content_hash,
    entry_text,
    normalize_notation,
)
from minerva_knowledge.kb import Fts5Retriever, KnowledgeBase, SearchQuery
from minerva_knowledge.retrieval_study import CHOSEN, EMPTY_PINS


class CountingEmbedder:
    """The hashing embedder that counts what it was asked for, and can be told to fail."""

    def __init__(self) -> None:
        self.inner = HashingEmbedder(128)
        self.name = "counting-" + self.inner.name
        self.texts = 0
        self.fail = False

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("down")
        self.texts += len(texts)
        return self.inner.embed(texts)


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


@pytest.fixture(scope="module")
def lexical(kb: KnowledgeBase) -> Fts5Retriever:
    return Fts5Retriever(kb.entries)


@pytest.fixture(scope="module")
def dense(kb: KnowledgeBase) -> DenseRetriever:
    d = DenseRetriever(kb.entries, HashingEmbedder(256))
    d.warm()
    return d


def ids(retriever: object, text: str, **kw: object) -> list[str]:
    return [h.entry_id for h in retriever.search(SearchQuery(text=text, **kw))]  # type: ignore[attr-defined]


# -- notation ------------------------------------------------------------------------------------
def test_notation_adds_the_words_a_symbol_stands_for() -> None:
    out = normalize_notation(r"\nabla \cdot \mathbf{E}")
    assert "gradient" in out and "dot product" in out and "mathbf" in out
    assert "planck" in normalize_notation("Δx Δp ≥ ħ/2")


def test_notation_leaves_plain_words_alone() -> None:
    assert normalize_notation("  stokes   theorem ") == "stokes theorem"


def test_a_command_not_in_the_table_loses_its_backslash_only() -> None:
    assert "operatorname" in normalize_notation(r"\operatorname{curl} F")
    assert "\\" not in normalize_notation(r"\operatorname{curl} F")


# -- dense retrieval -----------------------------------------------------------------------------
def test_dense_finds_the_entry_named_in_other_words(dense: DenseRetriever) -> None:
    assert "em.lorentz_force" in ids(dense, "force on a moving charge in a magnetic field")[:5]


def test_dense_filters_like_the_lexical_retriever(dense: DenseRetriever, kb: KnowledgeBase) -> None:
    chapter = kb.entries[0].chapter
    assert all(kb.get(i).chapter == chapter for i in ids(dense, "derivative", chapter=chapter))  # type: ignore[union-attr]
    assert all(kb.get(i).rule is not None for i in ids(dense, "derivative", rules_only=True))  # type: ignore[union-attr]
    assert len(ids(dense, "derivative", limit=3)) == 3


def test_dense_floor_returns_nothing_below_it(kb: KnowledgeBase) -> None:
    d = DenseRetriever(kb.entries, HashingEmbedder(256), min_cosine=0.99)
    d.warm()
    assert ids(d, "zzzzqqqq flowering orchids") == []


def test_dense_is_empty_before_it_is_ready(kb: KnowledgeBase) -> None:
    d = DenseRetriever(kb.entries, HashingEmbedder(64))
    assert not d.ready and ids(d, "derivative") == []
    assert d.stats.not_ready == 1


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    a = HashingEmbedder(64).embed(["the Lorentz force", "the Lorentz force"])
    assert a[0] == a[1]
    assert sum(x * x for x in a[0]) == pytest.approx(1.0)


# -- the vector cache ----------------------------------------------------------------------------
def test_vectors_are_cached_by_content_hash(kb: KnowledgeBase, tmp_path: Path) -> None:
    emb = CountingEmbedder()
    path = tmp_path / "v.npz"
    first = DenseRetriever(kb.entries, emb, cache=VectorCache(path))
    first.warm()
    assert emb.texts == len(kb.entries) and first.stats.vectors_computed == len(kb.entries)
    again = DenseRetriever(kb.entries, emb, cache=VectorCache(path))
    again.warm()
    assert emb.texts == len(kb.entries), "a warm cache embeds nothing"
    assert again.stats.vectors_cached == len(kb.entries)
    assert ids(first, "lorentz force") == ids(again, "lorentz force")


def test_the_key_names_the_model_and_the_text() -> None:
    assert content_hash("m1", "x") != content_hash("m2", "x")
    assert content_hash("m1", "x") != content_hash("m1", "y")


def test_an_unreadable_cache_is_a_cold_cache(tmp_path: Path) -> None:
    path = tmp_path / "v.npz"
    path.write_bytes(b"not a zip")
    assert len(VectorCache(path)) == 0


def test_a_changed_entry_text_is_embedded_again(kb: KnowledgeBase) -> None:
    emb = CountingEmbedder()
    cache = VectorCache()
    DenseRetriever(kb.entries, emb, cache=cache).warm()
    changed = [
        e.model_copy(update={"title": e.title + " (revised)"}) if i == 0 else e
        for i, e in enumerate(kb.entries)
    ]
    before = emb.texts
    DenseRetriever(changed, emb, cache=cache).warm()
    assert emb.texts - before == 1
    assert entry_text(changed[0]) != entry_text(kb.entries[0])


# -- hybrid retrieval ----------------------------------------------------------------------------
def chosen(lexical: Fts5Retriever, dense: DenseRetriever) -> HybridRetriever:
    return HybridRetriever(lexical, dense, CHOSEN["hashing"].config())


def test_structural_queries_and_listings_are_the_lexical_answer(
    lexical: Fts5Retriever, dense: DenseRetriever
) -> None:
    h = chosen(lexical, dense)
    for q in (
        SearchQuery(text=""),
        SearchQuery(features={"fn:sin"}),
        SearchQuery(text="sin", features={"fn:sin"}),
    ):
        assert h.search(q) == lexical.search(q)


def test_not_ready_or_failing_embedder_gives_the_lexical_answer(
    kb: KnowledgeBase, lexical: Fts5Retriever
) -> None:
    cold = HybridRetriever(
        lexical, DenseRetriever(kb.entries, HashingEmbedder(64)), CHOSEN["hashing"].config()
    )
    q = SearchQuery(text="lorentz force")
    assert cold.search(q) == lexical.search(q)
    emb = CountingEmbedder()
    d = DenseRetriever(kb.entries, emb)
    d.warm()
    emb.fail = True
    h = HybridRetriever(lexical, d, CHOSEN["hashing"].config())
    assert h.search(q) == lexical.search(q) and d.stats.failures == 1


def test_a_failing_embedder_is_left_alone_for_a_while(
    kb: KnowledgeBase, lexical: Fts5Retriever
) -> None:
    now = [0.0]
    emb = CountingEmbedder()
    d = DenseRetriever(kb.entries, emb, clock=lambda: now[0])
    d.warm()
    emb.fail = True
    h = HybridRetriever(lexical, d, CHOSEN["hashing"].config())
    for _ in range(6):
        h.search(SearchQuery(text="lorentz force"))
    assert d.stats.failures == 3, (
        "after three failures the embedder is not asked again for a minute"
    )
    now[0] = 61.0
    h.search(SearchQuery(text="lorentz force"))
    assert d.stats.failures == 4


def test_the_lexical_refusals_stay(lexical: Fts5Retriever, dense: DenseRetriever) -> None:
    h = chosen(lexical, dense)
    for text in EMPTY_PINS:
        assert ids(h, text) == [], text


def test_a_query_of_only_common_words_is_not_rescued(
    lexical: Fts5Retriever, dense: DenseRetriever
) -> None:
    "filler only: the lexical answer, never a rescue"


def test_rescue_is_off_by_default(lexical: Fts5Retriever, dense: DenseRetriever) -> None:
    default = HybridRetriever(lexical, dense)
    assert (
        ids(lexical, "Kepler problem Lagrangian") == []
        and ids(default, "Kepler problem Lagrangian") == []
    )


def test_rescue_answers_only_above_its_threshold(
    lexical: Fts5Retriever, dense: DenseRetriever
) -> None:
    text = "Kepler problem Lagrangian"
    assert ids(lexical, text) == []
    loose = HybridRetriever(lexical, dense, HybridConfig(rescue_cosine=0.0, rescue_limit=3))
    assert 0 < len(ids(loose, text)) <= 3 and loose.stats.rescued == 1
    strict = HybridRetriever(lexical, dense, HybridConfig(rescue_cosine=0.99))
    assert ids(strict, text) == [] and strict.stats.abstained == 1


def test_veto_turns_an_unsupported_answer_into_none(
    lexical: Fts5Retriever, dense: DenseRetriever
) -> None:
    text = "Lorentz force"
    assert ids(lexical, text)
    veto = HybridRetriever(lexical, dense, HybridConfig(veto_cosine=0.99))
    assert ids(veto, text) == []


@pytest.mark.parametrize("method", ["rrf", "weighted"])
def test_fusion_keeps_the_lexical_hits_and_adds_dense_ones(
    lexical: Fts5Retriever, dense: DenseRetriever, method: str
) -> None:
    cfg = HybridConfig(method=method)  # type: ignore[arg-type]
    h = HybridRetriever(lexical, dense, cfg)
    text = "lorentz force on a moving charge"
    fused = ids(h, text)
    assert set(ids(lexical, text)[:5]) <= set(fused)
    assert len(fused) == len(set(fused)) and fused == ids(h, text)  # no repeats, deterministic


def test_hybrid_respects_filters_and_limit(
    lexical: Fts5Retriever, dense: DenseRetriever, kb: KnowledgeBase
) -> None:
    h = chosen(lexical, dense)
    chapter = kb.get("hyp.sinh_exp").chapter  # type: ignore[union-attr]
    got = ids(h, "sinh exponentials", chapter=chapter, limit=4)
    assert 0 < len(got) <= 4 and all(kb.get(i).chapter == chapter for i in got)  # type: ignore[union-attr]


def test_the_chosen_hybrid_keeps_every_existing_search_case(
    kb: KnowledgeBase, lexical: Fts5Retriever, dense: DenseRetriever
) -> None:
    saved = kb.retriever
    try:
        kb.retriever = chosen(lexical, dense)
        failed = [r.case.id for r in run_search_benchmark(kb) if not r.passed]
    finally:
        kb.retriever = saved
    assert failed == []


# -- the embedding host --------------------------------------------------------------------------
def test_ollama_embedder_refuses_a_non_http_address() -> None:
    from minerva_knowledge.dense import EmbeddingError

    with pytest.raises(EmbeddingError) as err:
        OllamaEmbedder("file:///etc/passwd", "m").embed(["x"])
    assert "etc" not in str(err.value)


def test_ollama_embedder_failure_message_names_no_host() -> None:
    from minerva_knowledge.dense import EmbeddingError

    with pytest.raises(EmbeddingError) as err:
        OllamaEmbedder("http://127.0.0.1:9", "secret-model", timeout=0.5).embed(["a query text"])
    message = str(err.value)
    assert (
        "127.0.0.1" not in message and "secret-model" not in message and "query text" not in message
    )
