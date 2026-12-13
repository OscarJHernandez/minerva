"""Dense + hybrid handbook search is off unless configured, never logs a query, and falls back to FTS5."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import structlog
from minerva_api.embedding import attach_hybrid_search, attach_with_embedder, cache_path
from minerva_api.settings import Settings
from minerva_knowledge import KnowledgeBase
from minerva_knowledge.dense import HashingEmbedder, HybridRetriever
from minerva_knowledge.kb import Fts5Retriever, SearchQuery

from .conftest import make_settings

QUERY = "force on a moving charge in a magnetic field SECRET-QUERY-TEXT"


@pytest.fixture
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def test_nothing_configured_is_fts5_alone_with_no_log_line(kb: KnowledgeBase) -> None:
    settings = make_settings()
    assert settings.embed_model == ""
    with structlog.testing.capture_logs() as logs:
        assert attach_hybrid_search(kb, settings) is None
    assert isinstance(kb.retriever, Fts5Retriever) and logs == []


def test_a_model_without_a_host_is_off_with_one_fixed_warning(kb: KnowledgeBase) -> None:
    with structlog.testing.capture_logs() as logs:
        assert attach_hybrid_search(kb, make_settings(embed_model="some-model")) is None
    assert isinstance(kb.retriever, Fts5Retriever)
    assert [(e["event"], e["log_level"]) for e in logs] == [("retriever.off", "warning")]
    assert "some-model" not in repr(logs)


def test_the_hybrid_answers_through_the_knowledge_base(kb: KnowledgeBase) -> None:
    thread = attach_with_embedder(kb, make_settings(embed_model="m"), HashingEmbedder(128))
    thread.join(timeout=60)
    assert isinstance(kb.retriever, HybridRetriever) and kb.retriever.dense.ready
    found = [
        e.id for e in kb.search(SearchQuery(text="force on a moving charge in a magnetic field"))
    ]
    assert "em.lorentz_force" in found[:5]
    # a structural query is the lexical answer
    lex = Fts5Retriever(kb.entries)
    q = SearchQuery(text="", features={"fn:sin"})
    assert kb.retriever.search(q) == lex.search(q)


class Failing:
    name = "failing"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError(f"secret host http://10.0.0.1 {texts[:1]}")


def test_a_failing_host_keeps_the_lexical_answer_and_logs_no_content(kb: KnowledgeBase) -> None:
    lex = Fts5Retriever(kb.entries)
    with structlog.testing.capture_logs() as logs:
        thread = attach_with_embedder(kb, make_settings(embed_model="m"), Failing())
        thread.join(timeout=60)
        got = kb.retriever.search(SearchQuery(text=QUERY))
    assert got == lex.search(SearchQuery(text=QUERY))
    assert [e["event"] for e in logs] == ["retriever.degraded"]
    flat = repr(logs)
    assert "SECRET" not in flat and "10.0.0.1" not in flat and "secret host" not in flat


def test_the_cache_path_is_a_file_name_and_empty_means_memory_only() -> None:
    assert cache_path(make_settings(embed_model="m")) is None
    path = cache_path(
        make_settings(embed_model="../x/model:1", embed_cache_dir="/var/lib/cache-dir")
    )
    assert (
        path is not None
        and path.parent.as_posix() == "/var/lib/cache-dir"
        and ".." not in path.name
    )


def test_the_settings_have_safe_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.embed_model == "" and s.embed_rescue_cosine > 1.0 and s.embed_veto_cosine == 0.0
