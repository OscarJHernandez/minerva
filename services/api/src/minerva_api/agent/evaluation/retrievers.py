"""The handbook retriever an evaluation run uses (`--retriever`), recorded in the report.

`fts5` is what the server uses by default. `hybrid-hashing` is the retrieval study's chosen hybrid configuration
over a built-in hashing embedder: an evaluation-only stand-in that needs no model host, so the keyword and hybrid
paths can be compared offline, deterministically (the server never builds it). `hybrid-embed` is the server's own
hybrid search over an Ollama embedding model the operator names (`--embed-model`, `--embed-base-url`); it is the
real measurement.

What is recorded about a retriever is its name, the embedding model's name and a fixed note: never an address.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from minerva_knowledge import KnowledgeBase
from minerva_knowledge.dense import (
    DenseRetriever,
    HashingEmbedder,
    HybridRetriever,
    OllamaEmbedder,
)
from minerva_knowledge.retrieval_study import CHOSEN

RETRIEVERS = ("fts5", "hybrid-hashing", "hybrid-embed")


class RetrieverError(ValueError):
    """The requested retriever cannot be built (a missing setting); the message is fixed text."""


def build(
    name: str,
    kb: KnowledgeBase,
    *,
    embed_base_url: str | None = None,
    embed_model: str | None = None,
    embed_timeout: float = 30.0,
) -> tuple[Any, dict[str, Any]]:
    """The retriever and the description recorded in the report. `kb.retriever` is not touched."""
    lexical = kb.retriever
    if name == "fts5":
        return lexical, {"name": "fts5"}
    if name == "hybrid-hashing":
        dense = DenseRetriever(kb.entries, HashingEmbedder())
        dense.warm()
        return HybridRetriever(lexical, dense, CHOSEN["hashing"].config()), {
            "name": "hybrid-hashing",
            "embed_model": "hashing stand-in",
            "note": "evaluation only; the server does not build this retriever",
        }
    if name == "hybrid-embed":
        if not embed_model or not embed_base_url:
            raise RetrieverError(
                "--retriever hybrid-embed needs --embed-model and --embed-base-url "
                "(or MINERVA_EVAL_EMBED_MODEL and MINERVA_EVAL_EMBED_BASE_URL)"
            )
        from ...embedding import hybrid_config
        from ...settings import Settings

        embedder = OllamaEmbedder(embed_base_url, embed_model, timeout=embed_timeout)
        dense = DenseRetriever(kb.entries, embedder, min_cosine=0.0)
        note = "the server's hybrid configuration over an Ollama embedding model"
        try:
            dense.warm()
        except Exception:
            note = "embedding model unavailable: every search was answered lexically"
        return HybridRetriever(lexical, dense, hybrid_config(Settings())), {
            "name": "hybrid-embed",
            "embed_model": embed_model,
            "note": note,
        }
    raise RetrieverError(f"unknown retriever {name!r}")


@contextmanager
def using(kb: KnowledgeBase, retriever: Any) -> Iterator[None]:
    """Search with `retriever` inside the block and put the knowledge base back after it."""
    original = kb.retriever
    kb.retriever = retriever
    try:
        yield
    finally:
        kb.retriever = original
