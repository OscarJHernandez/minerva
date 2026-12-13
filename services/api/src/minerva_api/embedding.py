"""Optional dense + hybrid handbook search (issue #265). Off unless `MINERVA_EMBED_MODEL` is set.

The vectors come from the operator's Ollama host (`/api/embed`); the address and the model are settings, never
logged, never shown. With nothing configured the handbook is searched by FTS5 alone: no error, no warning.
Until the entry vectors exist, and whenever the host fails, the answer is the lexical one (a counter in the
retriever says so). Retrieval only proposes: nothing here touches verification, and a query text is never
logged (only counters and closed vocabulary).
"""

from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from minerva_knowledge.dense import (
    DenseRetriever,
    Embedder,
    HybridConfig,
    HybridRetriever,
    OllamaEmbedder,
    VectorCache,
)

from .logging import get_logger

if TYPE_CHECKING:
    from minerva_knowledge import KnowledgeBase

    from .settings import Settings


def hybrid_config(settings: Settings) -> HybridConfig:
    return HybridConfig(
        method="rrf" if settings.embed_fusion == "rrf" else "weighted",
        dense_weight=settings.embed_dense_weight,
        min_cosine=settings.embed_min_cosine,
        rescue_cosine=settings.embed_rescue_cosine,
        veto_cosine=settings.embed_veto_cosine,
    )


def cache_path(settings: Settings) -> Path | None:
    if not settings.embed_cache_dir:
        return None
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", settings.embed_model)[:60]
    digest = hashlib.sha256(settings.embed_model.encode()).hexdigest()[:8]
    return Path(settings.embed_cache_dir) / f"handbook-vectors-{safe}-{digest}.npz"


def attach_hybrid_search(kb: KnowledgeBase, settings: Settings) -> threading.Thread | None:
    """Replace `kb.retriever` by the hybrid one and compute the entry vectors in the background.
    Returns the thread (tests join it), or None when the feature is off."""
    if not settings.embed_model:
        return None
    log = get_logger()
    base_url = settings.embed_base_url or settings.llm_base_url
    if not base_url:
        log.warning("retriever.off", status="not_configured", stage="embedding")
        return None
    embedder = OllamaEmbedder(
        base_url, settings.embed_model, timeout=settings.embed_timeout_seconds
    )
    return attach_with_embedder(kb, settings, embedder)


def attach_with_embedder(
    kb: KnowledgeBase, settings: Settings, embedder: Embedder
) -> threading.Thread:
    log = get_logger()
    dense = DenseRetriever(
        kb.entries,
        embedder,
        cache=VectorCache(cache_path(settings)),
        min_cosine=0.0,
    )
    kb.retriever = HybridRetriever(kb.retriever, dense, hybrid_config(settings))

    def warm() -> None:
        try:
            dense.warm()
        except Exception:
            log.warning(
                "retriever.degraded",
                status="degraded",
                stage="embedding",
                failure="embedding_unavailable",
            )
            return
        log.info(
            "retriever.ready",
            status="ready",
            stage="embedding",
            rows=len(kb.entries),
            candidates=dense.stats.vectors_computed,
        )

    thread = threading.Thread(target=warm, name="handbook-embeddings", daemon=True)
    thread.start()
    return thread
