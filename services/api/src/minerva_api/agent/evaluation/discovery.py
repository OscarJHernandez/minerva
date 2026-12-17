"""Experimental, evaluation-only tool discovery. The index never sees benchmark prompts or answers."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from minerva_knowledge.dense import LsaEmbedder

from ..prompts import GROUP_TOOLS
from ..tools import TOOLS
from ..toolsets import GROUPS, group_of

_WORD = re.compile(r"[a-z0-9]+")
# Fixed before measuring the challenge set. No tuning on evaluation replies.
MIN_SCORE = 0.45
MIN_MARGIN = 0.08


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 2]


class Catalog:
    """Rank individual tools, exposing at most one extra group with a margin over other groups."""

    def __init__(self, *, include_core: bool = False) -> None:
        self.names = (
            sorted(TOOLS)
            if include_core
            else sorted(t for group in GROUPS for t in GROUP_TOOLS[group])
        )
        docs = [
            name.replace("_", " ") + " " + TOOLS[name].description.replace("_", " ")
            for name in self.names
        ]
        self.documents = docs
        self.model = LsaEmbedder(docs, dim=40)
        self.vectors = self.model.embed(docs)
        words = [Counter(_words(doc)) for doc in docs]
        df = Counter(w for doc in words for w in doc)
        self.idf = {w: math.log((1 + len(words)) / n) for w, n in df.items()}
        self.docs = words
        self.mean = sum(d.total() for d in words) / len(words)

    def rank(self, text: str, *, lexical: bool = False) -> list[tuple[str, float]]:
        if not text.strip() or len(text) > 4096:
            return []
        if lexical:
            query = set(_words(text))
            scores = [
                sum(
                    self.idf[w]
                    * doc[w]
                    * 2.2
                    / (doc[w] + 1.2 * (0.25 + 0.75 * doc.total() / self.mean))
                    for w in sorted(query)
                    if w in doc
                )
                for doc in self.docs
            ]
        else:
            vector = self.model.embed([text])[0]
            scores = [math.sumprod(vector, row) for row in self.vectors]
        return sorted(
            (
                (name, score)
                for name, score in zip(self.names, scores, strict=True)
                if math.isfinite(score) and score > 0
            ),
            key=lambda p: (-p[1], p[0]),
        )


def suggestion(ranked: list[tuple[str, float]]) -> str | None:
    if not ranked:
        return None
    name, score = ranked[0]
    group = group_of(name)
    runner_up = next((v for t, v in ranked if group_of(t) != group), 0.0)
    if score >= MIN_SCORE and score - runner_up >= MIN_MARGIN:
        return group
    return None


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    return Catalog()


def augment(active: list[str], text: str) -> list[str]:
    """Fail closed to the existing selection, preserving the prompt prefix."""
    try:
        extra = suggestion(catalog().rank(text))
    except (ArithmeticError, ValueError, RuntimeError, ImportError):
        return active
    return [*active, extra] if extra and extra not in active else active
