"""Experimental name recommendations only. No tool invocation or argument generation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..toolsets import group_of, groups_in_text
from .discovery import Catalog

SIGNALS = ("bm25", "lsa", "minilm", "keyword", "model")


@dataclass(frozen=True)
class Recommendation:
    ranking: tuple[str, ...]
    cosine: float
    margin: float

    def choose(self, min_cosine: float, min_margin: float) -> str | None:
        if self.ranking and self.cosine >= min_cosine and self.margin >= min_margin:
            return self.ranking[0]
        return None


@dataclass(frozen=True)
class Signals:
    scores: dict[str, dict[str, float]]
    cosines: dict[str, float]

    def combine(self, weights: Sequence[float]) -> Recommendation:
        combined: dict[str, float] = {}
        for key, weight in zip(SIGNALS, weights, strict=True):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("weights must be finite and nonnegative")
            if not weight:
                continue
            for name, value in self.scores[key].items():
                combined[name] = combined.get(name, 0.0) + weight * value
        # A keyword opens a group. It cannot nominate an individual tool by itself.
        candidates = sorted(
            (
                n
                for n in combined
                if any(
                    w and n in self.scores[k]
                    for k, w in zip(SIGNALS, weights, strict=True)
                    if k != "keyword"
                )
            ),
            key=lambda n: (-combined[n], n),
        )
        if not candidates:
            return Recommendation((), 0, 0)
        first = candidates[0]
        second = combined[candidates[1]] if len(candidates) > 1 else 0
        return Recommendation(
            tuple(candidates), self.cosines.get(first, 0), 1 - second / combined[first]
        )


def signals(index: Catalog, prompt: str, cosines: Sequence[float], vote: str | None) -> Signals:
    """Bound each ranking's influence, independently of its score scale. Keep ten neighbours."""
    if not prompt.strip() or len(prompt) > 4096:
        return Signals({k: {} for k in SIGNALS}, {})
    values = dict(zip(index.names, cosines, strict=True))
    if any(not math.isfinite(v) or abs(v) > 1.00001 for v in values.values()):
        raise ValueError("invalid cosine")
    neural = sorted(values.items(), key=lambda p: (-p[1], p[0]))
    groups = groups_in_text(prompt)
    scores = {
        key: {
            name: 2 / (rank + 1) for rank, (name, score) in enumerate(ranking[:10], 1) if score > 0
        }
        for key, ranking in (
            ("bm25", index.rank(prompt, lexical=True)),
            ("lsa", index.rank(prompt)),
            ("minilm", neural),
        )
    }
    scores["keyword"] = {n: 1.0 for n in index.names if group_of(n) in groups}
    scores["model"] = {vote: 1.0} if vote and vote in values else {}
    return Signals(scores, values)
