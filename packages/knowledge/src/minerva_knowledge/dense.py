"""Dense and hybrid retrieval behind the `Retriever` protocol (issue #265). Off unless an embedder is given.

Retrieval only proposes: a hit is an entry the engine and the checkers still decide on, so nothing here
touches verification. Three parts:

* `DenseRetriever`: one vector per entry, cached by content hash (model name + the text that was embedded),
  exact cosine search with NumPy, the same `kind` / `chapter` / `rules_only` filters as FTS5.
* `HybridRetriever`: fuses the lexical (`Fts5Retriever`) and the dense ranking (reciprocal-rank or weighted
  fusion). Structural queries (`features`, identity retrieval) and listings go to the lexical retriever
  untouched. "No entry matched" stays an answer: the lexical retriever's abstention is kept, and the dense
  side may only *rescue* a query the lexical side left empty when its best cosine is at least
  `rescue_cosine`; below `min_cosine` an entry is never proposed.
* `normalize_notation`: LaTeX and Unicode symbols to words, so a query typed as `\\nabla \\cdot E` shares
  words with an entry. A closed table, never a guess; the benchmark has an ablation.

A failing or absent embedder gives the lexical answer (a counter says so), never an error. The embedders
here that need no model (`HashingEmbedder`, `LsaEmbedder`) are deterministic stand-ins for tests and for the
offline study; they are not neural models and the benchmark report says which embedder it used. The HTTP
embedder for an operator's Ollama lives in the API package (`minerva_api.embedding`).
"""

# ruff: noqa: RUF001
# (the notation table is made of the Unicode symbols it maps)
from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from .kb import Hit, Retriever, SearchQuery
from .models import Entry
from .render import search_text

if TYPE_CHECKING:
    import numpy as np

MAX_ENTRY_CHARS = 2000
FAILURES_BEFORE_COOLDOWN = 3
COOLDOWN_SECONDS = 60.0
FETCH = 60  # candidates taken from each side before fusion


class Embedder(Protocol):
    """Turns texts into vectors. `name` identifies the model (it is part of the cache key)."""

    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


# -- notation ------------------------------------------------------------------------------------
_SYMBOLS: dict[str, str] = {
    r"\nabla": " nabla gradient del ",
    "∇": " nabla gradient del ",
    r"\partial": " partial derivative ",
    "∂": " partial derivative ",
    r"\int": " integral ",
    "∫": " integral ",
    r"\sum": " sum ",
    "∑": " sum ",
    r"\prod": " product ",
    r"\infty": " infinity ",
    "∞": " infinity ",
    r"\sqrt": " square root ",
    "√": " square root ",
    r"\times": " cross product times ",
    "×": " cross product times ",
    r"\cdot": " dot product ",
    "·": " dot product ",
    r"\otimes": " tensor product ",
    r"\hbar": " hbar planck ",
    "ħ": " hbar planck ",
    r"\langle": " expectation ",
    "⟨": " expectation ",
    r"\det": " determinant ",
    r"\mathbb{E}": " expectation ",
    r"\operatorname{Var}": " variance ",
    r"\operatorname{Cov}": " covariance ",
    r"\exp": " exponential ",
    r"\log": " logarithm ",
    r"\ln": " logarithm ",
    r"\sin": " sine ",
    r"\cos": " cosine ",
    r"\tan": " tangent ",
    r"\sinh": " hyperbolic sine ",
    r"\cosh": " hyperbolic cosine ",
    r"\Gamma": " gamma function ",
    "Γ": " gamma function ",
    r"\zeta": " zeta ",
    "ζ": " zeta ",
    r"\delta": " delta ",
    "δ": " delta ",
    r"\epsilon": " epsilon ",
    r"\varepsilon": " epsilon ",
    "ε": " epsilon ",
    r"\lambda": " lambda ",
    "λ": " lambda ",
    r"\mu": " mu ",
    "μ": " mu ",
    r"\sigma": " sigma ",
    "σ": " sigma ",
    r"\theta": " theta ",
    "θ": " theta ",
    r"\phi": " phi ",
    "φ": " phi ",
    r"\psi": " psi ",
    "ψ": " psi ",
    r"\omega": " omega ",
    "ω": " omega ",
    r"\pi": " pi ",
    "π": " pi ",
    r"\rho": " rho ",
    "ρ": " rho ",
    r"\tau": " tau ",
    "τ": " tau ",
    r"\alpha": " alpha ",
    r"\beta": " beta ",
    "α": " alpha ",
    "β": " beta ",
    "→": " tends to limit ",
    r"\to": " tends to limit ",
    r"\lim": " limit ",
    "≤": " inequality ",
    "≥": " inequality ",
    r"\leq": " inequality ",
    r"\geq": " inequality ",
}
_SYMBOL_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(_SYMBOLS, key=len, reverse=True)) + r"(?![A-Za-z])"
)
_COMMAND_RE = re.compile(r"\\([A-Za-z]+)")
_SUPER = str.maketrans("²³⁻¹", "23-1")


def normalize_notation(text: str, *, symbols: bool = True, commands: bool = True) -> str:
    """The words that a LaTeX or Unicode query stands for (a closed table), added after the original text.

    `symbols`: known symbols and functions become words. `commands`: any other `\\name` loses its
    backslash (`\\operatorname{curl}` is `operatorname curl`)."""
    out = text
    if symbols:
        words = [_SYMBOLS[m.group(0)].strip() for m in _SYMBOL_RE.finditer(text)]
        out = out + " " + " ".join(words) if words else out
    if commands:
        out = _COMMAND_RE.sub(lambda m: " " + m.group(1) + " ", out)
    return re.sub(r"\s+", " ", out.translate(_SUPER)).strip()


# -- the entry text ------------------------------------------------------------------------------
def entry_text(entry: Entry) -> str:
    """What is embedded for an entry: title, keywords and the search text (capped)."""
    parts = [entry.title, " ".join(entry.keywords), search_text(entry)]
    return " . ".join(p for p in parts if p)[:MAX_ENTRY_CHARS]


def content_hash(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


# -- embedders that need no model ----------------------------------------------------------------
_WORD = re.compile(r"[a-z0-9]+")


def _features(text: str) -> list[str]:
    words = _WORD.findall(text.lower())
    feats = list(words)
    feats += [f"{a}_{b}" for a, b in pairwise(words)]
    for w in words:
        if len(w) >= 5:
            feats += [f"#{w[i : i + 4]}" for i in range(len(w) - 3)]
    return feats


class HashingEmbedder:
    """Signed feature hashing of words, word pairs and 4-grams of characters; deterministic, no fitting.
    A stand-in for tests: it has lexical overlap and a little morphology, nothing semantic."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        out = np.zeros((len(texts), self.dim))
        for row, text in enumerate(texts):
            for feat, n in Counter(_features(text)).items():
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1.0 + np.log(n))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.where(norms == 0, 1.0, norms)
        return [list(map(float, r)) for r in out]


class LsaEmbedder:
    """TF-IDF over words and 4-grams of characters, reduced by a truncated SVD, fitted on the handbook's own
    entry texts (a latent semantic analysis). Deterministic; a stand-in for the offline study, not a neural
    model: it knows only which words co-occur in this handbook."""

    def __init__(self, texts: Iterable[str], dim: int = 96) -> None:
        import numpy as np

        docs = [Counter(_features(t)) for t in texts]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(d.keys())
        self._vocab = {f: i for i, f in enumerate(sorted(f for f, n in df.items() if n >= 2))}
        n_docs = len(docs)
        self._idf = np.zeros(len(self._vocab))
        for f, i in self._vocab.items():
            self._idf[i] = np.log((1 + n_docs) / (1 + df[f])) + 1.0
        matrix = np.vstack([self._tfidf(d) for d in docs])
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        k = min(dim, len(s))
        self._proj = vt[:k].T  # vocabulary -> latent
        self._scale = s[:k]
        self.name = f"lsa-{k}-{len(self._vocab)}"

    def _tfidf(self, counts: Counter[str]) -> np.ndarray:
        import numpy as np

        v = np.zeros(len(self._vocab))
        for f, n in counts.items():
            i = self._vocab.get(f)
            if i is not None:
                v[i] = (1.0 + np.log(n)) * self._idf[i]
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        z = np.vstack([self._tfidf(Counter(_features(t))) @ self._proj for t in texts])
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        z = z / np.where(norms == 0, 1.0, norms)
        return [list(map(float, r)) for r in z]


class OllamaEmbedder:
    """Vectors from an operator's Ollama server (`POST /api/embed`). The address is the operator's setting and
    is never logged or shown; a failure raises `EmbeddingError` with a fixed message (no address, no text)."""

    def __init__(self, base_url: str, model: str, *, timeout: float = 30.0) -> None:
        self._url = base_url.rstrip("/") + "/api/embed"
        self.name = f"ollama:{model}"
        self._model = model
        self._timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import json
        import urllib.error
        import urllib.request

        body = json.dumps({"model": self._model, "input": list(texts), "truncate": True}).encode()
        request = urllib.request.Request(  # noqa: S310 - the operator's own http(s) address
            self._url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        if not self._url.startswith(("http://", "https://")):
            raise EmbeddingError("the embedding host must be an http(s) address")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                payload = json.loads(response.read())
            vectors = payload["embeddings"]
        except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
            raise EmbeddingError("the embedding host did not answer") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError("the embedding host returned a different number of vectors")
        return [[float(x) for x in v] for v in vectors]


class EmbeddingError(RuntimeError):
    """An embedding call failed (the message is fixed: no host, no text)."""


# -- the vector cache ----------------------------------------------------------------------------
class VectorCache:
    """Content hash -> vector, in memory, optionally persisted as one `.npz` file."""

    def __init__(self, path: Path | None = None) -> None:
        self._vectors: dict[str, list[float]] = {}
        self._path = path
        self._dirty = False
        if path is not None and path.exists():
            try:
                import numpy as np

                with np.load(path, allow_pickle=False) as data:
                    for key, vec in zip(data["keys"].tolist(), data["vectors"], strict=True):
                        self._vectors[str(key)] = list(map(float, vec))
            except (OSError, ValueError, KeyError):
                self._vectors = {}  # an unreadable cache is a cold cache

    def get(self, key: str) -> list[float] | None:
        return self._vectors.get(key)

    def put(self, key: str, vector: list[float]) -> None:
        self._vectors[key] = vector
        self._dirty = True

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self) -> None:
        if self._path is None or not self._dirty or not self._vectors:
            return
        import numpy as np

        keys = sorted(self._vectors)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vectors=np.array([self._vectors[k] for k in keys]))
        tmp.replace(self._path)
        self._dirty = False


# -- dense retrieval -----------------------------------------------------------------------------
@dataclass
class DenseStats:
    """Counters only; no query text."""

    searches: int = 0
    failures: int = 0
    not_ready: int = 0
    vectors_computed: int = 0
    vectors_cached: int = 0


class DenseRetriever:
    """Exact cosine search over one vector per entry. `min_cosine` is the floor under which an entry is
    never proposed (so a query the handbook does not cover can come back empty)."""

    def __init__(
        self,
        entries: Iterable[Entry],
        embedder: Embedder,
        *,
        cache: VectorCache | None = None,
        min_cosine: float = 0.0,
        normalizer: Callable[[str], str] | None = normalize_notation,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._entries = list(entries)
        self._embedder = embedder
        self._cache = cache if cache is not None else VectorCache()
        self.min_cosine = min_cosine
        self.normalizer = normalizer
        self.stats = DenseStats()
        self._clock = clock
        self._consecutive_failures = 0
        self._cooldown_until = 0.0
        self._matrix: np.ndarray | None = None
        self._ids = [e.id for e in self._entries]
        self._meta = {e.id: (e.kind, e.chapter, e.rule is not None) for e in self._entries}
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._matrix is not None

    def warm(self, batch: int = 32) -> None:
        """Embed every entry not in the cache (in batches). Raises what the embedder raises; the caller
        decides what a failure means (the API keeps the lexical answer)."""
        import numpy as np

        texts = [entry_text(e) for e in self._entries]
        keys = [content_hash(self._embedder.name, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if self._cache.get(k) is None]
        self.stats.vectors_cached = len(keys) - len(missing)
        for start in range(0, len(missing), batch):
            chunk = missing[start : start + batch]
            vectors = self._embedder.embed([texts[i] for i in chunk])
            if len(vectors) != len(chunk):
                raise ValueError("the embedder returned a different number of vectors")
            for i, vec in zip(chunk, vectors, strict=True):
                self._cache.put(keys[i], vec)
            self.stats.vectors_computed += len(chunk)
        self._cache.save()
        matrix = np.array([self._cache.get(k) for k in keys], dtype=float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        with self._lock:
            self._matrix = matrix / np.where(norms == 0, 1.0, norms)

    def similarities(self, text: str) -> list[tuple[str, float]]:
        """Every entry's cosine to `text`, best first; empty when not ready or the embedder fails."""
        import numpy as np

        matrix = self._matrix
        if matrix is None:
            self.stats.not_ready += 1
            return []
        if self._clock() < self._cooldown_until:
            return []  # the embedder failed repeatedly a moment ago: no new wait for it
        query = self.normalizer(text) if self.normalizer else text
        try:
            (vec,) = self._embedder.embed([query])
        except Exception:
            self.stats.failures += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= FAILURES_BEFORE_COOLDOWN:
                self._cooldown_until = self._clock() + COOLDOWN_SECONDS
                self._consecutive_failures = 0
            return []
        self._consecutive_failures = 0
        v = np.array(vec, dtype=float)
        norm = np.linalg.norm(v)
        if not norm or v.shape[0] != matrix.shape[1]:
            self.stats.failures += 1
            return []
        sims = matrix @ (v / norm)
        order = np.lexsort((np.array(self._ids), -sims))
        return [(self._ids[i], float(sims[i])) for i in order]

    def search(self, query: SearchQuery) -> list[Hit]:
        self.stats.searches += 1
        if not query.text.strip():
            return []
        out: list[Hit] = []
        for entry_id, cos in self.similarities(query.text):
            if cos < self.min_cosine:
                break
            kind, chapter, has_rule = self._meta[entry_id]
            if (query.kind and kind != query.kind) or (query.chapter and chapter != query.chapter):
                continue
            if query.rules_only and not has_rule:
                continue
            out.append(Hit(entry_id=entry_id, score=-cos))
            if len(out) >= max(1, min(query.limit, 200)):
                break
        return out


# -- hybrid retrieval ----------------------------------------------------------------------------
@dataclass
class HybridStats:
    searches: int = 0
    lexical_only: int = 0  # structural queries, listings, and fallbacks
    rescued: int = 0  # lexical empty, dense proposed entries
    abstained: int = 0
    fused: int = 0


@dataclass
class HybridConfig:
    method: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    dense_weight: float = 1.0
    min_cosine: float = 0.0  # a dense entry below this is never fused in
    rescue_cosine: float = (
        1.1  # lexical empty: dense answers only with a best cosine >= this (1.1: never)
    )
    rescue_limit: int = 5
    # Lexical answered, but the best cosine is below this: the dense side does not support the answer and
    # the query is treated as not covered (0.0: never). Gives the dense side a say in abstention.
    veto_cosine: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class HybridTrace:
    """How a hybrid search came to its answer. `path` is the rule that decided: `lexical_only` (not sent to the
    dense side), `vetoed`, `lexical_refusal_no_dense`, `lexical_no_dense`, `abstained`, `rescued` or `fused`.
    `hits` is what is returned; `candidates` is the list it was cut from, before the result limit."""

    path: str
    hits: list[Hit]
    candidates: list[Hit]
    lexical: list[Hit] = field(default_factory=list)
    dense_all: list[Hit] = field(default_factory=list)  # the dense side's top candidates (FETCH)
    dense_kept: list[Hit] = field(default_factory=list)  # of those, at or above `min_cosine`


class HybridRetriever:
    """The lexical retriever's answer, extended and re-ranked by the dense one, never replacing its refusals
    except through `rescue_cosine`."""

    def __init__(
        self, lexical: Retriever, dense: DenseRetriever, config: HybridConfig | None = None
    ) -> None:
        self.lexical = lexical
        self.dense = dense
        self._is_common: Callable[[str], bool] | None = getattr(lexical, "is_common", None)
        self.config = config or HybridConfig()
        self.stats = HybridStats()

    def search(self, query: SearchQuery) -> list[Hit]:
        return self.trace(query).hits

    def trace(self, query: SearchQuery) -> HybridTrace:
        """The answer and the route to it. `search` is exactly `trace(...).hits`; the route (which rule decided,
        and the candidate lists before truncation) is for diagnosis and never changes the answer."""
        self.stats.searches += 1
        cfg = self.config
        if query.features or not query.text.strip() or not self.dense.ready:
            self.stats.lexical_only += 1
            hits = self.lexical.search(query)
            return HybridTrace("lexical_only", hits, hits)
        if self._is_common is not None:
            words = [w for w in re.findall(r"[A-Za-z0-9]+", query.text) if len(w) > 1]
            if words and all(self._is_common(w) for w in words):
                self.stats.lexical_only += (
                    1  # nothing in the query tells entries apart: not a query
                )
                hits = self.lexical.search(query)
                return HybridTrace("lexical_only", hits, hits)
        limit = max(1, min(query.limit, 200))
        wide = SearchQuery(**{**query.__dict__, "limit": FETCH})
        lex = self.lexical.search(wide)
        den_all = self.dense.search(wide)
        den = [h for h in den_all if -h.score >= cfg.min_cosine]
        if lex and cfg.veto_cosine and not any(-h.score >= cfg.veto_cosine for h in den_all):
            self.stats.abstained += 1
            return HybridTrace("vetoed", [], [], lex, den_all, den)
        if not den:
            self.stats.lexical_only += 1
            path = "lexical_refusal_no_dense" if not lex else "lexical_no_dense"
            return HybridTrace(path, lex[:limit], lex, lex, den_all, den)
        if not lex:
            if -den[0].score < cfg.rescue_cosine:
                self.stats.abstained += 1
                return HybridTrace("abstained", [], [], lex, den_all, den)
            self.stats.rescued += 1
            kept = den[: min(limit, cfg.rescue_limit)]
            return HybridTrace("rescued", kept, den, lex, den_all, den)
        self.stats.fused += 1
        fused = self._fuse(lex, den)
        return HybridTrace("fused", fused[:limit], fused, lex, den_all, den)

    def _fuse(self, lex: list[Hit], den: list[Hit]) -> list[Hit]:
        cfg = self.config
        scores: dict[str, float] = {}
        if cfg.method == "rrf":
            for rank, h in enumerate(lex):
                scores[h.entry_id] = scores.get(h.entry_id, 0.0) + 1.0 / (cfg.rrf_k + rank + 1)
            for rank, h in enumerate(den):
                scores[h.entry_id] = scores.get(h.entry_id, 0.0) + cfg.dense_weight / (
                    cfg.rrf_k + rank + 1
                )
        else:
            lo, hi = min(h.score for h in lex), max(h.score for h in lex)
            span = (hi - lo) or 1.0
            for h in lex:  # bm25: lower is better -> 1 for the best
                scores[h.entry_id] = 1.0 - (h.score - lo) / span
            dvals = [-h.score for h in den]
            dlo, dhi = min(dvals), max(dvals)
            dspan = (dhi - dlo) or 1.0
            for h in den:
                scores[h.entry_id] = scores.get(h.entry_id, 0.0) + cfg.dense_weight * (
                    (-h.score - dlo) / dspan
                )
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [Hit(entry_id=i, score=-s) for i, s in ranked]


def build_hybrid(
    entries: Collection[Entry],
    lexical: Retriever,
    embedder: Embedder,
    config: HybridConfig | None = None,
    *,
    cache: VectorCache | None = None,
    min_cosine: float = 0.0,
) -> HybridRetriever:
    dense = DenseRetriever(entries, embedder, cache=cache, min_cosine=min_cosine)
    dense.warm()
    return HybridRetriever(lexical, dense, config)
