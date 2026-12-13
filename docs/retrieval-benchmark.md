# Retrieval benchmark (issues #264 and #265)

How good is handbook search, and does dense or hybrid retrieval improve it? This page is the design, the way to
run it and what was found. The numbers are in [benchmarks/retrieval.md](benchmarks/retrieval.md) (generated) and
[benchmarks/retrieval.json](benchmarks/retrieval.json).

**Read this first: the ground truth is model-written.** The 818 queries and 880 relevance judgements in
`packages/knowledge/src/minerva_knowledge/data/benchmark/retrieval/` were written by a language model reading
entry ids, titles and keyword lists, not by a person and not by looking at search results. They are marked as such
in the data and its README. They have not been spot-checked by the maintainer. Treat every number as a first
measurement; a label error moves a retriever's score by about one query in 800.

## What is measured

* Query set: 461 `dev` and 357 `heldout` queries (kinds: keyword, question, paraphrase, notation (LaTeX and
  Unicode), misspelt, and 101 *negative* queries the handbook does not cover, 9 of them near misses). All 25
  chapters with entries are represented. The 43 queries of the existing `search_cases*.yaml` are in, in `dev`.
* Judgements: grade 3 (states what was asked), 2 (directly useful), 1 (same topic). A pair that is not listed is
  *unjudged*, not irrelevant. Recall, MRR and success count grade 2 and up; nDCG uses every grade (gain 2^g - 1).
  A pooled review of 22 dev queries found no unjudged grade-2 hit in FTS5's top 5 and about 14% at grade 1.
* Metrics (`retrieval_eval.py`, pure functions, tested against hand-computed values): recall@k, MRR@10, nDCG@10,
  success@1, unjudged@10; abstention precision, recall and false-abstention rate on empty results; latency p50,
  p95, p99 (a measurement on the running machine, not compared by `--check`). Intervals come from
  `evalstats.py`: bootstrap over queries for means, Wilson for proportions, a paired bootstrap for differences
  between retrievers and an exact McNemar test for the abstention decision.
* Missed recall: for every relevant pair FTS5 did not return, the first rule of the lexical retriever that
  explains it (filler-word filter, `enough_words` threshold, stemming, vocabulary mismatch, notation only, cut by the
  result limit). The labels were written against the whole list of entries, so this is a count over the full
  handbook (about 380 entries), not only over a pool.
* Missed recall of the hybrid retrievers (`hybrid_missed_recall` in the JSON, one table per retriever and split
  in the report; `hybrid-hashing` is the chosen one, the other two are its ablations). Each relevant pair the
  hybrid did not return gets one cause from a closed list (`HYBRID_CAUSES`), the first rule that explains it,
  in the order `HybridRetriever.trace` applies them: not sent to the dense side (structural, empty or
  common-word query); vetoed (best cosine below `veto_cosine`); abstained, lexical refusal kept (lexical empty and the best cosine below
  `rescue_cosine`, or no dense candidate above `min_cosine`); the rescue returns only its best
  `rescue_limit`; the dense cosine is below the `min_cosine` floor; dense also ranks it outside its top
  candidates (60); it was a candidate and ranked below the result limit. The diagnosis reads the route of the
  search and never changes its answer (`search` is `trace(...).hits`). Against FTS5 each hybrid reports
  `recovered` (FTS5 missed, hybrid returns), `still_missed` and `newly_lost` (FTS5 returned, hybrid misses),
  with the query ids in the JSON; `recovered + still_missed` is FTS5's missed count on that split, and
  `newly_lost` is also broken down by cause. FTS5's own table above is over both splits; the hybrid tables are per split.

## Running it

```bash
uv run python -m minerva_knowledge retrieval-benchmark            # print the report
uv run python -m minerva_knowledge retrieval-benchmark --write    # rewrite docs/benchmarks/retrieval.{json,md}
uv run python -m minerva_knowledge retrieval-benchmark --check    # recompute the deterministic part (~40 s)
uv run python -m minerva_knowledge retrieval-benchmark --calibrate   # search fusion settings on dev only
uv run python -m minerva_knowledge retrieval-benchmark --embed-url http://HOST:11434 --embed-model NAME --json out.json
```

The last form runs a real embedding model on your Ollama host: it calibrates on dev, then reports dense and hybrid
against FTS5 on both splits with the paired comparison. It was **not run** while this was written (no host is
reachable from the build environment); it is the step that decides whether to enable hybrid search for real.

## Rules

* Tune on `dev` only. The held-out split is read by `retrieval_benchmark` alone; a test fails if another module
  imports its loader or names the split, and `calibrate` is tested to read `dev` only.
* A failing query is fixed in the entry or the retriever, never in the label. Changing labels changes the dataset
  digest and has to be said.
* Retrieval only proposes. Nothing here touches verification, `candidate_rules` or identity retrieval.

## What dense and hybrid retrieval are (`dense.py`)

* `DenseRetriever`: one vector per entry (title, keywords and search text, at most 2000 characters), cached by the
  hash of the model name and that text (`VectorCache`, optionally one `.npz` file), exact cosine search with NumPy,
  the same `kind`, `chapter` and `rules_only` filters as FTS5.
* `HybridRetriever`: reciprocal-rank or weighted fusion of the lexical and dense lists. A structural query
  (`features`) or a listing is the lexical answer unchanged. The lexical refusals are kept: the dense side may only
  *rescue* a query the lexical side left empty when its best cosine reaches `rescue_cosine`, and it may *veto* a
  lexical answer it does not support (`veto_cosine`); a query whose words are all common is never rescued. Any
  embedder failure, or vectors not yet computed, gives the lexical answer, and after three failures the host is not
  asked again for a minute.
* `normalize_notation`: a closed table of LaTeX and Unicode symbols turned into words, added after the query.
* Embeddings come from the operator's Ollama (`/api/embed`) through `MINERVA_EMBED_MODEL` (and
  `MINERVA_EMBED_BASE_URL`, else `MINERVA_LLM_BASE_URL`). Off when empty: FTS5 alone, no error, no warning. The
  fusion settings (`MINERVA_EMBED_FUSION`, `_DENSE_WEIGHT`, `_MIN_COSINE`, `_RESCUE_COSINE`, `_VETO_COSINE`) are
  the operator's; the defaults never let the dense side answer alone. Query text and the host address are never
  logged: the log has fixed event names (`retriever.ready`, `retriever.degraded`, `retriever.off`) and counters.

## Findings

Numbers are in the generated report; the first conclusions:

1. **FTS5 alone** (heldout): recall@10 0.731, MRR 0.664, nDCG@10 0.675, abstention precision 0.48 and recall 0.54
   on negatives. It is excellent for keyword queries (recall@10 0.99) and weak for notation and paraphrases.
   Of its 206 missed relevant pairs, 133 are the `enough_words` threshold (an entry matched too few of the
   query's words), 36 vocabulary mismatch, 26 notation only, 6 the filler filter, 3 stemming.
2. **Hybrid with the offline stand-in embedder** (reciprocal-rank fusion, settings chosen on dev under the
   constraints "no worse abstention precision, recall and decision accuracy, no existing search pin broken"):
   heldout nDCG@10 +0.057 [+0.040, +0.078], recall@10 +0.072 [+0.046, +0.099], MRR +0.052 [+0.033, +0.073],
   success@1 +0.042 [+0.019, +0.068]; abstention precision 0.62 against 0.48, abstention recall unchanged, the
   decision accuracy better (13 gained, 1 lost, p = 0.002). Every existing search case and empty-result pin holds.
   The notation normalisation is worth about +0.014 nDCG@10 on heldout and +0.009 on dev (ablation `no-notation`).
3. **Weighted fusion** scored higher on dev when the pin constraint was dropped, but it breaks the search case
   `kl_divergence`; no weighted setting met every constraint. Reciprocal-rank fusion did.
4. **The stand-in embedders are not neural models.** The model hub is not reachable from the build environment
   (HTTP 403 from the proxy), so BGE, nomic, GTE and MiniLM were not run. What the numbers show is that a
   hashing embedder over words, pairs and 4-grams of characters already gives hybrid search a measurable gain over
   FTS5, mostly by finding entries the `enough_words` threshold dropped. A neural model may do better or worse
   on paraphrases; only the `--embed-url` run can say.

## Shipping decision

The rule: hybrid becomes the default only if it beats FTS5 on held-out by more than the interval, loses nothing on
abstention precision and keeps every search pin. The stand-in hybrid passes all three, but a stand-in is not what
would run. **Hybrid search ships opt-in** (`MINERVA_EMBED_MODEL` empty by default): it is not the default until
`retrieval-benchmark --embed-url ... --embed-model ...` shows the same on a real embedding model on the
operator's host, with `MINERVA_EMBED_*` set to the calibrated values. Nothing about verification changes either way.

## Not done

Identity-label ground truth (item 2 of #264), a neural-model study, sqlite-vec, pgvector or Qdrant comparisons,
multilingual queries, scale tests, LLM query rewriting and reranking (out of scope for this change).
