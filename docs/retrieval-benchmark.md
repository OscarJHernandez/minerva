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

## Answer level (does the reply use what was retrieved?)

The sections above measure the retriever alone. The answer level measures the next step, per chat turn, with
closed rules and **no model judge** (`agent/evaluation/grounding.py`; everything is computed from the stored
message: the `search_handbook` / `get_entry` cards, the reply's formulas with their marks, the tool calls).

What is measured, for each turn that looked something up (or that carries a case spec):

- **Retrieval in the loop.** Whether a grade 2 or 3 entry of the benchmark's judgements was among the results
  of the turn's searches, at which rank (the best of the turn's searches) and what share of the relevant entries.
- **Context use.** A retrieved or fetched entry is *used* when the reply shows its statement as a formula (the
  claim marker's own text match, at least six normalised characters), a tool call made after the first lookup
  carries its statement, the reply names its id, or the reply names its title (two words or more). The rule that
  fired is recorded, so a report separates the strong rules (formula, later call) from the named ones.
  *Retrieved but ignored* is a relevant entry in the context that none of those rules finds used. A reply that
  paraphrases without quoting a formula or naming anything is not seen as use, so ignored is an upper bound.
  A reply that quotes the statement, or names the id, of an entry the turn did **not** retrieve is counted
  apart (`unretrieved_quoted`) and never as use.
- **Faithfulness.** The marks of the reply's formulas (`from_tool`, `checked`, `conditional`, `quoted` are
  sourced; `unchecked`; `contradicted`), and one closed attribution rule: a displayed formula whose lead-in
  clause (the text since the last sentence end) says "handbook" is attributed to the entry it names, or to the
  handbook when it names none, and is *misattributed* when it is not the statement of that entry (or of any
  entry the turn retrieved). A turn is faithful when nothing is contradicted or misattributed; `unchecked` is
  not unfaithful. A turn is **grounded** when it retrieved a relevant entry, used one and is faithful.

Not measured: whether the prose is correct or answers the question, whether a paraphrase is faithful, whether
the model searched with good words, anything about an entry the reply does not quote or name. A grounded turn is
a statement about where its formulas came from, not that its mathematics is right (the engine decides that).

The per-turn record (`GroundingRecord`) holds public entry ids, counts and booleans. It is stored in the
evaluation report and derived from the stored message, so the server's log and trace events are unchanged and no
reply, query or formula is ever written to either (`test_evaluation_grounding.py`).

**The suite.** `--suite grounding` (outside `all`) is 30 cases drawn with a fixed seed by
`scripts/make_grounding_cases.py` from the held-out queries with a grade-3 entry (quotas per query kind, one case
per entry, at most five per chapter), each worded as a researcher's question through a seeded template. The
expected entries are the benchmark's own graded judgements. It is pinned like the other frozen suites
(`test_evaluation_grounding.py`); the generator lives in `scripts/` because only the benchmark may read the
held-out split. Tune nothing against its traces.

**Keyword against hybrid, end to end.** `scripts/eval_models.py --retriever fts5|hybrid-hashing|hybrid-embed`
sets the handbook search for the run and records it in the report ("Model under test" and the run configuration,
so `--compare` says when it differs). `hybrid-hashing` is the study's chosen configuration over the hashing
stand-in: evaluation only, the server never builds it. `hybrid-embed` is the server's hybrid search over an
Ollama embedding model (`--embed-model`, `--embed-base-url`, default `--base-url`); only the model's name is
recorded, never an address. `--compare` adds the grounding metrics paired by case (seeded case-level bootstrap and
exact McNemar from `evalstats`, worded better, worse or no detectable difference).

The real run, against your own Ollama (one report per retriever, then compare):

```bash
uv run python scripts/eval_models.py --base-url http://HOST:11434 --models MODEL --suite grounding \
    --repeat 5 --seed 7 --label grounding-fts5 --retriever fts5 \
    --json-out docs/benchmarks/grounding-fts5.json --out docs/benchmarks/grounding-fts5.md
uv run python scripts/eval_models.py --base-url http://HOST:11434 --models MODEL --suite grounding \
    --repeat 5 --seed 7 --label grounding-hybrid --retriever hybrid-embed --embed-model EMBED_MODEL \
    --json-out docs/benchmarks/grounding-hybrid.json --out docs/benchmarks/grounding-hybrid.md \
    --compare docs/benchmarks/grounding-fts5.json
```

**The offline version** (`scripts/eval_grounding_offline.py`, committed as
`docs/benchmarks/grounding-offline.{json,md}`; `--write` regenerates, `--check` is the CI test) runs the real
loop and tools with a **scripted stand-in model, not a language model**: it searches with the benchmark query's
own text and answers by quoting the first result's statement under its id. It shows that the machinery works end
to end and is reproducible bit for bit (no timing, no host), and it measures the retrieval-to-reply pipeline for a
model that always searches well and always quotes the top result. It does **not** show how a real model phrases a
search, paraphrases, or ignores what it was given, and its keyword-against-hybrid difference is the retrieval
study's difference seen through that script, not evidence about a deployment. A test pins the committed numbers
and that the comparison runs; it asserts nothing about which retriever must win.

## Shipping decision

The rule: hybrid becomes the default only if it beats FTS5 on held-out by more than the interval, loses nothing on
abstention precision and keeps every search pin. The stand-in hybrid passes all three, but a stand-in is not what
would run. **Hybrid search ships opt-in** (`MINERVA_EMBED_MODEL` empty by default): it is not the default until
`retrieval-benchmark --embed-url ... --embed-model ...` shows the same on a real embedding model on the
operator's host, with `MINERVA_EMBED_*` set to the calibrated values. Nothing about verification changes either way.

## Not done

Identity-label ground truth (item 2 of #264), a neural-model study, sqlite-vec, pgvector or Qdrant comparisons,
multilingual queries, scale tests, LLM query rewriting and reranking (out of scope for this change).
