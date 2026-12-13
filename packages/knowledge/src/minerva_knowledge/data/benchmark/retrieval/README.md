# Retrieval ground truth

**Model-written.** The queries and the relevance judgements in this folder were written by a language model
(an agent working on issue #264), reading the handbook's entry ids, titles and keyword lists, not by running
search and not by a person. Nobody has yet checked them. The maintainer should spot-check a sample (any
`qrels.yaml` line against the entry it names) before the numbers are quoted as more than a first measurement.

## Files

* `queries.yaml`: one JSON mapping per line: `id`, `text`, `kind`, `chapter`, `source`, `split`, and
  `near_miss: true` for a negative query that is close to something the handbook does cover.
  * `kind`: `keyword` (the words an entry is named by), `question` (a researcher's question), `paraphrase`
    (no title word reused), `notation` (LaTeX or Unicode), `misspelt`, `negative` (the handbook does not cover it:
    the right answer is an empty result).
  * `source`: `search-case` for a query imported from `data/benchmark/search_cases*.yaml` (these stay in `dev`),
    otherwise `model-written`.
  * `split`: `dev` (use it to look at failures and to choose parameters) or `heldout` (never tune on it; only
    `retrieval_benchmark` reads it, and a test fails if another module does). Chosen by a hash of the query id,
    half and half within each kind.
* `qrels.yaml`: `query` -> `grades`, entry id -> 3 (states exactly what was asked), 2 (directly useful for it),
  1 (same topic). A pair that is not listed is *unjudged*, not irrelevant. A negative query has no line.

## Rules for editing

Add a query with its judgements in the same change. Never move a query between splits, and never relabel after
seeing a retriever's answer to make a number better: a retriever that misses is fixed in the entry or the
retriever, not in the labels. A change of labels changes the dataset digest in the report; say so when comparing.
No problem text from books or question banks goes here; queries are short and original.
