# Combining tool rankings

## Decision

Use the combined ranking to propose a shortlist for research requests. Keep automatic tool groups
and all existing call validation in production. The experimental selector returns up to three
names and can decline to recommend a single one. It has no authority to run tools, fill arguments,
change a reference, or mark an answer correct.

On the [specialist evaluation](../benchmarks/tool-fusion.json), the combination placed the intended
tool first **147/160** times (91.9%, Wilson 95% interval 86.6–95.2%) and in the first three **159/160**
times. MiniLM alone placed it first 115 times. The 38 gains and 6 losses give a 20 percentage
point difference. Resampling whole tool groups gives a 95% interval of +11.2 to +29.8 points.
The two-sided group permutation test gives p = 0.00032. These are selection results on authored
prompts. The experiment did not measure complete chat answers or researcher satisfaction.

| Ranking method | First | First three | Reciprocal rank, mean |
| --- | ---: | ---: | ---: |
| BM25 | 99 | 132 | 0.732 |
| LSA | 87 | 112 | 0.643 |
| MiniLM | 115 | 143 | 0.819 |
| Qwen single vote | 119 | — | 0.744 |
| Equal weights | 145 | 159 | 0.948 |
| Development-selected weights | 147 | 159 | 0.9565 |
| Omit LSA | 148 | 160 | 0.9615 |
| Omit Qwen | 135 | 153 | 0.903 |

Removing LSA gained one first place overall, with five gains and four losses (paired p = 1).
That exploratory result does not establish a better configuration. Keep the weights selected
before evaluation. A cheaper variant without the Qwen vote deserves a paired latency study.
The weighted selector gained four first places and lost two relative to equal weighting
(p = 0.6875). Any claim that one weighting is optimal would require more data.

| Evaluation subset | First | First three |
| --- | ---: | ---: |
| Fresh requests, one per specialist group | 34/36 | 36/36 |
| Paraphrases, one per specialist tool | 69/76 | 75/76 |
| Prior cross-domain challenge | 44/48 | 48/48 |
| Separate core audit, including loader | 9/13 | 12/13 |

The 160 specialist prompts include 22 statistics requests (22 first), nine finite group and Lie
algebra requests (eight first), nine ML model requests (eight first), seven requests for the ML
group covering linear algebra, optimisation and information theory (seven first), four transformer
requests (four first) and six vector and EM requests (six first). The single missed shortlist
concerned pairwise ranking. The report lists each miss, its expected tool and the three suggestions.

## When to abstain

The margin gate selected a single tool on only 77/160 positive prompts. All 77 selections matched.
It also selected a tool for 5/28 unrelated requests. Counting those errors leaves **77/82**
single suggestions correct in this mix. The [core and clarification audit](../benchmarks/tool-fusion-core.json)
was added after the primary evaluation and kept separate. The gate selected 5/13 core requests
correctly and activated on 4/12 requests to clarify or wait. A large ranking margin can occur even
when computation is inappropriate. A scope check and explicit user inputs remain essential.

The current report recomputes rankings after revising the numeric description and adding
network and mixture discovery cues. It keeps the original weights and gate. The selector vote
used the same first 120 characters of each description throughout. The original measurements
are preserved at `c3d1bb0e`. Treat the refresh as a development diagnostic.

## Experiment design

- The index uses all 89 tool names and descriptions including the updated numeric wording. This differs
  from the [specialist-only benchmark](tool-discovery.md), where the core is available by default.
  Each prompt is scored against the same candidate catalog. Neither prompt labels nor reference
  arguments enter any selector.
- Development includes the 89 registry cases and 121 other distinct eligible core prompts.
  It includes 197 positive requests and 13 prompts labelled ask or no tool. We exclude history,
  optional and informational core cases and exact overlaps with evaluation. Different prompts for
  the same task may still be correlated. The challenge and paraphrases had been inspected during
  earlier experiments. The 36 additional specialist requests and 12 unrelated controls were
  frozen before fitting. All are developer-authored. Researcher QA remains paused.
- Each ranker contributes 2/(rank + 1) for up to ten positive-scoring names. A matching keyword
  group adds a bonus to existing candidates. Qwen3 4B (`359d7dd4bcda`) supplies at most one vote
  through the [local selector](tool-discovery.md#model-selection-versus-execution). Unknown names
  cannot enter the shortlist. Ties use name order. Reciprocal ranks outside the retained list
  count as zero. The model alone produces only one name.
- We evaluated 108 combinations on development positives, maximizing first place, then top three,
  with grid order breaking ties. We froze the weights before the paired answer trial.
  After the new numeric description and discovery cues, an exploratory refit picked 0.25
  for LSA and the same gate. We retained the original weights for all reported comparisons.
  The Qwen votes were reused because the selector sees only the unchanged description
  prefixes. We recomputed embeddings using the full updated descriptions.
  The [frozen settings](fusion-config.json) give BM25, LSA and keyword groups 0.5 each, MiniLM
  and Qwen 1 each. A separate 42-setting grid maximized the mean of correct positive selection
  rate and negative abstention rate, breaking ties by positive hits. Its chosen threshold requires
  a relative lead of at least 0.5 over second place and nonnegative MiniLM cosine.
- The primary comparison was combined versus MiniLM first place on the pooled specialist positives.
  The report gives exact paired binomial tests, Wilson intervals and 5,000 percentile bootstrap
  samples of whole groups with seed 7. The group swap test exchanges the two selectors within
  each entire group, enumerating the signed differences by dynamic programming. Other comparisons,
  including removal of each signal with the remaining weights unchanged, are exploratory and
  unadjusted. Small domain counts preclude broad conclusions.
- The model outputs are local measurements. The exported encoder input contains only catalog text
  and public prompts. Model votes carry prompt digests. The evaluator rejects incomplete or
  mismatched votes and scores. The fit reads only development rows. The core audit cannot fit.
  Input and vote digests in the reports identify the run. Timings and complete answer quality
  should be measured with the agent harness before changing default selection.

## Reproduce

Use the checkout Python for the harness and a separate Python with the cached MiniLM revision,
torch and transformers for the encoder. The vote uses a local Ollama server with Qwen3 4B.
The following example uses `python3` for the encoder.

```sh
uv run python scripts/bench_tool_fusion.py --export /tmp/inputs.json
python3 scripts/encode_discovery.py </tmp/inputs.json >/tmp/cosines.json
uv run python scripts/probe_tool_choice.py --model qwen3:4b --suite fusion >/tmp/votes.jsonl
uv run python scripts/bench_tool_fusion.py --scores /tmp/cosines.json --votes /tmp/votes.jsonl --fit >/tmp/fit.json
# The report uses fusion-config.json. The exploratory fit above does not replace it.
uv run python scripts/bench_tool_fusion.py --scores /tmp/cosines.json --votes /tmp/votes.jsonl >/tmp/report.json
uv run pytest scripts/tests/test_fusion.py
```

For the additional audit, add `--core-audit` to export and evaluation, use `--suite core_audit`
for the model, and re-encode the new export. Skip fitting. To try a single local request use

```sh
printf '%s' 'Determine the center and normal subgroups of S3.' | uv run python scripts/suggest_tool.py --encoder-python /usr/bin/python3
```

Substitute the path of your encoder Python. This diagnostic starts a fresh encoder process and
prints the shortlist, optional recommendation and relative margin. A margin is not a probability.

## Paired answer evaluation

The [Qwen 4 comparison](hybrid-answers.md) uses `--hybrid-tools PATH` to replay the selector
in the real agent loop. It separates changes in model inputs, reference-call checks, live tool
selection and delivery of the requested result.
