# Combining tool rankings

## Decision

Use the combined ranking to propose a shortlist for research requests. Keep automatic tool groups
and all existing call validation in production. The experimental selector returns up to three
names and can decline to recommend a single one. It has no authority to run tools, fill arguments,
change a reference, or mark an answer correct.

On the [specialist evaluation](../benchmarks/tool-fusion.json), the combination placed the intended
tool first **148/161** times (91.9%, Wilson 95% interval 86.7–95.2%) and in the first three **159/161**
times. MiniLM alone placed it first 116 times. The 37 gains and 5 losses give a 19.9 percentage
point difference. Resampling whole tool groups gives a 95% interval of +11.3 to +29.2 points.
The two-sided group permutation test gives p = 0.00028. These are selection results on authored
prompts. The experiment did not measure complete chat answers or researcher satisfaction.

| Ranking method | First | First three | Reciprocal rank, mean |
| --- | ---: | ---: | ---: |
| BM25 | 100 | 133 | 0.7323 |
| LSA | 87 | 114 | 0.6427 |
| MiniLM | 116 | 144 | 0.8198 |
| Qwen single vote | 120 | — | 0.7453 |
| Equal weights | 146 | 159 | 0.9464 |
| Development-selected weights | 148 | 159 | 0.9541 |
| Omit LSA | 147 | 160 | 0.9527 |
| Omit Qwen | 136 | 154 | 0.9034 |

Removing LSA lost one first place overall, with four gains and five losses (paired p = 1).
That exploratory result does not establish a better configuration. Keep the weights selected
before evaluation. A cheaper variant without the Qwen vote deserves a paired latency study.
The weighted selector gained three first places and lost one relative to equal weighting
(p = 0.625). Any claim that one weighting is optimal would require more data.

| Evaluation subset | First | First three |
| --- | ---: | ---: |
| Fresh requests, one per specialist group | 34/36 | 36/36 |
| Paraphrases, one per specialist tool | 70/77 | 75/77 |
| Prior cross-domain challenge | 44/48 | 48/48 |
| Separate core audit, including loader | 10/13 | 13/13 |

The shortlist missed two specialist requests, one for approximation and one for
pairwise ranking. The report lists each miss, its expected tool and the three suggestions.

## When to abstain

The margin gate selected a single tool on only 82/161 positive prompts. All 82 selections matched.
It also selected a tool for 5/28 unrelated requests. Counting those errors leaves **82/87**
single suggestions correct in this mix. The [core and clarification audit](../benchmarks/tool-fusion-core.json)
was added after the primary evaluation and kept separate. The gate selected 5/13 core requests
correctly and activated on 4/12 requests to clarify or wait. A large ranking margin can occur even
when computation is inappropriate. A scope check and explicit user inputs remain essential.

The current report reruns all votes and embeddings after adding nuclear forces in PR #334. It keeps the original weights and gate. The selector vote
used the same first 120 characters of each description throughout. The original measurements
are preserved at `c3d1bb0e`. Treat the refresh as a development diagnostic.

## Experiment design

- The index uses all 90 tool names and descriptions including the updated numeric wording. This differs
  from the [specialist-only benchmark](tool-discovery.md), where the core is available by default.
  Each prompt is scored against the same candidate catalog. Neither prompt labels nor reference
  arguments enter any selector.
- Development includes the 90 registry cases and 121 other distinct eligible core prompts.
  It includes 198 positive requests and 13 prompts labelled ask or no tool. We exclude history,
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
- Four tool descriptions have been reworded since the measurement. `sums` now says that a convergent
  infinite series is evaluated, where it said that infinite sums are refused. `curve_motion` adds that
  corners, pieces, cusps and a vertical start are handled. `variation` says that it evaluates the integral
  along paths the user gives, where that was left to the card's form. `quantum_perturbation` names orders
  up to 4, the checks of the user's own coefficients and the two-dimensional oscillator. The scores and votes were not
  repeated. The test restores the measured sentences before it compares the input digest, so any
  other change of a description still fails.
- `perturbation_series`, `check_trajectory`, `spin_multiplets`, `finite_probability` and `solve_conditions` were registered after the measurement. `UNMEASURED` in
  `scripts/bench_tool_discovery.py` names them, and the tests of the committed local-model reports leave their
  descriptions and prompts out until the next run.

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
