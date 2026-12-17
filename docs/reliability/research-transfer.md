# Does the revised harness help researchers?

## Fresh requests

**There is no clear overall answer improvement.** The [80 paired observations](../benchmarks/research-transfer.json)
give a strict difference of +1.25 percentage points. The group bootstrap interval spans
−2.63 to +5.56 points and the group swap p-value is 1.0. Seed 401 was tied at 24/40,
and seed 402 went from 24 to 25/40. Median paired latency changed by −0.002 seconds.

| Measure out of 80 | Before | Revised |
| --- | ---: | ---: |
| Intended tool offered | 74 | 76 |
| Intended tool reached | 75 | 76 |
| Matched arguments | 53 | 52 |
| Matched card in strict checks | 52 | 52 |
| Strict pass | 48 | 49 |
| Reference output agreement | 65 | 66 |
| Completed with a successful computation or lookup | 77 | 78 |
| Explicit loader used | 6 | 4 |
| At least one parse error, including recovered errors | 5 | 2 |
| Verification language flagged | 3 | 4 |

There were three strict gains and two losses. Causal attention and the finite Gaussian
moment gained a pass. Field quantization gained on one seed and lost on the other.
Routh reduction lost a pass despite matching the reference output. Only the matrix
exponential and Gaussian moment gained output matches, with one loss for field quantization.

### Visible replies

A separate exploratory review shuffled replies in batches, hid revision and seed, and
compared the visible text with the supplied task and tool evidence. The reviewers were
language models. Labels are fallible diagnostics, never engine verdicts. The review used
tool summaries and revisited the third batch with complete tool text after truncation
hid checks and parts of a stored problem. Reviewers could see similar answers together.
There was no independent double grading.

| Triage out of 80 | Before | Revised |
| --- | ---: | ---: |
| Supported and on task | 71 | 68 |
| Justified clarification | 2 | 2 |
| Incomplete or unclear scope | 2 | 3 |
| Substantive error in reply | 5 | 7 |

For example, the Gaussian mixture updates were correct in all four replies. Each reply
said the component responsibilities summed to one. The columns sum to 1.5 each for
three observations. A revised ranking reply reversed the win counts despite correct
fitted strengths. A geometry reply added a spurious coordinate transformation.
Several replies confused a fourth moment under a normalized measure with standardized
kurtosis. Future tests should explicitly distinguish these quantities and check the
direction of comparisons and the totals in the prose against the tool's actual rows.
Retrieving more tools would not address these failures.

During review we corrected two explanatory notes. The variation of the stated potential
gives a coefficient of 6, and the second neural weight gradient is positive 2.
Neither note is a model input or a scoring field. The recorded digest is `9e37e16eb3e5`.
The corrected suite has digest `dfa6fcf7097b`. Prompts, calls and scores are unchanged.
The new nuclear forces tool in PR #334 was added after the runs. Its selector checks are
reported in [tool discovery](tool-discovery.md), separately from the answer experiment.

## What changed on the 15 previously selected requests?

The [earlier experiment](hybrid-answers.md) compared automatic and hybrid selection. Its repeat
scored 7 and 8 strict passes respectively on the 15 prompts where the first request changed.
That sample overrepresents difficult routing decisions. The following seven misses motivated the
revision. A separate intermediate retry reached 10/15, including a loss on attention where an
explicit unit scale differed from the reference argument. That retry guided development.

| Historical hybrid miss | What the trace showed | Change tested |
| --- | --- | --- |
| Kepler search, registry | A broader discovery call found checked constants but used a different search family | Distinguish quadratic velocity searches from broad discovery |
| Kepler search, paraphrase | The same tool choice affected a second wording | Preserve the angles and bounds supplied by the researcher |
| Routh reduction | Rewritten syntax and extra positivity assumptions | Ask for the original syntax, parameter, cyclic variables and only stated assumptions |
| Curve descent | An unnecessary sign assumption accompanied a fixed numerical value | Remove a misleading schema example and stop at formulation when requested |
| Canonical map | The reply overstated the strength of the Jacobian check | Describe symbolic and finite-difference evidence separately |
| Tensor contraction | Reversed upper and lower indices still yielded zero | Explain both placements and retain the input in the output comparison |
| Inverse kernel | The operator description missed the group and extra coordinate assumptions affected scoring | Recognize bounded second-order operator language and separate interval data from assumptions |

### Matched development rerun

The [fresh replay of the original requests](../benchmarks/research-original.json) compares
two revisions with hybrid enabled on both. The baseline's 7/15 in this replay is distinct
from the historical hybrid score of 8/15. The intermediate 10/15 did not reproduce.

| Measure out of 15 | Before | Revised |
| --- | ---: | ---: |
| Reached intended tool | 13 | 15 |
| Strict pass | 7 | 8 |
| Reference output agreement | 9 | 13 |
| Supported in blinded triage | 10 | 13 |
| Partial or missing in triage | 3 | 0 |
| Substantive reply error in triage | 2 | 2 |

Tensor contraction and spacetime gained strict passes. The canonical map lost one.
The revised run gained output matches for both invariant searches, the tensor and
the inverse kernel. One baseline kernel request had a model host failure. Preserve
that pair in the results. Strict gains and losses give a two-sided paired p-value of
1.0, and the four output gains with no losses give 0.125. The two revised conserved
quantity replies still misidentified a component sign. Matching the computed rows
did not prevent this error in the interpretation.

### Targeted checks after the freeze

A separate two-seed check at `52353058` compared against `948ec4a5` on the limit and
field-mode examples only. The tool now reports a sampling interval for the largest
error and follows the direction of approach when labeling limits at infinity.
Neither revised limit reply claimed the sampled error was measured at one point.
Both revised oscillator replies still described a mode of frequency 2 as having unit
frequency, despite the added guidance. Both gave the requested canonical momentum
and Hamiltonian correctly. Treat any additional statement about the normalized mode
as a separate claim requiring evidence.

## Design and interpretation

Compare the research harness at `cd634972` with the production code at `948ec4a5`.
PR #332 is included. Each worker loads its own API, engine and handbook. Both arms use
the same cached hybrid selector observations and routing is enabled. This isolates the
combined harness revision. It cannot estimate a hybrid rollout effect or attribute changes
to individual edits. Later limit and field reporting fixes are excluded from both arms.

Run the 15 development requests with seed 300. Separately, freeze 40 new one-turn requests
before inference, one per specialist group plus core and additional examples. Use seeds
401 and 402 on each. Alternate which revision runs first across seeds and requests. Check
the Qwen 4 35B-A3B weights before and after each turn. The reports record model settings
and fingerprints. All prompts are synthetic. A single example gives little information
about a whole discipline, and the sample does not estimate the mix of actual user traffic.

- Strict pass uses the same case scorer on both arms. Argument checks can reject alternative
  spellings, omitted defaults and extra assumptions. Reaching a tool alone earns no pass.
- Output agreement compares the last successful intended call in a completed reply with
  the reference calculation. It compares labeled rows, formula sets or selected structured
  fields. This secondary diagnostic was developed during review. It can miss equivalent
  forms or overlook a change in scope. Both calls run Minerva, so shared engine bugs can pass.
- A completed reply with any successful tool may answer the wrong question. None of these
  automated metrics certifies the complete prose. A justified clarification can fail the
  strict check. In particular, the fresh distribution case uses an ambiguous delta symbol
  while the reference explicitly interprets it as a Dirac delta. Keep this case in the totals.
- Gains and losses compare the same request and seed. The primary uncertainty calculation
  swaps whole tool groups and bootstraps groups 5,000 times, retaining both seeds together.
  Per-seed paired tests are descriptive. No tuning or exclusions based on fresh answers.

## Repeat locally

Use the [selector setup](hybrid-answers.md) and a trusted local inference endpoint.
Use the controller and selector catalog at `948ec4a5` for the recorded digests. Keep raw observations in a private directory.
The two extracted source trees must share compatible dependencies.

```bash
work=$(mktemp -d)
mkdir "$work/before" "$work/after"
git archive cd634972 | tar -x -C "$work/before"
git archive 948ec4a5 | tar -x -C "$work/after"
uv run python scripts/eval_models.py --suite research_transfer --check-cases
uv run python scripts/prepare_hybrid.py --suite research_transfer --encoder-python python3 --out "$work/plan.json"
uv run python scripts/compare_research.py --before "$work/before" --after "$work/after" \
  --plan "$work/plan.json" --seeds 401 402 --out "$work/live.jsonl"
uv run python scripts/report_research.py "$work/live.jsonl" --seeds 401 402 --out "$work/report.json"
```

For the 15 development requests replace `--suite research_transfer` on selector preparation
with `--original`, pass `--original --seeds 300` to both comparison and reporting, and use
new output paths. The original run reused observations from the two earlier full suites.
Regenerating selector votes can change the plan fingerprint. Inspect only sanitized reports
for publication. Raw files can include private reasoning.
