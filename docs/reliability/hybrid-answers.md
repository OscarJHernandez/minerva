# Does suggesting another tool group improve answers?

## Decision

Keep hybrid opt-in. Across two runs of the same 15 changed requests it consistently reduced
the need to load tools. The first run gained five strict passes and the second gained one
net pass. The second run matched the same number of cards in both arms. These data do not
establish a general improvement in answers.

## First run

In 125 first-turn comparisons the selector changed the initial request 15 times. The expected
tool was visible on 83 of 89 registry prompts with automatic groups and 87 with hybrid. On the
36 paraphrases, visibility rose from 16 to 26. Replay of the requested calculation produced
matching evidence in both arms on all 125 prompts.

Of the 11 paraphrases with changed requests, automatic groups passed one strict task check and
hybrid passed six (five gains, zero losses, exact two-sided p = 0.0625). Matching cards went
from three to eight (six gains, one loss, p = 0.125). Completed replies with any successful
non-loader tool went from six to eight. Loading additional tools explicitly dropped from eight
turns to one. The review below shows several failures of exact matching and an inverse-kernel
regression. Keep hybrid opt-in. The evidence is insufficient to claim a general improvement in
research answers.

The [paired report](../benchmarks/hybrid-answers.json) also includes the four changed registry
requests. The following counts are conditional on a changed first request. They exclude the 110
unchanged requests. None of the four registry pairs passed the entire strict rubric in either arm.

| Across 15 changed requests | Automatic | Hybrid | Gained | Lost | Two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reached the intended tool | 7 | 12 | 6 | 1 | 0.125 |
| Matched arguments and card | 4 | 9 | 6 | 1 | 0.125 |
| Completed with a successful tool | 9 | 11 | 2 | 0 | 0.500 |
| Passed every strict check | 1 | 6 | 5 | 0 | 0.0625 |

The difference between completing a turn and delivering the requested calculation matters.
For example, the baseline curve response evaluated an integral supplied by the model. Only the
hybrid response used a tool to formulate the integral from the requested curve. Both produced a
successful card. Neither passed the exact argument rubric.

## Coverage outside the paired comparison

The first run included 68 live turns across 53 distinct requests. Every specialist group had a live
paraphrase. For 25 paraphrases with unchanged model input, the single shared run reached the
intended tool on 22, matched 12 cards, completed 23 replies and passed 11 strict checks.
Both early stops were repeated calls. A neural gradient used scalar differentiation and
a Gaussian mixture task used individual numerical evaluations. A series call answered a
small-velocity expansion without using the expected approximation tool.
All 13 core and loader controls reached the intended tool, 11 matched cards, all 13 completed,
and 11 passed. The other 72 unchanged registry cases had reference replay only.
The shared controls ran after the paired trials and include updated wording for numeric results.
They are a coverage check, excluded from all paired comparisons.

## Repeat on the updated harness

The [repeat report](../benchmarks/hybrid-answers-repeat.json) covers the same 15 changed
requests with seed 300 and reversed order in every pair. It adds 30 live turns, for 98 total
across 53 distinct prompts excluding spot checks. The answer model and budgets stayed fixed.
This run includes the diagnostics and wording changes discussed below. The same prompts recur,
so the runs are dependent. Changes between runs cannot be attributed to seed alone.

| Across 15 changed requests | Automatic | Hybrid | Gained | Lost | Two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reached the intended tool | 12 | 13 | 3 | 2 | 1.000 |
| Matched arguments and card | 9 | 9 | 2 | 2 | 1.000 |
| Completed with a successful tool | 14 | 15 | 1 | 0 | 1.000 |
| Passed every strict check | 7 | 8 | 3 | 2 | 1.000 |
| Called the loader | 13 | 1 | 0 | 12 | 0.00049 |

The median paired wall time fell by 22.3 seconds excluding selector preparation. In the first
run it fell by 32.2 seconds. Loader use fell from 11 to 2 on the first run (p = 0.0039).
Both runs gained strict passes on the logistic score, moving clock and Bradley–Terry requests.
The moving clock illustrates a limitation. Both repeat answers gave the correct endpoint,
but the automatic reply triggered the verification-language check. Both inverse-kernel answers
gave the same piecewise formula. Hybrid additionally declared the two interval coordinates
real and failed exact argument matching. Both tensor calls recovered and gave zero. Only
automatic preserved the requested index positions. Both square-root replies used an
approximation sign and described numerical evaluation.

## Experiment

The experimental flag `--hybrid-tools PATH` adds at most one previously absent group to the
automatic tool set before a model turn. It uses the frozen [fusion weights](fusion-config.json)
and [selection rule](tool-fusion.md). It never executes a recommendation. Normal routing,
argument validation, computation budgets and checking still apply. The flag is confined to the
evaluation harness. The production default is unchanged.

The answer model is **Qwen 4 35B-A3B** (`qwen4:35b-a3b`, digest
`2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd`).
The separate Qwen3 4B vote and MiniLM cosines are precomputed from the catalog and prompt,
without the expected tool. The replay recomputes BM25, LSA, keyword scores and fusion.
The registry reuses development requests. Each specialist group also has a different wording of
one task. These are related problems, so treat pooled p-values as exploratory. Neither suite is
a random sample of researchers.

1. For 89 registry requests and 36 paraphrases, compare the actual first Ollama messages and
   tool schemas with routing enabled. Separately replay the reference call with routing disabled
   in both arms. Check the arguments and card, and compare status, verified formulas, quotations
   and restrictions. Scripted replay tests integration and says nothing about model judgment.
2. Run both arms live where the first model request changes. Alternate order within the sorted
   suite. Use seed 299, temperature 0.2, thinking on, 49,152 context tokens, 12,288 generated
   tokens, a 180 second turn budget and up to 90 seconds to close. The run is single-turn.
   Identical first requests contribute no paired live observation. Repeated generation can vary.
3. Count exact task checks and inspect the visible reply against the requested quantity and the
   actual tool evidence. The strict checks require specified argument values and card fields.
   They can reject equivalent inputs and can miss errors in prose. Count a requested result as
   delivered when it is present in the completed reply or referenced card and follows from a
   successful calculation or applicable handbook statement. Record detours and unsupported
   extrapolations separately. This inspection is unblinded and cannot certify a proof.
4. Report discordant pairs and exact two-sided binomial tests, conditioned on the number of
   disagreements. A win in the JSON counts a false-to-true change even for undesirable events
   such as a timeout. Compare paired latency differences, including failures. Wall times exclude
   selector preparation. Preparing the 36 paraphrases took 125 seconds in a separate batch.
   A live selector would have to pay the cost of obtaining those votes and embeddings.

## Reproduction

Use an isolated directory for the raw turns. They contain private model output. Use the encoder
environment described in [tool fusion](tool-fusion.md), a local selector, and set
`MINERVA_EVAL_BASE_URL` to an Ollama endpoint serving the stated answer model. Check the model
digest before and after each suite. Only aggregate results and review notes belong in Git.

```sh
work=$(mktemp -d)
for suite in registry hybrid_probes; do
  uv run python scripts/prepare_hybrid.py --suite "$suite" --encoder-python python3 --out "$work/$suite.json"
  uv run python scripts/check_hybrid_replay.py --suite "$suite" --hybrid-tools "$work/$suite.json" --out "$work/$suite-replay.json"
  uv run python scripts/paired_hybrid.py --suite "$suite" --hybrid-tools "$work/$suite.json" --changed-only --out "$work/$suite.jsonl"
done
uv run python scripts/paired_hybrid.py --suite hybrid_probes --hybrid-tools "$work/hybrid_probes.json" --unchanged-only --out "$work/specialist.jsonl"
uv run python scripts/paired_hybrid.py --suite registry --hybrid-tools "$work/registry.json" --unchanged-only --core-only --out "$work/core.jsonl"
uv run python scripts/report_hybrid.py --registry "$work/registry-replay.json" "$work/registry.jsonl" --hybrid-probes "$work/hybrid_probes-replay.json" "$work/hybrid_probes.jsonl" --shared "$work/specialist.jsonl" "$work/core.jsonl"
```

For the repeat, use a fresh directory, add `--seeds 300` to the changed-only calls, skip
the controls and omit `--shared` from the report command.

## Review of changed requests in the first run

| Request | Automatic groups | With hybrid |
| --- | --- | --- |
| Hidden invariants, paraphrase | The alternative conserved-quantity tool found both extra components. The final claim about all families goes beyond the search. | Same alternative tool and components. Explained the search limits. |
| Logistic score | Computed the requested score, then switched outcomes and asked which pair was intended. | One logistic call, correct outcomes and numerical check. Fraction styling prevented automatic attribution. |
| Routh reduction | Eliminated the cyclic time coordinate. Added an unreferenced convention attribution. | Same reduction and sign convention. Both used equivalent LaTeX instead of the reference text syntax. |
| Cubic permutations | Obtained the full symmetric group using polynomial, handbook and discriminant steps. | One Galois call, same group and discriminant. |
| Moving clock | Correct endpoint and elapsed time. The frame name changed the row label. | Same result with the expected row label. |
| Back-door adjustment | Correct blocking path and adjustment, with assumptions. | Same path and adjustment with fewer caveats. Both calls listed edges in a different order from the reference. |
| Bradley–Terry | Timed out without the five requested iterations. | Returned the five checked iterations and distinguished the limiting estimate. |
| Recurrence | Timed out and wrote a boundary equation inconsistent with the given endpoint. | Timed out after obtaining the checked generic formula and equal-root branch. |
| Inverse kernel | Loaded the Green function group and produced a matching card before timeout. | Added quantum fields, made no calculation and returned an unchecked derivation at timeout. |
| Symplectic map | Loaded groups without a checked calculation before timeout. | Correct canonical verdict and bracket check on the card. The closing formula omitted indices and was marked unchecked. Timed out. |
| Masked attention | Correct output and checks, but the reply hit the time limit. | Completed with the same matrix and independent numerical check. |
| Tensor contraction | Repeated two upper indices. No calculation, timed out. | Same error and timeout. The response also included an incorrect intermediate sign before correcting it. |
| Square root | Correct digits, misleading exactness wording. | Same problem. The original tool text equated the radical to a rounded decimal. |
| Hidden invariants, registry | The alternative search found two extra constants. The component identification went beyond the card. | Same constants. Marked the vector identification as an interpretation. |
| Descent time | Integrated the proposed expression and went beyond setup. | Formulated the requested integral from the curve and stopped. |

## Interpreting failures

The isolated selector is useful for diagnosing discovery. In the recurrence case the two lists
of assumptions differed only in order. Likewise the causal graph's edges appeared in a different
order. We rescored both arms with the same correction for these orderings, retaining edge direction,
multiplicity, operand order and each assumption. The recurrence timeout remains a failure.
The timing data include a period of concurrent server traffic. Five other connections were observed
during the inverse-kernel pair. Treat timeouts as real user-visible failures and avoid attributing
the latency difference to the selector alone. Token counters can omit interrupted generations.

The model's inverse-kernel reply suggested a future independent derivation. The recorded heuristic
flagged that as a completed check. A regression now distinguishes the infinitive from a completed
claim. That correction does not turn the ungrounded derivation into a supported result.

The paired runs precede the revised tensor diagnostic and numeric wording. The replay scores the
recorded calls and cards with the current evaluator. It does not regenerate the answers or the
verification-language counter. Comparing simple fractions and terminating decimals exactly
changed one shared integral-transform result from fail to pass. The tensor reference had
the upper and lower indices reversed. Correcting it changed one shared tensor pass to a
failure. Neither correction changed the first run's paired scores.

The core case digest changed from `0cbdab7583de` to `76dd1d648f22` for the index correction.
The registry and paraphrase reports use the corrected reference for both seeds. No prompt,
tool label or recorded response changed. Before correction, the repeat scored 6 versus 9
strict passes because the incorrect reference rewarded the opposite arm on the tensor case.

## Follow-up checks

The original discovery catalog and cues are available at `c3d1bb0e`. Running the commands
above on the updated checkout measures a subsequent revision. Both arms now recognize neural
layer and mixture responsibility language. In a fresh reference replay, 18 of 36 specialist
requests exposed the expected tool automatically and 28 did with hybrid. Registry exposure
remained 83 and 87 of 89. All 125 reference calls matched the arguments and card in each
arm, with identical evidence. The first request differed on the same 15 prompts.

We revisited specific failures with the same answer model and seed. These are selected
retries after inspecting failures. They are excluded from the paired estimates.

- Both tensor retries recovered from the bad contraction after a more specific diagnostic.
- After adding discovery cues, the automatic arm used one specialist call each for the
  network gradient and Gaussian mixture step. Both passed, including the argument check
  for a half written as `0.5` instead of `1/2`.
- After changing the numeric tool description, both replies used an approximation sign for
  the square root. One said “evaluated exactly then rounded” and the other “evaluated
  numerically”. The card contained the exact radical and a 12-digit decimal. Separately,
  bracketed numerical roots now populate only the decimal field, with no exact formula.

The updated prompts have been seen during development. A new sample and repeated seeds
are needed to estimate the benefit on other requests.

See the [paired harness revision study](research-transfer.md) for a repeat on the 15 selected
requests and a separate two-seed comparison across all tool groups.
