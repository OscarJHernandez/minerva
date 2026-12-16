# Does suggesting another tool group improve answers?

## Initial findings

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
uv run python scripts/report_hybrid.py --registry "$work/registry-replay.json" "$work/registry.jsonl" --hybrid-probes "$work/hybrid_probes-replay.json" "$work/hybrid_probes.jsonl"
```

## Review of changed requests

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
