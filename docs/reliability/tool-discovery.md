# Research reliability and tool discovery

Minerva helps a researcher obtain an inspectable result. A selector can suggest a tool.
Only a calculation or a cited handbook entry supplies mathematical evidence. Keep these
measurements separate when diagnosing a failure.

See the [combined selector experiment](tool-fusion.md) for all 90 candidates ranked together,
including the separate core and clarification checks.

## Coverage by intended operation

The [registry manifest](../../services/api/src/minerva_api/agent/evaluation/registry_ids.yaml)
reuses 49 named development cases. The [additional cases](../../services/api/src/minerva_api/agent/evaluation/cases_registry.yaml)
supply the other 41. Every registered tool has one primary request, including the 12 core tools,
the group loader and 77 specialists in 36 groups. The unit test fails on a missing or duplicate
tool. Each specialist also has a [second wording](../../services/api/tests/tool_intents.tsv).
The separate [challenge](../../services/api/tests/tool_discovery.tsv) has 48 positive prompts and
16 out-of-scope controls. Keep the two pinned sets out of training and threshold selection.

The registry measures a particular first operation on an initial prompt. It requires the reference
argument values, accepting equivalent numeric strings, and checks the expected card on a matching
call. Extra arguments outside the checked fields can pass. Some cards check only successful status.
An equivalent derivation, a different valid expression or another first step can miss this strict
target. The original suites retain their alternatives, follow-ups and evidence checks.

Run from the checkout root.

```sh
uv run python scripts/eval_models.py --suite registry --check-cases
uv run python scripts/eval_models.py --suite registry --tool-coverage
uv run python scripts/eval_models.py --suite registry --tool-coverage --semantic-tools
uv run pytest services/api/tests/test_semantic_tool_replay.py scripts/tests/test_research_audits.py
uv run python scripts/bench_tool_discovery.py --check
```

All 90 reference calls met their expectations through the tool entry point. The replay test
supplies the intended call to the real loop, compares the actual schemas with the reported ones,
and checks arguments and cards. A directly named tool can run even if its schema was absent.
The initial automatic offer covered 84/90. Latent semantic analysis (LSA) increased that to 87/90,
recovering tensor canonicalization, numeric evaluation and curve motion. Numerical ODE solving,
variation and hidden invariant search remained absent. These are availability measurements.

## Ranking and abstention

The retrieval index contains only specialist names and descriptions. Core tools and the loader
are always available in automatic mode. BM25 is the lexical baseline. LSA uses the handbook's
local TF-IDF and truncated SVD implementation with 40 dimensions. An augmentation can append
one group when cosine is at least 0.45 and the lead over the best other group is at least 0.08.
An embedding failure preserves the original groups. The optional MiniLM comparison uses the same
gate for a controlled comparison. A common threshold can behave differently across encoders.

| Prompt set | Auto offered | Auto + LSA | Auto + MiniLM | BM25 first / top 3 | LSA first / top 3 | MiniLM first / top 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Registry specialists (77) | 71 | 74 | 71 | 64 / 73 | 56 / 64 | 61 / 70 |
| Specialist paraphrases (77) | 45 | 59 | 54 | 42 / 60 | 39 / 55 | 56 / 70 |
| Challenge positives (48) | 43 | 45 | 43 | 37 / 43 | 30 / 36 | 38 / 44 |

The nuclear forces registry request ranked first with all three rankers. On its second
wording BM25 and MiniLM placed it first and LSA second. Both prompts opened the QFT group.

On paraphrases, MiniLM gained 22 first places and lost 8 relative to BM25 (exact paired
two-sided p = 0.016). On the detailed registry it gained 8 and lost 11 (p = 0.648).
On the challenge it gained 8 and lost 7 (p = 1). The automatic selector left all specialist
groups closed on 11/16 controls, compared with 4/16 for automatic plus LSA and 11/16 for
automatic plus MiniLM. This measures group activation. A model can still abstain when groups open.

Prompt wording matters by domain. For example, the three ML model prompts cover a classifier,
boosted trees and backpropagation. Their detailed inputs all opened the right group. One of their
paraphrases did, although MiniLM ranked all three first. Across the 11 statistics paraphrases,
automatic selection exposed 8 and MiniLM ranked 9 first. For the three quantum mechanics paraphrases,
BM25 ranked 2 first and MiniLM ranked none first. The finite group and Lie algebra paraphrases
were both ranked first by both methods. Inspect per-tool misses before changing a group rule.

See the [offline report](../benchmarks/tool-discovery.json) and [neural report](../benchmarks/tool-discovery-neural.json)
for per-tool ranks, group breakdowns, Wilson intervals, reciprocal rank, paired counts and
mean schemas. The development subset overlaps the registry. Never pool them as independent data.
These hand-written probes reflect knowledge of the catalog, with few examples per group.
The p-values are exploratory, without multiple-comparison adjustment. One hit cannot establish
reliability across every action, premise, notation or user population.

To reproduce the optional neural run, use a separate local Python environment with torch,
transformers and the cached revision specified by `scripts/encode_discovery.py`. The encoder
uses CPU mean pooling and a 256-token limit. The benchmark checks the input digest, dimensions
and cosine range. It prints local timings separately from deterministic results.

```sh
uv run python scripts/bench_tool_discovery.py --export /tmp/catalog.json
python3 scripts/encode_discovery.py </tmp/catalog.json >/tmp/scores.json
uv run python scripts/bench_tool_discovery.py --scores /tmp/scores.json --check
```

## Model selection versus execution

The [local selector diagnostic](../benchmarks/tool-choice.json) uses Qwen3 4B, seed 7,
temperature zero, thinking off, a 16,384-token window and 64 output tokens. It sees a sorted
list of names with the first 120 characters of each description and selects a single name or
`none` through constrained JSON. The expected label stays outside the model request.
It chose 71/90 registry labels, 62/77 paraphrases and 32/48 positive challenge labels.
It selected a tool for all 16 negatives. A forced shortlist needs an effective abstention test.
This experiment measures name selection only. It cannot establish argument quality or task success.

```sh
uv run python scripts/probe_tool_choice.py --model qwen3:4b --suite registry
uv run python scripts/probe_tool_choice.py --model qwen3:4b --suite paraphrases
uv run python scripts/probe_tool_choice.py --model qwen3:4b --suite challenge
```

A separate pilot using the full automatic schemas and system prompt with a 192-token output
budget truncated the first 14 attempts before a call. A 768-token control produced the intended
simplification call. No complete live chat rate is available from that pilot. Keep production
selection unchanged. Compare full runs on the same host with the same model digest, seed,
context, routing, output budget and timeouts. Review the [stage measures](../model-evaluation.md#tool-discovery-and-answer-checks)
and complete replies, particularly cases with correct cards followed by unsupported conclusions.

```sh
uv run python scripts/eval_models.py --suite registry --base-url http://127.0.0.1:11434 --models qwen3:4b --toolset auto --seed 7 --temperature 0 --num-ctx 32768 --num-predict 2048 --json-out /tmp/auto.json
uv run python scripts/eval_models.py --suite registry --base-url http://127.0.0.1:11434 --models qwen3:4b --toolset auto --semantic-tools --seed 7 --temperature 0 --num-ctx 32768 --num-predict 2048 --json-out /tmp/lsa.json
```

## Derivation regressions

The [fields tests](../../services/api/tests/test_research_fields.py) cover curvature on a sphere,
Schwarzschild geometry, line integrals, signed SI balances and convolution of two finite Euclidean
free-particle kernels. That last check supplies a Gaussian integrand and checks the integral.
It does not evaluate a continuum path integral. The [algebra tests](../../services/api/tests/test_research_algebra.py)
exercise finite groups, ridge regression, information theory, PCA and backpropagation.
The [probability tests](../../services/api/tests/test_research_probability.py) check canonical
degeneracies, Itô calculus, Markov balance, weighted counts and variance conventions. These tests
invoke real tools directly. Their results describe the cards, independently of live model selection.

Text expressions reserve `E` and `I` for constants. A declaration using either as a symbol in
the same expression now returns an ambiguity diagnostic. Use LaTeX or consistently rename the
variable. Tensor contractions require one upper and one lower occurrence per term. The parser
checks for reused indices before dummy renaming.

## Scope, evidence and EM

A researcher may supply individual lines labelled `Target:`, `Method:`, `Frame:`, `Region:`,
`Units:`, `Stop after:` and `Assumptions:` with values up to 240 characters. These user instructions
survive history trimming. They do not prove a premise or enforce arbitrary prose. Start a line
with `Replace assumptions:`, `New assumptions:`, `Change of assumptions:` or `Reset assumptions:`
and a new premise to start a fresh evidence context. Changing a previous labelled
`Assumptions:` value also starts a fresh context. Other labels persist until replaced.
Resupply any necessary inputs. Earlier
messages remain stored, but prior handles, declarations and evidence are retired and numbering
is reserved. Ordinary prose edits do not trigger this reset. The assistant must recalculate
before relying on a changed premise. A label alone does not recalculate anything.

For the bounded SI cases, send one complete request using the following syntax.

```text
gauss SI: isolated static vacuum point charge, Q=16 C, r=2 m, outward
ampere SI: isolated infinite steady vacuum wire along +z, I=4 A, r=2 m, cw
faraday SI: fixed circular loop in uniform axial field along +z, dBz/dt=-3 T/s, r=2 m, ccw
gauss_d SI: regular interface with bounded fields and bulk charge, sigma_free=2.5 C/m2, 1 to 2
```

The tool reads the user's signed source and orientation. Use outward or inward, cw or ccw viewed
from +z, or 1 to 2 or 2 to 1 with the side labels fixed in D₂ − D₁. The engine compares integral
balances with a potential derivative, Biot–Savart integral, vector potential circulation or
shrinking pillbox. The geometry and laws remain conditional. General interfaces, moving loops
and arbitrary material models require other checks.

Run `uv run python scripts/reference_audit.py` to distinguish citation presence from independent
review. All 829 entries have source metadata and a locator or URL. Five have a recorded partial
cross-check in the [review ledger](reference-reviews.json). The other 824 still need review.
A changed statement or locator expires the review. Handbook verification at the declared level,
including 548 stated entries, cannot certify every cited edition or transcription.
