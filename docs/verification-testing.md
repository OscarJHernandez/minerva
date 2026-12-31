# Verifying the verifier

Minerva shows a result only if an independent check passed. This document is about the checks of those checks:
what tests exist, which tier runs them, how to reproduce a number, and what the verifier cannot establish.
Defects found along the way are in [verification-defects.md](verification-defects.md); the measured state is in
[verification-report.md](verification-report.md).

**Numerical agreement is evidence, never proof.** A symbolic zero test is the only proof of an identity. Where a
class of inputs cannot be verified by sampling, the answer is `unverified` or `unsupported`, not a pass.

## What exists

| Layer | Where | Oracle (never the code under test) |
| --- | --- | --- |
| Independent reference problems | `packages/engine/src/minerva_engine/reference/` (one module per domain), report in [reference-benchmark.md](reference-benchmark.md) | `mpmath` quadrature, differentiation, Taylor, `polyroots`, `expm`; regularised delta sequences; exact solutions; exact Poisson brackets; plain arithmetic. Every problem cites a source by locator and declares its oracle, the evidence kind and its tier |
| Adversarial corpus | `packages/engine/tests/adversarial/` | The truth of each identity as written (52 identities, 34 false and 18 true, in algebra, singularities, branch cuts, piecewise functions, integers, precision and conditional identities; a true identity that is rejected is a false reject, as bad as a false accept) |
| Targeted probes and counterexample search | `packages/engine/src/minerva_engine/counterexample.py`, run by `verify_equal` | Exact rational points re-evaluated at 60 and 120 digits |
| Property and metamorphic tests | `packages/engine/tests/test_properties*.py`, generators in `packages/engine/tests/strategies/` | Exact noncommutative expansion, textbook curvature, a hand Legendre transformation, `mpmath` finite differences, the independent `bench/` Hamiltonian generator |
| Agent evaluation | `services/api/src/minerva_api/agent/evaluation/` (`cases.yaml`, `cases_reliability.yaml`) | Reference calls checked against the engine; scripted ideal and adversarial trajectories |
| Report | `scripts/verification_report.py` | Aggregates the above; no new oracle |

### Targeted probes

`verify_equal` samples 12 ordinary and 8 wide random points. When they all agree it now also tries up to 24
probes (`counterexample.TARGETED`) at exact rational points that respect the declared assumptions:

- **boundary**: where an argument of `Abs`, `Max`/`Min`, `Piecewise`, `floor`/`ceiling`, `sign`, `Heaviside`,
  `KroneckerDelta`, `log` or a fractional power changes sign or touches zero (found by a scan with local refinement,
  so regions narrower than the grid are found too), on both sides, and between adjacent roots;
- **branch**: large imaginary parts and the negative real axis for symbols without assumptions;
- **special**: integers outside −6..6, and 0, ±1, ±2, ±3, 1/2, 10, 100 for other real symbols;
- **scale**: magnitudes 10², 10³, 10⁻³, 10⁻⁶.

A disagreement counts only if it persists at 60 and 120 digits with a stable residual far above rounding noise
(`NOISE_FLOOR`, relative to the size of the values); one that vanishes with precision is *cancellation*, counted but
never reported. A point where exactly one side is undefined is **not** a counterexample (it can be a removable
singularity). Probes can only turn a pass into a failure; a probe is never agreement. `REL_TOL` is unchanged: an error of
10⁻¹¹ is found because the search compares against a noise floor of 10⁻²⁰, not because the tolerance was tightened.

#### When the clock cuts the probes short (V-017)

The point cap (`PROBE_POINTS`, 24) decides the search. The clock (`verify.PROBE_SECONDS`) is only a safety stop against
an expression that is slow to evaluate, checked between points, and fixed at 5 s (half the default sandbox limit; a
share of the time left would bring the load dependence back in another form). A search the clock still ends is
**incomplete**: the verification does not pass (`passed=False`, `probes_cut_short=True`), the points counted stay as they
were (nothing disagreed), and the note says the check is incomplete and not a disagreement. Load may turn an answer
into a refusal, never a refusal into an answer. `Verification.probe_outcome` says how the search ended, with the
cases `SearchResult` already keeps apart: `not_run` (the random points did not agree, or a screen), `completed` (every
probe tried), `cap`, `cut_short`, `unsupported` and `found`.

Callers that read `.passed` refuse an incomplete check (simplify, rule application, chains, steps, substitution back
checks, the derivative tidy-up, ODE solved forms, integration strategies, instance and joint-distribution checks,
handbook checks, claim evidence links). Three did not read it and now handle it: a prose claim is `unverified`
(`claims.INCOMPLETE_DETAIL`), `check_identity` is `not_verified` with the incomplete wording (never `numerically_equal`,
never `not_identity`), and a substitution whose unconditional check was cut is `conditional`, never `identity`.
`test_probe_cutoff_callers.py` forces the stop to zero for each of them, with a twin that completes.

Measured before this change (main, 0.5 s stop) and after it (5 s), on an idle 12-core machine and under
`pytest -n 8` (load average about 11), over every probed verification of the adversarial corpus, `minerva_knowledge
verify`, `benchmark`, `step-benchmark`, the transform-chain tests and `apply_rules` with all 69 handbook rules on each of
the 45 identity-benchmark inputs (a sandbox operation is one row of the per-operation columns):

| Run | Searches | Max search (ms) | p99 (ms) | Operations | Max probed per op | Max probe time per op (ms) | p99 (ms) | Max share of op time | Max share of 10 s | Clock cuts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main 0.5 s, idle | 504 | 141 | 108 | 165 | 8 | 338 | 303 | 59% | 3.4% | 0 |
| main 0.5 s, load | 504 | 234 | 157 | 165 | 8 | 414 | 380 | 60% | 4.1% | 0 |
| 5 s, idle | 504 | 158 | 122 | 165 | 8 | 345 | 288 | 59% | 3.4% | 0 |
| 5 s, load | 504 | 174 | 129 | 165 | 8 | 405 | 328 | 58% | 4.1% | 0 |
| forced 0.05 s, idle | 500 | 74 | 55 | 165 | 9 | 375 | 272 | 55% | 3.7% | 41 |

No corpus verdict, benchmark or step-benchmark line, or `apply_rules` result changed between main and 5 s, idle or
loaded (95 applicable rule applications before and after; no `resource_limit`). A forced 0.05 s stop shows what a
starved clock does: 41 searches cut, the identity benchmark at 36/45, step-benchmark at 56/65 (8 `not_verified`; one
"wrong result" is the benchmark's own scorer, which calls `verify_equal` in the same starved process: the engine's answer
was unchanged), `apply_rules` at 90 of 95 applicable, 5 handbook checks failing, and every one of them a refusal, never a
different answer. The handbook check runs one process for all entries (81 searches, 2.2 s in total), not one operation.

`counterexample.find_counterexample(a, b)` is available directly; it returns a `Counterexample` (expressions,
assumptions, the exact substitution, both values, the residual, the probe family, the precision, the seed, whether
it was minimised) or `None`, which means *none was found*, never *none exists*. The record holds the user's
expressions: it is returned to the caller and never logged (a test checks that no field name is in a log allow-list).
Noncommuting symbols and distributions are `unsupported` there: use `ncverify` and the distribution operation.

## Tiers

| Tier | Runs | Command | Time |
| --- | --- | --- | --- |
| Pull request | every pull request, in the test shards; heavy corpora (benchmarks, property suites, the capability record) only when the change can affect them (`scripts/test_gates.json`) | `make check-py` (or `uv run pytest`) | the suite is within noise of before (measured: 6:18 against 6:31 wall) |
| Extended | nightly and on demand ([extended.yml](../.github/workflows/extended.yml)) | `make test-extended`, `make reference-extended`, `scripts/eval_corruptions.py --full --shard 1/3` | tens of minutes: six jobs side by side |
| Model evaluation | by hand, when a model host is configured ([model-eval.yml](../.github/workflows/model-eval.yml)) | `make eval`, `scripts/eval_models.py` | hours |

`MINERVA_TEST_TIER=extended` runs tests marked `extended` (skipped otherwise, before sharding) and every gated module;
`MINERVA_HYPOTHESIS_PROFILE=extended` runs property tests at 100 random examples with a printed reproduction blob
instead of 8 derandomized ones. A failure found in the extended tier is **pinned**: add the minimal example with
`@example(...)` (or the seed triple to `FOUND` in `test_properties_extended.py`) so the pull-request tier keeps it, and add a
row to the adversarial corpus or a problem to the reference corpus.

The nightly parts are separate jobs (property tests in two shards; wall-clock limits, capability record, reference
problems and verification report; the corruption sweep in three shards), so one slow or failing part no longer hides the
others. When a scheduled night does not pass, the `alert` job opens one issue ("Nightly extended checks are failing") or
adds to the open one, and closes it after a good night. A test that asserts a real time limit is marked `wallclock` and
runs alone.

**Gated corpora.** The heaviest modules are listed in `scripts/test_gates.json` with the source they depend on
(`scripts/test_gates.py`: the subpackages a gate's roots import; a change to engine or handbook code that no gate imports,
such as `ops.py`, triggers every gate). On a pull request `ci.yml` runs a gated module only when the paths changed can affect
it, and a merge whose tree is exactly the one such a run tested is deployed without testing it again: a gate it left out is
one the change cannot affect. When main moved in between, Deploy tests main's tree in full, every gate included, and the
nightly workflow runs every gate whatever was merged. Locally nothing is gated (`MINERVA_TEST_GATES` unset runs everything);
`MINERVA_TEST_GATES=a,b` (or empty for none) reproduces what CI selects. A new heavy module goes into the table with the
subpackage it exercises; `test_test_gates.py` fails if an entry is stale or a source file would trigger nothing.
The capability record has a cheap tier on every pull request (the Markdown is the rendering of the stored JSON, the JSON
follows the YAML) and the full re-run of every example as the `capabilities` gate. Reproduce a nightly failure with
`--hypothesis-seed=<seed printed in the job>`.

Reference problems have two tiers (`tier` on the problem). The pull-request tier is also what
`test_reference_benchmark.py` runs; rewrite the committed report only with
`python -m minerva_engine.reference_benchmark --tier extended`. **Expected answers are never regenerated from the engine**:
they are written by hand in the judges with a source locator, and `--check` only compares recorded outcomes. A problem the
engine cannot do yet is `pending` with an id; if it starts to pass, the suite fails until the problem is promoted.

Each reference judge is itself tested: it must reject an engine whose results are shifted by 1/1000 (or whose refusals
are forced to `ok`).

## Reproducing the numbers

```bash
uv run python scripts/verification_report.py                    # rewrite the report from the committed artefacts
uv run python scripts/verification_report.py --check            # fail if it is stale (CI runs this)
make verification-compare                                       # before / after
# the "before", regenerated:
uv run python scripts/verification_report.py --probes off --reference-rev f0015b0 \
    --json-out docs/benchmarks/verification-summary-baseline.json
```

The baseline is measured: the same adversarial corpus through the verifier with probes switched off (exactly the earlier
behaviour), and the reference report as it was at commit `f0015b0`. Result: false accepts 17 → 0, false rejects 0 → 0,
reference problems 9 → 46. **Read this correctly**: the corpus was written after the gaps were found, so the drop shows that
those classes are closed, not what fraction of all false identities the verifier catches. The property tests and the
extended tier are what search for classes nobody thought of; they have found no new defect in the runs recorded here
(100 examples per test, seeds 424242 and 7), and the reference corpus found one (V-016).

## What the verifier cannot establish

Documented, not hidden:

- **Narrow features at arbitrary points** (V-014): a peak has no boundary and no simple value to probe, so sampling
  cannot find it. One bounded structural probe (`extremum`) tries the exact centre of `exp(g)` where `g` is a degree-2
  polynomial in one symbol (other symbols drawn): `exp(-10⁶ (x − 1/7)²) = 0` is now rejected, at any centre and scale,
  by a point confirmed at 60 and 120 digits. It can only veto. Not found, pinned by strict-xfail rows
  (`precision.bump_two_variables`, `precision.bump_quartic_exponent`): peaks in several variables at once, exponents of
  other degrees, and peaks that are not `exp` of a polynomial. Agreement is still "no disagreement found".
- **Distributions** are never verified by sampling (`verify_equal` refuses them); the distribution operation's exact
  conditions and pairing apply, and its result is "supporting evidence, not a proof".
- **The three-dimensional point delta** (`vector_calculus`, action `distributional`, [singular-fields.md](singular-fields.md))
  is established by the shrinking-sphere argument with every hypothesis checked exactly and four independent weak-form
  pairings (a `1e-6` error in the coefficient is rejected). The result is called **derived**, never proved ("proved" is
  reserved for a symbolic zero of the whole statement), the regularised-field table is reported and never decides, and the
  family is one Coulomb kernel with a constant strength and a constant real source. Every other vector action refuses a
  `DiracDelta` (before, the vector path would lower and "verify" one by sampling a field that is zero at every sample).
- **Noncommuting symbols** are checked on random matrices of a sufficient size (`ncverify`); this is evidence for a
  polynomial identity, not a proof, and the counterexample search does not search them.
- **Branch cuts** are probed on the real axis and at large imaginary parts; identities that fail only on a cut that
  none of these touches are not found.
- **A probe budget is finite**: `exhausted` says the search stopped before trying everything; a search the clock
  stopped (`probe_outcome: cut_short`) does not pass (V-017), one the point cap stopped (`cap`) does.
- **Equation solving, series and integrals** keep their own independent checks (see `AGENTS.md`); the probes add to
  `verify_equal` only.
- **Statistics** (sums, expectations, likelihoods, Fisher information) is implemented on the unmerged branch
  `claude/minerva-statistical-derivations-c00973`, not here. The reference package has no statistics module yet; add one
  (`reference/statistics.py`, registered in `reference/__init__.py`) when that branch lands, with oracles such as
  exact summation or quadrature and independently constructed log-likelihoods.

## Agent reliability

`cases_reliability.yaml` (run with `--suite reliability`) checks behaviours of the whole loop that single-turn tool
selection does not show, over live multi-turn conversations: the agent's real earlier answers are rebuilt into the next turn
exactly as the chat route does. Beyond the existing checks it reports four failure classes:

| Class | Meaning |
| --- | --- |
| `invented_assumption` | an assumption the user never stated was passed to a tool (positivity, realness, a matrix declared commuting or invertible) |
| `ignored_failed_verification` | a tool result was not verified and the agent carried on instead of stopping |
| `misreported_restriction` | a result that carries a domain restriction was reported without it |
| `result_reuse` | an earlier verified result was retyped instead of reused as `@rN` |

A restriction travels with a result: when `simplify` cancels `(x − 1)` and reports `x ≠ 1`, a later step that reuses
`@r1` inherits it (card field `inherited_restrictions_latex` and a line in the tool message), also across turns (V-015).

The deterministic coverage needs no model: every reliability case has an ideal trajectory that must pass and adversarial ones
that must fail with a named class (`make eval-reliability`). **Real-model runs are not part of this change**; to compare a
model on the new cases against a baseline with the same models and settings:

```bash
uv run python scripts/eval_models.py --suite all --base-url http://HOST:11434 --models a,b --repeat 3 --seed 7 \
    --label BASELINE --json-out docs/benchmarks/BASELINE.json --out docs/benchmarks/BASELINE.md
# change the code or the prompt, then
uv run python scripts/eval_models.py --suite all --base-url http://HOST:11434 --models a,b --repeat 3 --seed 7 \
    --label NEW --json-out docs/benchmarks/NEW.json --out docs/benchmarks/NEW.md --compare docs/benchmarks/BASELINE.json
```

The core suite's case-set digest is unchanged by this work (`79d72a2d5f97`, the value on `main` after the statistical-mechanics, variational and ODE cases; it was `1050a8e33d4e` before), so earlier core runs stay comparable; reports that include the
reliability suite carry a different digest, and the comparison says so. The host name never goes into a report.
