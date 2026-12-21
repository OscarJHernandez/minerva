# Reliability overview

Minerva has two reliability problems that need different evidence. **Engine reliability**: is a result that is
shown mathematically right? **Agent reliability**: does the loop around a small model call the right tool, read its
input, stop in bounded time and say only what a tool established? The model never computes and never decides
correctness, so a failure of the second kind can waste a turn or mislead about a result's origin, but it cannot
make an unverified formula look verified. Several guards exist to keep it that way.

Latest live measurements, what changed and what is still open: `progress-2026-11-18.md` (triage: `triage-2026-11-18.md`). The current reference point (core suite, three repeats, noise, weak categories): `baseline-core-x3-2026-11-18.md`. Every live run, with the model, its configuration and the decision taken: `experiment-log.md`.

## Guarantees (and the test that holds each)

| Guarantee | Held by |
| --- | --- |
| A shown result passed a check that shares no code with the route that built it | engine tests, `verification_report.py --check`, domain benchmarks |
| A formula in the prose is marked verified only if a verified tool result or machine-checked handbook entry produced it | `agent/segments.py`, `test_agent_reliability.py`, `test_claim_evidence.py` |
| A turn is bounded: steps, tool calls, seconds; it ends with one stop reason | `AgentLimits`, `test_agent_reliability.py`, `test_fault_injection.py` |
| A tool that outlives the turn does not keep a sandbox child or slot | `sandbox.cancel_event`, `test_sandbox_cancel.py`, A-003 |
| A model's known input mistakes give the clean result or a typed refusal, never a different verified result | `eval_corruptions.py`, `test_argument_corruption.py` |
| Logs and trace events hold no user content | `test_tracing.py`, the log allow-list |
| A failed turn explains itself: first failure, owning subsystem, whether it can be replayed | `agent/diagnosis.py`, report format 3 |

## Limits

- Sampling agreement is evidence, not proof (`docs/verification-testing.md`); the symbolic zero is reported separately.
- "Not found" and "no closed form" are statements about what was searched.
- The diagnosis is a rule over recorded events. It names a subsystem only when one rule decides; otherwise it says
  `undetermined`. It is a pointer for a human, not a verdict.
- Replayed and scripted runs show the loop and tools, not a real model. Only a live run (`scripts/eval_models.py`)
  says something about a model, and it is noisy: compare pass counts to the run-to-run spread and do not compare
  latency across days or hosts.
- Live evaluation scores are not comparable across the change that made the harness build a turn's context with the
  chat route's own function (`agent/turn_context.py`, issue 150). Since then a case's prompt carries the notes the chat
  appends (what "equation 3" is, the handle of a displayed formula), its equations are numbered, consecutive user
  messages are merged and the unverified-input provenance is passed, as in the chat; scores recorded before it
  measured a slightly different prompt. The committed benchmark JSON was not re-baselined (`scripts/eval_offline.py
  --check` did not need it); compare new runs with new runs.

## How the pieces fit

```
user message -> prepare arguments (cleaning, derivative reader) -> tool (sandbox child) -> verification -> card
                      |                                              |
                 typed diagnostic                              evidence kinds
model <- tool text (for_model) ...                     claim check on the prose afterwards
        every step is a trace event (ids, counts, durations, hex digests only)
turn end -> debug.diagnosis -> debug report (format 4) -> replay_trace.py -> fixture -> regression test
```

See `evaluation-matrix.md` for what covers each tool and `triage-playbook.md` for what to do with a failure.

## Risk register

Known and not fixed (ids in `docs/verification-defects.md`):

| Risk | State |
| --- | --- |
| A turn stopped by a client that left stores no trace or result ids (A-006) | open; a later turn cannot reuse its results |
| Recording gaps of A-007 (claim-check error site, queue time, tool-level `verify_ms`, meaning of `steps`) | fixed (issue #171): `verify_ms` is the engine's own measurement or `null`, `queue_ms` is reported, `steps` is defined as model calls with `routed_calls` beside it; the pin in `test_tracing.py` changed on purpose |
| No engine adversarial corpora beyond `verify_equal`; no property tests for `stats/` and `approx/`; geometry, statistics and approximation lack `reference/` problems | not started |
| No per-tool breakdown (selection, argument validity, recovery) in live reports | not started |
| Few multi-turn cases (follow-ups, changed assumptions, correcting a mistake) in offline and live suites | not started |
| Benchmark reports carry little provenance (commit, dataset digest, replay or live) | not started |
| Provider behaviour on the wire (HTTP 5xx, streaming cut) is tested through `LLMError` only | open |

## Scope of a check

The researcher supplies the physical model and chooses the step to check. On a self-contained
first turn, the chat loop compares explicit conversion requests, supported two-body extrema and
bounded canonical spectra with the arguments sent to the corresponding tool. A conflicting call
produces an error before computation. Follow-ups and free-form questions can involve intermediate
calculations and are outside this comparison.

The comparison is about meaning, so another name of the same unit (`hours`, `h`) or another spelling of
the same number (`1,5`, `1.5`) is accepted. A changed magnitude, prefix capital (`meV`, `MeV`) or
direction is refused. `1,000` could be one or one thousand, so the assistant asks. A plain temperature
such as 25 °C is converted as an absolute reading, and the answer says so. An electromagnetic conversion
using measured permittivity carries uncertainty even when its tabulated value is rational.

For a decay, masses and momenta may use different energy units, which are converted exactly. A lower-case
`mev` is asked about. For collinear backward emission, specify the frame in any usual wording. In a moving
parent's rest frame the backward endpoint gives the minimum lab energy when the decay is above threshold.
The engine checks both daughters' mass shells at each endpoint. A consistent calculation cannot establish
the researcher's choice of physical model.

The final reply includes a verification note when the claim checks flag an equation mismatch, a
contradiction or unsupported verification language. General advice about how to check a result does not add
the note. This note follows streamed prose and remains with the saved answer. The checks recognize specific
statements and equations. Silence does not certify every sentence or physical interpretation.