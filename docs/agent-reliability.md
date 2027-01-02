# Agent reliability: tool names, notation, evidence, routing and cost

This records one investigation (a chat turn that took 24 s, four model calls, 58 009 input tokens and showed
"formulas with engine evidence 0/12" although the engine had derived the right equations) and what was
changed. Every number below was measured here; where something was not measured, it says so.

## The failure, and what the code showed

The request: the equations of motion of `L = ½ m R² (θ̇² + sin²θ φ̇²) − m g R cos θ`.

| Observation | Cause found in the code | Change |
| --- | --- | --- |
| `mechanics.analyze_lagrangian` was refused | Nothing builds a dotted name. The prompt wrote ``Tools: mechanics. … `analyze_lagrangian` `` and `load_tools` answered `Loaded mechanics: analyze_lagrangian…`; the model copied the pattern. Dispatch is an exact registry lookup, and the refusal listed all 34 tools. | Group names are never written next to a tool name with a period (a test over every group). `toolsets.resolve_tool_name` accepts only closed aliases (`<group>.<tool>` when that group really holds the tool, `functions.<tool>`, case and spacing). Anything else stays unknown and is refused, with the instruction to call a tool by exactly its name. The trace keeps the name the model wrote and how it was read. |
| `theta_dot^2 + sin(theta)^2*phi_dot^2` "has no generalized velocities" | `analyze_lagrangian` always parsed LaTeX. The LaTeX parser reads a run of letters as a product of one-letter symbols: `theta_dot` became `t·h·e·t·a_d·o·t` and `sin(` became `s·i·n`. The engine itself reads text `theta_dot` correctly. | The LaTeX parser now refuses an unbraced multi-letter subscript, a function name followed by `(` without a backslash, and a spelled Greek letter name, each with the corrected form (all operations). `analyze_lagrangian` and `search_invariants` take `format` (`auto`, `latex`, `text`; `auto` picks one of the two strict parsers and never rewrites the input), strip a leading `L =`, and name a declared coordinate that appears nowhere. |
| 0/12 formulas with evidence | The match was a string comparison on lightly normalised LaTeX (`segments._mark`): `\sin\theta` against `\sin{\left(\theta\right)}`, term order and `E` against `h` all missed. The claim checker never saw tool results, and classified every equation with a time derivative as "an equation of motion → unverified". Lone symbols were sent to the checker and counted. | `claim_evidence.py` links a claim to a verified equation by mathematics (below). Lone symbols are not counted; non-relations are not sent to the checker. |
| 58 009 input tokens | About 14 000 estimated tokens per call (system 2 900 + core schemas 5 500 + mechanics rules and schemas 5 400) times four calls; every earlier result of the turn is re-sent in full. | The turn needs one model call when routed (below). The per-call size did not shrink (see "Not done"). |
| 24 s | Engine analysis is 0.5 s warm (parse 5 ms, derive 100, solve 30, check 35, conserved-quantity search 355) and 2.3 s on the first call after start, which `Engine.warm_up` already pays at API startup. Four sequential model calls and one claim check made up the rest. | Fewer model calls; stage timings in the report. The 8.1 s tool time in the recorded trace was **not reproduced** here (0.7 s warm through `execute`); the next debug report will show whether it was the sandbox queue, the host or the model call. |
| Long answers and numerical-integration offers | `run_lagrangian`'s model text ended with an unconditional "next step: integrate_motion" paragraph. | It now says to answer what was asked and that numerical integration only follows a request, with the user's numbers. |

## Evidence: how a model equation is linked to a verified result

Implemented in `packages/engine/src/minerva_engine/claim_evidence.py`, used by `ClaimChecker` before the
relation logic. Three rules, nothing else:

1. **Same left side, equivalent right side** (`\ddot\theta`, `p_\phi`): the right sides agree under
   `verify_equal` (sampled points; a symbolic zero only where the result's own check was symbolic).
2. **Proportional residuals**: `(a − b) = k (c − d)` for a verified `c = d`, with `k` free of the coordinates,
   velocities and accelerations of the system. The zeros of `k` (`m ≠ 0`, `R ≠ 0`) are reported as conditions.
   Covers terms moved across the equals sign and an equation multiplied by parameters.
3. **The model's name for a verified conserved quantity or momentum** (`E = …` against `h = …`). Only for those
   roles: `y = 2` is not supported by a verified `x = 2`.

A match is status `supported` and shows the `from_tool` mark with a note ("same statement as the verified
result r1, in an equivalent form; equivalent when sampled. It holds where …"). It carries the restrictions of the
result. It never raises a claim to "proved": the basis is symbolic only when the tool's check was a symbolic zero
as well. Matrices, vectors, distributions and sums are never linked.

What stays unchecked, deliberately: a wrong sign, an error of 1e-6, a different conserved quantity, a plain
renaming, and a true form multiplied by a factor that depends on the coordinates (`sin θ · θ̈ = …`). A wrong
equation is **not** shown as contradicted (a false statement about a system Minerva was not asked about cannot be
told from a different system), it is simply not backed. All of these are tests
(`packages/engine/tests/test_claim_evidence.py`, `services/api/tests/test_claim_evidence_agent.py`).

**Restated derivatives and integrals** (`operation_evidence.py`). The evaluation traces showed the model writing
`\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}` or `\int_{-\infty}^{\infty} e^{-y^2/2}\,dy = \sqrt{2\pi}` right after the
tool verified exactly that, and the reply marked it unchecked (the left side is operator notation, which the claim
check never reads). Of 537 unchecked formulas in turns that also had a verified card (two sessions sets, 217 replies)
5 were such restatements; 340 were values and definitions of one symbol, matrix, statistics or sum notation, and 181
the model's own steps, correctly unchecked. A claim is now linked to a verified `differentiate` or `integrate` call when
the operator, variable, order or bounds and operand are the call's own and the other sides equal its result; see
AGENTS.md for the grammar, the constant of integration and what is not read.


One more outcome is neither: the model re-types a verified constant under the tool's own name with another
expression (`C_4 = … r^2 \dot r\,\ddot\theta …` for `\dot\theta`, seen in issue #132). If the left side is
exactly the name of a verified conserved quantity or momentum and the right side provably differs (a gap
confirmed at 60 and 120 digits), the claim stays `unchecked` and its note names the verified equation
(`evidence_rule: "mismatch"`). Still not "contradicted": the mark says the equation was not backed, and why it
should be compared. A different name on the left, or evidence from a result that set no role, never mismatches.

A discovered constant is a scalar, whatever the reply calls the set it belongs to (issue #146). A reply that says "the
Laplace-Runge-Lenz vector ($C_3$)" used to make `C_3` a vector for the claim check, which tests "is a vector" before
it looks for evidence, so the correct relation among the constants got the vector note. Now the names a *verified* tool
result typed (the left sides of `conserved` and `momentum` rows, the system's variables and their velocities) are removed
from what the model's own prose declared (`declarations.typed_scalar_names`, applied in `loop.check_model_claims` and
`turn_context.declarations_of`); a user's declaration, a `vector_calculus` field and a `noncommutative` assumption are never
removed. The generous reading itself is narrower: only a formula that is a bare name, a list of names or an equation with
a bare name on the left declares anything, function and layout commands are never names, and a sentence about the
components of a vector declares nothing. The cost, stated: "for vectors, $(u+v)^2 = u^2 + 2uv + v^2$" with `u`, `v` never
declared is now tested as scalars; declared, it stays unchecked. The bare right side of a verified `name = expression`
row (`analyze_lagrangian`, `find_conserved_quantities`, `search_invariants`) is known to the reply check by text, as in
`geometry`; a reordered expression is not matched.

A component restated by its index label is the fifth link (issue #146 part 4, the Schwarzschild reply of #131). A
`geometry` row is printed `\Gamma^{r}{}_{t t} = \frac{M (r - 2M)}{r^{3}}`; its left side is not an expression (the parser
refuses `\Gamma^{r}{}_{tt}`, and reads `T^{ab}` as the power `T^{(ab)}`, which made `T^{ab}` and `T^{ba}` one
statement). `claim_evidence.read_index_label` reads a closed shape instead: a kernel (one Latin letter or a Greek command)
and index groups (`^` or `_`, one index or a braced run of letters and Greek commands, `{}` spacers, consecutive groups
of one position merged). A claim with the same label, kernel and indices in order, and an equivalent right side under the
conversation's assumptions (rule 1's check) is `supported` with `evidence_rule: "same_indexed_label"`, called proved
only with a symbolic zero, and the result's restrictions travel with it. No index symmetry is used:
`\Gamma^{\theta}_{\theta r}` against the row `r \theta` stays unchecked although the connection is symmetric. A label
that no verified row lists is `unverified` with a plain reason (it used to be `unparsed`); a label with a row and a
value not shown equivalent names that row and is never called false; two labels on both sides are not compared. A
label without a spacer and without an upper index followed by a lower one could be a power (`e^{i\pi}`, `x_i^n`): it is
read as a label only when the parser cannot read it or a verified row has the same kernel; digits are never indices
(`x^{2}`), and a label the parser reads as one name (`R_{t t}`, `C_{4}`) keeps rules 1 and 3. Tests: the Schwarzschild
rows with reordered algebra and wrong twins (a wrong or swapped index, a sign, another kernel letter, a 1e-6 factor, a
dropped term) in `test_claim_evidence.py`; a geometry card and a reply restating Γ rows in
`test_geometry_indexed_rows_agent.py`.

Coverage is narrower than "every correct statement": any form that is neither a restatement of the same left
side nor proportional by a constant factor is not linked, and the evaluation reports exactly that.

## Routing

`agent/routing.py`: a message with one formula that reads as a Lagrangian with unambiguous velocities
(`\dot{q}` or `q_dot`) **and** the words "equations of motion" or "Euler–Lagrange" around it runs
`analyze_lagrangian` before the first model call. Either signal alone never routes; indexed coordinates
(`\dot{q}_1`), accelerations, several formulas and requests that mention the Hamiltonian are left to the model.
The call is executed like any other (validation, sandbox, verification); if it does not come back verified the
route is dropped and the model plans the turn. The model still writes every word of the answer. Routed steps
cost no model call, are marked in the trace, timeline and log (`agent.routed`), and
`MINERVA_AGENT_ROUTING=false` turns every rule off. `routing.RULES` lists them: after the Lagrangian rule came
`followup_reuse`, `ode_analyze`, `matrix_simplify` and (2026-11-19) `explicit_operation`, each added because a live trace showed the model not making
the call (`docs/reliability/triage-2026-11-18.md`). A routed call is resolved (`@rN`), repaired, cleaned and run in the
per-call tool context exactly like a model call, and a rule names the statuses it keeps as the answer: a non-commuting
matrix product that comes back `conditions_not_satisfied` is the answer, an ODE the analyser refuses is not.
The rules never fill in what the user did not write (variable, bounds, sizes, commutation, invertibility,
assumptions) and decline when a message is ambiguous (two results in the last turn, two variables named, bounds
in words, a method named for an ODE). The `explicit_row_column` rule uses `matrix_calculus` to evaluate one
numerical LaTeX row times column on a direct request to multiply or evaluate. It passes through the supplied
entries and limits the route to matching rectangular shapes. Symbolic entries and requests for additional
operations stay with the model.

## Measurements (offline suite, same trajectories before and after)

`scripts/eval_offline.py` runs the real loop, tools and claim check with a replayed model
(`docs/benchmarks/orchestration-offline.md`; baseline: the same trajectories on the code before this work,
`orchestration-offline-baseline.json`; refreshed to main at 709b6c8 on 2026-12-07, so the table below compares against the original
baseline at 56b1ea4 from git history). Tokens are estimated with the pessimistic `budget.estimate_tokens`; the
recorded failure replays to 57 239 against the 58 009 the host reported.

| Spherical pendulum | Model calls | Tool calls (ok) | Est. input tokens | Equations backed |
| --- | --- | --- | --- | --- |
| Recorded failure, before | 4 | 3 (1) | 57 239 | 0 of 4 |
| Same model behaviour, after | 4 | 3 (2) | 59 866 | 4 of 4 |
| Model calls the tool itself with text syntax (no routing), after | 2 | 1 (1) | 28 990 | 4 of 4 |
| Routed, after | 1 | 1 (1) | 14 923 | 4 of 4 |

So the supplied example needs one successful tool call and one model call, with ≈74 % fewer estimated input
tokens than the recorded run (the test requires at least 50 %). That is a change of *behaviour* (routing removes
three of the four calls), not a smaller request: **the per-call prompt is about 4 % larger now** (longer group
headings, a `format` field, the restriction line). The suite flags any trajectory whose tokens grow by more than
5 % as a regression.

Across all 16 trajectories (algebra, calculus, Lagrangians, conserved quantities, matrices, ODE, vector
calculus, notation variants, malformed and unreadable calls, an unknown tool): 8 of 16 ended correct before,
16 of 16 after; claims without backing 30 → 6, none of the 6 a wrong statement presented as checked.

Latency, measured on this machine (one run, noisy, shared CPU): tool call 0.7 s warm; claim check of four
equations about 1.0 s (it was 0.7 s before, but linked nothing). Timings are reported in the suite and never
gated.

## What the offline suite cannot show

How a real small model behaves. It replays given model actions; whether a model *chooses* `analyze_lagrangian`,
avoids dotted names now that the prompt no longer shows them, or recovers from a refusal is only measurable with
`scripts/eval_models.py` against a host. **That live comparison has not been run for this change**; run
`make eval-reliability` style suites (`--suite reliability`, `--repeat 3`) before and after on the target model
and compare with `--compare`.

## Not done, and why

* Per-call prompt size was not reduced. The largest schemas (`find_conserved_quantities`, `perturbation_solve`,
  `integrate_motion`, `creative_telescoping`, `integrate`: 2.4–3.5 k characters each) carry safety wording that
  must not be trimmed without a model to test the effect on; the debug report now shows the size by source
  (system, tools, history, this turn) so that work can be measured.
* The 8.1 s tool time was not reproduced; see above.
* Distinct verification marks (proved / numerically checked / under conditions) were not added: the existing six
  marks and the new evidence note already say which, and the split touches the UI, scoring and the debug report
  for a presentation change. The `basis` is available in the claim debug record.
* Routed: Lagrangian equations of motion, `differentiate`/`integrate` of "that result" (`followup_reuse`), `ode_analyze` of a bare equation and `matrix_simplify` over matrices the user declared n x n. Not routed, deliberately: simplify, differentiate and integrate of a formula in the message (the 2026-11-18 baseline shows the model choosing them correctly), vector calculus and distributions (a coordinate system, declared fields and the delta notation are the user's to state). See `docs/reliability/triage-2026-11-18.md`.
* `format` exists for `analyze_lagrangian`, `search_invariants` and `find_conserved_quantities` (visible; the last one
  since issue 131: the engine reads the Hamiltonian in text too) and, hidden, for the formula tools listed
  in the audit below. Other Lagrangian tools (`expand_motion`, `perturbation_solve`, `integrate_motion`) take LaTeX only: their engine entry points read LaTeX, so a text Lagrangian is refused
  with the fix there (see "Second pass").

## Argument audit

Every main expression field of every tool must state its syntax (a test). Syntax by tool family:

| Tools | Expression syntax | `format` argument |
| --- | --- | --- |
| `simplify`, `differentiate`, `integrate`, `series`, `time_derivative`, `find_identities` | LaTeX; a text form (`sin(x)`, `x*y`) that LaTeX refuses is re-read as text by the loop | hidden `format` (`latex` default, `text`), switched by the recovery policy |
| `substitute`, `rewrite_part`, `isolate_variable`, `solve_polynomial`, `check_units`, `sums`, `expectation`, `distribution`, `creative_telescoping`, `approximation`, `variation` | LaTeX | none (text is refused with the fix) |
| `analyze_lagrangian`, `search_invariants`, `find_conserved_quantities` | LaTeX or text (`theta_dot`, `Xdot`) | `auto` / `latex` / `text` |
| `expand_motion`, `perturbation_solve`, `integrate_motion` | LaTeX (spelled velocities of a declared coordinate are refused with the fix in LaTeX) | none |
| `matrix_calculus` | LaTeX; text for the gradient actions | per action |
| `vector_calculus`, `electromagnetism` | LaTeX (explicit components: text) | none |
| `ode_*` | the user's notation, `format` `latex` or `text` | `format` |
| `tensor_canonicalize` | text (`S(a,b)*A(-a,-b)`) | none |

## Second pass: the input layer, typed diagnostics and recovery

The first pass made the tool names and the notation of one tool dependable. The recorded turn that prompted this one
shows what remained: a model picked `analyze_lagrangian` correctly and wrote the velocities of a block on a wedge as
`Xdot`, `Ydot`, `sdot`; the engine did not know them (`unsupported`, later `parse_error`); the retry arrived with
markdown-escaped products (`\*`); the third call repeated the first; 4 model calls, 3 tool calls, 18.6 s, no formula with
engine evidence. The mathematics was well within the engine's reach (the accelerations are `X'' = 0`, `Y'' = -g`,
`s'' = 0`, derived by hand in the tests); only the spelling was not.

### Root causes, from the code

| Cause | Where |
| --- | --- |
| Derivative spelling was decided in five unrelated places, each with its own closed list (`f"{q}_dot"`, the ODE reader's regexes, the variation jets, the router's regexes, the format marker) | `lagrangian.derive_expr`, `time_derivative`, `ode/reading.py`, `variational/jets.py`, `agent/routing.py`, `tools._TEXT_MARKERS` |
| A symbol that was not a coordinate or a velocity silently became a parameter, so `Xdot` surfaced later as "no velocity" | `lagrangian.derive_expr` |
| Transport damage reached the strict parsers: one `\*` made the whole text LaTeX | `resolve_syntax`, the parsers |
| Failures were prose: the loop could not tell "re-spell this" from "this is unsupported" | `ParseError`, `ops._failure`, the report models |
| A call that differed from an earlier one only by `\*`, a `$` wrapper, `L =` or a default was a new call | `loop._call_key` (raw JSON) |
| No budget per tool, no notion of progress between failures | `MAX_UNPRODUCTIVE`, `MAX_REPEATS` only |
| Three hand-kept lists of which arguments are formulas, none complete | `refs`, `tools`, `loop` |
| The model was never told the numbers of the formulas it had been given, so it copied them | `routers_chat` |

### What was built

Everything is a closed list with a test and an inverse; nothing rewrites a meaning, and nothing touches verification.

1. **One derivative reader** (`minerva_engine/notation/derivatives.py`). Spellings of the derivative of a *declared*
   coordinate are generated from parts (`Xdot`, `X_DOT`, `dX_dt`, `dot_X`, `X_prime`, `X dot`...), the keyword is
   case-insensitive and the stem exact. A name with two readings, two spellings of one derivative in one expression,
   a name that is itself declared, a name with declared assumptions or a velocity of an undeclared coordinate is
   refused with a typed code and the candidates. In LaTeX a letter run such as `Xdot` is a product, so it is refused
   with the fix (`\dot{X}`), never reinterpreted. Used by `analyze_lagrangian`, `time_derivative`, and through them
   every tool that derives equations of motion; routing finds coordinates with the same generator.
2. **Transport cleaning** (`notation/transport.py`, `agent/mathinput.py`): markdown escapes, `$` and code-fence
   wrappers, doubled backslashes, Unicode look-alikes, HTML entities, sentence punctuation, a leading `L =`/`H =`,
   Greek and dotted letters in the syntax of the tool. Runs on every formula argument after `@rN` references are filled
   in and before the call is keyed. In a field read as text syntax only, a braced exponent is the parenthesised one
   (`x^{-1}` -> `x^(-1)`, `(a+b)^{n+1}`; `transport.read_braced_exponents`: directly after `^`, balanced braces, nested
   groups handled; a group with a top-level comma, an empty or an unbalanced one stays refused, and no set literal is
   ever accepted; LaTeX is never touched). The same function runs in the text parser itself, because geometry
   metric entries and the workbench reach it without this layer (issue 131: `(1-2*M/r)^{-1}` was `unsupported syntax: Set`).
   It is not in `clean_transport` (that one is format-independent and `^{12}` is the syntax in LaTeX), so its inverse is
   the corruption operator `syntax:braced_exponent`, not a `DAMAGE` row.
   **Names** (`notation/names.py`, `agent/mathinput.py` `NAME_FIELDS`, `NAME_LIST_FIELDS`, `NAME_KEY_FIELDS`,
   `NAMED_OBJECT_FIELDS`): in the arguments that hold a bare name (`variable`, `parameter`, `unknown`, `constants`,
   `unknowns`, the keys of `assumptions` and `values`, the `name` of a `fields` or `variables` entry...) a Greek name
   written as the LaTeX command or the Unicode letter (`\nu`, `\theta_{1}`, `\hbar`) is the name the parser gives that
   command (`nu`, `theta_1`, `hbar`): `read_command_name`, one closed list (the commands the LaTeX parser reads as one
   plain symbol, one optional subscript; `\Gamma`, `\dot{x}`, anything else is left alone), shown as a `name_spelling`
   normalization. Two spellings of one name in one mapping are never merged. The formula fields are not touched by it.
   The inverse is the corruption operator `names:latex_greek`.
   **Matrix plain text** (`matrix/input_reading.py`, the gradient, Jacobian, Hessian and identity actions of `matrix_calculus`,
   read by the engine after this layer): LaTeX for the names the call declares (`\Sigma^{-1}`, `x^\top A x`,
   `\operatorname{tr}(A B)`, `\log\det\Sigma`) is read by a closed all-or-nothing rule set as one `matrix_latex`
   normalization; `X.T` of a declared matrix is a `transpose_notation`; `I` is `eye(n)` (`identity_symbol`) only when
   exactly one declared square size fits and is otherwise refused (`identity_matrix_size`); index notation
   (`index_notation`), other attributes (`matrix_attribute_unsupported`), an undeclared variable
   (`undeclared_matrix_name`) and a sum of different shapes (`matrix_shapes_differ`) are typed refusals that say the
   whole-matrix spelling or how to declare a vector. Inverses: `syntax:matrix_latex`, `syntax:transpose_attribute`,
   `syntax:identity_symbol`.
3. **Shape repair** (`agent/arguments.py`): a list sent as a string, one equation where a list is wanted, JSON sent as
   text, a formula under `expression`, a number where text is wanted.
4. **Typed diagnostics** (`notation/models.py`): `InputDiagnostic` (closed `code`, `field`, `symbols`, `suggestions`,
   `recoverable`) on every report that reads a formula; the model sees one JSON line, the log only the code
   (`reason_code`). `InputReading` says what was changed on an accepted input; the card shows "Read as:" and the model
   an `input:` line.
5. **Recovery policy** (`agent/recovery.py`): `FailureClass`; one re-run with the other strict parser when a parse error
   says the text is of the other syntax (`policy: format_switch`); a canonical call key (schema defaults filled,
   numbers and text unified, `format: auto` resolved) so an equivalent call that ran or failed is not run again
   (`refused_equivalent`); a budget of consecutive failures per tool (`budget_exhausted`); a failure with a diagnostic
   code not seen before for the tool is progress. Unsupported mathematics is an answer and is never retried with
   equivalent input. A `resource_limit` result gets a fixed hint (`tools.RESOURCE_LIMIT_HINT`; for `expand_motion`,
   `order: 1` is the smaller call when the user asked for small oscillations) and the turn ends with a summary
   even at the step limit (issue 137).
6. **Handles**: the model is told the handles (`@e4`) of the formulas the user displayed, so it passes the handle and
   Minerva substitutes the user's exact text. The user's own formula is never marked verified by being used.

### Measurements

All numbers were measured here, offline (a replayed model, the real loop, tools and engine). `docs/benchmarks/`:
`orchestration-offline-main-421998e.json` is the stage-0 report of the unchanged code, `orchestration-offline.json`
the current one, `corruption.json` and `corruption-without-cleaning.json` the corruption test.

| The recorded wedge turn | Model calls | Tool calls (ok) | Est. input tokens | Equations backed |
| --- | --- | --- | --- | --- |
| Recorded script, unchanged code | 4 | 3 (0) | 57 164 | 0 of 4 |
| Same script, now (the first call succeeds; the next two are refused as equivalent) | 4 | 3 (1) | 49 393 | 4 of 4 |
| The model writes `Xdot` and gets the analysis at once | 2 | 1 (1) | 29 170 | 4 of 4 |
| `format` stated wrongly (`latex`), re-read as text by the loop | 2 | 1 (1) | 29 198 | 4 of 4 |
| Coordinates as one string, formula under `expression`, `\*` in the text | 2 | 1 (1) | 29 240 | 4 of 4 |
| The Lagrangian typed with `Xdot` is routed | 1 | 1 (1) | 15 052 | 4 of 4 |

The suite now has 25 trajectories (17 before); all end mathematically correct (16 of 17 of the earlier ones did before
this pass; the wedge was added as a failing one first). Claims without backing across the suite: 10 → 6, none a wrong
statement presented as checked. Tokens per trajectory moved by at most +1.3 % (the diagnostics add lines only when
something was adjusted); no trajectory is flagged by `--compare`.

**Corruption test** (`make eval-corruptions`): every known model mistake applied to the 133 reference calls of the
benchmark (33 tools), through the model's own pipeline. 737 corrupted calls: **730 recovered without a model call
(99.1 %)**, 7 refused with a typed reason, **0 different verified results, 0 untyped failures**. Without the cleaning
layer, on a sample of 222 calls that all go through the engine: 26 recovered (11.7 %), 65 refused with a typed reason,
131 untyped failures (the velocity spellings are still read there: that reader is in the engine, not in the cleaning). The
operators are the inverses of the cleaning rules, so this rate says the rules undo what they were written to undo; it is
not an estimate of how often real models make these mistakes (that is what `scripts/diagnostic_codes.py` on a real log
tells), and it is not a measure of the model.

### What this cannot show, and what is not done

* **No live model was run.** Whether a small model passes `Xdot`, follows a `suggestions` list, or uses a handle is
  measurable only with `scripts/eval_models.py` against a host; the targets of the brief (valid arguments, recovery
  from known notation errors, repeated identical failed calls, incorrect verification claims) are measured here
  offline only where a replayed model can show them: repeated identical failed calls are 0 by construction
  (the call key), incorrect verification claims did not change (no check was touched).
* **Function notation is not read**: `x(t)`, `diff(x(t), t)`, `\frac{d}{dt}x(t)` and differentiating with respect to
  `x(t)` or `\dot{x}` are not implemented. In text syntax `x(t)` is still an error and in LaTeX it is still the
  product `x t` unless the tool declares functions.
* **The ODE and variational readers keep their own derivative spellings**; `ydot` is read only where the Lagrangian
  reader is used.
* `expand_motion`, `perturbation_solve`, `integrate_motion` read LaTeX only (a spelled velocity in LaTeX is refused
  with the fix). `find_conserved_quantities` takes `format` since issue 131 and refuses more than four coordinates
  (three before issue 152) with the typed code `too_many_coordinates` (the limit, what a user may do by hand, and that a
  larger search is not available); the coordinate cap of its schema is 8 so that this reason, not a generic length error,
  is shown. The `lagrangian_followup` route carries the earlier `analyze_lagrangian` call's `time`, so a Schwarzschild
  follow-up (coordinate `t`, time `s`) does not clash with the default time symbol (not its `format`: the stored value
  is the model's raw choice, which recovery may have switched; the default `auto` reads the formula).
* A coordinate named `t` clashes with the default time symbol `t` (Schwarzschild in `(t, r, theta, phi)`). Every tool
  with both `coordinates` and `time` (`analyze_lagrangian`, `find_conserved_quantities`, `search_invariants`,
  `expand_motion`, `perturbation_solve`, `integrate_motion`, `time_derivative`) refuses it with `parse_error` and the typed,
  recoverable code `time_symbol_is_coordinate` (field `time`, the clashing name, free names to use such as `s`; checked
  in `derive`, `hamiltonian_flow` and `time_derivative` through `notation/time_symbol.py`). Nothing is renamed and no
  time symbol is chosen; the call with `time: s` is a different call and runs.
* Inline formulas have no handle (only displayed ones); distinct verification marks and the per-call prompt size are
  still open (see "Not done" above).
* A coordinate named like a derivative spelling (`xdot` with `x`) is kept as declared, but the LaTeX printer shows a
  symbol named `xdot` as `\dot{x}`: name coordinates so that this cannot happen.

## Equation labels inside a formula

The server numbers equations; the model is told not to, but it copies the `$$...$$ (3)` pattern from the replayed
history and sometimes writes the number inside the formula (`$$E = mc^2 (1)$$`). The key of the formula then contained
the label, so the same formula restated without it was a new equation (issue 134: one cycloid under (2), (3) and (7)).
`strip_label` reads one label off the very end of a displayed formula, by who wrote it:

| Form | model reply | user message | tool output |
| --- | --- | --- | --- |
| `\tag{3}`, `\tag*{3}` | removed | removed from the key | kept |
| `\quad`, `\qquad`, `\hfill`, `\hspace{..}` then `(3)` | removed | removed from the key | kept |
| `\text{(3)}`, `\mathrm{(3)}` | removed | removed from the key | kept |
| whitespace then `(3)` | removed unless it can be a factor | kept | kept |

A bare ` (3)` is kept after a command name (`\sin (2)`, `\Gamma (3)`), an operator, relation, comma or opening bracket,
a letter the same formula applies as a function elsewhere, and when removing it would unbalance brackets. `f(1)`,
`(1+x)`, `2(3)`, limits and matrix entries are never touched. A formula already numbered as written is found first and
never stripped. Accepted risk: a formula new to the conversation such as `y = g (1)` loses its `(1)`; every removal is
recorded. Not handled: labels inside `align`, `aligned`, `gather`, `eqnarray`; a tool result that ends in `(N)` quoted
before its card.

## The three-dimensional delta and the model

The model reaches `distributional` only through `vector_calculus` (a keyword group and one rule block); the coefficient,
the sign, the source and the verdict on a user's statement come from the engine, which has no argument for any of them.
`known_latex` carries the engine's printed equation, and `segments.normalize` treats `\mathbf r`/`\mathbf{r}` and
`\delta^3(...)`/`\delta^{(3)}(...)` as one spelling so a correctly written formula is not shown as unchecked for its
spelling; a `\delta^{(3)}(...)` is never sampled by the claim checker. Vector and distribution formulas are still never
linked by mathematics (an equation about a delta is marked verified only by an exact match with what the tool printed).
The offline trajectory `vector-distributional-divergence` and the eight `distributional-*` cases cover this; the first
real-model measurement is recorded in the homepage evaluation.

## Units of a quantity (issue #184)

A conversation asked "What are the units of C_3? in Equation (3)" after a conserved-quantity search. `check_units` could
only check an equation whose every symbol already had a unit, so the model sent the asked-for quantity as
`{"name": "C_3", "unit": null}` and the kind `"Kepler parameter"` (not in the table). `QuantitySpec` refused both, the
model repeated the call twice, and the turn ended at `repeated_calls` with no answer.

What changed, each part closed and visible:

- `check_units` has `unknown` (at most 4 names). The engine finds the dimension of those names (`dimension_solver.py`: exact
  linear equations over the rationals) and answers `determined`, `inconsistent` or `underdetermined`, never a guess. It shows a
  dimension only if the unchanged checker (`dimension_of`) accepts the equation with it put in.
- `{"name": X, "unit": null}` with no kind is repaired to "X is unknown" (a normalization in the trace). A kind outside the
  table is refused with `unknown_quantity_kind`, whose text names both ways out, so a second identical refusal has something to
  change.
- `x_dot` / `x_ddot` of a declared `x` are read as `dim(x)/s`, `dim(x)/s^2` and listed.
- Units the user never stated are labelled "assumed by the assistant" (card and tool text), the model is told to say so, and the
  result is worded "given these inputs". The rule errs towards "assumed": tests cover a stated unit marked assumed (acceptable)
  and an assumed unit marked stated (a failure). The label never reaches the computation.
- Evaluation: the two-turn case `kepler-constant-then-its-units` in `cases_reliability.yaml` (reference call checked by
  `--check-cases`, ideal and adversarial scripts in `test_evaluation_reliability.py`, corruption reference in
  `docs/benchmarks/corruption.json`). The reliability case-set digest moved from `c174b4db4fad` (25 cases) to `8db17f046b66`
  (26 cases); the core, probe, heldout and heldout2 digests did not change.

Not done: no live-model measurement of the new case yet (it needs the model host); the unit reader still accepts coherent SI
only, so a user's "grams" or "km" stays an assumption the model must convert, as before.


When the researcher reserves part of a derivation for themselves, the chat instructions ask for the chosen check, its evidence and its conditions, then a stop. The inference retest exercises this with a likelihood-ratio calculation where the researcher keeps the minimality argument. This is a model instruction; a verified algebra card alone does not establish that the reply respected the boundary.

## Constrained tool-call arguments on Ollama (issue #285)

Decision (maintainer, 2026-12-13): reduce unusable tool calls from the local Qwen 4 on Ollama; no comparison
of other model servers.

What Ollama offers. `/api/chat` takes `format` (a JSON schema) and constrains the message *content*. Its
structured-output documentation says nothing about `tools` or `think`, and the constraint does not apply to
`tool_calls`, so a constrained decode cannot replace the tool-call path. Design therefore: when the host
delivers an unusable call, make ONE extra request for just that call's arguments.

- Trigger (closed): a call whose arguments came back as not-JSON or not-an-object (`ToolCall.malformed`) for a
  registered tool, or a reply that is a tool call written as prose naming a registered tool. Calls whose
  arguments are a valid object are never touched; repair, cleaning and typed refusals handle those as before.
- The request (`agent/constrained.py`, `OllamaClient.with_schema`): same host and model, thinking off, no
  `tools`, `format` = the tool's own argument schema (the one the model was shown), temperature 0, a system
  notice with the tool name and schema. The reply must parse as a JSON object; anything else leaves the
  existing behaviour (typed refusal, the `malformed_output` stop).
- The object is put into a call of the **same name** and then takes the normal path (shape repair, transport
  cleaning, typed refusals, the tool's checks, the claim checker). The tool is never chosen or changed by it.
- Bounds: one request per call, at most two per turn, only with more than 15 s left, never across hosts or
  providers (OpenRouter has no such method and is unchanged).
- Trace: `agent.retry` with `reason: constrained_arguments` and an `llm_calls` entry with purpose
  `constrained_arguments`; counters only, no content.
- Setting: `MINERVA_LLM_CONSTRAINED_TOOLS` (chart `api.llm.constrainedTools`), default **off** until measured.
  It is an operator setting, not a model parameter (not in `PARAM_FIELDS`).
- Measure it on your own host with `scripts/template_check.py` (fixed prompts, usable calls with it off and
  on; host-run, never CI). Turn the setting on only if usable calls rise without a drop in the `reliability`
  suite.

Not done: re-asking for a call whose arguments are a valid object but fail the schema (the shape-repair layer
owns those), and any other server.

## What a turn has worked out reaches its reply

In a run on 30 unseen two-turn problems (2026-12-31), 42 of 60 replies were wrong or partly right. In 20 of those 42
the right result stood in the turn's own reasoning, its draft or a tool result, but not in the reply. Causes and changes, in
`agent/loop.py` and `agent/second_look.py`:

- **Reasoning was dropped between the calls of a turn** (12 of the 20). With `MINERVA_AGENT_KEEP_REASONING` (on) the last
  3,000 characters of a finished call's reasoning go back to the model as the `thinking` field of its message, for the later calls
  of this turn only, on the operator's Ollama host only. They are never shown, never part of a reply and never replayed in
  a later turn. When the window fills, the oldest go first, before any of the conversation. A call that ended the turn
  while reasoning hands the end of it to the closing call. Every call of a turn, the closing one too, is fitted to the
  window by one function (`budget.fit_request`); a reply that repeats the handed-over block is shown without it.
- **What is handed on is every call's working, not the end of the last call's** (January 2027, one conversation read in
  full). Tool descriptions of groups loaded by single words took 35,900 of 36,900 tokens, so the carried reasoning and
  the first message of the conversation were dropped; the closing call saw only the end of the last call, a loop, and
  contradicted a result derived three times before. Now keyword-only groups give way (`toolsets.make_room`), older
  exchanges are kept in words, and the notices carry a cleaned part of each call (`reasoning.working_so_far`).
- **A closing call that wrote a tool call lost the answer** (January 2027, a second conversation). No tool is offered there, so
  the call was dropped and the user got the server's fixed sentence, although both estimates stood in the working. The
  request now ends with the order to write (the working above it may end with a plan to call a tool), and a closing
  without words is asked once more while there is time. In the same turn `differentiate` by two variables gave the
  correct mixed partial 0 where the two first derivatives were meant; its text now says which one it is.
- **A cut second look kept the verdict it had overturned** (same conversation). Its reasoning had the right statistic and the
  opposite verdict, and the call for its conclusion, made without reasoning, copied the verdict of the draft. It now writes the
  findings in a line of their own first (`Found:`, never shown) and the reply after them (`Reply:`, `without_findings`).
- **A sum beside a typeset dot was read without its first term.** `2·7 + 6 = 20` in prose gave the equation `+ 6 = 20`, which
  the server reported as wrong to the model and to the user. A run that starts or ends with an operator is not read now.
- **A missing independence is answered in words.** Only the user can state it, so the conditional answer that replaces a
  bare question is asked for without tools (`second_look.user_only_premise`): a tool call would present the guess as their word.
- **The second look ended without an answer** (14 of 29 kept drafts). It now has at least three model calls and four tool
  calls of its own, and failures from before the draft no longer block its checks. A limit that would end it asks once for
  its conclusion instead (`CONCLUDE_REQUEST`, no tools, up to the grace time past the limit); without an answer the draft
  is shown as before.
- **A cut call used up a step.** It no longer does.
- **The closing call was told not to give a new result.** It now gives what the turn worked out and says which
  results no tool checked. The marks and the claim check are unchanged.
- **The second look missed a wrong quantity.** It is asked to compare every stated result with the tool results: the same
  quantity (not its square or inverse), sign, order and convention. The equation of an identity check is no longer
  reported to it as a result missing from the draft.
- **The look ran without reasoning after two cuts, and told the user about "the draft".** It may now reason (within its own cap)
  in such a turn too, and words about the draft are rewritten (`second_look._for_the_user`).

## A turn does not stop on a count while it has time

The limits on steps, tool calls and repeated calls exist to bound the time a turn takes. Read replies of a longer test showed
turns ended by one of them after 37 to 221 of their 600 seconds, with a short closing note instead of an answer. In thinking
turns on the operator's own Ollama host (`MINERVA_AGENT_USE_TIME_LEFT`, on by default), while at least a third of the time
is left:

- up to twice as many steps and tool calls are allowed, the calls only while they lead somewhere (not after six in a row
  without a result);
- a count that would still end the turn asks the model for its answer instead, once, without tools, in an ordinary call: it
  may think, finish the working itself and gets the second look. The reply says what a tool verified and what is its own
  working, and the claim check runs on it as on every reply;
- if the model writes nothing, the turn ends as before.

The time limit is unchanged. Three more causes from the same reading were removed for every turn:

- Several failures of one tool in one step count as one failure, whatever each names, and so do invalid arguments
  whatever position they name. The calls were sent together, before the model could read the first refusal, and used to
  exhaust the tool's retries at once.
- `evaluate_numeric` reads a value given for `n1` as the value of `n_1` (and the other way round) when nothing else can be
  meant, and says so in its notes.
- Inputs that were refused although their meaning is clear are read: a name with a doubled backslash (`\\theta`) and an
  inverse written `A^{-1}` in a matrix expression. `simplify` gives the decimal value of every number it returns.
- When the previous question and answer do not fit beside large tool descriptions, their words are kept and only the calls
  between them are left out. A follow-up was answered as if it were a new question.

## An ending with time to think

Off by default, under test. Switch it on with `MINERVA_AGENT_FULL_ENDING=true`; it applies to turns with thinking on the
operator's own model host. A turn that runs out of time or steps without an answer used to end in one short call without
reasoning. In a blind reading of 32 replies, of the five such endings one was right, and in most of the weak replies the right answer
already stood somewhere in the turn's work. The full ending reads that work again: all tool results and the reasoning of
every call, as much as the window holds. It may reason for 180 s and takes at most 270 s, beside the turn's own time. If it
is cut or writes nothing, the short call answers as before.

On the saved work of those 32 turns (script outside Minerva, two seeds, blind grades, right 1 and partly right 0.5) such a
step gave 22 and 24.5 points against 20.5; 1.75 of the average gain of 2.75 came from the five turns without an answer.
That step was also used where a draft existed, so it says little about this switch alone: the measurement on unread
conversations is still to come.

## Answer twice and keep the better reply

Off by default. Switch it on with `MINERVA_AGENT_ANSWER_TWICE=true` (chart: `api.llm.agentEnv`). It applies only to turns with
thinking on the operator's own Ollama host.

Why. Most wrong replies start from a wrong setup, before any tool is called, and the model rarely notices that when it
rereads its own draft. Two independent replies often differ, and comparing them is an easier task: on saved replies the
model picked the better one in 72 of 80 comparisons, with no preference for the first or second position.

How (`agent/two_replies.py`):

1. The turn runs as usual and is streamed.
2. It runs again, unseen, from the same conversation with another seed. Neither attempt sees the other's tool results.
3. One call without tools works the problem out, compares the two finished replies and names the better one. Beside each
   reply it gets the server's own record of it: how many tool calls gave a result and which gave none, the results the
   tools accepted, and equations the server found not to hold. If the call uses its whole budget on reasoning and names
   none (19 of 201 comparisons in earlier runs), one short call without reasoning gets the end of that reasoning and
   decides from it (`compare_conclude` in `debug.llm_calls`).
4. If the second is picked it replaces the first when the turn ends. Without a usable pick the first stays, unless a limit
   cut it and the second is complete. Stop keeps what has arrived of the first.

A second attempt that breaks or writes nothing is run once more, with yet another seed, if at least half of its time is
left. The reply that was not shown and the text of the comparison are stored with the message (`debug.other_reply`,
`debug.comparison`), so a wrong pick can be read in debug mode afterwards. They never reach the server log.

How good the pick is. Qwen 4 compared 50 pairs of saved replies to first questions, each pair with one reply graded better than
the other (32 different problems, the better reply first in half of them). It picked the better one in 47 with the server's
record and in 44 without it; the three pairs that differ do not prove a gain. Every comparison ended with a pick, also those that
used up their budget on reasoning. On cases saved because an earlier pick had failed or looked doubtful it is much weaker: about as
many worse as better picks. What remains is judgement: the model misses the flaw in the reply it prefers. Letting it go on
reasoning for up to two more minutes instead of the short call was no better (8 cases, 5 better picks each).

The pick is a judgement of the model and never evidence: nothing is marked verified because of it.

What was measured. Qwen 4 (`qwen4:35b-a3b`), 30 two-turn textbook problems (six each from mathematics, physics,
probability, statistics and machine learning), each version run twice with different seeds, so 120 replies per version. Graders did
not know which version wrote a reply.

| Version | Right | Partly right | Wrong | Median time per reply |
| --- | --- | --- | --- | --- |
| Defaults | 80 | 29 | 11 | 74 s |
| The other three switches on | 88 | 29 | 3 | 96 s |
| The same, answering twice | 104 | 13 | 3 | 230 s |

Answering twice was better than the defaults in 32 replies and worse in 6 (sign test, p < 0.001). The step without it (88
against 80) is not distinguishable from chance. The settings of the last two rows: `MINERVA_AGENT_KEEP_REASONING`,
`MINERVA_AGENT_SETUP_CHECK` and `MINERVA_AGENT_ANSWER_CONDITIONALLY` on, `MINERVA_AGENT_MAX_THINKING_SECONDS=240`,
`MINERVA_AGENT_RETRY_THINKING_SECONDS=150`, `MINERVA_AGENT_MAX_SECONDS_THINKING=600`
(for each attempt). All rows: `num_predict` 12288, `num_ctx` 49152, temperature 0.2, thinking and the second look on.

Those problems were also used while the changes were developed. So the first and the last version then answered 30 other two-turn
problems (12 replies per subject) that had not been used before, once each, graded in the same way:

| Version | Right | Partly right | Wrong | Median time per reply | Longest |
| --- | --- | --- | --- | --- | --- |
| Defaults | 25 | 17 | 18 | 165 s | 380 s |
| All four switches on, longer limits | 47 | 10 | 3 | 534 s | 1208 s |

The second version was better in 28 of the 60 replies, worse in 1 and equal in 31 (sign test, p < 0.001). Counted by problem it
was better in 19 of 30 and worse in none. Scores by subject are in [the progress table](progress.md).

Since then the three other switches and the longer limits are the defaults (next section); answering twice stays off.

Limits of this measurement: each version ran once on the unseen problems; the gain belongs to the whole package (longer
limits, the three other switches and answering twice), because answering twice was not measured without the others; the
problems, the model and the hardware are one choice of each, and the times depend on the hardware and its load.
