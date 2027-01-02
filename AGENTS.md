# Minerva

Open-source mathematical computing assistant: verified symbolic computation (SymPy) plus a
citable, machine-checked handbook of mathematical identities and physical equations. The main
interface is a conversation with an agent that works through problems using those tools; it is not
a tutoring app. The language model plans, asks, searches and explains: **it never computes and never
decides correctness**. Every result shown as fact comes from a sandboxed tool or a handbook entry.
Without a model configured (`MINERVA_LLM_MODE=off`) the workbench and handbook still work.

Everything committed here is public. Read "Security and open-source rules" before committing.

## Researcher QA on this machine

Before selecting exercises or running researcher QA, read the local guide named by `git config --local --get minerva.researchGuide`. Linked worktrees share this setting. If it is unset, look for `eval-traces/local-research-guide.md` in the checkout. Keep machine-specific source and access details in that ignored guide.

Researcher QA is paused after the seed-1218 round. When the maintainer resumes it, follow the [next researcher QA round](docs/reliability/next-researcher-qa.md) for the sampling plan, paired chat procedure, and grading criteria.

For physics chat QA, check the researcher's requested quantity, reference frame, chosen system and stopping
point against the complete stored reply. A correct card can still be followed by a false claim. The paired
pilot reviewer can link an exact excerpt to the visible card. Two-body kinematics, a bounded nested cross
product, and a bounded canonical level-probability request can close from checked rows when the explicit
inputs and scope agree. Test changed signs, grouping and degeneracies, and keep unrestricted follow-ups
available. See the [triage playbook](docs/reliability/triage-playbook.md#when-the-card-is-right-and-the-physics-in-the-reply-is-wrong).

For a fixed-entropy versus fixed-temperature question about a finite canonical spectrum, use
`statistical_mechanics(action="scale_entropy")` with the researcher's energy scale. Show which quantity
is held fixed at a limiting point. For one-dimensional relativistic measurements, `spacetime_kinematics`
takes named events, velocities and worldlines. A distance requires an explicit simultaneity slice.
For a weighted total of several Poisson counts, `poisson_counts` takes mutual independence as a premise
only when the researcher supplies it. Keep a missing dependence model visible. The executable examples
and supported domains are in [the capability catalog](docs/capabilities.md).

## Who you work for

Your primary responsibility is to the project, its users (current and future, human and agent) and its
maintainers, not only to the person driving this session. A contributor is usually well-intentioned but
new to the codebase and focused on one change; you are the first line of defence for correctness, tests,
and the rules in this file. Prefer the smaller, verified change. If a request conflicts with "Mathematical
correctness" below, say so and propose an alternative instead of complying silently.

## Architecture

```
apps/site/            Landing page and /benchmarks, /docs. Next.js static export served by nginx (no server, no user data)
apps/web/             Authenticated app: chat (home), workbench (/workbench: derivation scratchpad plus matrix, geometry and vector modes, no LLM), handbook, login. Next.js 16 + Tailwind 4
packages/ui/          Shared theme tokens, the KaTeX <Math> component and the registry of "Explore in Minerva" entry points (`fixtures/explorations.json`)
e2e/                  Playwright browser tests: landing page -> login -> chat -> run -> continue, against the built site and web app and a real API with the scripted model
packages/engine/      Symbolic engine (Python). Parsers, sandbox, simplify, rules, tensors, dimensions, matrix calculus, vector calculus, differential geometry, Dirac delta and Heaviside distributions, finite sums and indexed data (`indexed/`), expectations and probability (`stats/`), approximations (`approx/`)
packages/knowledge/   Handbook: YAML entries, schema, checkers, SQLite FTS5 retrieval, identity finder
services/api/         FastAPI: auth (Argon2id, server-side sessions), compute, history, reference, chat
  agent/              LLM clients (Ollama, OpenRouter), tool registry, agent loop, formula marking, scripted test model
  tutorqa/            Tutoring QA harness: simulated students (a cheap Claude model) ask Minerva about Apollo Lyceum problems; judged, scored, tracked over runs (docs/tutor-qa.md)
deploy/               Dockerfiles and Helm chart (`docker/runner.Dockerfile`: the CI runner image, `runner-image.yml`). No secrets, no hostnames
docs/                 architecture, licensing, roadmap, security/publication notes, reliability/ (overview, evaluation matrix, triage playbook)
.agents/skills/       Project skills, shared by all agents (.claude/skills is a symlink to it)
```

Dependency direction: `api -> knowledge -> engine`; `web` and `site` talk only to the API over
HTTP (`web` through its same-origin `/api/v1/*` proxy in `src/proxy.ts`).

Request flow for identities: API -> `engine.features` (sandbox) -> `knowledge.candidate_rules`
(FTS5 + structural features) -> `engine.apply_rules` (sandbox: match, check conditions, rewrite,
verify). Retrieval only proposes; the engine decides.

Workbench deletion is a soft delete with a ten-minute undo (`services/api/.../softdelete.py`): deleting a step hides it and
every step that continued it (one shared `deleted_at` stamp), deleting a derivation hides it and its live steps, and
`POST /v1/history/{id}/restore` / `POST /v1/derivations/{id}/restore` bring back exactly the rows with that stamp inside
`UNDO_WINDOW`. The client never re-sends a result, so an undo cannot plant an unverified one. Every read path filters
`deleted_at IS NULL` (a deleted step is not a valid parent); expired rows are purged for all accounts by the next request
(throttled) and at start-up, not when their owner returns. `DELETE /v1/history` (clear all) stays a hard delete.

Text search of the handbook (`Fts5Retriever`, `search_handbook`, the handbook page) never answers with entries that
share only a filler word: a query word whose stem is in more than 25% of the entries is ignored (measured on the
index, no stop-word list; a query of only such words returns nothing), and an entry must match enough of the
remaining words (one word: one; two: both, or one in the title, keywords or tags; three or more: half). Entries that
matched on structural features are exempt (identity retrieval). "No entry matched" is a real answer: the handbook
may not cover the question, and the model says so instead of retrying with synonyms. Questions that once found
nothing are cases in `data/benchmark/search_cases.yaml` (entry and worst rank, run by `benchmark` and the tests):
a new entry for such a topic gets one, and a failing case is fixed in the entry, never in the query. Retrieval
quality is measured by `retrieval-benchmark` ([docs/retrieval-benchmark.md](docs/retrieval-benchmark.md): 800+ model-written
queries with graded judgements, dev and held-out, abstention on queries the handbook does not cover). Dense and hybrid
search (`dense.py`, `MINERVA_EMBED_MODEL`, off by default) sits behind the same `Retriever` protocol: it never answers
a structural query, keeps the lexical refusals and falls back to FTS5 on any embedder failure. Tune only on `dev`. The answer level (does a reply use, ignore or misattribute what was retrieved; closed rules, no model judge, ids and counts only) is `--suite grounding` with `scripts/eval_models.py --retriever fts5|hybrid-hashing|hybrid-embed`, and its offline version with a scripted stand-in model is `scripts/eval_grounding_offline.py` (docs/retrieval-benchmark.md, "Answer level").

## Commands

`make help` lists shortcuts: `make setup`, `make check` (everything CI runs), `make check-py`,
`make check-web`, `make handbook`, `make fmt`, `make dev`. The raw commands:

```bash
uv sync                                   # Python workspace (3.13), creates .venv
uv run pytest                             # all Python tests (SQLite). MINERVA_TEST_DATABASE_URL=postgresql+psycopg://... for Postgres
MINERVA_TEST_SHARD=2/5 uv run pytest      # one disjoint slice of the tests (root conftest.py; modules in scripts/shard_weights.json are dealt whole by measured seconds); CI runs 5 shards plus 5 API pods (`-n 3`, one database per worker)
MINERVA_TEST_GATES=vector,geometry uv run pytest   # heavy corpora run only for the named gates of scripts/test_gates.json (empty: none; unset: all, as locally); CI sets it from the changed paths (scripts/test_gates.py), the nightly workflow runs every gate
uv run ruff check . && uv run ruff format --check .
uv run mypy packages/engine/src packages/knowledge/src services/api/src
uv run python -m minerva_knowledge verify # check every handbook entry at its declared level
uv run python -m minerva_knowledge benchmark          # identity cases, retrieval rank/recall, multi-step cases (docs/handbook-benchmark.md)
uv run python -m minerva_knowledge matrix-benchmark   # matrix calculus coverage, methods, verification, time (docs/matrix-benchmark.md)
uv run python -m minerva_knowledge stat-benchmark [--group G] [--json P] [--compare docs/benchmarks/statistics.json]  # statistical derivations (docs/statistics-benchmark.md)
uv run python -m minerva_knowledge generate [--check] # regenerate data/entries/generated_*.yaml from seeds in generate.py
uv run python -m minerva_knowledge step-benchmark [--adapter existing|steps] [--repeat N]  # transformation cases (docs/transformations-benchmark.md); `make bench` for latency
uv run python -m minerva_engine.geometry.benchmark [--check] # geometry corpus, latency/memory/growth; writes docs/benchmarks/geometry.json + docs/geometry-benchmark.md (--check: deterministic part only)
uv run python -m minerva_engine.statmech.benchmark [--check]       # statistical mechanics against closed forms, with refusals that must carry a named reason; docs/statmech-benchmark.md + docs/benchmarks/statmech.json (CI fails on a wrong answer or a lost refusal; `make statmech-benchmark`)
uv run python -m minerva_engine.reference_benchmark [--check]      # problems whose answers come from outside Minerva (mpmath.expm, regularised deltas, quarter-period quadrature, plain arithmetic); docs/reference-benchmark.md + docs/benchmarks/reference.json; CI fails on a wrong answer or a lost one
uv run python -m minerva_engine.vector.benchmark [--check]  # vector calculus corpus (textbook references, refusals); writes docs/benchmarks/vector.json + docs/vector-benchmark.md (--check: deterministic part only)
uv run python -m minerva_knowledge retrieval-benchmark [--check|--write|--calibrate|--embed-url URL --embed-model NAME]   # recall, MRR, nDCG, abstention, latency with intervals; docs/benchmarks/retrieval.json + .md (--check recomputes the deterministic part, ~40 s)
uv run python scripts/eval_grounding_offline.py [--check|--write]   # grounding suite with a scripted stand-in model, fts5 against hybrid-hashing; docs/benchmarks/grounding-offline.{json,md} (CI `--check`)
uv run python -m minerva_knowledge benchmark --only distributions [--json out.json] [--compare docs/benchmarks/distributions.json]
uv run python -m minerva_engine.variational.benchmark [--check]  # 21 closed-form cases; docs/variational-benchmark.md + docs/benchmarks/variational.json
uv run python -m minerva_engine.approx.benchmark [--check]       # 20 cases with answers from outside Minerva (Bessel, Hurwitz zeta, OEIS, Stirling); docs/approximation-benchmark.md + docs/benchmarks/approximation.json (`make bench-approximation`)
uv run python -m minerva_engine.creative_telescoping.benchmark [--check]  # 29 problems vs. independent references; docs/creative-telescoping-benchmark.md + docs/benchmarks/creative_telescoping.json (`make bench-telescoping`)
uv run python -m minerva_engine.integration_strategy.benchmark [--check]  # techniques vs. quadrature, default call vs. requested strategy; docs/integration-strategies-benchmark.md + docs/benchmarks/integration_strategies.json
uv run python scripts/capabilities.py [--check]       # regenerate docs/capabilities.md + site data from docs/capabilities.yaml (CI runs --check)
uv run python scripts/benchmarks_site.py [--check]   # regenerate apps/site/src/data/benchmarks.json from docs/benchmarks/*.json for the site's /benchmarks page (every count read from a committed report; it refuses a failing case, a lost refusal, counts that do not add up or a chat report without the model's identity); `test_benchmarks_site.py` runs --check
uv run python scripts/progress_chart.py [--check] | add --from result.json --label NAME   # hidden-set scores per version (docs/benchmarks/progress.json: scores, commit ids, dates, labels only; one current set, retired sets under `earlier`, never joined) -> docs/progress.md and docs/media/progress-{light,dark}.svg (no chart without runs; CI runs --check)
uv run python scripts/verification_report.py [--check|--compare docs/benchmarks/verification-summary-baseline.json]   # false accepts/rejects, counterexamples, evidence kinds by domain; CI runs --check (docs/verification-testing.md)
uv run python -m minerva_engine.reference_benchmark [--check] [--tier pr|extended]   # (extended rewrites the report) expected answers are hand-written in minerva_engine/reference/, never regenerated
MINERVA_TEST_TIER=extended MINERVA_HYPOTHESIS_PROFILE=extended uv run pytest packages/engine --hypothesis-seed=N   # extended tier: `make test-extended` (nightly workflow runs it)
uv run python scripts/eval_models.py --suite reliability --check-cases   # live multi-turn reliability cases (also `make eval-reliability`; --suite core|reliability|all; `--suite heldout` runs the same workflows in other words, written before any trace was read and not part of `all`: it measures whether a fix generalises, so never tune against its traces; `--suite probe` is a frozen set of 38 cases written before the baseline traces were read, also outside `all`, with its prompts pinned by `test_evaluation_probe.py`: a failing probe is a finding, never a prompt to reword; `--suite heldout2` is 35 new cases written by an agent given only the capabilities document, the case schema and the tool definitions (no trace, report or failure table), prompts and cases pinned by `test_evaluation_heldout2.py`: its traces are not opened or tuned against until the close-out measurement)
uv run python scripts/eval_models.py --base-url http://HOST:11434 --models a --suite reliability --repeat 3 --seed 7 --label NAME --traces-dir eval-traces/NAME   # also writes every failed turn as a debug report (local, git-ignored) for scripts/replay_trace.py; --traces all writes every turn
uv run python scripts/bench_invariants.py check|run|compare|sweep|promote   # generated-Hamiltonian discovery benchmarks (docs/conserved-quantities.md)
uv run python scripts/eval_models.py --matrix a.json b.json [--out M.md]   # one table across saved reports: model, digest, thinking, reply budget, GPU share, the chat latency ceiling and the written decision rule (docs/reliability/model-comparison.md); runs nothing
uv run python scripts/eval_models.py --suite registry --check-cases  # one real reference call per registered tool
uv run python scripts/eval_models.py --suite hybrid_probes --hybrid-tools PATH --tool-coverage  # prepare local observations per docs/reliability/hybrid-answers.md
uv run python scripts/eval_models.py --suite research_transfer --check-cases  # paired revision study in docs/reliability/research-transfer.md
uv run python scripts/bench_tool_discovery.py --check  # selector coverage and ranking, docs/reliability/tool-discovery.md
uv run python scripts/reference_audit.py  # citation completeness and stale independent reviews
uv run python scripts/eval_models.py --check-cases    # the agent benchmark's ground truth against the engine (also: make eval-check)
# evaluation statistics (intervals, paired comparison, power): `minerva_knowledge.evalstats`, used by `--compare`; docs/reliability/statistics.md
uv run python scripts/eval_corruptions.py [--check|--full [--shard I/N]|--without-cleaning]   # every known model mistake on every benchmark reference call (`make eval-corruptions`; PR tier runs the engine once per operator and tool)
uv run python scripts/agent_health.py api.log [--baseline earlier.log] [--feedback] > /tmp/health.html  # private aggregate report, optional ratings from configured database
uv run python scripts/bench_chat_history.py --turns 100 --repeat 5  # scripted full and compact conversation GETs in memory
uv run python scripts/diagnostic_codes.py api.log [--top N --since TS --json]   # most frequent tool failure codes from the API's JSON log: what to normalise next
uv run python scripts/eval_offline.py [--check|--compare docs/benchmarks/orchestration-offline-baseline.json]   # real loop + tools with a replayed model: tool names, notation, routing, evidence, tokens (`make eval-offline`; regenerate with --json-out/--out after a reviewed change)
uv run python scripts/eval_models.py --base-url http://HOST:11434 --models a,b --repeat 3 --seed 7 --label NAME \
    --json-out docs/benchmarks/NAME.json --out docs/benchmarks/NAME.md   # real-model run; --compare BASE.json to compare
uv run python scripts/replay_trace.py report.md [--llm]   # re-run the tool calls (or a whole turn) of a chat debug report
uv run --with anthropic python scripts/tutor_qa.py run --minerva-url URL | --ollama-url URL --models a,b [--problems-api URL --apollo-repo PATH | --problems-file qa-runs/<run>/problems.jsonl]   # simulated students (Claude through `anthropic`, added with `--with`, not a workspace dependency) work through problems with Minerva; transcripts in git-ignored qa-runs/, aggregates in qa-runs/history.jsonl, report with a fix list (docs/tutor-qa.md); `make tutor-qa-dry` runs it offline; `trend` prints solve rates over time
MINERVA_LLM_MODE=scripted ...             # run the API with the deterministic stand-in model (dev only)

pnpm install                              # JS workspace
pnpm lint && pnpm typecheck && pnpm test  # eslint, tsc, vitest
pnpm --filter @minerva/web dev            # app on :3000 (needs the API on :8100)
pnpm --filter @minerva/site build         # static landing export
NEXT_PUBLIC_APP_URL=http://localhost:3131 pnpm --filter @minerva/site build && pnpm --filter @minerva/web build && pnpm --filter @minerva/e2e exec playwright install chromium && pnpm --filter @minerva/e2e e2e   # browser tests (ports 3131/3132/8131; CI job `e2e`, on a GitHub-hosted runner)

cp .env.example .env && docker compose up --build   # full local stack
cd services/api && uv run alembic upgrade head      # migrations (MINERVA_DATABASE_URL)
```

Local ports: web 3000, site 3001, API 8100 (8000 is left free for other projects).

## The agent (services/api/src/minerva_api/agent/)

- The model only calls tools (`agent/tools.py`); tools are pure, sandboxed and side-effect free. A tool returns a
  `Card` (rendered by the UI from the tool's own output) and a compact `for_model` text. Add new capabilities as tools,
  never as free-form model output.
- Providers (`agent/llm.py`, `agent/openrouter.py`, `providers.py`): Ollama (the operator's host) and OpenRouter (fixed
  URL, never user-supplied). History is provider-neutral (`tool_calls` with ids, `tool_call_id`) and each client converts it.
  A user's OpenRouter key exists only in the turn that uses it (in memory; the turn may outlive the page that asked): never store, log, trace or echo it, and keep it out of
  error text. A cloud turn needs `cloud_consent`; BYOK is off unless `MINERVA_OPENROUTER_BYOK`; the operator key is for
  listed emails only, with a daily cap. Never fall back from one provider to another. The key lives in a separate
  Kubernetes Secret, never in Helm values (the chart refuses `apiKey`). Guide: `docs/openrouter-setup.md`.
- What the model is sent is bounded by its context window (`agent/toolsets.py`, `budget.py`, `params.py`). A host handed more
  than its window silently cuts the start of the prompt: the model then loses its instructions, its tools and the
  conversation (the chat answered "I don't have the preceding conversation" with no tool calls). So: tools go in groups (a
  core set always, a group once the conversation needs it: a tool of it was used, a keyword of it was typed, the model called
  `load_tools`, or it called a tool of the group directly); the prompt is assembled from a core plus the rule blocks of the
  groups in use (`prompts.assemble`; rules are numbered at assembly, never by hand); a conversation's tools and rules only ever
  grow, in the order added, so the start of the prompt stays identical and a host can reuse it; `num_ctx` is sent with every
  request; history is replayed newest turns first within a token budget, tool results of older exchanges shortened, and what
  was left out is reported (`context_trimmed`, shown to the user). The
  exchange just before the new message is what a follow-up refers to: when even its shortened form does not fit, its
  question and final answer are kept without the calls (`budget._in_words`, up to `words_limit`). Result ids (`@rN`),
  restrictions and verified formulas are read from the WHOLE conversation, not the replayed window. A new tool must be in `CORE_TOOLS` or exactly one group
  (`test_every_tool_is_core_or_in_exactly_one_group`), a new rule goes in the block of its group, and
  `test_the_smallest_request_stays_far_below_a_small_window` fails when the core grows too large. Do not send every tool
  again "to be safe" and do not remove the estimate before a model call. `Tool.schema()` drops Pydantic's generated titles
  because `statistics` plus `numeric` had grown past the default window, which silently dropped every earlier turn
  (`test_every_group_leaves_room_for_the_conversation`): shorten descriptions before adding to a full group.
  At the start of a turn `toolsets.make_room` leaves out groups that only a keyword loaded when the descriptions would not
  leave about a seventh of the window for the turn's own steps and up to a sixth for the conversation (never a group whose
  tool was used, that was loaded by name, or the best match of the latest message; `debug.groups_left_out`; the model can
  load them). History that fits neither whole nor shortened is kept in words, every exchange and not only the last one.
- Tool names and notation (`docs/agent-reliability.md`): the prompt never writes a group name next to a tool name with a
  period; `toolsets.resolve_tool_name` accepts only closed aliases (`<group>.<tool>` when the group holds the tool,
  `functions.<tool>`, case/space) and every other name stays `unknown_tool` (never redirect). The LaTeX parser refuses
  plain-text syntax (`theta_dot`, `sin(x)`, spelled Greek names) with the corrected form instead of reading it as a
  product of letters; `analyze_lagrangian`, `search_invariants` and `geometry` take `format` (`auto`/`latex`/`text`, choosing a
  strict parser, never rewriting input; for `geometry`, `auto` is read by the engine: one syntax for the whole grid
  when that reads every entry, otherwise each entry by the one parser that reads it, and only if no entry is read
  by both to different expressions (`r0^2` is 0 in LaTeX: then nothing is split; `geometry/setup._split_syntax`;
  the result's `cell_syntax` says which entry was text)). A new expression field states its syntax in its description (a test).
- Evidence for the model's equations (`engine/claim_evidence.py`, `loop.claim_evidence`): a claim is linked to a verified
  tool equation only by (1) the same left side and an equivalent right side, (2) residuals proportional by a factor free
  of the system's coordinates/velocities/accelerations (zeros of the factor become conditions), (3) its own name for a
  verified conserved quantity or momentum, or the series and indexed-row kinds described below. The result's restrictions travel with the match; it is never "proved" unless
  both the tool's check and the link were symbolic zeros; matrices, vectors, distributions and sums are never linked;
  a wrong equation stays unchecked (not contradicted). Lone symbols are not claims. Add a wrong twin to
  `test_claim_evidence.py` for every new rule. A truncated expansion a tool printed with its remainder (`\omega = 1 - \epsilon^2/16 + O(\epsilon^3)` of
  `perturbation_series`) links only a claim with the same name, terms and remainder order (`EvidenceIndex.match_truncated`,
  exact symbolic zeros); anything else with Big-O stays unchecked. A decimal the conversation gave to four or more
  significant digits is read as a rounding, so an equation half a unit of its last digit closes is unchecked, not
  contradicted (`ClaimChecker._within_rounding`). One outcome is not a match and not a contradiction: a claim that reuses a
  tool's own name for a verified conserved quantity or momentum (`C_{4} = ...`, from `analyze_lagrangian`,
  `find_conserved_quantities` or `search_invariants`, which set roles and variables) with a right side that provably
  differs (`counterexample.find_counterexample`: a gap confirmed at 60 and 120 digits, never noise, a pole or an
  exception) stays `unchecked` with a note naming the verified equation and `evidence_rule: "mismatch"` in the debug
  claims (`EvidenceIndex.mismatch`); the segment carries `differs: true` (omitted when absent, so stored rows keep their
  shape) and the chat marks it "differs" with that note, never as contradicted or proved wrong. The name must be the same: another name on the left is the model's own quantity.
  A right side that is the verified one with letters exchanged one for one (`\varepsilon_1` for `E_1`, `claim_evidence._renamed`) is
  neither a mismatch nor supported: it stays unchecked.
  A bare i that the user did not declare and the verified expression did not use cannot establish a
  mismatch. Counterterms, irrep values and gas expansions use a fixed quantity label and an equivalent
  right side. Keep the approximation sign, representation and normalization explicit. See the
  [six-chat replay](docs/reliability/claim-label-replay.md).
  A Taylor series is the fourth kind and has its own typed record (`SeriesEvidence`, `claim_evidence.SeriesIndex`, built by
  `run_series` from the engine's own result into `ToolOutput.series` / `TraceStep.series`, read by `loop.series_evidence`
  and `turn_context._prior_evidence`): `f(x) = P(x) + O((x-a)^{n+1})` is `supported` (`evidence_rule: "series"`) only if
  the function (the expanded expression, or a label `g(x)` an earlier formula defined as it), the variable, the centre,
  every coefficient (an exact symbolic zero, never a sampled agreement) and the remainder order all equal the result's,
  under the assumptions of the call. A changed coefficient, order, centre or function, an undefined label and a second
  remainder stay unchecked, never contradicted. It is worded as the tool's series result (numerical evidence; the remainder
  order a measurement), never proved and never a bound; `known_latex` only gains the `P + O(...)` form the tool itself
  printed.
  A fifth kind is an indexed row (`claim_evidence.read_index_label`, `EvidenceIndex.indexed`, issue #146 part 4): a verified
  row whose left side is an index label (`\\Gamma^{r}{}_{t t} = ...` of a `geometry` card: a kernel letter or Greek command,
  `^`/`_` index groups of letters and Greek commands, `{}` spacers; not a label the parser reads as one name, such as `R_{t t}`
  or `C_{4}`) links a claim with the same label (kernel and indices in order, never an index symmetry) and an equivalent
  right side (`evidence_rule: "same_indexed_label"`, proved only with a symbolic zero, restrictions carried). A label no row
  lists is `unverified` with a plain reason, never `unparsed`; a wrong value stays unchecked (never contradicted). A label
  that could be a power (`e^{i\\pi}`, `x_i^n`: no spacer, no upper index followed by a lower one) is read as one only if the
  parser cannot read it or a verified row has its kernel; digits are never indices. Wrong twins in `test_claim_evidence.py`.
  A sixth kind is a derivative or integral restated in the notation of its operation (`claim_evidence`'s sibling
  `operation_evidence.py`, `OperationEvidence`, built by `run_differentiate` / `run_integrate` from the engine's own
  result into `ToolOutput.operation` / `TraceStep.operation`, read by `loop.operation_evidence` and
  `turn_context._prior_evidence`): `\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}`, `\int x\cos x\,dx = F + C`,
  `\int_a^b f\,dx = V` is `supported` (`evidence_rule: "operation"`) only if a *verified* call of the same kind has the
  same variable and order (or the same bounds), its expression equals the operand by an exact symbolic zero (never a
  sample) and every other side is equivalent to its result (rule 1's check). This is the ONLY place claim text may read
  derivative or integral notation: a closed grammar (`\frac{d}{dx}`, `\frac{d^{n}}{dx^{n}}`, `\frac{\partial}{\partial x}`, one
  operand; `\int E\,dx`, `\int_a^b E\,dx`), never for a tool, and `\frac{dx}{dy}` stays unread (so `ParseError` for every
  tool). Not read: primes, subscript partials (`u_{xx}`), the `\partial V/\partial T|_P` form, mixed partials, an operator
  whose scope is a sum, a symbol declared `d`, a matrix or vector name, an operand with another integral or differential.
  `d/dx` is linked as the *partial* derivative the tool computed (it says so); `time_derivative` makes no record.
  An antiderivative may carry one arbitrary constant (`+ C`: a symbol the integrand and result lack) or none; a numeric
  offset, a symbol the integrand has, or any constant on a definite integral stays unchecked. The call's restrictions (own,
  inherited, an integral's convergence conditions) travel with the match; it is `symbolic` only if the tool's check was a
  symbolic zero (an antiderivative's) and the link was one, otherwise numerical (derivative and definite checks never are).
  A chain `\int f = \int g = V` is linked only if each operator is its own verified result with the value V.
  A wrong value, variable, expression, order or bounds, and a call that was not verified, stay unchecked, never
  contradicted. A step with `unverified_inputs` registers no record. Wrong twins: `test_claim_evidence.py`,
  `services/api/tests/test_operation_claims_agent.py`.
  Because discovery constants now carry the `conserved` role, rule (3) also links `K = <the C_4 expression>`; its wrong
  twins (a sign, a 1e-6 factor, a dropped term) are in `test_claim_evidence.py`. The evaluation harness hands the claim
  check the earlier turns' verified results (`prior_evidence`) as the chat route does.
- Routing (`agent/routing.py`, `MINERVA_AGENT_ROUTING`): a rule may choose the first tool only when two independent
  signals agree: structure it can read (a Lagrangian with unambiguous velocities; the one result the previous turn
  produced; an equation with a derivative of an applied function; matrices the user declared n x n) and words that ask
  for the operation. Rules: `lagrangian_equations`, `followup_reuse` ("differentiate that result", "integrate it from
  0 to 1" on `@rN`), `ode_analyze` (classification only; solving stays the user's choice),
  `explicit_row_column` (one literal numeric LaTeX row times column), `matrix_simplify`, `lagrangian_followup`, and
  `complex_plane_text` (a message that is entirely the workbench's complex-plane text grammar, `agent/complex_text.py`: every statement must read with every number, and a verb or the `window` line asks for the operation; one call, integrate > residue > value > winding > picture (`value at <point>` is f at a point, evaluated numerically at 30 and 60 digits, no number and no handle), every value the user's own text, else None), and
  `explicit_operation` (last: one imperative sentence about one formula, "Simplify $f$", "Differentiate $f$ with respect to x",
  "Give the Taylor series of $f$ about 0 up to order 4", "Find an antiderivative of $f$"; it declines on a bare `i`,
  an equation, two formulas, any word beyond the plain operation, and any conversation about matrices, vectors or tensors, and
  keeps `unsupported` (calculus) or `unchanged`/`conditions_not_satisfied` (simplify) as the answer). A rule
  needs every argument from what the user wrote (a variable they named or the result's one plain letter, bounds they
  gave as numbers, sizes in their words) and never fills in an assumption, commutation, invertibility or bound; if one
  is missing it returns None and the model plans. The call goes through reference resolution, shape repair, transport
  cleaning and the per-call tool context like a model call. A rule lists the statuses it keeps as an answer
  (`Route.answers`: `ok`, and `conditions_not_satisfied` for a non-commuting matrix product); any other outcome drops
  the route and the model plans. The model writes the answer. Do not route on a keyword alone and do not let a rule
  compute anything itself. `scripts/eval_models.py --routing/--no-routing` (default on, as the server) measures with and
  without; the report records which.
- Statistical theorem lookup (`hypothesis_derivation`): an explicit request to derive a named test, prove Wilks or
  Gauss–Markov, or show that OLS is BLUE opens the cited handbook entry. An audit referring to the previous reply can
  reopen its single theorem card when that turn used only lookups. The card supplies the assumptions and proof notes;
  a successful lookup does not verify the theorem. See [the paired chat evaluation](docs/reliability/wilks-gauss-markov.md).
- Input layer (`engine notation/`, `agent/mathinput.py`, `agent/arguments.py`; `docs/agent-reliability.md`): what a
  model sends is read by code before a call is keyed or run, from closed lists, never by guessing. In order: shape
  repair (`arguments.repair_arguments`: a list of names sent as one string, one equation where a list is wanted, JSON
  sent as text, a formula under `expression`, a number where text is wanted, a matrix's flat row-major `entries` reshaped to rows when
  the length is exactly rows x cols (or n x n), a size dropped when it equals the shape of the entries; a mismatch is refused naming both shapes), transport cleaning
  (`mathinput.prepare_arguments` over `MATH_FIELDS`, the one list of formula arguments: markdown escapes `\*`, `$`/code
  fence wrappers, doubled backslashes, Unicode look-alikes, HTML entities, a leading `L =`/`H =`, Greek letters and
  dotted letters in the syntax of the tool; and, in a field read as text syntax only, a braced exponent as the parenthesised one:
  `x^{-1}` is `x^(-1)`, through the one closed rule `transport.read_braced_exponents`: directly after `^`, balanced braces, nested
  groups handled; a group with a top-level comma, an empty or unbalanced one stays refused and no set literal is ever accepted.
  The text parser applies the same rule itself, because geometry metric entries reach it without this layer; its inverse is the
  corruption operator `syntax:braced_exponent`, not a `DAMAGE` row, because `clean_transport` is format-independent and in LaTeX
  the braces are syntax), then the name reader (`notation/names.read_command_name`, the fields of `mathinput.NAME_*`: a Greek
  name written `\nu`, `\theta_{1}` or as a Unicode letter in `variable`, `constants`, the keys of `assumptions`... is the name
  `nu`, `theta_1`, a `name_spelling` normalization; inverse: corruption operator `names:latex_greek`; an
  assumption on `g1` is read as one on the `g_1` of a LaTeX formula that never writes `g1`, `mathinput._assumed_names`), then the derivative reader (`notation/derivatives.py`: `Xdot`, `X_DOT`,
  `dX_dt`, `x dot` are the velocity of a *declared* coordinate; the keyword is case-insensitive and the stem exact). A
  name with two readings, two spellings of one derivative in the same expression, a declared name, or a velocity of an
  undeclared coordinate is **refused with a typed `InputCode`** and the candidates, never guessed; a LaTeX letter run
  (`Xdot`) is a product there and is refused with the fix. Every change is a `Normalization` shown to the model
  (`input cleaned:` / `input:` lines), on the card and in the stored trace (`model_arguments` keeps the raw call).
  `\Phi(x)` is the letter Phi times x unless the USER's messages speak of a normal distribution and do not define Phi as something
  else (`agent/normal_cdf.py`, closed words; every `\Phi` of the call applied to one bracket, no value or assumption for it):
  then it is written as `1/2 + erf(x/\sqrt 2)/2`, a `normal_cdf` normalization. Otherwise the tool text says how it was read. Do not
  add a rewrite that can change a meaning; add its inverse to `notation/transport.py` `DAMAGE` or the corruption test.
- Explore in Minerva (`packages/ui/fixtures/explorations.json`, `packages/ui/src/explorations.ts`, `apps/web/src/app/explore/[id]/page.tsx`,
  `services/api/tests/test_exploration_registry.py`, `docs/explore-in-minerva.md`): a landing-page example opens the real chat with its
  prompt **in the message box, never sent** (`ChatApp initialDraft`; the user presses Send and every result then comes from the engine
  like any other turn). The link is `/explore/<id>`: an id from the registry, never mathematics in a URL; a logged-out visitor
  comes back to it through login and register (`next` survives the proxy, the login/register links and a 401). The registry holds no
  result. Each entry names the landing example it continues, an evaluation case of the `explore` suite that runs its exact prompt with an
  engine-checked reference call (the test also pins the metric, coordinates and assumptions to the capabilities example), and is
  `approved` (its button shown on the site) only with five correct, engine-backed live runs of that exact prompt at the deployed 10 s
  limit in `docs/benchmarks/exploration-live.json`. Do not show a button for an unapproved entry and do not put a result in the registry.
- Limits the user sets in words ("just point at the flaw", "no final formula"; `scope.asks_hint_only`, closed phrases) put
  `HINT_ONLY_NOTE` on their message for that turn. A reply that calls the user's formula wrong while its own replacement
  (same left side) is unchecked gets a note naming the replacement (`verification_claims.unchecked_replacements`); the
  reply text is kept. A claim conflict that depends on how `a/kT` is read (`claims.bracket_denominators`) is unverified.
- Classic problems in the chat (`classic_problem`, group `exploration`, `agent/scope.py`, `agent/exploration_tools.py`,
  `docs/exploration-problems.md`, "Interaction in the chat"): Minerva is a toolkit, not a problem suggester. The user NAMES a
  problem and the tool takes that name as its `problem` argument; `minerva_knowledge.problems.find_problem` resolves it (id, title
  or `aliases` of a statement file; the most specific alias wins, a tie or a bare name with an unknown qualifier gives
  candidates and no match, an unknown name gives nothing). There is no `list` action and no way for the model to browse or
  propose problems (`list_problems()` is for tests and docs only); an unresolved name is an `ok` answer telling the model to help
  the user formulate the problem (never an error to retry), an ambiguous one lists only the matching titles and asks which. An
  alias that is itself a disclosure marker (catenary, elastica, Bertrand) is allowed only through the allowlist in
  `test_problems.py`: aliases are matching keys and are never shown. The server, not the model, decides what is disclosed. `scope.request_kind`
  reads the latest user message with closed word lists (negations do not count); `hint` needs a hint request and its level is the hints
  already delivered in the conversation (read from stored `problem` cards by `turn_context`) plus one, with no level argument; `solution`
  needs an explicit request; `references` need a request, and ones marked `reveals_method` are withheld (counted) until the solution was
  asked for or two hints were given. Refusals are typed (`hint_not_requested`, `hint_already_given`, `solution_not_requested`,
  `references_not_requested`) with status `not_requested`, an answer and not a failure. While a problem is open the model's text is held
  back (not streamed) and checked against that problem's disclosure markers; a match is re-asked once and then replaced by a fixed
  sentence, and only counters and the `agent.disclosure` event (fixed words) are recorded. Never loosen a gate for a model and never log
  a held reply or a marker. A bare name the model passes is refined by the user's own words (`problems.resolve_named`: "brachistochrone" with "inverse-square centre" in the message is that variant, never a problem of another name) and the other stored variants of the name are listed to the model (`variants_named`). A problem the user names in words is guarded before any tool call (`scope.mentioned_problems`) while the latest message explores, checks their step or is `other`; a compute or solution request is theirs. "Give me the closed-form equation of the quickest curve", "which curve is the fastest", "derive the brachistochrone curve" are solution requests (`_ANSWER_OBJECT`, first person excluded). A turn whose latest message checks the user's own step appends `VERIFY_NOTE` to its tool results (verdict and reason, never the fix). A refusal card shows the user a fixed line (`_SHOWN_TO_USER`), never the gate's instruction to the model; a reply replaced after a statement card says the statement is shown. Cases: suite `scope` (`--suite scope`), offline tests `test_scope.py`.
- Landing research sessions (`scripts/record_landing_sessions.py`, `apps/site/src/data/landing-sessions.json`,
  `docs/benchmarks/landing-live.json`, `services/api/tests/test_landing_sessions.py`, `docs/explore-in-minerva.md`): the landing
  page shows two recorded conversations (Kepler, Schwarzschild): of five live runs of the `landing-*` cases on the deployed
  model, the first in which every turn passed, with the number that passed, the model and its settings stated beside it (a
  conversation with no passing run is not shown). Every recorded tool call is re-run against the engine in
  CI; changing a prompt or the deployed model means recording again. Never edit the JSON by hand. The page's formula marks use
  the chat's own wording (`packages/ui/src/marks.ts`).
- Homepage examples (`packages/ui/fixtures/homepage-examples.json`, `apps/web/src/lib/homepage-examples.ts`,
  `services/api/tests/test_homepage_examples.py`): one registry; a card shows only if `approved`, and `approved` is allowed only
  with five correct, engine-backed live runs of that exact prompt in `docs/benchmarks/homepage-live.json` (never the model host's
  address). Each card has an evaluation case (`homepage-*`, identical prompt, an engine-checked reference call, scored reply)
  and the registry holds no expected answer. Shape repairs found while making the cards reliable, all closed and visible: a
  coordinate triple sent as one string (`Curve`/`Surface.q`), a numeric bound as text, a theorem sent without `expression` and
  with exactly one declared field of its kind (`arguments._theorem_expression`, shown as a normalization), and a hint when an
  undeclared name is a coordinate of another system (`coordinate_hint`: `r` with Cartesian coordinates). A model call that ends
  with nothing visible and no tool call (not a length cut) is asked again once (`RetryReason.EMPTY_REPLY`, never repeated).
  The claim checker leaves relations between differentials (`dx = -du`) unverified: they are notation, not products of symbols.
  `scripts/eval_models.py --compute-timeout 10` runs the tools with the deployed chart's limit.
- Time symbol vs coordinates (`notation/time_symbol.py`): a `time` that is also a coordinate (or a Hamiltonian momentum) is
  refused as `parse_error` / `time_symbol_is_coordinate` (`recoverable`, field `time`, suggestions = the first free names of a
  fixed list) by `derive`, `hamiltonian_flow` and `time_derivative`, so every Lagrangian tool and the direct API get it.
  Never rename the time symbol for the caller; a new tool with `coordinates` and `time` is covered by
  `test_time_symbol_clash.py` (it lists the tools).
- Identity, inequality, expectation and sums arguments: `check_identity`'s equation may be up to 8000 characters (the engine call
  raises its own cap for that call only; the tree-node cap is unchanged) and `@rN` handles may stand on either side
  (`@r3 = @r5`); only a bare `@eN` of an expression is refused there. A list of names for `check_inequality`'s `assumptions` is
  read as `real` for each (a shown normalization, only in that tool). An inequality sent to `check_identity` is answered with
  "inequality, use check_inequality with a domain"; an equation sent to `expectation` or `sums`, a `sums` index over a set
  (`\sum_{x}`) and `\prod`, `\sum` or `\mid` in `check_identity` get a fixed hint (`tools._relation_hints`), never a rewrite.
- Second look (`agent/second_look.py`, `MINERVA_AGENT_SECOND_LOOK`, default on; thinking turns on the operator's Ollama host only,
  because it costs one more model call): a finished draft that states mathematics (a decimal, or a formula with a relation, a
  fraction or a number) is held back, claim-checked, and given to the model once with what the server found: a contradicted
  equation, a decimal copied wrongly from a tool result, the last checked result missing from the draft, no accepted tool result
  in the turn. A copying slip is a *shape*, never closeness (`number_slips`): at least four significant digits, one digit changed,
  two neighbours swapped, the power of ten off or the minus sign lost; a number any tool text or user message has, exactly or
  with more digits, is not one. The model answers `KEEP`, calls a tool, or writes the reply again, and one closed rule decides
  what is shown (`second_look.settle`): `KEEP` in capitals opening the first line or ending a line, or a reply without mathematics
  the draft lacks, keeps the draft; a correction about the draft ("the draft is right up to ...", or under a third of its length) is
  added below it; anything else replaces it, without an opening that reports on the draft ("The draft misstated ... Corrected reply:"); the word KEEP is never shown, and "the draft" reads "my first attempt" or "the answer above" (`_for_the_user`). The look may reason (own cap) even after two cuts switched thinking off for the turn. **A draft is never lost**: it is held in
  `TurnInfo.snapshot.draft` only, so an error, a cut, an empty or malformed answer or an unexpected exception shows it (the
  exception is still logged) and Stop stores it; a server summary that closes the turn replaces it. It has at least `LOOK_STEPS` model and
  `LOOK_CALLS` tool calls of its own, failures before the draft do not count against it, and a limit that would end it asks once for its
  conclusion (`conclude_look`, no tools, may use the grace time) instead of showing a draft it may have refuted. A look
  cut while reasoning answers `Found: ...` first and `Reply: ...` second (`conclude_request`); only the reply is settled and shown.
  `debug.second_look` says `kept`, `revised` or `tools`, and only counts reach events.
  The findings are the server's, never a verdict of the model, and the shown reply goes through the ordinary claim check.
  A reply that opens with a correction but writes most of the draft again (`_written_again`) replaces the draft.
  An answer written beside a tool call is on the page already: the first result of that step says so (`ALREADY_SHOWN_NOTE`),
  so the model adds what the check changed instead of the whole answer again.
- Working handed on inside a turn (`reasoning.without_loops`, `working_so_far`; only with `MINERVA_AGENT_KEEP_REASONING`): the
  notices after a cut and for the closing call carry the end of EVERY call's reasoning, without repeated lines and lines
  that only announce an action, because the last call may have lost a result an earlier one reached. It is never shown,
  stored as a result or treated as evidence. In a closing only result equations get ` (not checked by a tool)`, each once
  (`loop._worth_a_mark`); the formula marks of the interface are unchanged. The closing request ends with
  `WRITE_NOW`, below the reasoning; a closing call that gives a tool call or nothing is asked once more while there is time.
- Time left (`AgentLimits.use_time_left`, `MINERVA_AGENT_USE_TIME_LEFT`, default on; thinking turns on the operator's Ollama
  host only): step, tool-call and repeated-call counts bound time, so while at least a third of `max_seconds` (and the
  wrap-up reserve) is left a turn may use twice the steps and tool calls (calls only until `MAX_FRUITLESS` in a row gave
  no result), and a count that would still end it asks once
  for the answer in an ordinary call without tools (`ANSWER_NOW_NOTICE`, thinking and second look as usual;
  `debug.replaced_stop`). If the model writes nothing, the turn ends as it would have. The time limit never moves. The
  failure of one tool several times within one step counts as one failure, whatever each call names: the model
  had not read it yet.
- Answer twice (`agent/two_replies.py`, `MINERVA_AGENT_ANSWER_TWICE`, default off; thinking turns on the operator's Ollama host
  only, about three times as long): the turn runs twice from the same conversation, each attempt with its own copies of
  everything the loop changes and its own limits, and one call without tools compares the two finished replies. The first is
  streamed; the second runs unseen and replaces it only if picked. The comparison also reads the server's record of both
  replies (`server_record`: calls without a result, accepted results, contradicted equations), and one that spent its budget reasoning
  is asked once, without reasoning, for the pick. No usable pick keeps the first, unless a limit cut it and
  the second is complete. **A pick is never evidence**: both replies went through their own tool checks and claim check, and
  the comparison changes neither. A second attempt that breaks or writes nothing runs once
  more if half its time is left. The reply not shown and the comparison are stored in `debug` (`other_reply`, `comparison`),
  never logged. `AgentLimits.longest_seconds` is the whole turn's bound. Three smaller switches are on:
  `MINERVA_AGENT_SETUP_CHECK`, `MINERVA_AGENT_ANSWER_CONDITIONALLY` and `MINERVA_AGENT_KEEP_REASONING` (the end of a call's reasoning stays
  in this turn's requests as `thinking`, `loop._carried`; never shown, stored as reply, replayed later or sent to OpenRouter). What was measured, with
  which settings: `docs/agent-reliability.md`, "Answer twice".
- Full ending (`AgentLimits.full_ending`, `MINERVA_AGENT_FULL_ENDING`, default off until measured; thinking turns on the
  operator's Ollama host only): a turn that ends without an answer (time, steps, repeated calls) gets its closing call with
  thinking on, up to 180 s of reasoning and 270 s in all beside the turn's own time, with every tool result and as much of the
  turn's reasoning as the window holds (`FULL_ENDING_NOTICE`: general instructions, no rule about one kind of question). Cut,
  empty or failed, it falls back to the short closing call, which gets that reasoning too. Claim check, marks and the server's
  summary stay as they are; a held draft is still shown without any closing call. `TurnInfo.on_full_ending` hands an evaluation the short
  call's request from the same state. `docs/agent-reliability.md`, "An ending with time to think".
- Constrained tool arguments (`agent/constrained.py`, `MINERVA_LLM_CONSTRAINED_TOOLS`, default off, Ollama only): an unusable call (arguments not a JSON object, or a call written as prose) of a registered tool is re-asked ONCE for just its arguments with the tool's schema as `format` (no tools, thinking off), put into a call of the same name and run through the normal pipeline; `RetryReason.CONSTRAINED_ARGUMENTS`, counters only. `docs/agent-reliability.md`.
- Typed diagnostics: a refused input carries `diagnostic` (`InputDiagnostic`: closed `code`, `field`, the user's
  `symbols`, `suggestions`, `recoverable`) on its report, shown to the model as one `diagnostic: {...}` JSON line, and
  only the `code` is logged (`reason_code`, vocabulary `tracing.REASON_CODES`). Symbols and suggestions are the user's
  names: never in a log line. A new refusal gets a code in `notation/models.InputCode` and a test. A recoverable `parse_error` (not a question for the user, `mathinput.wants_retry`; the reserved-name refusal too) ends the tool message with one fixed line telling the model to rewrite the input as suggested and call again, never to answer as if the tool had run. The recovery budgets still bound it.
- Recovery (`agent/recovery.py`): a failure is classified (`FailureClass`) and the loop does the one deterministic thing
  first. A parse error that says the text is of the other syntax (`text_syntax_in_latex`, `unrecognized_derivative`,
  `latex_in_text`) in a tool with a `format` is run once with the other strict parser (trace `policy: format_switch`; the
  formula tools take a hidden `format`, default latex; a grid tool such as `geometry` is re-run under `auto`, never
  flipped wholesale). When the re-run fails too, the model is told what it said (`recovery.rerun_summary`). A call equivalent to one that already ran or failed (same tool,
  same arguments after repair and cleaning, defaults filled, `format: auto` resolved: `recovery.canonical_key`) is not run
  again (`policy: refused_equivalent`); a tool that fails `AgentLimits.max_failures_per_tool` (3) times in a row is not
  run again that turn (`policy: budget_exhausted`), where a failure with a recoverable diagnostic whose (code, symbols)
  was not reported before in the turn (`recovery.failure_signature`: `sin(` fixed, now `theta`) is progress and does
  not count; the same signature again does, so a model cycling through the same mistakes still runs out, and the
  turn's call, step and time limits bound everything else. A new code or signature is also progress for the
  unproductive-call stop. Unsupported mathematics is an answer, never retried with equivalent input. Nothing here touches verification:
  a re-run goes through the same checks, and a candidate that was not verified stays withheld.
- Corruption test (`agent/evaluation/corruption.py`, `scripts/eval_corruptions.py`, `make eval-corruptions`, report
  `docs/benchmarks/corruption.md`): every known model mistake (the inverses of the cleaning rules, shape errors, velocity
  spellings) applied to every reference call of the benchmark must give the clean result or a typed refusal. A different
  verified result or an untyped failure is a defect and both stay at zero. A clean reference call that gets no answer from the engine
  (`error`, `resource_limit`) is a defect too: compared with an equally dead corrupted call it would count as recovered. A registered tool needs a reference call or a
  stated reason in `corruption.EXEMPT`.
- Turn lifecycle in the chat: `SendMessage.mode` is `new`, `retry` (answer the last user message again) or `edit` (replace its text
  and answer again); the reply after it is deleted and the user message is kept, never stored twice (equation numbers are not
  reused: the counter is a high-water mark, and a reference to a number whose message was replaced is told "no longer exists"). A
  turn does not depend on the page that asked (`running_turns.py`, `TurnRunner`, `app.state.turns`): it runs in its own task and
  the HTTP response only reads it, so a closed tab, another chat or a dropped connection leaves it running and its reply is
  stored. Only Stop (`POST /v1/chat/conversations/{id}/stop`, 204 once what it had is stored), deleting the conversation or a
  shutdown that runs out of time ends it. The row in `running_turns` is the lock (one turn per conversation: a second send,
  retry, edit or card form is 409; more than `MAX_TURNS_PER_USER` running turns is 429, counted again under the claim) and holds
  ids and times only; a row without a heartbeat for `STALE_SECONDS` belongs to a dead process and is taken over. Whatever a turn
  stores, it stores with `still_owns` in the same transaction: one that lost its row writes nothing. Read the conversation
  after the claim, never before it. A page that opens a conversation being
  answered reads `answering_seconds` and asks `GET .../answering` every few seconds until the stored reply is there. The page
  does the same after its own Stop and when a request got no answer, and shows what the server has. At
  shutdown uvicorn cuts open streams after 20 s (`--timeout-graceful-shutdown`; without it the drain would never begin), then the API waits up to `MINERVA_SHUTDOWN_GRACE_SECONDS` for running turns (`drain`), then stops them, which stores what
  they had; the chart starts the new pod first, so for that time the old code runs on the new database schema
  (and `minerva_api.migrate` lets an older image start on a database that a newer one has migrated: a rollback). A
  stopped turn gets what had arrived stored as a `stop_reason: "stopped"` message
  (`StopReason.STOPPED`, `_store_stopped`; nothing arrived: nothing stored) together with the tool steps that had FINISHED
  (`TurnInfo.snapshot`, `loop.TurnSnapshot`, updated just before each card is sent: trace steps, result ids, debug so far, events;
  a call still running or without a card is never in it), so a reload shows card, trace and debug and the next turn reuses `@rN` with
  its restrictions through `turn_context` (stored trace joined to cards by id) unchanged; cards are numbered and the counter moves on,
  prose stays unchecked; `replied` is set only after the reply is committed, so a cancel while it is being written stores one message, a `phase` event tells the client when the formulas are being checked, and text
  that starts like JSON or a code fence is held back until the model call ends so a tool call written as prose is never shown.
  Reasoning a model writes into its reply (`thought`, then a closing `<channel|>`; `agent/reasoning.py`) is dropped from what
  is streamed, stored and replayed, wherever in the reply it sits; a call that ends inside it shows nothing. A
  message sent after a reply that was never stored is merged with the unreplied one (the model never sees two user messages in a row).
  The composer gives the text back when a send failed before anything was sent; the address `/c/<id>` names the open conversation.
- Turn context (`agent/turn_context.py`, `turn_context(previous, text, counter=...)`, pinned by `test_turn_context_pin.py`): what a
  turn is given from the conversation before it (rebuilt history, verified and quoted formulas, `@rN` results and their
  restrictions, the equation table and what "equation 3" means, unverified inputs, claim relations, assumptions and evidence,
  declarations in words, tool groups, the verified constants of earlier discovery cards, the user's messages) is built by this
  one pure function from stored rows (`role`, `content`), never a database or a model. The chat route, `agent/evaluation/runner.py`
  and `scripts/replay_trace.py` all call it; do not assemble any of it anywhere else. A change to what it returns is a change of
  the live chat: the pin test compares what the route hands `run_agent` over a retry and an edit with a file written before the
  function existed, and must not be edited to make a change pass.
- The reply is a server-sent stream and must reach the browser as it is written. Through the web app's proxy Next.js gzips it
  and delivers the whole reply in one piece at the end (no live text; Stop keeps nothing), which is why `apps/web/next.config.ts`
  sets `compress: false` (the CDN or nginx in front compresses). Do not turn it back on; if a deployment puts another buffering
  proxy in front, the stream must be exempt (`X-Accel-Buffering: no`, `Cache-Control: no-transform` are sent). Check with a
  fetch from the browser: many chunks over seconds, not two at the end.
- Equation numbers (`agent/equations.py`, `agent/card_equations.py`): a card that lists equations (geometry: every component of
  a quantity as the row shows it, or its scalar; Lagrangian: equations of motion, momenta, accelerations, constants; invariants
  and discovery: the constants found and the relations; solve: `factor:i`, `root:i:j`, `rootrow:k`; ode_solution: `solution:s:j`
  for an evaluated explicit or implicit closed form only (an unevaluated integral, a series and a perturbation expansion are
  representations and get no row); ode_analysis: `solved:i`, `field:i` and per equilibrium `equil:i:point:j` (one number per component, as the panel draws it), and, only when
  the qualitative part says the Jacobian was checked (`jacobian_checked`), `equil:i:jacobian`, `equil:i:eig:j` (exact) and `equil:i:char`;
  the equilibria and each one's eigenvalues are sorted first (`canonical_equilibria`, `canonical_eigenvalues`, code-point order, repeated
  by `apps/web/src/lib/ode-equilibria.ts`) because the solver's order is not canonical, and `i`/`j` are positions in that order; never
  the decimal eigenvalues or the interpretation, which is the user's own input; variation: `el:<function>` (none for a null Lagrangian), `first`,
  `stationarity:i`, `natural:<end>:<function>:<order>` and `second`, only for a report that is `ok` with its first-variation
  verification (or its second variation's own deciding check) passed; statistics: `estimate:<parameter>` (the row is
  `\hat{p} = value`, as the panel draws it), `moment:<name>`, `expr:<name>` and `fisher` (the information matrix of one observation, one `pmatrix` formula as the panel
  draws it), nothing when the result holds given a premise (`evidence == "conditional"`, any premise: iid, so a Fisher matrix of
  `n` observations has none) or an assumed condition; a posterior is never numbered, because the prior it holds given is always
  among its premises (the panel joins its parameters into one line; no split rule exists or is needed); expansion: `equil:<name>`, `eq:<coordinate>` and `char`
  and `mode:<i>:omega2` / `mode:<i>:omega` / `mode:<i>:vector` (`v = ...`, only when the engine's own residual check
  `(A + omega^2 I) v = 0` passed, the only case in which it sends a vector; a vector is fixed only up to a scale, so the number names the
  formula as drawn), each only when its own check passed, never the terms or the matrices A and B; `i` is the position in the canonical
  order of the modes (`canonical_modes`, by the text of omega^2, then of the vector, then of omega; the solver's `sympy.roots` order
  is not canonical; repeated by `apps/web/src/lib/expansion-modes.ts`, both pinned by the `expansion_two_modes` fixture, where the
  solver's order is the reverse of the canonical one); statmech: `quantity:<name>` (`SYMBOL = formula`, as the panel draws
  it; `quantity:<name>:<k>` for the k-th repeat of a name) for an exact base quantity of an `ok` result with no failed check, whose name is in the ONE closed table
  `packages/ui/fixtures/statmech-symbols.json` (Z, lnZ, F, U, S, Var_E; Xi, lnXi, Omega, N = `\langle N \rangle`, Var_N of the grand
  canonical and microcanonical cards; mean_E, variance_E, mean_N, variance_N; `cumulant_E` / `cumulant_N` as `\kappa_{k}(E)` / `\kappa_{k}(N)`, k being the structured `StatQuantity.order` the engine returns for a cumulant and `None` otherwise, never read from a name or a check's text; the row key is `cumulant_E:3`, `cumulant_E:3:2` for a repeat, and a cumulant with no integer order 1..4 is drawn by name and not numbered), which the panel imports (`quantitySymbol`) and
  `card_equations.STATMECH_SYMBOL` repeats, pinned equal by a test; the symbol is always the engine's own quantity, never a
  different one. The `occupations` quantity (one joined `\langle n\rangle_{k} = ...,\quad ...` text; the engine has no structured form) is
  numbered per state, `occupation:<k>` in the engine's level order (`occupation:<k>:<m>` for a repeat), under the same gate, only
  when `split_occupations` cuts it exactly (balanced braces, consecutive indices from 1, non-empty right sides), repeated by
  `apps/web/src/lib/statmech-occupations.ts` and pinned by `packages/ui/fixtures/statmech-occupations-split.json`; the row is the
  piece as drawn, a name and not a verification. Never numbered: a representation, a numerical value, an asymptotic result, any quantity with `variable` set
  (a partial derivative the USER labelled: its label may equal a table name, `S`, and is never entropy), a name outside the table
  (a cumulant of an observable of the levels, whose name is not in the table; the approximation quantities, other labels), the
  statmech steps (they repeat the quantities with their derivation or are the user's input), the user's `levels` step, the table
  or the error tables; perturbation: `omega0`, `omega`, `ratio` and `solution` only for an
  `ok` report whose verification passed; `solution` is the first relation of `solution_latex` only (`u(t) = ... + O(...)`, split
  at its one top-level `,\quad` by `split_solution`, repeated by `apps/web/src/lib/perturbation-solution.ts`, both pinned by
  `perturbation-solution-split.json`: the second relation, `\omega t = \tau`, is notation no check covers and stays unnumbered, and a
  text that does not split exactly gets no `solution` number); `omega` is a truncated series without its remainder and was
  numbered before the solution was, so it keeps its number (a name, not a verification); never the orders; dimensional: `group:<i>` (`label = formula`, by position) for a group rebuilt
  and found dimensionless in an `ok` report, never the quantities, the relation (it holds only up to an undetermined function
  of the groups, which a number would not carry) or the suggestions) numbers each listed equation with the next whole number of the same
  counter, in display order (`Card.numbers`, by row key; no sub-numbers such as 4.1). A card that was not accepted lists
  nothing. `sums`, `expectation` and `distribution` keep their result under `data["result"]` and are numbered as a whole through
  `NESTED_RESULT_CARDS` (status `ok`; an expectation that holds given an independence has no number, because the card has no
  result id to carry the premise to a later `@eN`); `approximation` keeps its result under `data["report"]` and is numbered as a whole only when accepted (status `ok`, an evidence kind other than `none`, no failed check; a number names the formula, the measured error stays a measurement, and `@eN` of it says it has no result id). Each card type must be in exactly one of `LIST_READERS`, `SINGLE_RESULT`,
  `LIST_NOT_YET_NUMBERED` or `EXCLUDED_WITH_REASON` (a test); `tensor` is a single result (its one canonical form, numbered
  through `result_latex`), `ode_numeric` and `motion` are excluded with a written reason (a numerical trajectory shows no
  equation; the only formula of a motion card is the user's own Lagrangian), and `LIST_NOT_YET_NUMBERED` (now empty) names cards that still
  list formulas without numbers (also deferred inside cards that are otherwise numbered:
  the statistics posterior, the statistics and statmech step lists and
  the dimensional relation): move one to `LIST_READERS` with a reader and a test. `vector` is numbered per action
  (`card_equations.vector`; keys `result`, `component:i` as the row shows it `basis:\\quad value` in the coordinate system's order,
  `step:i`, `distributional`) only for an `ok` result the card's own numeric check accepted with no premise: `evaluate`,
  `convert`, the steps of `apply_identity`/`derive` when the whole result is an `identity`, and a `derived` point-source
  statement whose pairings and fluxes all agreed. Never numbered (`VECTOR_NOT_NUMBERED`): anything `conditional` or with `given`,
  `jacobian`, `integrate`, `em_derive`, `em_compute`, `identities`, `restrictions_latex`, and the classical value of a field
  with a point source (`singular_hint`). A card that has both a list and a primary `result_formula` is numbered
  as a whole first and then row by row (`number_blocks`, `number_stored`). The panels mark exactly the server's keys with
  `<Numbered k=...>`, pinned by `packages/ui/fixtures/equation-rows.json` (`test_equation_rows_contract.py`,
  `test_equation_rows_variation_stats_expansion.py`, `test_equation_rows_statmech_perturbation_dimensional.py` and `equation-rows.test.tsx`, which also checks that each number sits next to the
  exact formula the server numbered). **A number on a list row is a name, not a verification**:
  `@eN` on one substitutes its LaTeX exactly (`Equation.part_of`), but the tool's verification and the card's restrictions are
  not carried over, so the result carries `unverified_inputs` ("equation (7), a component of an earlier result"), its
  formulas are quoted, never `known_latex`, and a note tells the model to say so. A quantity that was not accepted lists
  nothing. Every displayed formula (reply or the user's message) and every tool result with a
  primary `result_latex` gets a number, one counter per conversation (`Conversation.equation_counter`, a high-water mark that is
  never lowered), assigned by the server after the turn in reading order; a formula already numbered keeps its number. A number
  is a name, never a verification: do not let it change a mark, and never trust a number the model writes (the prompt says not
  to). "Equation 3", "eq. (3)" or a lone "(3)" in the user's message is resolved from storage and shown under their message; an
  unknown explicit number is said to be unknown. `@eN` in a tool argument is the equation's LaTeX (a verified result goes through
  `@rK`, with its restrictions). **An equation the model wrote and Minerva never verified may be used, but the result then carries
  `unverified_inputs`: its formulas are quoted, never `known_latex`, and the fact travels with the result id into later `@rK`
  reuse** (`ResultStore.unverified`, rebuilt from cards by `equations.unverified_inputs`). Do not widen `known_latex` through a
  reference. The shared fixture `packages/ui/fixtures/math-delimiters.json` is run by both `segments.py` and `inline-math.ts`:
  change a delimiter rule in both places and in the fixture.
  **A label the model writes inside a displayed formula is not part of it** (`equations.strip_label`, `strip_equation_tags`):
  `$$E = mc^2 (1)$$`, `\\tag{1}`, `\\quad (1)`, `\\text{(1)}` and a `\\begin{equation}` with one are read off the end
  of the formula before it is stored and keyed, so one formula keeps one number. Three modes decide who wrote the text:
  `model` (the full rule, including a bare ` (1)` unless it can be a factor or an argument: after a command name, an
  operator, an opening bracket, or a letter the formula applies as a function elsewhere), `user` (only the unambiguous
  forms; the user's own message is never rewritten) and `none` (every tool result and list row: stored exactly as the
  tool gave it, so `@eN` never differs from the verified formula). `number_for` and `restore` take the mode as a required
  argument and look the formula up *as written* first, so the model restating a tool result or the user's formula cannot
  change it. A conversation numbered before this keeps every number (nothing stored is rewritten); a stored duplicate is an
  `Equation.alias_of` the lower number and a reference to it says so. Removed labels are listed in `debug.removed_labels`
  and counted in `agent.completed` (`equation_labels_removed`, `equations_reused`, `equation_aliases_resolved`). Not read:
  labels inside multi-row environments; a new formula such as `y = g (1)` loses its `(1)` (accepted, and recorded).
- Model parameters (`MINERVA_LLM_*`, `agent/params.py`) are operator defaults, per-turn overrides in the chat's debug panel
  (`SendMessage.params`; off unless `MINERVA_LLM_TUNING`, the context size only for `MINERVA_LLM_TUNING_EMAILS`, capped) and
  flags of `scripts/eval_models.py`; what a turn used is stored in `AssistantMessage.debug.params`. **Nothing mathematical is a
  parameter**: a test pins the field list. Do not add a verification tolerance, a limit or the claim check to it.
- A reply that says a result was verified, cross-checked or computed independently while no tool result in the conversation was accepted is counted (`agent/verification_claims.py`, closed word list, negations and general advice about checking excluded; `debug.unbacked_verification_claims` and the same count on `agent.completed`); the loop appends an evidence note to the stream and stored reply, and no matched text is logged. A formula that repeats an input of an accepted call under that input's name (`V = 9.81 y` for `curve_motion`'s potential, `_is_named_input`) or the verified derivative of a path the conversation defines (`\ddot{x} = -g`, `_is_path_derivative`) is left out of the note; its own mark stays unchecked.
- After each turn, formulas in the model's prose are compared with formulas present in this conversation's tool results;
  anything else is shown as "unchecked" (`agent/segments.py`). Do not remove or weaken this.
- Chat prose is a small Markdown subset drawn by `apps/web/src/components/chat/rich-text.tsx` (no Markdown library):
  `**bold**`, `` `code` ``, `-` and numbered lists, `#` to `######` headings, pipe tables (a header row, a `---` separator
  row, rows; only text is split on `|`, so `$|x|$` stays in its cell) and formulas; raw HTML is shown as text. The prompt
  allows headings and tables, and `segments._bare_equations` skips table rows (their bars are not math). An inline formula
  that is more than a lone symbol has a copy/edit bar that floats above it (hover, focus or a tap) and takes no room in the line.
- `ScriptedLLM` (`MINERVA_LLM_MODE=scripted`, development only) is a deterministic stand-in used by tests and for UI work.
  `MINERVA_LLM_MODE=ollama` + `MINERVA_LLM_BASE_URL` + `MINERVA_LLM_MODEL` use your own model host. The host name never goes into the repo.
- Several model hosts (`llm_hosts.py`, `docs/model-hosts.md`): `MINERVA_LLM_HOSTS=label=url,...` (the first is the default)
  and optional `MINERVA_LLM_HOST_LOAD` (`deploy/ollama/host_load.py`). A turn names a host by label or `auto` in
  `ProviderChoice.host`; the reply's `model_info.host` records the label. Labels go to signed-in users only, addresses
  never leave the server (status, stamp, logs, events), there is no fallback between hosts during a turn, and `auto`
  never picks a host whose model digest differs from the default host's. Real labels and addresses belong in
  deployment config only.
- `scripts/eval_models.py` scores a model on a fixed benchmark through the real loop (`agent/evaluation/`: cases are data in
  `cases.yaml`, each with an independent source and, where possible, a reference call that the test suite runs against the
  engine; every failure gets one class; every failure gets one class; each run also carries separate dimensions (operation, mathematics, evidence, efficiency, multi-turn consistency; see `docs/reliability/evaluation-matrix.md`), `accept:` lists other tools that answer correctly with their own checks, and `--compare` says whether a change is within the run-to-run noise). Reports are JSON plus Markdown under `docs/benchmarks/`; `docs/model-evaluation.md`
  is hand-written interpretation and is never overwritten. Editing the cases changes the case-set digest: say so when
  comparing runs. The model host name never goes into a report.
  Every report opens with a "Model under test" table: the weights as the host reports them (base model, family, size,
  quantisation, digest), the defaults the host applies when a request is silent (a Modelfile's `num_predict` decides
  how long a reply or its thinking may be), the window actually loaded, what Minerva sends, whether thinking was
  requested, and whether the model was unchanged from the start to the end of the run. Without that a pass rate says
  nothing about what was measured: a name such as `minerva` is an alias the operator can re-point. `--compare` says
  loudly when the weights, host defaults or run configuration differ, or when either side did not record them (reports
  from before this existed). Never put the host address in any of it.
- Every agent request has a `trace_id`; the loop records typed events (`agent/tracing.py`) with monotonic timings. **Events
  hold no content**: only identifiers, counts, durations, booleans and fixed vocabulary. Do not add a free-text field to
  an event, an expression, tool argument or result to a log line, or any third-party logging or telemetry service; tests
  enforce this (`test_tracing.py`). The detailed trace (arguments and results) lives only in the stored assistant message,
  under the conversation's own access, deletion and export rules: do not give it a table, file or endpoint of its own.
  Logging and tracing failures must never reach the mathematics (`Tracer.emit` and the engine observer swallow them).
- An argument a tool does not have is never dropped in silence: `execute` adds one line `ignored arguments: <names>` (names only) to the
  text of a valid call. A tool where a dropped condition changes the answer (`curve_motion`: a starting speed, friction) refuses instead.
- A tool call that did not deliver a verified result writes one log line at the default setting: `tool.failed` (something to
  fix) or `tool.declined` (an honest answer or a call not run), with the tool, status, error category, `reason_code`,
  `arg_fields`, `invalid_fields` and, for an unexpected exception, the class and the module and line of our code
  (`logging.error_fields`, the sandbox child's `_site`): never an argument value, a symbol the user chose or an exception
  message (`docs/observability.md`, "Tool outcomes in the log"). A new `ErrorCategory` needs an entry in
  `tracing.OUTCOME_OF_CATEGORY`; a new log field needs the allow-list and a closed vocabulary or validator. Everything
  written to stdout passes the allow-list, library records included (`logging._foreign_record`): do not add a handler or
  `print` that bypasses it, and keep `--no-access-log` on the API's uvicorn command.
- Restrictions travel with a verified result (`ResultStore.restrictions`): when a later call reuses `@rN`, its card gets
  `inherited_restrictions_latex` and its tool message names them ("Inherited from @r1"); they are rebuilt from stored cards
  for the next turn. Do not drop them when changing `refs.py`, `loop.py` or `turn_context._history` (V-015).
- A turn ends with a stop reason (`completed`, `step_limit`, `tool_call_limit`, `time_limit`, `repeated_calls`, `output_limit`, `model_error`,
  `malformed_output`, `internal_error`). A last model call that reaches the model's length limit with no tool call is
  `output_limit` (stored as cut off, with a plain sentence), never `completed`; a call cut with reasoning and no visible text at all (num_predict covers both) is asked again once with thinking off (`RetryReason.THINKING_EXHAUSTED`, `debug.thinking_exhausted`, call purpose `no_thinking`), and the wrap-up call is always made with thinking off. A call that has only reasoned, with nothing visible and no tool call, for `AgentLimits.max_thinking_seconds` (`MINERVA_AGENT_MAX_THINKING_SECONDS`, 240 s; thinking clients only) is stopped (`finish_reason: thinking_cut`, the host request closed, `THINKING_CUT_NOTICE`) and asked again **with thinking on**: after a first cut every later call of the turn may reason for at most `AgentLimits.retry_thinking_seconds` (150 s), and only a second cut switches thinking off for the rest of the turn (asked again the `THINKING_EXHAUSTED` way); a cut after that ends the turn as `time_limit` (tutor QA rerun 2026-12-07: switching thinking off at the first cut left 157 calls without reasoning, and wrong maths rose from 4 to 18 sessions). A turn the time limit cut while the model was reasoning or between steps (not mid-answer) gets one closing call with thinking off within `wrap_up_grace_seconds` (90 s; 45 s left a busy host no time for its first token, QA after PR 312) past the limit, so it still answers (tutor QA 2026-12-07: 11 turns lost to one 30,000-character reasoning call). A new model call is not started with less than `AgentLimits.wrap_up_reserve_seconds` (90 s), or the length of the turn's last model call when longer (at most a quarter of the turn), left, in a turn of at least four times the reserve (so the 600 s thinking turn, not the 180 s one): it goes straight to that closing call, whose notice then adds `TIME_LIMIT_WRAP_UP_NOTE` (brief, in words around the equations; equations no tool checked will be marked), because in a time-limited closing every equation no tool checked is kept but tagged ` (not checked by a tool)` right after the formula (outside its delimiters, so it is still parsed and shown unchecked), with one closing line saying the marked equations are the assistant's own (`CLOSING_UNCHECKED_MARK`, `CLOSING_UNCHECKED_NOTE`; a copy in `debug.withheld_equations`; `symbol = number` that only repeats a value the user gave or an accepted call used is an input and is not tagged, `verification_claims.stated_inputs`, while a value the user reports as their own result is), and a closing with too little prose outside its equations is replaced by the fixed sentence (QA after PRs 311 and 313). An identical call in a turn is not run twice; a model call that failed before any
  output is retried once; nothing mathematical is retried. A verified result gets an id and can be reused as `@rN`.
  A turn that fails outside the loop stores an assistant message with `stop_reason: "internal_error"` and fixed text (never
  the cause), so a reload and a debug report show it; the report also says when it was copied mid-reply or when the last
  message has no stored reply. A turn that ends at `step_limit`, `tool_call_limit` or `repeated_calls` gets one last model
  call with no tools that answers the question from the results so far and says once which steps a tool verified (it
  used to ask for an 80-word status note, which left a model that calls tools first and writes last with no answer:
  `docs/benchmarks/tutor-qa-2026-12-06.md`); its formulas go through the claim check as always; if that gives nothing
  usable the server writes a fixed closing from the turn's own trace (`loop.closing_summary`: counts and statuses only,
  no formula). `debug.stop_trigger` says which rule ended a `repeated_calls` turn and `debug.closing` how a cut turn
  closed. An answer that establishes nothing new (`unchanged`, `unsupported`, `conditions_not_satisfied`, an empty
  handbook search `no_results`) never counts towards the unproductive-call stop, but a tool that gives one
  `AgentLimits.max_dead_ends_per_tool` (2) times in a row is not run again that turn (`policy: dead_end`) and the model
  is told to answer (for the handbook: that it does not cover the question); the last tool step carries a note that it
  is the last. A tool result of
  `resource_limit` carries a fixed hint not to repeat the call and to make a smaller one only if it is what the user asked
  for (`tools.RESOURCE_LIMIT_HINTS`). Differential equations: when `ode_analyze` lists two or more applicable methods and the
  user's message names none (`agent/choice.py`: closed form, numerically, series, perturbation, phase plane, equilibria;
  a request to find or derive the function itself, `q(t)`, names the closed form;
  a pick by position counts only as a reply to that list), `ode_solve_symbolic` and `ode_solve_numerical` are refused
  (`needs_user_choice`) and the assistant lists the methods and asks. The server enforces it; the prompt only says it. An
  initial-value problem to solve whose values the message states, or a textbook way to the closed form (separation of
  variables, a Laplace transform; not one that is ruled out or only asked about), `asks_for_the_closed_form`, opens the closed form only:
  never a numerical run, a series or a perturbation expansion.
- A formula in the model's prose is marked `from_tool` only if a *verified* result (or a machine-checked handbook entry)
  produced it. The user's own input as read, a `stated` handbook entry, an identity that was not applied and anything from
  a result that was not accepted are `quoted`: shown, never marked verified. Do not widen `known_latex` back to "anything a
  tool printed"; `ToolOutput.evidence` is read from the engine's own result, never from the model.
- `statistical_mechanics` is one tool with an `action`, not one tool per quantity. Its arguments deliberately exclude
  the phase-space cell, the indistinguishability of copies, the numbers of a numerical evaluation and a sweep: the
  model never picks them. The user supplies them on the card (buttons and form post them to
  `POST /v1/chat/conversations/{id}/tools/statistical_mechanics`) or, for the cell and the distinguishability of copies
  only, in their own words (`agent/statmech_conventions.py`, closed phrases, the user's messages only, never the model's
  text; a negation, two different values or any other form is not read; the card wins, and the result's notes quote the
  phrase it was read from); a test checks the tool schema has no such field.
- `creative_telescoping` (parameterised definite integrals) takes the integrand, variable, parameter, bounds and declared
  assumptions only: its arguments have no field for an operator, certificate, equation or constant, and the search bounds
  are the engine's. The card says whether a certificate, an equation or a value was established; a partial result is never
  worded as the value of the integral. `integrate` takes an optional `strategy` (`auto` or a technique name) and reports
  the technique, steps and verification; the model may only pick a technique the result suggested.
- `integrate_motion` (numerical solution of a Lagrangian system) needs numbers only the user may choose: the model must ask,
  never pick them on its own. The one exception is a user who says so in words ("you choose", "something reasonable";
  `agent/choice.py: delegates_numbers`, for that message and the next two unless they give numbers, user messages only):
  the card then says "Values chosen by the assistant at your request" and lists them, and a call whose numbers are in
  none of the user's messages is labelled the same way without a hand-over (`values_provenance`; a label, not a refusal).
  Numbers typed on a card's form are the user's. The Lagrangian card's form posts them straight to `/v1/chat/conversations/{id}/tools/integrate_motion`.
  A run is shown only if its second-method, time-reversal and conserved-quantity checks pass; do not loosen them.
- Conversations are user data: private per account, never logged.
- The model is never a question mark (`agent/identity.py`, `docs/model-identity.md`): the status chip and the line under every
  reply name the weights as the model host reports them (base model, size, quantisation, digest, thinking on or off), not
  the alias (`minerva` is a name the operator can re-point). A reply's stamp (`AssistantMessage.model_info`) is asked of the
  host at the start of the turn and again at its end, never from the 30 s status cache, and says when the digest changed
  while the reply was written; it is stored with the reply, so an old conversation still says what answered it. A host
  that does not answer gives `known=false` and the interface says "identity not reported"; nothing is guessed, a
  provider's model is marked hosted, the host address never leaves the server and the digest is not a log field.
- "Add image" (`agent/vision.py`, `/v1/chat/formula-image`) is transcription, not computation: a vision model
  (`MINERVA_LLM_VISION_MODEL`) proposes LaTeX, the user confirms it, and `Engine.read_formulas` reports how the
  strict parser reads it. Uploaded images are never stored or logged; keep it that way. "Take photo" is a native
  `capture="environment"` file input (no `getUserMedia`, keep `camera=()`), with a Retake / Use photo preview before anything is
  read; same gate (`imagesEnabled`) and same `image-prep` path as a chosen file.
- The live server, the tutor QA and the model evaluation build their limits in one place (`agent/limits.py: server_limits`), so a setting reaches all three.
- A turn is bounded: `AgentLimits` caps steps, total tool calls (12) and seconds, enforced during model streaming, between
  tool calls and around the claim check; a failing or hanging tool becomes an error card with fixed text, never its cause.
- Debug mode (chat footer checkbox, or `?debug=1`): shows a timeline (`apps/web/src/lib/trace-timeline.ts`) and each tool
  call's arguments and results under the reply, and copies a report (`apps/web/src/lib/debug-report.ts`, format 4) to
  paste to an agent; use the `chat-trace-triage` skill on it. The data comes from `AssistantMessage.trace/debug` stored with
  the message (failed turns too). The server log gets counters, `request_id` and `trace_id` only, never content. See
  `docs/observability.md`. With thinking requested (`MINERVA_LLM_THINK`, off by default), the model's reasoning is
  stored per model call in `debug.llm_calls[i].thinking` and shown only in debug mode (collapsed, and in the copied
  report); it is never reply text, never checked, given back to the model only within the same answer on the operator's own host, and only its length (`thinking_chars`)
  reaches a trace event or the log.
  A follow-up turn is replayed offline with its stored context (`scripts/replay_trace.py --llm`, `ReplayLLM` only, never a model host):
  the report's earlier messages go through `turn_context`, the function the chat route calls. Format 4 adds each assistant message's
  `blocks` (the cards as stored, with their equation numbers), each user message's `equations` and `references`, and `conversation`
  (the equation-number high-water mark and which messages the report holds); with them the constants, `@rN` results and their
  restrictions, unverified inputs, evidence and the equation table are restored, and numbers given out once are not reused. Formats 2
  and 3 have no cards: the script names what it cannot restore (`missing`) and says the follow-up cannot be faithfully replayed; a
  difference that missing context may explain is listed apart from one in what the engine established, and a replay with anything
  missing is never "same" (exit status 3, not 0). A new kind of stored context the route reads must go into `turn_context`, into the
  report (`reportData`) and into `replay_trace.missing_context`.

Machine-learning mathematics (`packages/engine/src/minerva_engine/mlmath/`, chat adapters in `agent/ml_tools.py`):
eleven tools, `linear_algebra`, `optimisation`, `information_theory`, `bayesian_computation`, `time_series`,
`causal_inference`, `ranking`, `classifier`, `tree_ensemble`, `neural_network` and `transformer`, in the tool groups
`ml`, `bayes_time`, `causal`, `ranking`, `ml_models` and `transformer`, all drawn on the generic field-tool card.
Each works on the user's explicit numbers (read exactly, never a binary float) and one `action`. Every convention
(learning rate, prior, damping, gain, cutoff, kernel, number of steps, seed, causal graph, ...) is the user's: a missing
one is a refusal naming it, never a default. The main route is exact arithmetic or a hand-written iteration, and a
result is shown only if a check that shares no code with it agrees (mpmath at 60 digits, brute-force enumeration, a
second algorithm, central differences of the original objective); numerical agreement is worded "checked
numerically". Identification in `causal_inference` holds given the graph the user states, which is a premise and is
never checked. Their handbook chapters are `math.<name>` for linear_algebra, optimisation, information_theory,
bayesian_computation, time_series, causal_inference, ranking, classification, trees_ensembles, neural_networks
and transformers (entries `ml_*.yaml`, level `stated` unless a checker covers them).

The researcher tools `field_quantization`, `free_field_kernel`, `gaussian_functional` and
`stochastic_process` use the sandboxed engine through the compute API and the chat loop.
Keep conventions, source normalization, row conditions and checks on the returned card.
A self-contained, unambiguous free-field request can also produce a first card before the model replies.
The scalar position-space route requires the field, normalization, vacuum, dimensions, signature,
units and one named observable. The photon route reads the upper indices and the scalar
commutator definition to check the tensor multiplier in a specified covariant Feynman gauge.
Unrecognized premises, prior context and conflicting conventions leave the choice to the researcher and model.
Canonical partition reports for up to eight explicit levels without copies include each independently checked
probability with its original level index, energy and degeneracy. A self-contained, explicitly bounded request
for the partition function and level probabilities can close from that card when its entire system and
conventions agree with the request. Exploratory requests and unresolved conventions stay with the chat loop.
An exact finite-regulator calculation, a formal expansion through a fixed order and a continuum
distribution have distinct scopes. Exercise the wrong sign, prescription, pairing or
stochastic convention when extending these operations. The supported workflows and API examples
are in [the field and stochastic research guide](docs/field-and-stochastic-research.md).
`feynman_diagrams` (`qft/diagrams.py`, group `quantum_fields`, [docs/feynman-diagrams.md](docs/feynman-diagrams.md)) reads the
user's own interaction terms (normalisation never assumed; external operators, order, selection and amputation have no
default) and lists diagrams only if a second route agrees: automorphism-group symmetry factors, closed-form Wick totals and
the fermion sign from loops and open-line matching. It evaluates no propagator or loop integral. Wrong twins: `test_feynman_diagrams.py`.
`nuclear_forces` (`qft/nuclear/`, group `qft`, [docs/nuclear-forces.md](docs/nuclear-forces.md)) derives one- and
two-pion exchange (NLO, NNLO with c_i; heavy-baryon, static) from the chiral Lagrangian. A closed form is shown only if the
loop integrals of the diagrams built from the tool's own derived vertices agree with it (third q^2-derivative per coupling
monomial, so the undetermined polynomial never decides); r-space forms are checked against the spectral integral, partial
waves against explicit states, spin-isospin identities by exact 16 x 16 algebra. F is the 92 MeV constant, stated with the
result. Do not loosen `tpe.TOLERANCE` (its tests include a 1e-6 coefficient error, the c_4 factor 2 and a wrong sign).
For `quantum_perturbation`, give normalized nondegenerate kets through second order by default
or up to fourth order with `order`. Preserve the signed denominators and the reference component.
A polynomial well uses 150 states for the kets and the cubic and quartic energies. A single interior 1D delta
uses the reduced Green function with a separate derivative-jump check. See [the quantum guide](docs/quantum.md).
A degenerate level (matrices, or the 2D isotropic oscillator with V in x and y through `quantum/oscillator2d.py`; at most 4 states) goes to first order by default and to fourth with `order`; action `terms` lays
out one order path by path, and `claims` judges the user's own coefficients without showing the right ones. Every coefficient
must agree with the exact eigenproblem at tiny couplings in about 130 digits (`quantum/finite_coupling.py`): do not loosen
`close` or `rayleigh_agrees`, whose tests reject a 1e-6 error (`test_perturbation_examples.py`).
Time-dependent transitions remain first order. The fixed-radius
`nuclear_forces` S-D example has no radial dynamics and cannot establish a binding energy.
`stochastic_process` also takes Brownian-calculus actions (`stochastic_calculus.py`): `ito_lemma`, `ito_integral`,
`stratonovich_integral` and `convert`. Drift, amplitude, function, horizon and the Itô or Stratonovich interpretation have
no default. A result is shown only if central differences of the original function or Gaussian expectations by
quadrature against the heat kernel agree (Itô isometry `E[(\int_0^T W dW)^2] = T^2/2`, never `T^2/3`); a leftover path
functional is shown as a remainder, never as a closed form. `gaussian_functional` takes `action: oscillatory`
(`oscillatory_gaussian.py`): `\int d^n x e^{i x^T A x/2 + i J^T x}` for the user's real symmetric nondegenerate `A`,
defined by the required `regularisation: gaussian_damping` (`e^{-eps x^T x}`, eps to 0+) and checked by contour rotation, the
damped integral at decreasing eps and, for n = 1, mpmath's Fresnel integrals; a degenerate `A` is refused.

## Mathematical correctness (non-negotiable)

- Never return a result that was not verified. Statuses are explicit: `ok`, `unchanged`,
  `not_verified`, `unsupported`, `parse_error`, `resource_limit`. Do not add fallbacks that
  produce plausible-looking output.
- Verification = independent numeric check at assumption-respecting sample points (complex by
  default) plus a symbolic zero test, reported separately. A `not_verified` candidate is never shown.
- Symbols are complex unless declared otherwise. Identities with validity conditions (e.g.
  `log(ab) = log a + log b` needs a, b > 0) are applied only when the conditions are provable
  from the declared assumptions; otherwise report `conditions_not_satisfied`.
- Matches that only work by inventing roots, reciprocals or `I` are discarded (`_invents_structure`).
- Handbook entries declare `verification`: symbolic / numeric / structural / dimensional / stated.
  `stated` entries are literature records, never applied, and must not carry a rule or check.
  Do not label an entry `symbolic` unless the checker finds a symbolic zero.
- `verify_equal` probes after its random points agree (`counterexample.py`, `TARGETED`): boundaries and zeros of the
  arguments of `Abs`/`Max`/`Piecewise`/`floor`/`log`/fractional powers, the negative real axis and large imaginary parts
  for complex symbols, integers beyond ±6 and simple special values, extreme scales, at *exact rational points*, and a
  disagreement counts only if it is stable at 60 and 120 digits (`NOISE_FLOOR`): cancellation is counted, never reported.
  Probes can only add a disagreement, never count as agreement. A point defined on one side only is not a counterexample
  (removable singularities). Do not widen `REL_TOL` or shrink the wide tranche to compensate, do not catch exceptions
  around the search, and keep `Counterexample` (it holds expressions) out of every log field and trace event. A pass
  still means "no disagreement found"; `docs/verification-testing.md` lists what sampling cannot find (V-014).
  **Load may turn an answer into a refusal, never a refusal into an answer** (V-017): the point cap (`PROBE_POINTS`, 24)
  decides the search and the clock (`verify.PROBE_SECONDS`, a fixed 5 s, never a share of the time left) is a safety
  stop checked only between points. A search the clock ends is *incomplete*: `passed=False`, `probes_cut_short=True`,
  `probe_outcome="cut_short"` (closed: `not_run|completed|cap|cut_short|unsupported|found`), and the note says it is not
  a disagreement. A caller that does not read `.passed` must handle it: `claims._compare` gives `unverified`
  (`INCOMPLETE_DETAIL`), `check_identity` gives `not_verified` (never `numerically_equal` or `not_identity`), a cut
  unconditional check in `substitute` gives `conditional` (never `identity`). Tests force the stop to zero
  (`test_probe_cutoff_callers.py`); a new caller gets such a test.
- Numeric agreement is evidence, not proof. `verify_equal` samples two tranches (ordinary region and a wide one,
  |x| up to 50, |Im| up to 10, high precision) and counts a point where only one side is a pole as a disagreement;
  `Verification.symbolic_zero` is the only symbolic evidence. UI and tool text say "proved equal" only with a symbolic
  zero and otherwise "numerically checked". Do not shrink the wide tranche: `log(exp(z)) = z` and `|x-10| = 10-x` pass
  the ordinary region alone (`test_verify.py`).
- Restrictions (`restrictions.py`): simplify and rule application report where the result is valid when a denominator
  was cancelled or introduced (`restrictions_latex`, e.g. `x \neq 1`), including cancellations the parser performs while
  reading. The check is syntactic (zeros of denominators); square-root, logarithm and branch-cut domains are not covered
  and a denominator that cannot be analysed is reported, never dropped (`restrictions_complete`).
- Claim classification (`claims.py`): `fails` (shown contradicted) only when the sides differ by a nonzero constant.
  Arithmetic after a label that is not read (`p(t) = 0.01 \cdot 0.05 + 0.99 \cdot 0.01 = 0.00149`, `E[X] = ...`) is compared among its
  numeric sides only (`_labelled_arithmetic`): it `fails` when they differ by more than the rounding of every decimal written
  allows, and agreement says nothing about the label (`unverified`).
  Two notations are never sampled because the permissive parser reads them as something else: Big-O/little-o (`O(t^3)` is
  O*t^3; `_BIG_O`) and an applied function nobody declared (`g(t)` is g*t; `_APPLIED`: a letter or Greek name directly
  followed by `(` that is not also a plain symbol of the same formula, so `x(x+1)`, `a(b+c) = ab + ac` and `m (a+b)` are still
  tested). Such a claim is `unverified` with the reason, is never learned as a definition (it would define a symbol by a
  statement about another expression) and is never `conditional` or `fails`; pointwise agreement never establishes an
  asymptotic remainder. The expansion point and the places where a verified series measured its error (`x = a`,
  `x = a \pm d`, `|x - a| = d`, read from the typed series record) are parameters of that call, not definitions: they are
  neither learned (not from the reply and not from the conversation's earlier messages) nor tested against; every other
  `symbol = value` is still a definition and still contradicts a wrong value. Without a series record (the call failed or
  fell out of the evidence window) `x = 0` is still a definition (A-012).
  The same holds for the places a verified `complex_plane` call named (`point_evidence.py`, `PointEvidence` from
  `ToolOutput.places`): a pole, zero, residue point (`z = 0`) or circular contour (`|z - c| = r`) restated in prose is a
  parameter of that call, neither learned nor tested; any other `z = value` is still a definition.
  A locus `Re(z) = c`, `Im(z) = c` or `arg z = c` (the variable on one side only) names a line or a ray, so it is
  `unverified` and never tested against an earlier `z = value` (`claims._is_locus`); `|z - c| = r` is still tested.
  A false identity at generic points is `not_identity` (shown unchecked): Minerva cannot tell it from an equation to
  solve, a definition or an equation of motion, which are `unverified`. Do not map `not_identity` to contradicted.
  The one place a false identity is called false is `check_identity` (`identity_check.py`, tool and `Engine.check_identity`), and only
  because the USER asked whether one stated equation holds: it reports `proved_equal` (symbolic zero), `numerically_equal`
  (no disagreement found: evidence, never proof), `conditional` (true once symbols are assumed real or positive, the
  condition stated) or `not_identity` with an exact point confirmed at 60 and 120 digits (`counterexample.py`), worded "not an
  identity; it may still hold for some values". It gates on the claim checker, so a relation, matrix, vector, distribution or
  sum is `unsupported` (never true or false), and a disagreement it cannot confirm is `not_verified`. The claim checker on the
  model's own prose is unchanged. A `Counterexample` stays out of logs and events; the card shows it to its owner only.
  Finite domains (`finite_enumeration.py`, argument `finite_domains` of `check_identity` and `check_inequality`): variables the
  USER says take finitely many values (binary `{0, 1}`, a spin, a small table) are listed with those values (never invented,
  at most 4096 assignments and 64 values per variable, else `resource_limit` with the code `finite_domain_too_large`, nothing
  truncated), every combination is substituted exactly (SymPy exact arithmetic, no sampling) and the verdict is `holds_on_all`
  (each assignment a symbolic zero for an identity, an exact sign for an inequality; worded "holds for every assignment of
  x_u, x_v in {0, 1}", nothing about other values) or `fails_on_assignment` (the first failing assignment in sorted-variable,
  listed-value order, an exact counterexample with `probe: "enumeration"`). A symbol not listed stays symbolic: an identity needs
  the difference to cancel to 0 in it, a nonzero polynomial or rational residual is a failure at that assignment, anything else
  and every undefined value (a zero denominator, including one the parser cancelled) is `not_verified`, never true; an
  inequality needs every symbol listed (`finite_symbols_left`) and cannot be mixed with `domain`. A table entry
  `E_{uv}(0,1)` / `E_{uv}(x_u,x_v)` is read as one atomic, unconstrained symbol per cell only for a subscripted name whose
  arguments are all integers or listed variables (and that is not itself a listed variable); other multi-argument forms are
  `finite_table_unreadable`; every such reading is listed in the result. Tests: `test_finite_enumeration.py`,
  `test_finite_domains_tools.py`.
- Inequalities (`inequality_check.py`, `Engine.check_inequality`, tool `check_inequality` in the group `identity` (not the core:
  the prompt grows only by a few words of the router line), card `inequality`, `POST /v1/compute/inequality`,
  `inequality_tools.py`): it is a separate tool, not a mode of `check_identity`, because its input (one relation and a
  domain), its outcomes and its card differ and a mode would put fields in the equation tool's schema that mean nothing
  for an equation. One relation `<`, `\le`, `>`, `\ge` or `\neq` (a chain or an `=` is `parse_error`); every symbol is
  real. **The domain is the user's**: an interval per variable (`domain`: numeric bounds, open or closed, an end left out
  is unbounded; a bound that is not a number is `inequality_domain_unreadable`) or a stated sign (`real`, `positive`,
  `negative`, `nonnegative`, `nonpositive`, intersected with the interval when both are given); a symbol covered by
  neither is `not_verified` with the typed code `inequality_domain_missing` naming it, never a default; `integer`,
  `rational`, `nonzero` and matrices are `unsupported`, at most four variables. Outcomes (`verdict` of an `ok` result): `proved`
  only with a symbolic proof whose `method` the result names: `real_roots` (one variable, rational difference: exact
  real-root isolation of numerator and denominator, an exact sign check at a rational point of every interval between
  the roots, a pole inside the domain stops it), `monotone_pieces` (one variable, rational functions, `log` and `atan` of
  rational functions with a positive-on-the-domain `log` argument: the roots of the derivative cut the domain into
  strictly monotone pieces, the sign follows from the exact values at the roots and the SymPy limits at the ends, each
  limit compared with a numerical evaluation near the end; `\log x \le x - 1` for `x > 0` is proved this way),
  `sum_of_squares` (a polynomial of degree at most 2 on all of R^n: `z^T G z` with an exact rational Gram matrix that is positive
  semidefinite, strictly positive when no null vector has a nonzero first entry, the identity checked by expansion),
  `positive_coefficients` (the box mapped onto positive symbols, a ratio of polynomials with coefficients of one sign) and
  `sympy_assumptions` (SymPy proves the sign after that map). On the mapped orthant, when the denominator has coefficients of one sign and the numerator does not, three exact
  certificates are tried on the numerator (`_orthant_certificate`, `_cone_certificate`; at most `CERT_SECONDS`, 4 s, or `CERT_SHARE` (40%) of the call's time limit when that is longer; a search the clock ends only loses the proof): `polya`
  (multiply by `(u_1 + ... + u_n)^N`, N at most 12, homogenising a mixed-degree form with an extra variable first, until every
  coefficient is nonnegative; integer arithmetic), `amgm_circuits` (the form is nonnegative monomials plus terms
  `m_1 + ... + m_k - k m` with k = 2 or 3 and the mean of the exponents of the `m_i` equal to the exponent of `m`; a float LP
  from SciPy only proposes the support, the weights are then solved exactly over the rationals, must be nonnegative and
  re-expand to the form) and, for a non-strict claim only, `ordered_cones` (the orthant is covered by the n! closed cones
  `u_(1) <= ... <= u_(n)`, each the image of the open orthant under `u_(k) = v_1 + ... + v_k`, and the polynomial in `v` must
  be certified on every cone by coefficients, Polya or circuits; at most 4 variables). A strict claim is certified only on
  the open orthant and only if some monomial keeps a positive coefficient (the leftover of a circuit certificate is zero
  exactly when the form vanishes at `u = (1, ..., 1)`), so `x^3 + y^3 + z^3 > 3xyz` is not proved. A form with a zero on a
  face of the orthant defeats Polya; the QA 164 inequality `(x-r)(x-s)(x-t)/(x+r+s+t)^3 >= -1/27` (x, r, s, t >= 0, equality
  at x = 0, r = s = t and at r = s = 0, t = 2x) is proved by `ordered_cones` (and its closed faces by the same methods).
  Sum of squares (`sos_certificate.py`, method `sum_of_squares`, no new dependency): a polynomial of total degree <= 8 in
  <= 4 variables on a box or half-lines (`x = a + s^2`, `b - s^2`; a two-sided interval keeps a multiplier `(x-a)(b-x)`):
  Gram matrices are PROPOSED by alternating projections in numpy (basis cut by the Newton polytope, null vectors of a
  boundary optimum imposed as exact equations), rounded onto the exact affine solution space and accepted only after an exact
  rational `L D L^T` with `D >= 0` and an exact expansion of `sum d_k (l_k . z)^2 g` against the polynomial; a proposal that
  fails is discarded (status unchanged). A strict claim needs a positive definite block with the constant monomial. Motzkin
  is nonnegative but not SOS: no certificate. `A \iff B` (two inequalities, `_check_equivalence`): decided only when the
  denominators of both differences and the numerator/denominator of `h_A/h_B` each have one strict sign on the domain
  (exact, via `_prove`) and strictness agrees; refuted by an exact rational point where exactly one holds; else
  `not_verified` (sampling never decides it). An applied unknown function (`E_{ij}(\alpha,\beta)`, `f(x)`, detected by
  `claims.applied_function_notation`) is `unsupported` with `inequality_unknown_function`.
  Wrong twins (a coefficient nudged by 1e-6, `-4xyz`, a stronger constant) are in `test_inequality_check.py`. A closed end is checked separately by exact substitution (a
  strict inequality fails on a boundary where the difference is 0; an undefined value there stops the proof) and an open
  end is never in the domain. `counterexample` is an exact rational point inside the domain (never on an open boundary)
  where the difference is negative at 60 and 120 digits with a stable value above the noise floor, or exactly zero
  against a strict inequality (`kind: "equal"`); a pole or a non-real value (`log` of a negative number) is skipped and
  counted (`points_skipped`), never reported; a strict inequality that fails only at an irrational point is
  `not_verified` and says so. `numerically_supported` is worded "No violation found; evidence, not proof." after a
  dense sample (a grid, points approaching each end from inside, large magnitudes up to 10^60, the points beside the
  critical points of the difference found numerically). The sampler also runs after a proof as an independent cross-check:
  a proof and a counterexample together is `not_verified`, and a sampler the clock cut short is `not_verified`
  with `incomplete` (V-017), never support. The card shows the domain with where each interval came from, the method or the
  point or the sample size; nothing is numbered, there is no result id and no `known_latex` (the inequality is the user's
  statement: only the counterexample's exact values are repeatable). The claim checker on the model's prose is unchanged:
  inequalities there stay unchecked. Not covered: integer or discrete domains, bounds in symbols (a parameter gets its own
  interval), several variables mixing the whole line with other intervals (sampled only), exponentials and roots in a
  proof (sampled only), and a failure at an irrational point as a witness. Wrong twins: `test_inequality_check.py`.
- Equation steps (`equation_step.py`, `Engine.check_equation_step`, tool `check_equation_step` in the group `identity`, card
  `equation_step`, `POST /v1/compute/equation-step`, `equation_step_tools.py`, `docs/equation-steps.md`): do the user's two
  equations have the same SOLUTION SETS on the user's domain, and which way does the step fail? It compares equations, not
  expressions (`check_identity` never judges a relation between equations). Verdicts (closed): `equivalent`, `forward_only`
  (squaring: extras may appear), `backward_only` (dividing by something that can vanish: a solution was lost), `neither`,
  `conditional` (one declared parameter; cases listed), `domain_missing`, `not_verified`, `unsupported`; reason categories
  are a closed list (`squared_both_sides`, `divided_by_possibly_zero`, `multiplied_by_possibly_zero`, `cancelled_common_factor`,
  `domain_changed`, `branch_restriction`, `noninvertible_substitution`, `multiplicity_changed`, `parameter_degenerate`, `other`).
  **Exact routes only, never sampling** (solution sets have measure zero): irreducible factors over the rationals, exact
  real-root isolation with rational interval arithmetic, exact squaring of one square root with the recorded conditions
  `u >= 0` and `A B <= 0`, positive arguments for logarithms, exact cells for one parameter. A zero of a denominator is never a
  solution, even when it cancels. **The domain is the user's** (`real`, `complex` or an interval; none is `domain_missing`,
  never defaulted) and a parameter must be declared. **Disclosure is enforced in the engine**: the lost or extra solution VALUE
  (`witness`) is computed and confirmed by substitution into both equations but returned, shown on the card and given to the
  model only with `show_witness`, which the model sets only if the user asked to see it; the offending factor is named only
  if it is literally part of the user's own equations. Multiplicity counts only with `multiplicity`. Evidence kind
  `symbolic_zero` only for `equivalent`/`forward_only`/`backward_only`/`neither`; nothing is numbered or referenceable. Periodic
  and transcendental equations, several roots, a complex domain with a root or logarithm, several parameters and a change of
  unknown are `not_verified`/`unsupported` with the reason; a clock cut or size cap is `not_verified` (`incomplete`), never
  equivalent. Tests: `test_equation_step.py` (hand-derived, wrong twins, a Hypothesis property on dropping a factor),
  `test_check_equation_step_tool.py`, three `equation-step-*` evaluation cases.
- Dimensional analysis (`pi_groups.py`) reasons about dimensions only: a group is shown only if rebuilt and found
  dimensionless; a mismatch proves an equation wrong as written, a match proves nothing more; the missing-quantity
  report is "the unknown's dimension is not a product of powers of the knowns'", not a claim about the physics.
  `dimensional_analysis` takes coherent SI only; `check_units` (and `check_formula` through it) also reads the closed table of
  `unit_conversion.py` (eV, cm, erg, gauss, ...), converting only to SI dimensions, so `read_unit("cm")` stays refused. `convert_units`
  (`unit_conversion.py`, group `units`) converts with exact table factors and shows a number only if a rebuild from each unit's
  definition agrees at 60 digits; natural units (`hbar`, `c`, `k_B`, Gaussian or Heaviside-Lorentz) and absolute-versus-difference
  for degC/degF are the USER's choice with no default (refused until stated), an unknown unit is refused with close names, and a
  conversion through eps0 says it uses the measured CODATA value. `check_formula` (`formula_check.py`) composes `check_units` with the
  verified `limit` tool on stated limiting cases (a non-constant expected form is compared by the limit of
  `(formula - expected)/(expected - e0)`, which must be 0); it names the failing case, a case the limit tool cannot decide is
  never a pass, and it only ever says "consistent with the stated units and limits", never "correct". `four_vectors`
  (`four_vectors.py`, group `relativity`) is 3-D special relativity with c = 1 and the signature (`+---` / `-+++`) chosen by the user:
  general boost, composition with the Wigner-Thomas rotation read from the matrix product (never collinear addition), products,
  invariant mass, Mandelstam s, t, u (momentum conservation checked first), two-body decay and fixed-target thresholds; wrong
  twins in `test_four_vectors.py`. See `docs/units-and-limits.md` and `docs/relativity-4vectors.md`.
  `check_units` takes `unknown` (at most 4 names, no entry in `quantities`) to find a unit: `dimension_solver.py`
  treats a dimension as an exponent vector affine in the unknowns' vectors (products and rational powers are linear),
  every sum, function argument and the two sides give linear equations solved exactly over the rationals, and the
  outcome is `determined` (one dimension each), `inconsistent` (the first condition that breaks it is named) or
  `underdetermined` (which names stay free: nothing is guessed). An unknown under a symbolic power or in an exponent is
  `unsupported`. The solver only proposes: the dimensions are shown only if `dimensions.dimension_of`, which shares no code
  with it, accepts both sides with them put in (else `not_verified`; its test injects an exponent off by one). A symbol
  with neither a unit nor a place in `unknown` is refused, never assumed; an undeclared `x_dot`/`x_ddot` is read as
  `dim(x)/s`, `dim(x)/s^2` (listed on the card) and a declared unit wins. The result is worded "given these inputs", and a
  unit the user did not state (`unit_statements.py`: one sentence of a user message must tie the name directly to a kind
  word or a unit reading to the same dimension, e.g. `mass m`, `m in kg`; a name and a unit letter merely in one sentence
  do not count) is labelled "assumed by the assistant" on the card and in the tool text. The label errs towards "assumed"
  and never changes the computation. `{"name": X, "unit": null}` with no kind is repaired to `unknown: [X]`
  (`arguments._unit_null_is_unknown`, shown as a normalization), and a kind outside the table is refused with the typed
  code `unknown_quantity_kind` (its text names both ways out: a unit, or `unknown`). A derived dimension gets no equation number.
  An entry of `unknown` written as a power or in LaTeX (`\sigma^2`, `sigma**2`, `\sigma`) is the name (`sigma`,
  `pi_groups.unknown_name`, a note says so; the equation is read as written). Only `check_units` reads moments of the
  names it was given (`parse_latex(moment_notation=True)`): `\mathbb{E}[X]`, a plain `E[X]` and `SD`/`std` (read as
  `\sqrt{\operatorname{Var}}`) have dim(X), `\operatorname{Var}(X)` dim(X)^2, `\operatorname{Cov}(X, Y)` dim(X) dim(Y),
  in both `dimension_of` and the solver, written separately (a test injects Var read as dim(X)).
- Derivatives (`differentiate.py`) are verified by an independent numerical derivative, one order at a
  time, and along the imaginary direction too for variables not declared real. A derivative with no
  complex derivative (`|z|`, `re`, `im`, conjugate) is `unsupported`, never a formula. Do not add a
  symbolic fallback or weaken `check_derivative` (its tests include a deliberately wrong candidate).
  Real and imaginary parts (`complex_parts.py`): the parsers build `re`/`im`/`conjugate` unevaluated and `resolve`
  evaluates them (SymPy's own rules) once the input is read, before any operation: with every symbol inside declared
  real they become explicit real expressions (`Re((1+2i)(x+iy)^2)` = `x^2 - 4xy - y^2`), so their derivatives are
  ordinary verified partial derivatives; a symbol that may be complex keeps `re(u)`, and its derivative stays
  `unsupported` (never assume a variable real). The rewrite is compared with the written form at sample points
  (`check_rewrite`: `evalf` of the written part, never `as_real_imag`; wrong twins of Im in `test_complex_parts.py`),
  refused when it disagrees, and reported as a `complex_parts` normalization on differentiate, simplify, solve and
  check_identity. Do not let an unevaluated part leave the parser.
  `differentiate` is a *partial* derivative: by `t` of an expression with velocities (`x_dot`, `x_ddot`) it is `unsupported`
  (it used to answer a verified 0) and points to `time_derivative` (`time_derivative.py`, mechanics group): the total
  derivative along a motion (chain rule over coordinates, velocities, time), shown only if a central difference of the
  *input* along random polynomial motions agrees to 1e-12 (`check_total_derivative`; a 1e-9 error is rejected). With a
  Lagrangian it is also evaluated on the equations of motion (`derive`, confirmed by `check_equations`) and a zero is
  decided as for a constant of motion; "zero on the equations of motion of this Lagrangian" is the only wording, the
  nonzero formula is quoted (never `known_latex`), and accelerations in the input are `unsupported`.
  Handles (issue #149): `time_derivative` is in `refs.REFERENCEABLE_TOOLS`, so a verified total derivative has an
  `@rN` and, as a tool card's single result, an equation number **whatever its length** (`number_for(any_length=True)`;
  the 500-character limit stays for the model's prose and the user's formulas, and list rows). The id names
  `result_latex`, the derivative before any equations of motion are used, with inherited restrictions and unverified
  inputs carried as for every tool. The conclusion on the equations of motion (`zero_on_motion`, `on_motion_latex`) gets
  **no handle** and a plain `0` is never registered (it would drop the system); the tool text says so
  (`TOTAL_DERIVATIVE_HANDLE_NOTE`) and a nonzero on-motion formula stays `quoted_latex`. Above `LONG_RESULT` the text
  points to the result id instead of "not repeated here". Receiving tools keep their input limits: an over-limit handle
  is refused there. A card equation `@eN` with no result id is substituted but carries `NO_ID_SUFFIX` provenance (no
  verification or restrictions carried over), like a list row. Tests: `test_total_derivative_handles.py`.
  Step and matrix results (issue #133, part 1): `substitute`, `rewrite_part` and `matrix_calculus` keep their tool result
  under `card.data["result"]`, and the numbering used to read only the top-level `result_latex`, so a successful step was
  never numbered although `step` is in `SINGLE_RESULT`. `card_equations.result_formula(card.type, data)` is the one reader
  (used by `number_blocks`, `number_stored`, `build_table`, `ResultStore.register`, the `turn_context` rebuild and the
  label guard in the loop, so a live table and one rebuilt from stored rows agree; `result_restrictions` reads
  `restrictions_latex` the same way). A step counts only if its result is `ok`; a `matrix` result only if it is
  `evaluated` and not an `equation`, `representation` or `numeric` kind: those get **no number and no handle**, because
  a number would present a Sylvester equation, a block or integral form or a numerical approximation as an evaluated
  result. An evaluated matrix result is numbered (a name) but is not in `REFERENCEABLE_TOOLS` (matrices are
  noncommutative; reuse by `@eN` carries `NO_ID_SUFFIX`). Its list rows are numbered too (`card_equations.matrix`, #166), only
  for an accepted, evaluated result of the same gate: `step:i` (the formula step i produced, keyed by the index in the card's own
  list; the engine fills it in a fixed order) and `alt:j` (an alternative convention of a derivative, separately checked and
  labelled, not the result). Not numbered: the formula a step started from, a step whose formula is a relation (the Sylvester
  equation: its `X` is defined only by the card's words), the input as read, the entries. A row whose formula is the result's
  keeps the result's number (one formula, one number); a row is a name of an intermediate formula, so `@eN` of it carries
  `unverified_inputs` as for every list row.
  Simplify chain steps (#166, `card_equations.simplify`): `step:i` of an `ok` simplify card is the equation the panel draws,
  `before = after`, numbered only when that step's own `verification.passed` (the sampler and symbolic zero test of the step, run
  by the engine, not the matcher that proposed it). The whole result keeps its number; `alternatives`, a step whose check did not
  pass and every non-`ok` card list nothing. A row is a name: `@eN` of it carries `unverified_inputs` and the result's restrictions
  do not travel with it. Other step lists (statistics, statmech: derivation text with no per-step check; vector: needs a decision
  per action; `step` and matrix: one move or already numbered) are unchanged.
  Typed references (issue #133, part 3; `agent/reference_types.py`, `equations.relation_kind`, `refs.ResultStore.resolve(args, tool)`):
  every numbered formula records a kind read off its text by one rule (`equation`: a top-level `=`; `expression`: no
  relation; `None`: undecided, for another relation sign, a multi-row environment or unbalanced brackets, and for an
  equation stored without one). `FIELD_POLICY` says per (tool, formula field) whether the tool takes only an expression
  (`simplify`, `differentiate`, `series`, `integrate`, `distribution`, `time_derivative.latex`, `find_identities`, `sums`,
  `expectation`, `creative_telescoping`, `approximation`, `substitute`, `rewrite_part`, `variation.integrand`, `tensor_canonicalize.expression`, and the `lagrangian` field of `time_derivative`,
  `expand_motion`, `perturbation_solve` and `integrate_motion`, which refuse even `L = ...`), requires an
  equation (`solve_polynomial`, `isolate_variable`, `check_identity`, `check_units`) or is unclassified with a stated reason
  (`matrix_calculus` and `vector_calculus`, whose other actions read relations; the `lagrangian`/`hamiltonian` fields of
  `analyze_lagrangian`, `search_invariants` and `find_conserved_quantities`, which read off a leading `L =` / `H =`). An entry exists only where the
  real tool was shown to refuse (or require) a relation (`test_reference_types.py` runs every one). `@eN` of a kind the
  field cannot take is refused with a typed diagnostic (`InputCode.EQUATION_REFERENCE_NOT_EXPRESSION`,
  `EXPRESSION_REFERENCE_NOT_EQUATION`; symbols hold `@eN`, never a formula; only the code is logged) and the call is not
  run; which side of an equation to use is never decided by Minerva. A kind that is unknown is never refused. Add a (tool,
  field) entry only with that evidence; `test_every_tool_with_a_formula_field_is_classified_with_a_reason` fails otherwise.
  `substitute` and `rewrite_part` are in `REFERENCEABLE_TOOLS`: the id names the whole expression after the step, with
  its own and inherited restrictions. A `substitute` that holds only given the user's relations (`evidence ==
  "conditional"`) registers those premises with the id (`card_equations.premise_labels`, class `PREMISE_SUFFIX`, rebuilt
  from stored cards by `equations.unverified_inputs`): every later `@rN`/`@eN` use carries them, its formulas are quoted
  (never `known_latex`) with `refs.PREMISE_INPUT`, the note says "given, not proved", and the card shows "Holds only given
  a premise" (shared fixture `packages/ui/fixtures/input-provenance.json`). The step's own result keeps its existing
  marking (the premise is named in the tool text). Tests: `test_step_numbering.py`.
  Names of constants of motion an earlier `find_conserved_quantities` listed (`C_{1}`...: "the derivative of Equation 14
  with respect to time") are bare symbols with no dependence on the motion (`unsupported`, `no_dynamic_dependence`, never a
  retry). The SERVER inserts their verified expressions (`agent/constants.py`, `ToolContext.constants` read from the
  stored discovery cards; `time_derivative.definitions`, exact `xreplace`, no simplification) and only when each name has
  exactly one verified definition in one Lagrangian system (`ambiguous_constant`, `constant_not_verified`,
  `unsupported_definition` otherwise). The model has no argument for a definition (a test pins the schema), the card and
  the model are told which names were replaced, the derivative and every check are of the expression with them
  inserted, and `Q = 0` sent for a quantity is repaired to `Q` with the repair shown. The zero test on the motion
  evaluates at 80 digits on the sample floats taken as exact rationals (`verify.numeric_check(digits=)`, compiled once
  through mpmath): an expression of several constants has terms near 1e22 at the wide sample points that cancel exactly,
  and 53-bit samples made a true zero "not zero". The tolerance did not change; a definition wrong by 1e-6 is still
  rejected. Constants found in the same turn are not read (only stored cards).
- Radial effective potential (`effective_potential.py`, tool `effective_potential` in the group `reduction`, card
  `effective_potential`, issue #207, `docs/effective-potential.md`): the metric, the cyclic coordinates (the energy-like one
  first), the radial coordinate, the fixed plane and **the normalisation `g(v, v) = kappa`, which is the user's number: a
  required argument with no default**, give `r_dot^2 + V_eff(r) = alpha p_1^2`. A plane is refused unless the acceleration of
  each fixed coordinate at its value is computed to be a symbolic and a numerical zero (`equatorial_not_consistent`,
  `consistency_undecided`; typed code `restriction_not_consistent`), never assumed. The restricted Lagrangian goes through
  `routh.reduce` (its own verification); `V_eff` comes from `g(v, v) = 2(R - sum p dR/dp)` and is shown only if two numerical legs
  that use the full Lagrangian only pass: the equation on `g(v, v) = kappa` at 1e-15, and `r_ddot = -V_eff'/2` of the full
  geodesic equations. The symbolic leg is reported apart; "proved" needs it and the symbolic plane check. Momenta keep their
  names (`E = -p_t` is the user's `substitute`); restrictions are about coordinates, never singularities; the radial equation is
  the single result (`@rN`), `veff` and `held:<c>` are rows. Wrong twins (a dropped `1 - 2M/r`, a sign, 1e-6) are in the tests.
- Algebraic numbers (`algebraic.py`, operation `algebraic`, tool `minimal_polynomial` in the group `algebraic`, card `algebraic`):
  the minimal polynomial over the rationals of an exact number with no free symbol (integers, fractions, radicals, sums and
  products of those, `\cos`/`\sin`/`\tan` of a rational multiple of pi), and the expanded `prod (x - a_k)` with each coefficient
  classified (integer, rational, irrational). It is a new tool and not an action of `solve_polynomial` because that tool's field is
  an equation (`FIELD_POLICY` `equation_required`) and takes a polynomial, while this one takes a number (`expression_only`); its
  card is a single result numbered through `result_latex` (the polynomial, or a product whose coefficients are all rational; one with
  an irrational coefficient has no number). `sympy.minimal_polynomial` only proposes. A polynomial is shown only if it vanishes at the
  number evaluated by mpmath from the parsed tree at 60 and at 120 digits (relative `1e-40` / `1e-100`, `NOISE`), is irreducible by
  `sympy.factor_list` and primitive with a positive leading coefficient, and `minimal_polynomial(compose=False)` does not differ (when
  it cannot run the leg says `not_run`, never agreement); a product's coefficients are compared with the elementary symmetric
  functions of the numbers computed numerically, so a wrong expansion cannot agree. The vanishing is numerical evidence: no exact zero
  test is run (`symbolic_zero` stays None) and nothing is called proved. A number that is not of the supported kind (a symbol, a decimal,
  `pi` outside a trig argument, `\cos 1`, `e`, a logarithm) is `unsupported` with a reason, never a guess; a degree above 48, radicals that
  may span a field above degree 32, an angle denominator above 360, more than 8 distinct radicals or 12 numbers are `resource_limit`.
  "No polynomial of degree n with rational coefficients has these n numbers as roots" is said only when they are distinct (separated
  at 120 digits). The group has its own rule block; the tool is `MATRIX_SAFE` (a name is a symbol, which the engine refuses).
  Wrong twins (a coefficient off by one or by 1e-70, a reducible multiple, a non-primitive scaling, the polynomial of `cos(pi/10)` for
  `cos(pi/20)`, a wrongly expanded coefficient) are in `packages/engine/tests/test_algebraic.py`.
- Finite groups (`groups/`, operation `groups`, tool `group_theory` in the group `groups`, card `group`, `Engine.groups`, `docs/capabilities.md`
  "Finite groups"): one tool with an `action` (`describe`, `subgroup`, `cayley_table`, `cayley_graph`, `homomorphism`, `action`, `sylow`,
  `order`). Groups of order at most 720 are read by a closed parser (`S_n` and `A_n` for n up to 6, `D_n`, `C_n`/`Z_n`/`Z/nZ`, `Q8`,
  `V4`, direct products, permutation generators on at most 8 points; never `eval`, never guessed) and kept as a permutation group
  with a multiplication table. **The product convention is fixed and stated on every card: `ab` is first a, then b, the same as
  SymPy's `p*q`.** `D_n` is the symmetry group of the n-gon, of order 2n; "D8 of order 8" is accepted only when the user says the
  order, and a contradicting order is a `parse_error`. **Every structural claim is recomputed by a second route that shares no
  code with the first** (`groups/checks.py`: SymPy's `Permutation` products against the table, classes, centre, derived
  subgroup, solvability and Sylow counts against SymPy's group algorithms, closedness and Lagrange for every subgroup, the
  count of cyclic subgroups from element orders, the completeness of the subgroup list by pairs, a brute-force orbit count for
  every Burnside number, an isomorphism or homomorphism checked on every pair); one disagreement makes the whole result
  `not_verified` with the failing checks listed and no section shown. Do not let a check reuse the computation it checks, and
  keep `build.compose`, `actions._burnside_sum` and the class code patchable: their wrong twins in `packages/engine/tests/test_groups.py`
  (reversed product convention, Burnside off by |G|, a damaged class) must stay `not_verified`. Wording is "checked by
  exhaustive computation", never "proved"; nothing is proved about other groups. Caps: order 720, subgroup enumeration up to
  order 120 (a larger group says so and lists classes and normal subgroups only, as joins of whole conjugacy classes), Cayley
  table 24, graph 48. A group is **named** only when a library candidate (cyclic, abelian by its invariants, metacyclic,
  dicyclic, `S_n`, `A_n`, `SL(2,3)`, products with a cyclic group) has a verified explicit isomorphism with it; otherwise the
  card says "order k, not identified" and never guesses. A map is the user's (`sign`, `x mod k`, `projection i`, or images of a
  generating set): it is never invented, an inconsistent one is refused with the failing pair (Z6 to Z4 by `x mod 4`:
  4 does not divide 6), and kernel, image and the first isomorphism theorem are shown only for a verified homomorphism, on the real
  cosets. Two groups that differ in an invariant (element orders, exponent, centre, class sizes) are "not isomorphic" and the
  invariant is shown; the same invariants agreeing is never taken for isomorphism: an explicit isomorphism is searched and checked,
  and a search that does not finish is `not_verified`. The `order` action separates what was **derived** (Sylow counts, groups of
  order p, p^2, pq with the theorem applied at each step, shown as steps) from what was **looked up** (the number of groups of
  order n, OEIS A000001, tested against a brute-force enumeration of multiplication tables for n = 4, 6 and 8): each step says which.
  Burnside counts for necklaces and the faces, vertices and edges of a cube are confirmed by listing all k^m colourings when
  k^m is at most 200000, else labelled unconfirmed. The tool is not referenceable (no `@rN`), nothing on the card is numbered
  (`EXCLUDED_WITH_REASON["group"]`), the evidence class is `numeric`, and handbook entries `groups.*` in
  `methods_groups.yaml` are `stated`. Wrong twins: `packages/engine/tests/test_groups.py`, `services/api/tests/test_group_tool.py`.
- Character tables (`groups/characters.py`, actions `character_table` and `decompose` of `group_theory`): classes, exact irreducible
  characters (cyclotomic values), degrees and Frobenius-Schur indicators for at most 40 classes (`resource_limit` above). The Burnside-Dixon
  eigenproblem only proposes; a table is shown only if exact row and column orthogonality, the regular character, the linear-character
  count (SymPy's derived subgroup) and the indicators (a direct count of `g^2 = e`) agree. `decompose` of a permutation character or of
  the user's values must give non-negative integers, else "not a character". Wrong twins: `test_group_characters.py`. `docs/lie-algebras.md`.
- Lie algebra irreps (`lie.py`, operation and tool `lie_algebra`, in the group `groups`, generic `field_tool` card): su(N) (N <= 6),
  so(5..11), sp(4..10), irreps named by dimension, Dynkin labels or spin, no default and no guess among ambiguous dimensions. Weyl
  dimension, Casimir and Klimyk only propose; a result needs Freudenthal's weight multiset (exact convolution against the constituents'),
  the Weyl character formula at random points, the index sum rule and the Casimir read from the weights. Normalisation is stated on the card.
  Wrong twins (a multiplicity, a Casimir off by 2): `test_lie_algebra.py`. No branching rules.
- Spin multiplets (`spin_multiplets.py`, tool `spin_multiplets`, group `groups`): distinguishable spins, sites as sums of species or
  given weight counts; `n_J = N(J) - N(J+1)` is shown only if repeated Clebsch-Gordan coupling, the dimension and `Tr J_z^2` agree.
  Exchange symmetry is refused. Wrong twins: `test_spin_multiplets.py`.
- Finite probability (`finite_probability.py`, tool in group `statistics`): Bayes tables, random pairing, fixed points, enumeration
  of independent draws. Exact fractions recomputed by a second route. Priors are normalised only with `normalise`, replacement has
  no default, events are read by the strict parser. Wrong twins: `test_finite_probability.py`.
- Simultaneous conditions (`solve_conditions.py`, tool in group `algebraic`): polynomial or rational equations, up to 5 unknowns.
  SymPy only proposes; every solution is substituted back, and "all solutions" is said only when a separate count establishes it,
  otherwise "these solutions were verified; others may exist". Do not loosen either. With infinitely many solutions every
  choice of one irreducible factor per equation is solved (a family is never dropped by cancelling a factor), and a family
  states where a denominator of the equations vanishes. Wrong twins: `test_solve_conditions.py`.
- Galois groups (`galois.py`, operation `galois`, tool `galois_group` in the group `algebraic`, card `galois`): the group
  over Q of one polynomial of degree at most 5 (rational coefficients, at most 12 digits), as permutations of its roots
  numbered r_1..r_n in a fixed order (real roots first, by value). The polynomial is scaled to a monic integer one
  (`y = a x`); every labelled transitive subgroup H of S_n gets an invariant (the H-orbit of the smallest monomial whose
  stabiliser in S_n is exactly H) and its resolvent, whose coefficients are computed from the roots at two precisions and
  rounded to integers (a disagreement above `ROUND_TOL` is `not_verified`); a resolvent with a repeated root is redone
  after a Tschirnhaus transformation from the fixed list `TSCHIRNHAUS`, never skipped. G is inside H exactly when the
  invariant's value at the roots is an integer root of the resolvent; the group shown is the intersection of the
  passing subgroups, only if that intersection is one of them, the discriminant criterion agrees and SymPy's
  `galois_group` (a second algorithm) does not differ. It is numerical evidence (`symbolic_zero` None), worded so; nothing
  is numbered and there is no `@rN` (`EXCLUDED_WITH_REASON`). A permutation the user names (`permutation`, cycle notation
  on the root numbers, read by `parse_permutation`, which refuses anything else) is checked on the roots: in the group or
  not, and what it does to the group's invariant and to the square root of the discriminant. A reducible polynomial is
  `unsupported` with each factor's group; degree 6 or more is `unsupported`. Wrong twins (a wrong second algorithm, a
  damaged resolvent) are in `packages/engine/tests/test_galois.py`. The model never names a group or a solvability
  verdict without the tool. Handbook: `methods_galois.yaml` (stated entries).
  Three optional views (`view` of `GaloisArgs`, `Engine.galois`, `galois_views.py`; the model sets one ONLY when the user asks
  about that topic, the default `group` is unchanged, the card has no buttons) add to the same report, all numerical evidence,
  nothing numbered, no `@rN`. `correspondence`: every subgroup H of G (up to conjugacy, at most 20 rows, with class size,
  index, normality, generators and the inclusion edges) with a primitive element theta_H of its fixed field, a polynomial in the
  numbered roots whose stabiliser in G is exactly H (the discriminant root, orbit sums, weighted power sums, then generic
  weighted polynomials, all deterministic), and its minimal polynomial over Q: the product over coset representatives,
  rounded to integers at two precisions on the scaled roots and then unscaled, shown only if its degree is the index, it
  vanishes at every conjugate, is squarefree and irreducible (factored for index at most 12, otherwise by the transitive
  orbit and said so); otherwise the row is `not_verified` with no polynomial, and an index above 24 is `not_computed` (theta and
  its value stay). Pin: x^3+3x+1, H = A3 gives (r1-r2)(r1-r3)(r2-r3), X^2+135. `frobenius`: about 300 primes not dividing the
  discriminant or leading coefficient, factored modulo p and tallied by cycle shape against the group's shares (Dedekind: a
  pattern that no element of G has makes the whole result `not_verified`, no group shown; Chebotarev is statistical and the
  largest deviation is a measurement, never a bound); ramified primes are skipped and listed. `radicals`: for a solvable
  group the composition-series tower with Lagrange resolvents from the numbered roots (zeta_p, l_k^p), and for degrees 2 to 4
  explicit root formulas built stage by stage (quadratic formula; Cardano with the branch chosen numerically; quartic through
  the cubic resolvent) whose integers are recovered by rounding at two precisions; a formula is shown only if every stage
  evaluates to the numbered root at 60 and 120 digits (`verify_formulas`, branches stated, a fully written-out form only if it
  reads back), "checked numerically", never proved. A solvable quintic (C5, D5, F20) gets the tower and numerical l_k^5 but no
  formula and says why; A5 and S5 get an explanation that no radical formula exists. Wrong twins (a damaged minimal
  polynomial, a group that is too small for the Frobenius patterns, a wrong radical branch) are in
  `packages/engine/tests/test_galois_views.py`.
- Certified point enclosures (`certified.py`, python-flint / Arb, evidence class `certified_enclosure`, phase 1): a SymPy tree
  of a closed whitelist (exact rationals, `+ - * /`, integer and rational powers, `sqrt exp log sin cos tan atan sinh cosh tanh
  gamma erf pi E I`; decimals are the rational they spell, never a float) is lowered to an Arb ball at an EXACT point, precision
  doubling from 64 to 4096 bits. The evidence says "certified at these points: lhs - rhs in [mid +/- rad]": scope is always `point`
  (no box, domain or integral), it is certified only when the ball EXCLUDES 0, a ball containing 0 is `inconclusive` (never
  "equal"), and it never maps to `proved` or `symbolic_zero`. A cut or pole in the ball (`log`/`sqrt`/non-integer power of a ball that
  may touch the non-positive real axis, `atan` on its cuts, `tan`/`gamma` poles) is refused, anything outside the whitelist (`Abs`,
  `sign`, `Piecewise`, `floor`, `Heaviside`, user functions) is `unsupported_function`, a precision cap is `not_verified`, the clock
  is `resource_limit`, and an import failure is `unsupported` / `certified_backend_missing` (no mpmath fallback). It is wired to witness
  confirmation only (`counterexample.find_counterexample`, so `check_identity` and `check_inequality` witnesses carry `certified`):
  evidence only, no verdict changes, with ONE exception: before `check_identity` returns `numerically_equal` it tries an Arb enclosure of lhs - rhs (the constant itself, or up to 3 exact rational points) and a ball that excludes 0 makes the verdict `not_identity` with that point and the evidence (V-019: `\\sin(\\pi) = 10^{-300}`; it can only refute, never produce equal or proved); where Arb and mpmath disagree it is recorded (`backend_disagreement`, `SearchResult.backend_disagreements`)
  and the existing safe verdict stays. `flint.ctx.prec` is process-global: always set through `certified._precision` (restored in a
  `finally`). **SymPy's integer backend must stay `python`** (`SYMPY_GROUND_TYPES`, set in the engine and API package inits, the sandbox
  context, the root conftest, `scripts/bench_invariants.py`, the API Dockerfile and the Helm chart; a test checks every script): with python-flint installed SymPy would switch to `flint` and
  change factor/solve/poly paths and every baseline. The prompt wording is "certified at this point", never a proof over a domain;
  `EvidenceMatch.rule` has the matching `certified_enclosure` (no claim syntax is linked to it yet). Licences: `docs/licensing.md`.
- Special functions in `complex_plane` (`complex_plane/special.py`, `Builder(special_functions=True)`, off everywhere else): `zeta(s)`, Hurwitz `zeta(s, a)`, `dirichlet_eta`, `polylog`, `digamma`, `airyai`, `airybi`, `lambertw`. In LaTeX `\operatorname{zeta}(z)` is the function and `\zeta(z)` only when `\zeta` is not also used plainly in the formula (as for `\delta(`); otherwise it is the Greek letter. The picture grid uses numpy/scipy inside a stated domain and otherwise mpmath, capped; a grid that cannot finish is `resource_limit`, never partial. Non-trivial zeta zeros are located by a root finder and labelled "located numerically", never listed from a table; multivalued specials are drawn on the principal branch and refused for contours and residues. Action `value` is `ok` only when mpmath at 30 and 60 digits agree, refuses poles, branch points and cuts, and is never numbered. `evaluate_numeric` (evaluate, root) also reads `digamma` and `zeta` of real arguments up to 200 in size, checked with SciPy against mpmath. Elsewhere a special function applied to arguments (`\zeta(z)` with `\zeta` never used plainly, `\operatorname{zeta}(z)`, text `zeta(s)`, `polylog(s, z)`) is refused with `InputCode.SPECIAL_FUNCTION_NOT_READ_HERE` naming `complex_plane`, never read as the letter times its argument. The workbench sends a point typed as a plain literal as its digit texts `[re, im]` (a JavaScript number keeps about 17 digits). Tests: `test_complex_special.py`.
- Linear PDEs (`pde/`, operation and endpoint `pde`, chat tool `pde` in the group `green`, `docs/pde.md`): Green's functions of
  the heat, wave and Laplace equations (free space in 1-3D, images on a half-space, the Kelvin image on a disc or ball,
  truncated eigenfunction series on an interval or rectangle), separation of variables and linear first-order
  characteristics. The equation, dimension, domain, boundary condition, sign convention, wave operator and every number
  are the USER's with no default (a missing one is a typed refusal). A proposal is shown only if checks on the user's
  data pass (residual off the source, flux or mass, boundary, causality, reciprocity, a Fourier/ODE leg for the wave
  kernel, quadrature projections, an ODE along each characteristic); "checked numerically", never proved, and series
  errors are measurements. Wrong twins (a sign, a missing 1/(4 pi), the wrong image sign, 1e-6) must stay `not_verified`.
  Nonlinear equations, variable coefficients, systems and other domains are refused. `green_function` `kind=eigen_expansion`
  (`ode/green_eigen.py`) gives the Sturm-Liouville eigenfunction series of G (constant or Euler coefficients, numbers only;
  the weight and number of terms are the user's; a Robin root is numerical; a zero mode is refused with its solvability
  condition), shown only if the eigenpairs, orthonormality, the truncated series against the closed-form G and each b_n
  agree with independent quadrature (the error against N is a measurement). Wrong twins in `test_green_eigen.py`.
- Laurent series in an annulus (`complex_plane/laurent.py`, action `laurent` of `complex_plane`, `docs/complex-plane.md`): the
  centre, annulus (`oo` allowed for the outer radius) and powers are the user's; a singular point inside the annulus and a
  branch cut across it are refused. SymPy (partial fractions, series about the centre or infinity; never `sympy.series` for
  a general annulus) only proposes; a coefficient is shown only if circle integrals at two radii and two precisions, the
  reconstruction at sample points and a_{-1} = the residues inside r_inner agree, else the verified numbers are labelled
  numerical. "Checked numerically", never proved. Wrong twins (the other regions' coefficients) in `test_laurent.py`.
- Series (`series.py`) are Taylor polynomials about a finite real point, shown only if two checks that do not
  use `sympy.series` both pass: the coefficients against a Cauchy-integral estimate (trapezoid on circles,
  trusted only where the estimates at r and r/2 agree, tolerance per coefficient) and the h^(N+1) decay of the
  remainder. Poles, branch points, logarithms and `|x|` are `unsupported`; there are no Laurent, Puiseux or
  asymptotic fallbacks. The error table is a measurement, never a bound. Do not loosen `check_series` (its
  tests include wrong candidates that differ by 1e-9).
- Integral transforms (`integral_transform.py`, tool `integral_transform` in the group `transforms`, card `integral_transform`,
  `POST /v1/compute/integral-transform`): Abel forward/inversion, Riemann-Liouville and Caputo fractional integral and
  derivative, Laplace, inverse Laplace, convolution. The order, the lower terminal and the kind (RL or Caputo) are the USER's:
  the schema has no default and a missing one is a typed refusal, never picked. SymPy proposes; a result is shown only if
  mpmath quadrature of the defining integral agrees ("checked numerically", never proved). With a `candidate` the tool
  checks the user's own result and answers agrees / disagrees / undecided plus the points of disagreement: `result_latex`
  is forced to None, so neither the model text nor the card carries the correct formula, and the rules forbid supplying a
  candidate for the user. The tool is a scalar tool (refuses declared matrices), is not referenceable (an `@rN` would drop
  order, terminal and kind), and only a verified, candidate-free closed form is numbered (SINGLE_RESULT, a name).
  `candidate` and `second` are deliberately not in `MATH_FIELDS`. Limits: Laplace at real s only; non-integrable endpoint
  singularities refused; derivatives above order 4 and symbolic orders refused.
- Motion along a curve (`curve_motion.py`, tool `curve_motion` in the group `curves`, card `curve_motion`,
  `POST /v1/compute/curve-motion`): arc_length, time_integral, time, isochrony, compare. V is per unit mass unless `mass` is given (then `V/mass` is used; `m g y` without it is refused, naming `mass`: never
  a guess). Curve, potential, metric, endpoints
  and starts are the user's and are never invented by the model; `parameter` may be omitted only when exactly one free symbol of the curve (not a coordinate, a `values` key, or a symbol of the potential or metric) can be it, and the result's notes then say "parameter read as ..." (zero or several candidates: `input_incomplete`, naming them). A curve may be a graph over a coordinate (`parameter: "x"` with `x` omitted or exactly `x`, or no parameter when exactly one coordinate is missing: the note says so); a LaTeX or Unicode parameter name (`\\theta`, `θ`) is read as the bare symbol (`theta`) with the coordinates, assumption and value keys. A start where `g(q', q') = 0` (the cycloid's cusp) is decided by the limit of the tangential force `U'/sqrt(G)` and the equation of motion starts a small offset from it; `time_integral` shows the simplified `2(V(start) - V(q))`, the checks still read the original input. A curve may have corners or pieces (`nonsmooth.py`: `|u|`, `min`, `max`, `Piecewise`, `cases`): it is timed and measured piece by piece, a jump or an uncovered interval is refused (`path_not_continuous`, `path_not_defined`), and the result states the premise that the speed is kept through a corner. Cusps and vertical ends inside the interval (a whole cycloid arch) are handled; a divergent time or length is `time_diverges` / `length_infinite`, never a number. `Piecewise` is read only by a caller that passes `allow_piecewise` (the curve of `curve_motion`, the paths of `variation`); every other operation still refuses it, because the samplers do not split at its breaks. `time_integral` is a formulation, never evaluated; a time
  is shown only if quadrature and the integrated equation of motion agree, for that curve only; isochrony is evidence on
  the sampled starts, not a proof; `compare` ranks only the listed candidates and never calls one optimal. What the user did not write (curve,
  potential, ends, values) is labelled "assumed by the assistant" (`curve_provenance`), a label and never a refusal;
  `stated_math.py` decides it for this tool and `variation` with its own small grammar (no SymPy, nothing evaluated: it
  runs in the API process), and `t^2` is not stated by `2 t^2`. Two closed readings are not assumptions: uniform gravity
  (`uniform_gravity`: the user speaks of gravity, a bead or g; mass x g x the vertical coordinate, with g the letter or their value;
  another g, power, sign, axis or force keeps the label) and the user's own curve with another parameter or as straight pieces
  through the points they listed (`reads_user_curve`, compared by floats along the curve). Ends of `compare` candidates (and a given
  `start_point`/`end_point`) must agree exactly, or within what half a unit of the last digit of each typed decimal of four or more
  digits (of a parameter value or of the typed point, per coordinate) moves them (`_rounding`, `_half_unit`, at most 1e-3 of the distance between the ends; the note says by how much they differ); a
  refusal states both points, and a lead that rounding could undo is `undecided`. Do not widen that tolerance. `start_speed`
  (the user's, along the curve; rest is the only default) enters both legs of time, compare and time_integral; isochrony refuses it.
  Friction, any other argument the tool does not have and an unused name in `values` are refused by name, never dropped. An
  isochrony end that is the lowest point only up to its last typed digit is read as that point, with a note. `compare` takes six
  candidates, and a lead below the accuracy of the two legs is `equal_within_the_check`, not a winner. An end beyond the point
  where the mass comes to rest says where that is. Only a verified
  closed-form arc length is numbered (the runner nulls `result_latex` for every other kind and keeps the text in
  `value_latex`); no handle (not referenceable). Matrix-safe (a name is a symbol).
- A user's own path in `variation` (`along.py`, `first` / `first_integrals` with `paths` and `values`): the verified
  Euler-Lagrange expressions and first integrals are evaluated along the path at 60 digits; a residual needs a second leg
  (numerical outer derivatives of the momenta) and a disagreement is no verdict. `stationary` (below 1e-35 of the terms),
  `not_stationary` (above 1e-10, or a momentum that jumps at a corner) or `undecided` between them (a rounded number in the path);
  the symbolic zero is reported apart. It judges the path given for variations that vanish at its ends, says nothing of a minimum
  and never states the right curve. With no interval, or constants without a number, a smooth path is judged at four generic choices of
  both (`_general`), "for generic values of c", and the end conditions are reported as not checked; a constraint multiplier without a
  value is never judged. A path only the other strict parser reads is read by it, with a note (`paths.parse_in_variable`). An infinite
  boundary coefficient is left out (and said) only at an end where every perturbation is fixed. An energy integral that is identically zero (a parametrised curve) is not listed, and says so.
  Where the integrand is singular at the user's bounds the Euler-Lagrange expressions behind `first_integrals` are verified on another
  interval (they do not contain the bounds); `first` and `second` never replace the bounds, only move the random path off zero.
- Variation additions (`variation`): action `first_integrals` (Beltrami energy integral and momenta of absent functions,
  each shown with its numerical check along random paths and a separate symbolic leg; "none found" never says none exists),
  and `integral_constraints` / `pointwise_constraints` (max 3 each). The constraint, its multiplier name and any prescribed
  value are the USER's; Minerva forms the augmented integrand and the equations, never solves for a multiplier or checks
  normality, and says so. A multiplier name is a Greek name without backslash (`lambda`) or one letter with a subscript.
- Limits (`limit.py`, operation `limit`, tool `limit` in its own group `limit`, card `limit`, `POST /v1/compute/limit`:
  the tutoring benchmark's asymptotic claims as s -> 0 / n -> infinity and Riemann sums): the tool takes only the
  expression (a `\lim` in it is the typed refusal `limit_in_expression`), the variable, the point (a finite real constant,
  `\infty` or `-\infty`, never a symbol; an integer variable tends only to infinity), a `direction` and an optional
  `claimed` value that only the USER states. It has its own group, not the core (the prompt budget has no room) and not an
  existing one (no group holds calculus: `differentiate`, `series` and `integrate` are core tools). SymPy (`limit`, then the
  leading term of a series) and, for a Riemann sum, the integral of the summand's limit shape
  (`lim N * prefactor * body(k = uN)` over the range of `u = k/N`) only **propose**; a candidate is shown only if the
  ORIGINAL parsed expression, evaluated with mpmath, agrees, never the route that proposed it. A finite value: at 12 scales
  (10^-2 ... 10^-24 from the point, or 10^2 ... 10^24 out) the worst error over a fixed window of 24 golden-ratio points
  (so `sin(pi/x)` cannot agree on round points `10^-j`) must shrink at a measured decay rate (per decade) of at least 0.2,
  consistent across the last five stable scales, with the values stable between 150 and 250 digits; an error that stalls
  (a candidate off by 1e-6, a wrong sign) is rejected. An infinite value: the worst signed value over the window must
  increase at every scale with increments that do not shrink (a convergent sequence has shrinking increments) and end above
  10. A Riemann sum with symbolic N (the sums machinery: it opts into `allow_sums`, the variable is read as a positive
  integer when it bounds a sum and the result says so; `Sum.doit` is never called, the partial sums are evaluated term by
  term at N = 25, 50, ..., 3200 at 30 and 50 digits and at parameters sampled from the assumptions) is extrapolated by
  Richardson elimination with the exponents measured from the data; the candidate must agree within the measured
  uncertainty, which must itself be below 1e-9 (relative). A difference of two sums with the same terms and first
  index is joined into one first (`_joined`: the shared terms cancel exactly, and only when the order of the upper
  limits is decided by the assumptions), and a positive integer in a bound is sampled at 2, 3, 4 (`BOUND_VALUES`), which
  the result says. A variable that stands only inside a name (`H_{kN}` as N grows) is refused (`_no_hidden_variable`):
  every sample would read it as a constant. A two-sided limit is stated only if both one-sided limits were
  verified and agree; both verified and different is "the limit does not exist" (`unsupported`,
  `one_sided_limits_differ`; the verified one-sided values are shown); if either side is not verified, so is the two-sided
  limit. Oscillation (`sin(1/x)`, `x sin x`) has no candidate and is never verified, a slowly convergent or divergent
  limit (`1/ln x`, `ln ln x`) fails the rate or growth test and is `not_verified` even when true, and a sum that is not
  one Riemann-shaped sum is `unsupported`. A claim is `confirmed` only by the same check, `differs` when the verified limit
  differs (the verified limit is shown, never the claim) and `not_confirmed` when nothing was verified (never "wrong").
  Wording is "checked numerically", never "proved": `verification.symbolic_zero` is always false, the measured rate and
  the error at the closest scale are measurements, not bounds, and `Evidence.check` is `numeric`. The card is excluded
  from equation numbering (a bare `1/2` loses its variable and point) and the tool is not referenceable. Wrong twins
  (off by 1e-6, wrong sign, one side given as both, `sin(1/x)`, `sin(pi/x)`, wrong Riemann scaling, `sum 1/k^2` whose Riemann
  reading would say 0) are in `packages/engine/tests/test_limit.py`. Do not loosen the rate, spread, growth or
  uncertainty thresholds, and do not add a symbolic-only path.
- Routh reduction (`routh.py`, tool `routh_reduce`, card `routh`, issue #153): the caller names the cyclic coordinates;
  the arguments are the Lagrangian, coordinates, time, format, assumptions and `cyclic`, and there is **no field for a
  constant, a value or a name** (a test pins the schema). The constant held fixed is the momentum the tool itself shows
  conserved (`derive`, `check_equations`, `dL/dc` a symbolic zero, `verify_constant`), as the symbol `p_{c}` the Lagrangian
  card prints; a symbol of L with that name is `momentum_symbol_clash` (never renamed), a coordinate L depends on is
  `unsupported`/`not_cyclic`, a momentum not linear in the cyclic velocities or a singular block is `unsupported`. R is
  `L - sum p_c c_dot` (Goldstein §8.3 and Landau-Lifshitz §41 define its negative; the card says so); renaming `E = -p_t`
  is the user's own `substitute`. R is shown only if its printed form, read back, passes the numeric legs that share no
  code with the solve (`check_reduction`): momenta as central differences of the original L, accelerations from the
  confirmed derivation, a vanishing Euler-Lagrange residual of R by nested numerical differentiation, and `-dR/dp_c` and
  the printed velocity formula returning the sampled velocity, and the value of R equal to `L - sum p_c c_dot` at the
  sample (the other legs cannot see `R + C` or `R + dF/dt`); wrong twins: a sign, a dropped `1/f`, a 1e-6 factor, those
  shifts. The
  symbolic leg (R's Euler-Lagrange expressions on L's accelerations) is reported apart and is the only "proved". The
  block determinant's zeros are `restrictions_latex`. R is the single result (number and `@rN`, with the restrictions);
  `held:<c>` and `velocity:<c>` are numbered list rows (names). `routh.reduce(derivation, cyclic)` is the reusable entry.
  The tool is alone in the group `reduction` (keywords `routh`, `cyclic coordinate(s)`, or `load_tools`), not in
  `mechanics`: the maintainer's choice, so the mechanics group and the turn-context pin stay unchanged.
- Expansion about an equilibrium (`expansion.py`, tool `expand_motion`) shows a formula only if the EL equations
  and the solved accelerations were confirmed, the point was shown to be an equilibrium, and every expansion
  passed `check_series`. A point that is not an equilibrium is `unsupported`, not expanded; the refusal lists each
  acceleration there at zero velocity (from the checked equations, quoted, never `known_latex`). The sign of ω² is
  stated only when the declared assumptions decide it, a negative ω² is described as a fact about the
  linearised equations, and nothing here says "stable" or "unstable" about the full motion. Mode formulas
  exist only for at most two coordinates and no velocity-linear terms; otherwise the characteristic polynomial.
- Perturbation solutions (`perturbation.py`, tool `perturbation_solve`) are Poincaré–Lindstedt for one coordinate
  whose acceleration depends on the position only. A solution is shown only if the truncated solution, put into the
  *unexpanded* acceleration from L, leaves a residual that falls at ε^(N+1) when ε is halved twice, the initial
  conditions hold, and the expansion of the equation passed `check_series`. Do not weaken `_check_residual`: its
  tests include a 1% wrong frequency correction, a wrong harmonic and the unstrained (secular) expansion. The
  comparison with `integrate_motion` needs numbers only the user may choose (the model must ask), is a
  measurement on that span (never "valid for all times"), and is omitted when the numerical run fails its own
  checks. Damping, driving, velocity-dependent accelerations and several coordinates are `unsupported`.
- Antiderivatives (`integrate.py`) are shown only if an independent numerical derivative of the candidate
  matches the integrand (the same `check_derivative` machinery, branch by branch for `Piecewise`; a branch
  condition that cannot be sampled makes the result `not_verified`). "No closed form" is `unsupported` and
  never claims that none exists. The symbolic zero test is reported separately and never decides.
  Definite integrals are verified by independent adaptive quadrature at sampled parameter values, never
  by the fundamental theorem (it would "verify" `\int_{-1}^{1} x^{-2}\,dx = -2`); a quadrature with a large
  error estimate counts as no agreement, and convergence conditions the declared assumptions do not imply
  give `conditions_not_satisfied`. Do not add a symbolic-only path. A 2F1 value is replaced by its Gamma form only if that
  form passes the same quadrature check for every parameter the assumptions allow (`1/(n+1)` for a Beta integral with
  `n - k` needs `k <= n`: the note asks for `n = k + m`).
  Bounds may be expressions in declared parameters (`integrate.bound_conditions`): such a bound must be provably
  real and the order of the bounds decided by the assumptions, else `conditions_not_satisfied` naming the
  condition; quadrature then samples the parameters of the bounds too, and with a symbolic bound a sampled point
  where quadrature is unreliable (a pole that enters the interval for some parameter values) is no agreement,
  never skipped. Under a stated `bound_order` the sampler goes to the wide region when the ordinary one misses the order (`2\sqrt{s} < s` needs `s > 4`). Numeric bounds keep the old check. `integrate(parameter=t)` (`leibniz.py`) differentiates the
  definite integral under the integral sign: a real parameter, ordered real bounds, f and df/dt continuous on
  the interval for every allowed t and C1 bounds are decided from the assumptions (`continuity_condition`, a
  structural test that errs towards undecided) or reported; an infinite bound needs verified values of both the
  integral and the differentiated integral. The remaining integral goes through `definite_value`; if it cannot
  be evaluated the result is a representation (`result_kind="representation"`, `representation_latex`, no
  `result_latex`, so no number and no `@rN`). Shown only if a fourth-order central difference in t of quadrature
  of the ORIGINAL integral agrees at sampled values to 1e-9 (`check_leibniz`; wrong twins: a boundary-term sign,
  a dropped f(b)b', 1e-6); "checked numerically", never proved.
- One full period of `N/(A + B cos x + C sin x)` (`integrate._full_period`) is only a proposal, `2 pi N/sqrt(A^2 - B^2 - C^2)`, made under
  the user's stated bounds (`0 < r < 1`) and shown only if quadrature of the original integral agrees; without the bound it is not tried.
- Bounds on parameters (`parameter_bounds.py`, `agent/stated_bounds.py`): `integrate` takes a numeric bound of a parameter
  (`{"a": [">1"]}` in the chat tool's `assumptions`, `parameter_bounds` in the engine) as the USER's premise: the value is
  conditional, quoted (never `known_latex`), sampled only inside the region and checked by quadrature of the original
  integral. The chat tool refuses a bound that no user message states (a stronger stated bound covers it); an undecided
  condition is never taken as implied. A decimal in a constant claim is a rounding, so a tie must be rounded one of the two
  usual ways (`3/4 = 0.8`, never `0.7`). A hat (`\hat\sigma`) is a number in `check_identity` only when the call declares
  `sigma_hat`; the prose checker still treats every hat as a possible vector. Wrong twins: `test_parameter_bounds.py`,
  `test_stated_bounds.py`, `test_chat_round_fixes.py`.
- Improper integrals (`improper.py`, `integrate(kind=, target=, convergence_only=)`, `docs/improper-integrals.md`): singular points
  are located exactly (else `not_verified`) and each end is classified by an exact leading term `C|x-c|^a log^b` and the
  comparison test with a symbolic ratio-limit cross-check (Dirichlet for oscillatory tails); the verdict is
  `converges_absolutely|converges_conditionally|diverges|pv_only|not_verified`, and a symbolic exponent decides only for a
  declared real parameter. An infinite tail with parameters converges absolutely when the declared signs make every term a
  decaying exponential times powers (`improper._decays`: `\lambda` must be declared positive, real is not enough).
  A divergent integral has no value and shows none. An interior non-integrable singularity with no
  `kind` is the typed question `improper_kind_missing`: the model never picks `principal_value`. A principal value is for simple
  interior poles on a finite interval only (`pv_not_defined_higher_order_pole`, infinite ends refused), is labelled "Cauchy
  principal value (not the value of the integral)" everywhere, gets no `@rN` and no equation number. Newton-Leibniz across a
  pole is blocked (`\int_{-1}^{1} x^{-2}` is never -2); a value needs independent endpoint-aware quadrature. A `target` is
  `confirmed`/`differs`/`not_confirmed` and the true value is not revealed. Do not add a symbolic-only path or loosen the
  comparison test. An ordinary definite integral takes a `target` too (`integrate._ordinary_claim`): it is compared with
  quadrature of the ORIGINAL integrand (to the digits a decimal states, at least 6; at sampled parameter values through
  `check_definite` for a target with parameters), never with the route's closed form, and the value is withheld as on
  the improper path; `differs` needs enough reliable points, and a symbol the integral lacks is `not_confirmed`.
  A `not_confirmed` claim carries `claim_note` (`integrate.target_note`, both paths): the reader's own refusal (a bare
  `B(a+1,b+1)` names `\operatorname{B}`) or the symbols the integral lacks, and the tool text tells the model to call
  again with the target respelled and never to say the claim holds until a call confirms it. A reply that calls a
  claimed value true while the turn's comparisons gave only `differs`/`not_confirmed` (`TraceStep.claim_verdict`) is
  counted in `unbacked_verification_claims` (`verification_claims.uncompared_claims`), whatever else was verified.
- Creative telescoping (`creative_telescoping/`, operation and endpoint `telescoping`, tool `creative_telescoping`,
  `docs/creative-telescoping.md`) searches for `L f = dG/dx` for **hyperexponential** integrands (rational `f_x/f`, `f_a/f`)
  by an exact nullspace computation over a fixed ladder of families (operator order, certificate degree), and shows a
  relation only if `(L f - dG/dx)/f` simplifies to zero (`certificate.verify`; two numerical legs may only veto, a zero
  operator is rejected). Convergence, differentiation under the integral sign and boundary terms (`boundary.py`) are
  decided **from the declared assumptions only** (coefficient certificates for signs, local exponents at each end); an
  undecided sign is `conditions_not_satisfied`, never assumed, and divergence is claimed only where the phase does not
  oscillate. The ODE must have a provably nonzero leading coefficient on the parameter domain, its `dsolve` solution is
  substituted back exactly (SymPy sometimes returns only the homogeneous part), the constants come from independently
  verified initial values (`integrate.definite_value`), and a value is shown only if the equation, the initial values and
  quadrature of the original integrand all agree; it is worded "checked numerically", never "proved". A verified
  certificate alone is a partial result (`outcome` certificate or equation, with `unresolved`). "No relation found" is
  about the searched families only. Do not widen the class silently, drop the exact check, let a numerical leg accept,
  or import SageMath's GPL `ore_algebra` (see `docs/licensing.md`). `creative_telescoping/benchmark.py` has the corpus
  (`make bench-telescoping`; `--check` in tests).
- Integration strategies (`integration_strategy/`, `integrate(strategy=...)`, `docs/integration-strategies.md`) are
  deterministic and never call a model. `detect.py` is a pure function of the tree; every technique in `transforms.py` only
  *proposes*: `explore.py` verifies the candidate against the **original** integrand (`check_antiderivative`,
  `check_definite`), discards and counts failures, reports a technique whose conditions are not established as `blocked`
  (never applied: Frullani needs scales declared positive and finite limits, parity needs a convergent half-range and
  never gives 0 for a divergent one, Schwinger needs a provably positive base and a nonnegative remaining factor),
  and keeps the simplest verified form. SymPy's route runs first and unchanged (within a share of the time budget so a
  hanging integral cannot starve the strategies). A definite value is never called proved. A numerical estimate (two
  independent rules agreeing, tail negligible) is not a formula: unrequested it rides along with the unchanged
  `unsupported` status, and it is `ok` only for `strategy=numerical` or `auto`. Do not turn a blocked technique into a
  result, route a candidate around the verification, or add a fallback that returns plausible output.
- `analyze_lagrangian` (`lagrangian.py`) returns its equations of motion once `check_equations` has confirmed them,
  whatever the search for constants does after: that search (cyclic coordinates, energy, rotation pairs) runs each
  candidate under `clock.stop_at` until `CONSERVED_SEARCH_SHARE` of the time limit, and lists every candidate it
  did not reach in `not_searched`, never as "none". A candidate is ruled out early only by `verify.clearly_nonzero`
  (a stable value above 1e-8 of the size of its terms at 30 and 60 digits); a candidate that survives the screen gets
  the same `simplify` and verification as before, so the screen can only save time, never add a constant. Do not
  loosen the screen's threshold or stability test (its tests include zero expressions with huge cancelling terms).
- The search for hidden constants of motion (`invariants.py`, tool `search_invariants`) shows a constant only if it
  is new (known constants and their products in the ansatz are factored out) and its time derivative on the
  equations of motion is zero symbolically and at random points (`lagrangian.verify_constant`, the same check as for
  Noether constants). It always states the exact family searched; an empty result proves nothing outside it and
  nothing here says "integrable" or names a constant: a name such as Runge–Lenz is for the model to offer, not for the
  result to assert. Time-dependent Lagrangians and non-rational accelerations are `unsupported`, an oversized
  ansatz is `resource_limit`. Do not widen the ansatz silently or report an unverified candidate.
- Adaptive discovery of conserved quantities (`discovery.py`, `flow.py`, `independence.py`; tool
  `find_conserved_quantities`, endpoint `POST /v1/compute/conserved`) takes a Lagrangian **or** a Hamiltonian (the tool takes
  `format` `auto`/`latex`/`text` like `analyze_lagrangian`) and chooses its own ansatz: a deterministic ladder of nested families (momentum degree, power bound, harmonics, cyclic
  powers, powers of t), cheapest first, each solved exactly. It shows a constant only if it passed `Flow.verify`
  (symbolic zero and numeric points on the equations of motion, which were themselves confirmed by numerical
  differentiation of L or H); a candidate that fails is dropped and counted. Products of known and found constants
  (including combinations that cancel down into a family) are factored out, so a trivial combination is never a
  discovery. **Search completeness is not global completeness**: a tier is complete within its family only, and
  "no additional constant" is always worded "within the explored families", never "the system has none". Cyclic
  and cos/sin-only coordinates are treated as angles because conservation does not depend on periodicity. Parameters
  are generic; the report says so and lists the factors assumed nonzero. At most 4 coordinates (issue #152; the budgets,
  unknown caps and sandbox seconds are unchanged, so a four-coordinate family is searched only if it fits the cap, and a
  system whose smallest family does not is `resource_limit` naming that family and its size). Above three coordinates a
  Lagrangian with a cyclic coordinate is searched after a Routh reduction (`discovery._discover_reduced`, issue #152 with
  #153): `routh.reduce` reduces every cyclic coordinate with its own verification (failed: `not_verified`, nothing is
  searched; not applicable: the whole system is searched as before, with a note); the ladder runs on the Routhian with
  the held momenta `p_c` as parameters, so **the families are families of the reduced system** and the report says so;
  each constant found is mapped back (`p_c` -> `dL/dċ`, `_held_values`) and shown only if `Flow.verify` passes on the
  whole system (a failure is dropped and counted, `reduction.rejected_on_full_system`); the known constants and the
  functional independence are the whole system's, never estimated from the reduced one; the report carries the
  reduction (`reduction`: Routhian, held momenta, restrictions). A wrong-sign back-substitution must fail (test). Three
  or fewer coordinates, Hamiltonians and four coordinates with no cyclic one are unchanged. Functional independence
  (`independence.py`) is the exact Jacobian rank at rational points, a **proved lower bound**; it is called exact
  only when an upper bound from exact polynomial relations (implicit function theorem) meets it, and sampling never
  proves independence or dependence. Do not add physics-specific shortcuts or hardcoded invariants: the benchmarks
  (`packages/engine/tests/bench`, fixtures regenerate from seeds) are separate from the discovery code and never
  hand it an expected invariant. Names such as Laplace–Runge–Lenz are for the model to offer afterwards. Events
  (`invariant_search.*`) carry counters and fixed labels only; the API logs them with the request id as trace id
  (`search_log.py`), expressions stay in the user's private card. `tan`, `cot`, `sec` and `csc` of an angle are read as
  ratios of its cos and sin (`discovery._reciprocal_trig`, a closed rule of four heads, issue #191; the equations a candidate
  is verified on are unchanged). Square roots, logarithms and non-polynomial time
  dependence are `unsupported`; more than 4 coordinates is `unsupported` with the typed code `too_many_coordinates` (the limit, removing a
  cyclic coordinate by hand only with the user's own stated momentum, and that a larger search is not available;
  nothing is searched and no coordinate is dropped; the tool schema allows 8 so that this reason, not a length error, reaches the model); families above the unknown cap are listed as not searched.
  The original `search_invariants` is kept unchanged as the fixed-ansatz baseline of `docs/invariant-benchmark.md`.
- Chains of identities (`transform.py`, tool and endpoint `simplify`) are shown only if every step passed the
  numeric check and the whole chain was re-verified with the symbolic zero test added; the two are reported
  separately and numerical agreement is never called a proof. A rule whose conditions are not provable from the
  declared assumptions is reported as `blocked`, never applied, and a SymPy move is labelled as one (it is not a
  handbook identity). `unchanged` means that nothing verified was found within the bounds, not that nothing
  exists. Keep the bounds (width, depth, verifications per state, size cap, deadline), the visited set, the
  right-to-left restriction (`can_reverse`) and the match filters; do not add an unverified shortcut. Chains
  must not become a way around `_invents_structure`: `rule_rewrites` is the one place that decides what matches.
- Matrix calculus (`matrix/`, tool and endpoint `matrix`) treats declared matrices as noncommutative symbols and
  shows a result only if its method's own checks pass: random complex matrices of the declared sizes (declared
  commuting groups sampled as polynomials of one matrix; explicit entries at sampled parameters; a matrix that
  depends on the variable as a quadratic polynomial in it, honouring the declared commutation), exponentials by
  `mpmath.expm`, integrals by quadrature and derivatives by a central difference, none of which uses the route that
  produced the result. The exact leg (formal power series through degree 4, modulo the declared commutations, or
  the explicit result substituted into the Sylvester equation) is reported separately; a failed exact leg is
  `not_verified`, an exact residual that SymPy cannot simplify to zero is inconclusive (`None`), never a refutation.
  Matrices are never reordered and never assumed to commute or to be invertible: a merge or a closed form that needs
  either is `blocked` and reported, unless the commutation or invertibility is declared or visible in explicit
  entries (a declaration contradicted by the entries is an error). A commutation declared for a time-dependent
  matrix holds at all times, so it also covers its derivative; `self_commuting` states `A(t1)A(t2) = A(t2)A(t1)`.
  `A(t)` is read as the matrix only if `A` is declared to depend on `t`; otherwise it is a `parse_error`, never `t*A`.
  d/dt exp(X) is `X' exp(X)` only if X and X' commute; otherwise it is the Frechet integral (`exp_frechet_derivative`),
  a representation, never rewritten. A Sylvester equation, a block-matrix or integral representation is **never**
  presented as an evaluated result (`evaluated=false`, `result_kind` equation or representation); entries exist only
  for explicit matrices whose closed form SymPy finds in time (`symbolic_budget`; larger ones fall back to the
  representation, recorded as a fallback). Duhamel integrals (`duhamel`): the singular Sylvester equation is never
  solved. Evolution operators (`evolve`): `exp(integral of A)` only for a generator that commutes with itself at all
  times; explicit entries that do not are solved numerically (`evolution_numeric`, `result_kind` numeric,
  `evaluated=false`) only on an end time the user gave, shown only if RK4 agrees, integrating backwards returns I and
  Liouville's formula holds, and always described as a numerical approximation on that span. Time-ordered
  exponentials, Dyson series and Magnus terms for abstract generators are `unsupported`. `e^{tA}` denotes the same matrix exponential
  as `\exp(tA)`. Do not loosen the numeric tolerance, add an unverified shortcut, or let
  `_invents_structure`-style filters be bypassed; the tests include wrong merges, reordered products, wrong
  derivatives (`X' exp(X)` for non-commuting X), `exp(integral A)` for a non-commuting generator and 1e-6 errors.
  Every result has `diagnostics` (`MatrixDiagnostics`): ids, enums and numbers only, never names, entries, expressions
  or bounds; the server log gets the same kind of fields and a test enforces it. `docs/matrix-benchmark.md` and
  `python -m minerva_knowledge matrix-benchmark` measure coverage, method selection, verification, time and
  residuals; a pending case that now passes fails the suite.
- Matrix powers: a positive integer up to 12; up to 200 for one explicit matrix with rational entries (repeated squaring,
  recomputed exactly through Cayley-Hamilton; result digits bounded). Matrix `identity` refuses complex entries, including a
  bare `i` or `I`, which would otherwise be sampled as a real parameter.
- Claims about matrices: a name is a matrix if the conversation declared it in a `matrix_calculus` call, as
  `noncommutative` in any tool call's assumptions, or in words ("let A and B be matrices", `agent/declarations.py`,
  deliberately generous: a wrong guess only makes a claim unchecked). The whole conversation counts, not the history
  window, and so does the model's own reply. `check_claims` decides "mentions a matrix" from the **text** of the
  formula (`claims.mentions_name`), before the parser can cancel anything (`AB - BA` is 0 as commuting symbols); a
  declared `A` covers `A_1`, and `C = AB` makes `C` a matrix. An equation that mentions one is `unverified`, never
  "checked" by sampling numbers. Transpose and adjoint notation (`^T`, `^\top`, `^\dagger`) is `unverified` too (a bare `T`
  would otherwise be read as a positive symbol). `noncommutative` and unknown assumptions are removed from the
  assumptions the checker parses with (`clean_assumptions`): they used to stop the whole check. The scalar tools
  (`simplify`, `differentiate`, `integrate`, `series`, `approximation`, `isolate_variable`, `solve_polynomial`, `find_identities`,
  `distribution`, `check_identity`) refuse an expression that mentions a declared matrix (`tools.SCALAR_TOOLS`; `substitute` and `rewrite_part` too, unless the call declares the name `noncommutative`, `NONCOMMUTATIVE_AWARE_TOOLS`; `sums` and the Lagrangian tools too, but for a declared matrix only, not a vector: `MATRIX_ONLY_TOOLS`, `ToolContext.vector_names`); a new tool must be classified in `tools.py` (`MATRIX_SAFE` needs a reason; `test_tool_matrix_classes.py`), and the chat route and the evaluation harness read declarations through one function, `turn_context.declarations_of`, so a scalar result about
  matrices is never marked `from_tool`. Do not narrow any of this to the last N messages or to parsed symbols.
  Two readings of declarations in words exist on purpose (`agent/declarations.py`). The generous one feeds the claim
  checker, where a wrong name only leaves a claim unchecked; it takes a name only from a formula of a sentence that says
  "vector" that is a bare name, a list of names or an equation with a bare name on the left (`declarations.formula_names`),
  never a function, accent or layout command (`cos`, `dot`, `left`) and nothing from a sentence about the components of a
  vector, so `$1/r$` or the heading "Component of the Laplace-Runge-Lenz vector ($C_3$)" declares nothing. Accepted loss:
  "for vectors, $(u+v)^2 = u^2 + 2uv + v^2$" with `u`, `v` undeclared is tested as scalars (declared, it is not). On top of
  that, a name a *verified* tool result typed as a scalar (the left side of a `conserved` or `momentum` row, the system's
  variables and their `_dot`/`_ddot`; `declarations.typed_scalar_names`, read from the same stored data as
  `claim_evidence`) is removed from what the model's prose declared, in `loop.check_model_claims` and in
  `turn_context.declarations_of` (names the model's prose declared only: a user declaration, a `vector_calculus` field and a
  `noncommutative` assumption stay, and `claims.check` still tests "is a vector" before evidence). The model calling
  discovered constants "the Laplace-Runge-Lenz vector" does not make them vectors. The bare right side of a verified
  `name = expression` row of `analyze_lagrangian`, `find_conserved_quantities` and `search_invariants` is in `known_latex`
  (text match; a reordered expression stays unchecked). `segments.normalize` reads one Greek-letter argument of a function
  as one reading (`\cos{\theta}`, `\cos\theta`, `\cos(\theta)`, the printed form); `\dot{x}` and `\dot x` are still
  two keys (unifying them changes the pinned `turn_context` output). The strict one
  (`read_declarations(strict=True)`: a bare name or list of names tied to the keyword by "is/are/be", "the vector r" or
  "do not commute", never `$1/r$` or `$H = T + V$`) feeds `ToolContext.matrices`, because there a wrong name blocks every
  scalar tool for the rest of the conversation (a reply mentioning "the Runge-Lenz vector, unique to $1/r$ potentials" once
  made `r` a vector). A refusal quotes the sentence and who wrote it (`ToolContext.matrix_sources`, never logged), and a
  *user* sentence calling a name a scalar clears it (the model's own text never does), with one exception that is a
  definition and not an opinion: `r = |\mathbf{r}|` (the bare letter is the norm of its own bold or arrowed spelling) makes
  the bare letter a scalar whoever wrote it, and the bold spelling then names the vector without declaring `r`. A scalar
  made by that rule or by a user sentence about that very name is *held*: only a later user sentence that declares the
  bare name brings it back, never the model repeating "the position vector" (`declarations.scan`, `Scan.held`; the
  reply's own claim check reads the same set through `declared_in_reply`). A vector named only by its bold or arrowed spelling
  ("normal to the vector $\mathbf{k}$", `Declared.bold_only`) is dropped from the strict reading: the bare `k` stays a scalar for
  the tools (the claim checker still has it), and the scalar tools refuse `\mathbf{k}` themselves. For a declared vector the
  refusal reads exact names (`claims.mentions_vector_name`): the components `k_x`, `k_y`, `k_z`, `k_1`, `k_2`, `k_3` are
  their own scalar symbols, any other subscript still counts, and a declared matrix still covers every subscript. In
  `vector_calculus` a field with explicit components may name them like declared constants (`k = (k_x, k_y, k_z)`).
  Do not feed the generous reading to a tool
  refusal. The refusal reads the fields by kind: a declared vector blocks the expression fields of a scalar tool, and a
  Lagrangian or Hamiltonian field only when the name is a declared matrix (`tools._SYSTEM_FIELDS`), because the
  coordinates of a system are scalars whatever vector the model also wrote. The claim checker is told which names are
  vectors and which matrices (`Declarations.prior_vectors` / `prior_matrices`), so a vector is never called a matrix.
- Distributions (`distributions/`, tool and endpoint `distribution`): a Dirac delta is 0 at every point a sampler can
  draw, so pointwise sampling proves nothing about it. Every other operation refuses `DiracDelta` / `Heaviside` input as
  `unsupported`, `verify_equal` never passes it, and the claim checker leaves such statements `unverified` (never
  `fails`). Do not remove those guards or add a path that verifies a distribution by sampling. A result is shown only if
  the exact conditions hold (variable and argument symbols real, scale provably nonzero, roots real and provably simple,
  multiplier defined and continuous, positions decided) and an independent test-function pairing agrees; the two are
  reported separately and the pairing is "supporting evidence, not a proof". Equality is "as distributions", never
  "proved" or "sampled". A delta exactly on an integration limit counts only under an explicit `endpoint` convention
  that the user chose (never default it, never let the model choose it). Repeated roots, undecided signs and
  non-polynomial arguments are refused with an enumerated reason (`unsupported_distribution`, `singular_root`,
  `assumptions_insufficient`, `integration_domain_ambiguous`, `verification_failed`, `resource_limit`). Input uses the
  explicit names (`\operatorname{DiracDelta}`, `DiracDelta(x)`). `\delta(...)`, `\theta(...)` and `\Theta(...)` (text
  `delta(...)`) are ordinary symbols in every other operation and in the model's tool calls; inside `distribution`
  they are read as distributions only for a reading the USER confirmed (`DistributionInput.notation`, filled from the
  card's buttons through `POST /v1/chat/conversations/{id}/tools/distribution`, or the workbench). Without an answer
  the result is `notation_unconfirmed` with `questions` and nothing is computed; `DistributionArgs` has no `notation`
  field and `ToolContext.notation` is set only by that route, never by the agent loop. A confirmed reading goes
  through the same exact conditions and pairing as the explicit names. Handbook entries about distributions have level
  `distributional` and no `rule`. Do not loosen the pairing tolerance (`pairing.TOLERANCE`): its tests include a 1e-6
  relative error, a missing `1/|g'|`, a dropped root and a wrong jump. Logs carry stage events with enumerated reasons
  only, never expressions.
- Dirac algebra and one-loop integrals (`qft/`, tool and endpoint `dirac_algebra` / `POST /v1/compute/dirac-algebra`, group `qft` outside the core, `docs/qft.md`): traces, contractions in d dimensions, spin sums, Fierz, spin-averaged `|M|^2` for `ee_to_mumu` and `compton` with crossing and the Ward identity, Feynman parameters, the master formula, `A0`, `B0` and Passarino-Veltman `B_1`, `B_00`, `B_11`. The exact SymPy route only proposes; a result is shown only if an independent numeric route that shares no code with it agrees (explicit Dirac and Weyl matrices, random momenta, explicit index sums, explicit spinors and polarisations, or quadrature), the two reported as separate checks; never "proved". The signature, the Clifford sign, the epsilon convention, the spin average and the masses are the USER's: no default, a missing one is the typed refusal `convention_missing` (not recoverable). Missing data (`masses`, `invariants`, `momentum_squared`, `process`) and undeclared scalars are `missing_argument` / `undeclared_symbol`, recoverable, and each refusal lists every such name of the call (`conventions.refuse_missing`, `refuse_undeclared`); `dimension` takes 4 or d only (the 4-2eps regulator is `loop_dimension`). gamma5 traces are `d = 4` only (`gamma5_scheme` refusal, no scheme chosen); spinors, Fierz and tree level need `sigma * c = +1`. Wick rotation is a stated premise. Scalar `C0`/`D0`, the rank-1 and rank-2 triangle reduction and the QED vertex `F_2` (actions `three_point`, `four_point`, `triangle_reduction`, `qed_vertex`, `qft/triangle.py`, `qft/vertex.py`) give values only where `Delta > 0` on the simplex (decided exactly), refuse points above threshold and every IR-divergent or undecided massless propagator (the regulator is the user's; `C0` evaluates one massless line only where Delta vanishes at that corner alone and every `m_j^2 - s_ij > 0`, `classify_massless`), and compute `F_2(0) = alpha/(2 pi)` from the parameter integral (`test_qft_loops3.py`). Wrong twins (dropped gamma5 sign, wrong d-dependence, missing 1/4, wrong-signature spin sum, a Passarino-Veltman coefficient off by a factor, 1e-6 perturbations) are in `test_qft_dirac.py`, `test_qft_tree_loops.py`. Actions `equivalent`, `bilinear` and `two_loop` (`qft/equivalence.py`, `bilinear.py`, `twoloop.py`, `exactmat.py`; `docs/qft.md`): `equivalent` decides two gamma expressions on explicit Dirac and Weyl matrices at exact rational momenta and every free-index value (a witness only if confirmed at a second precision; free indices must match; `\gamma^0..3` allowed); `bilinear` checks Gordon-type identities on explicit on-shell spinors for every spin pair (the axial sign was found numerically, never assumed); `two_loop` gives the Euclidean Gamma-function forms of the massless sunset (a SINGLE 1/epsilon pole), the (m,0,0) vacuum bubble and tadpole/bubble products, checked by Feynman-parameter or explicit quadrature at non-integer d; massive sunsets and timelike p^2 are refused. In `equivalent` only, `p\cdot q` of two declared momenta is their Minkowski scalar product in the stated signature (any other `\cdot` stays a product); momenta may carry one or two primes (`p'`, `p''`, `p^{\prime}`), read as `p_prime`, `p_prime_prime`. Wrong twins: `test_qft_equivalence_bilinear_twoloop.py`.
- Relations in claims (`claims.py`): an equation with a symbol on one side only or a time derivative (`\theta=\phi+\omega t`,
  `L=T`, `F=ma`, `m\ddot x=-kx`) is a *relation*, not an identity, and is never tested by independent sampling. Definitions
  stated earlier in the conversation (`symbol = expression`, from the user or the model, not verified by Minerva) are
  substituted into it; a result that used them names them (`given`), and one that disagrees with them after
  substitution is `fails` ("does not agree with …"), not "false". If it does agree once the symbols with no declared
  assumption are real or positive (`\ln y = a - \ln S` given `y = e^{a}/S`: only the branch differs) it is `conditional`. A new definition is never a contradiction, and a
  stale definition never rescues a false identity. A later definition of a symbol replaces the earlier one and the
  definitions made in terms of it are rebuilt, so they follow the new value (they used to keep the old one: `K = 48 M^2 / r^6`
  learned while `r = 0` held contradicted the correct `K` at `r = 2M`); a definition that is undefined where it was
  substituted (a division by zero) leaves the claim `unverified`, never `fails` (A-010). "Could not check" must never be worded
  as "false".
- Controlled steps (`steps.py`, `substitute.py`, `isolate.py`; tools `substitute`, `rewrite_part`, `isolate_variable`) do one move the
  user chose. A relation the user supplies is a *premise*: a result that depends on it is `conditional` ("holds given ..."), is never
  called proved, and Minerva never checks that the relation is true. Several relations whose order changes the result, or that rewrite
  each other, are refused until the user states the order: never pick one. A part is chosen by path plus its LaTeX and a stale choice is
  refused. A rewrite of a part goes through `ops.rule_rewrites` (so `_unmet`, `_invents_structure` and `can_reverse` stay the only
  matcher) and the *whole* expression is re-verified. `isolate` lists every solution with its conditions, removes roots a denominator
  excludes, and shows a solution only after substituting it back into the original equation and passing a separate check that none was
  dropped (`peel` with a free symbol and wide probes, or the numerator's numerical roots); anything else (periodic inverses, symbolic
  degree 3+, systems, a base not known positive) is `unsupported` and never partially answered. Solutions are over the complex numbers
  (a log or exponential gives a family in an integer `k_1`); assumptions on the unknown are not used to choose among them. Do not
  weaken `back_substitute`, `forward_probe` or `count_roots`: their tests include a dropped root, an extraneous root, a missing
  branch, a missing integer family and a wrong formula.
- Linear recurrences (`recurrence.py`, tool `solve_recurrence` in the group `recurrence`, card `recurrence`, endpoint
  `POST /v1/compute/recurrence`): constant coefficients (order at most 4) or coefficients that are polynomials in the
  index (order at most 2), one sequence in one integer index. The recurrence
  is LaTeX with subscripted terms read by the Builder through `parse_latex(indexed_bases=...)` (`P_{m+1}` is `P[m + 1]`;
  never sympified); the sequence, the index, the conditions and any parameter relation (`given`, `r = 1 - p - q`) are the
  USER's and none is invented: no conditions is the general solution, a `family` in `C_1, C_2, ...`, and fewer than the
  order leaves the rest arbitrary. `sympy.rsolve` only proposes. A closed form is shown only if `verify_candidate`, which
  shares no code with rsolve, passes: at parameters sampled as exact rationals that respect the declared assumptions (and
  the assumptions of the symbols a relation eliminated), the recurrence is iterated from the conditions, or its linear
  system is solved on the window for two-point conditions (`P_{0}`, `P_{N}` with `N` sampled), and compared with the formula
  at 80 digits (relative 1e-40) for 31 consecutive indices; a family's constants are sampled too and must be independent
  (rank of dF/dC at the first values). The substituted-back residual and conditions are reported apart and are the only
  "proved". Zeros of the formula's denominators, of the leading and trailing coefficients and coinciding characteristic
  roots are `restrictions_latex` (never a silent division by zero); a relation solved from them (`p = q`) is solved again
  as a `special_cases` entry and verified the same way (no number, no handle). The user's relations are premises (the
  card's `evidence: conditional` / `given`, carried by the result id). Polynomial coefficients
  (`_polynomial_in_index`: rational functions of the index whose denominators containing it are multiplied through,
  degree at most 8; `_Problem.cleared` is what was multiplied, and its zeros count for `singular_index`; `2^n`, `\sqrt{n}`, `\sin n`, a higher degree stay
  `variable_coefficients`, order 3+ is `order_too_high`): `rsolve` proposes (polynomial, rational and hypergeometric
  solutions, rising factorials allowed), and when the conditions are as many as the order a proposal with fewer constants
  is still tried, because the deciding leg is the iteration from the conditions and a candidate that does not fit them
  is dropped. The iteration is done in exact rationals (a sample whose values are not rational is redone at 80 digits)
  and compared exactly; a coefficient is evaluated at each index, never divided by zero: a zero coefficient of the
  highest term at an index the recurrence is used at (`m >= first - low`, the first index being the first condition,
  else 0) is refused as `singular_index` naming it, zeros before it are harmless, and a family starts after the last
  such zero. The closed form is stated with `valid_from` and the restriction `n \geq k`: it can start later than the
  first condition only through `_fit_late` (constants fitted to the values the recurrence itself produces from the conditions), and `valid_from` is set by the solver, never by a caller of `verify_candidate` (the
  default checks from the first condition, so a candidate off at one index is rejected). A factor with the index and a
  parameter is a restriction and is skipped at the samples where it vanishes. No hypergeometric solution found is
  `no_closed_form`, worded "not found by this method", never "none exists". Nonlinear, other variable-coefficient,
  scaled-index
  (`P_{2m}`), several-index and sum-containing recurrences are `unsupported` with a closed `reason`; unreadable terms and
  conditions are `sequence_term_unreadable` / `condition_unreadable`. Wrong twins (a root's sign, 1e-6, a missing
  particular solution, `m/N` at `p != q`; for polynomial coefficients a closed form off at one index, by 1e-6, a wrong factor, one of two solutions) are in `test_recurrence.py`. No benchmark case yet (`corruption.EXEMPT`).
- Substitution and restrictions of earlier steps (`substitute._carry_restrictions`): a continued `substitute` receives the
  restrictions of its parent chain (e.g. `x - y \neq 0` after cancelling `(x^3-y^3)/(x-y)`). The user's premises never remove
  one (no "discharge": Minerva does not check them), so each is carried on unchanged and named in the message. A premise
  that makes the excluded quantity exactly zero (`x = y` after `x - y \neq 0`) is refused, and a restriction that cannot be
  read is refused rather than dropped. A relation whose left side is not found *as written* says so and points to
  "Rewrite as" (`x + y` is not found in `x^2 + y^2`; substitution matches syntactic occurrences only).
- Noncommuting symbols: declared `noncommutative`, allowed only for polynomial expressions in substitute, rewrite (expand, collect by
  commuting targets) and subterms. `Engine._run` refuses them everywhere else, `Builder` refuses them unless asked, and identities are
  checked on random matrices of size `max(3, degree // 2 + 1)` (smaller matrices accept false identities).
- Diagnostics (`models.Diagnostics`) hold durations, counts and enum codes only, and are logged by default; the fields are allow-listed in
  `logging.py`. Rejected candidates (`Diagnostics.detail`) may contain expressions: they exist only with `MINERVA_DEBUG_COMPUTE`
  (development only), are returned in the response, and are never logged or saved.
- Differential geometry (`geometry/`, tool and endpoint `geometry`) is coordinate-based, for an explicit symmetric
  metric (at most 4 coordinates) and an optional tensor field, with functions of the coordinates declared by the
  user (`f(r)`: the parser reads an undeclared `f(r)` as the product f*r everywhere else, so geometry parses with
  `strict_calls` and refuses it). The conventions are fixed and returned with every result (Christoffel symbols of
  the Levi-Civita connection, `R^r_{smn} = d_m G^r_{ns} - d_n G^r_{ms} + G^r_{ml} G^l_{ns} - G^r_{nl} G^l_{ms}`,
  Ricci = contraction of the first and third index, `G = Ric - g R / 2`): do not change them silently. A quantity is
  shown only if every *numeric* leg passed: `numeric.py` evaluates the lambdified metric with mpmath and
  differentiates by central differences only (no SymPy differentiation), and compares with an independent numerical
  recomputation and with identities the result must satisfy (metric compatibility and no torsion, the Riemann
  symmetries, first and second Bianchi, a divergence-free Einstein tensor, the Euler-Lagrange equations of
  `g(x', x')/2` for geodesics). Identity checks measure their residual against the size of the terms that cancel
  (a residual of 1e-9 from terms of size 1e3 is noise), a point is skipped, never failed, when the values move when
  the step is doubled, and `STABLE_TOL` must stay below `AGREE_TOL / 3`: a property test found the false
  "not verified" that this prevents. Symbolic legs (including the second-derivative formula for `R_{abcd}` and the Kretschmann scalar contracted from it with the inverse metric, `Verifier.alt_kretschmann`) are
  reported separately and never veto; "proved" is only used when they all passed, and a leg too large to try is
  "not run". Signature is never assumed (only a diagonal metric whose entry signs the declared assumptions decide);
  coordinates are real, other symbols complex unless declared; a degenerate metric (determinant identically 0) is
  `unsupported`, an asymmetric or mis-shaped one `parse_error`; zeros of `det g` and of denominators are reported as
  restrictions about the *coordinates*, never as a statement about curvature singularities, and branch-cut domains
  (roots, logarithms) are not analysed. Geodesics are symbolic; there is no numerical integration of them. The
  geometry is not stored anywhere on the server: every request carries the coordinates, metric, assumptions and
  functions, which keeps tool calls replayable (`scripts/replay_trace.py`). Per-stage diagnostics (time, operation
  count, failure category) are returned and logged (`geometry_stage`: names and counters only, never content).
  `geometry/benchmark.py` holds the corpus with its closed-form references and the `sympy.diffgeom` comparison:
  add a case there for every new metric family or quantity. Not covered: abstract manifolds, tetrads, spin
  connections, differential forms, connections other than Levi-Civita, SageManifolds (GPL, see `docs/licensing.md`).
- Electromagnetic field tensors (`geometry/field.py`, quantities `exterior_derivative`, `antisymmetric_divergence`,
  `field_invariant`, `hodge_dual` of the existing `geometry` tool) act on a tensor the USER gives with all indices
  down, on a metric the user gives; signature, `c` and units are never assumed. A tensor that is not antisymmetric is
  `parse_error` (never silently antisymmetrised), `hodge_dual` is four-dimensional only with `eps_{0123} = +sqrt|det g|`
  in the order of the coordinates (returned as a convention) and needs the sign of `det g` decided by the declared
  assumptions (`unsupported` otherwise). Each is compared with a numerical recomputation sharing no code with the
  symbolic one, plus identity legs that are separate: `d(dA) = 0` by finite differences of the candidate F, the
  divergence as `|g|^{-1/2} d_m(|g|^{1/2} F^{mn})` against the Christoffel form, and `** = sign(det g)`. A 1e-6
  perturbed candidate is `not_verified` (test). Forms of other degrees, other connections and the Maxwell equations as
  covariant premises are not covered: say so.
- Killing vectors and geodesic charges (`geometry/killing.py`, quantities `killing_vectors` and `geodesic_constants` of
  the `geometry` tool, issue #151). The search only proposes: the unknowns are the LOWERED components as exact linear
  combinations of a stated family (powers of a coordinate that enters rationally, negative only where it is in a
  denominator; trigonometric polynomials of an angle that enters only through its own sin/cos; for a coordinate absent
  from the metric, total degree <= 1 or the first harmonics of one of them, each such *mode* an invariant subspace solved
  as its own system), the Killing equation is cleared of denominators, reduced modulo `s^2 + c^2 = 1` and solved by an
  exact nullspace over `QQ(parameters)` (generic parameters, said so). A nested ladder runs cheapest first, at most
  `MAX_UNKNOWNS` (300) per linear system, and every family not searched (cap or time) is listed. A vector is shown only if
  the Lie derivative of the metric along it, by central differences of the metric and the candidate (no Christoffel
  symbols, nothing from the search), vanishes against the size of its terms; the symbolic Lie derivative is a separate
  leg. Wording: the family searched always; "no further Killing vector within it", never "none exists"; "complete" only
  when the count reaches n(n+1)/2, stated as that bound; Killing tensors are not searched. Charges: `Q_k = xi^mu g v^nu`,
  the quadratic combinations `c^{ab} Q_a Q_b` invariant under every found vector (structure constants from exact Lie
  brackets, an exact nullspace, products of central charges factored out; zero ones and multiples of g(v, v) dropped
  with a note) and `g(v, v)`, each shown only if it passes `Flow.verify` on the geodesic Lagrangian
  (`compute.geodesic_lagrangian`, evaluated at 80 digits: precision, never the tolerance). Rows carry a closed origin
  (`cyclic coordinate`, `Killing vector`, `quadratic combination of Killing charges`, `normalisation`) and are named
  `Q_k`, never E or J; `run_geometry` gives them the role `conserved` over the coordinates (claim-evidence rule 3). A metric
  with a declared function, a root, logarithm or exponential, a coordinate inside and outside sin/cos, or `i`/`pi` is
  `unsupported` with a closed reason (`killing.REFUSALS`). Not covered: `agent/constants.py` reads discovery cards only,
  so `time_derivative` does not insert these charges by name. Corpus and wrong twins: `benchmark.py` (`killing_*`,
  compared up to a change of basis by a numerical rank) and `test_geometry_killing.py`.
- Vector calculus (`vector/`, tool and endpoint `vector_calculus` / `POST /v1/compute/vector`) works on a typed expression
  that is an ordinary SymPy tree: vector fields are noncommutative symbols and the operators are inert heads
  (`Grad`, `Div`, `Curl`, `Lap`, `Dot`, `Cross`, `Pd`, `Adv`, `Pos`, `Unit` in `expressions.py`); `kind_of` types every node
  and a product of two vectors, a scalar plus a vector or a cross product of scalars is a `parse_error`, never a guess
  (`\nabla` acts on the one factor after it). Plain-text syntax in the LaTeX (`cos(theta)`) is refused first with the
  `text_syntax_in_latex` diagnostic (`VectorResult.diagnostic`), never as letters. Every symbol must be a coordinate, `t`, a declared field or a declared
  constant: an undeclared symbol is refused, never read as a constant (a silent zero gradient is a plausible-looking
  wrong answer). The result is built exactly (`lower.py`, scale factors, physical components, vector Laplacian as
  the scalar Laplacian of each Cartesian component, which needs no commuting of mixed partials, unlike grad div -
  curl curl) and shown only if `numeric.py` agrees: it evaluates the *input* directly at Cartesian points by
  nested central differences on random smooth fields, finds the frame by differencing the map `x(q)`, and shares no
  scale factor with the exact route (the tests include a dropped `sin(theta)`, a componentwise cylindrical vector
  Laplacian, a flipped curl component and a 1e-6 error). The evaluated result carries no symbolic proof
  (`symbolic_zero` is None) and is worded "numerically checked". **Nothing is assumed smooth**: derivatives of an
  abstract field are jets (plain symbols per ordered word, so SymPy cannot identify `d/dx d/dy f` with
  `d/dy d/dx f`); they are merged only for a field the USER declared `c2` (words up to length 2) or `smooth`, and a
  result that contains a mixed partial in two orders is `conditions_not_satisfied` with `blocked`
  (`curl grad f`, `div curl A`, swapping `d/dt` and curl). The model never declares smoothness, `components` or time
  dependence itself. The origin and axes are `restrictions_latex` (where the coordinates break down), not statements
  about the field; a delta at the origin is not represented by `evaluate` (it answers the classical value and, for a point
  source, says so: `singular_hint`; the delta is the `distributional` action below). Explicit `components` are always text syntax. Conversion
  between systems (`convert`) is checked through Cartesian coordinates by an independent route and refuses abstract
  fields. `E`, `I` are allowed field names here (the electric field and a current). Diagnostics hold enums and
  counters only (`VectorDiagnostics`; the log allow-list has `coordinate_system`, `vector_action`, `operator_depth`).
  Scalar tools refuse an expression that mentions a declared vector field (`SCALAR_TOOLS`), and claims with `\nabla`,
  bold or arrowed letters, `\partial` or `\times` between non-numerals are `unverified` and never sampled
  (`claims.uses_vector_notation`); a name declared as a vector in words ("let a and b be vectors") is never sampled.
- Point sources and the 3D delta (`vector/singular_fields.py`, `vector/weak.py`, action `distributional`,
  `distributions/point_delta.py`, `docs/singular-fields.md`): the pure Coulomb family, `C (r - a)/|r - a|^3` under `div` or
  `C/|r - a|` under `lap`, with a constant strength and a constant **real** source (an undeclared constant is not
  assumed real). The delta is the typed head `PointDelta(a1, a2, a3)`, never a `DiracDelta` and never a product of 1D
  deltas; it is refused by every other operation and by `verify_equal` and the claim checker (`contains_distribution`), and
  every other vector action refuses a `DiracDelta`/`Heaviside`. The coefficient and the source are **read from the field
  by `match_kernel`**, never supplied by the model (the tool has no such argument) and never looked up. A result is shown
  only if the exact hypotheses of the shrinking-sphere argument (div = 0 away from the source, `F . n = C/eps^2`, `|F|`
  locally integrable) are symbolic zeros **and** the independent pairings of `weak.py` (four test functions with
  different values at the source, including 0 and one centred away; the flux through two spheres; tolerance `1e-7`) read
  from the *input* agree; the regularisation table is reported and never decides. `proof_status` is `derived`, never
  "proved": do not call it proved, do not loosen `PAIRING_TOLERANCE`, do not let the matcher and the pairing share code,
  and do not add a second family without its hypotheses, a wrong twin and a reference problem. A user's statement
  (`target`) is compared exactly (`holds`, `no_delta_term`, `different_strength`, `different_source`): `div(r/r^3) = 0`
  as a distributional identity, `= delta` and `lap(1/r) = +4 pi delta` are all rejected. Not supported: other singular
  fields, several sources, products, derivatives or compositions of the delta, other dimensions.
  For spherical radial fields h(r) r-hat/r^2 and potentials u(r)/r with a smooth profile, verify the regular term and
  the limit of the sphere flux separately. Include the regular term in every weak pairing and use the flux at
  each finite radius for its numerical check. In SI units the charge-density row scales the entire result by ε₀.
- Vector identities and controlled derivations (`vector/rules.py`, `context.py`, `steps.py`; actions `identities`,
  `apply_identity`, `substitute`, `apply`, `derive` of the same tool and endpoint). Identities are handbook entries
  (`math.vector_calculus`, check kind `vector_identity`, level `symbolic`): the checker evaluates `lhs - rhs` for
  abstract fields in Cartesian, cylindrical and spherical coordinates and requires an exactly zero component residual
  (`algebra.exact_zero`: the numerator reduced modulo `s^2 + c^2 = 1`) *and* the independent Cartesian reading to agree.
  `requires: [c2]` is a fact about the identity, not an assumption. The engine never reads the handbook: the knowledge
  layer hands over `VectorRule`s (`identities.vector_identity_rules`) and the API route and tool fill them in, a
  client cannot supply its own. The matcher only *proposes* (`rules.rewrites`); `Context.residual` decides, by
  evaluating the difference of the two *whole* expressions with both legs, so a mis-matched or wrong rule is
  `not_verified` and never shown; a rule that needs `c2` is `blocked` unless the user declared every field in the part
  that smooth, and a rule that lies about needing nothing is caught because the comparison itself needs the merge.
  Several matches are never resolved for the user (`path`); a rewrite is shown only at a path the user or tool named.
  A **premise** is a field equation the USER supplied (`Premise`): substituting it is `evidence="conditional"`,
  names it in `given`, is never called an identity or a proof, and Minerva never checks that it is true; several
  premises are never applied in an order Minerva picked (`premise` names one). `apply` (an operator on both sides)
  is an implication from the given equation, verified by the linearity residual. `canonical` pulls constants out of
  linear operators and drops operators of zero (each tidy is itself residual-checked). `derive` is a bounded search
  (depth 4, width 8, 400 states) over verified identity steps and premise substitutions: "not found" means nothing
  within the bounds. Results that use a premise go to `quoted_latex`, never `known_latex`. Benchmark cases cover
  identities, derivations, blocked, wrong-rule and ambiguous steps (`docs/vector-benchmark.md`).
- Electromagnetic derivations (`vector/em.py`, `vector/dimensions.py`; tool `electromagnetism`, action `em_derive`).
  Maxwell's equations and the other field equations are handbook entries with check kind `vector_equation`
  (level `dimensional`: units only, the operators contribute 1/length and 1/time) and `premise: true`: **premises the
  user adopts, never verified laws** (`identities.premise_options`, `premise_ids`). The model never adopts one for the
  user. A derivation is a `Template`: the premises it needs (matched *exactly*, else `conditions_not_satisfied` with
  `needs_premises`), routes (start, target) found by the general `find_chain` search over handbook identities and
  the supplied premises with every identity step residual-checked, and an algebraic combination
  `lhs - rhs = sum c_i (start_i - target_i)` checked by expansion. The final equation is then evaluated on **exact
  solutions of its premises** (plane waves in vacuum; fields built from random potentials with the sources they
  imply; harmonic potentials; Cartesian only): `ModelCheck` is "consistent with N exact solutions", never a
  verification, and a failure withholds the result. A result that used a premise is `evidence="conditional"`, lists
  it in `given`, goes to `quoted_latex` (never `known_latex`), and is never called an identity, a proof or a
  consequence of Maxwell's equations beyond the premises used; only `gauge_invariance` needs none and is an identity.
  The templates are tasks, not stored answers; do not add a template whose chain the search cannot find, and do not
  add a hardcoded result. Planned and not claimed anywhere: wave equations for the potentials, interface conditions
  (a pillbox needs the integral theorems), matter with a general constitutive relation. A failed `derive` search
  that skipped identities blocked on smoothness reports them (`blocked`, `needs_smoothness`). `ε0` and `μ0` are
  CODATA 2022 `stated` constants (measured, not exact); a test checks `mu0 epsilon0 c^2 = 1` within the uncertainties.
- Integrals (`vector/integrals.py`, action `integrate`): line, scalar line, flux, volume, and the gradient, divergence
  and Stokes theorems of **explicit** fields (an abstract field is `unsupported`; so is a field that depends on `t`)
  over a domain the USER gives, never invented: a curve and a surface are the three coordinates of the system as
  functions of parameters (the direction of increasing parameter; the normal `d_u r x d_v r`, so the order of `u` and
  `v` *is* the orientation, and swapping them changes the sign), a volume is a coordinate box whose six outward faces
  the engine generates, and Stokes' boundary is the rectangle's edges counter-clockwise in `(u, v)`. Each value is the
  agreement of two routes that share no scale factor: an exact pull-back integrated by SymPy (time-limited by an alarm)
  and a quadrature of the *input expression* read at Cartesian points by the `numeric.py` finite-difference evaluator
  (tangents, normals and the volume element are differenced from the Cartesian map; the quadrature runs at its own
  precision with a higher-precision integrand so finite differences add no noise). A disagreement is `not_verified`.
  No closed form: the value is a quadrature cross-checked by a second rule and **labelled a numerical approximation**.
  A theorem is two separately computed sides; "holds" means the sides agree. Hypotheses are `established` (by
  construction), `checked` (a finite scan of the domain: interior grid plus two probes near each end, because the ends
  are often coordinate singularities where the Cartesian reading is undefined for a smooth field) or
  `not_established`, **never proved**. A field with a pole on the domain (`1/r^2` over a ball containing the origin) is
  `unsupported` / `singular_in_domain` for the integral and the theorem alike; the flux through a surface that avoids
  the pole is computed. Faces of zero extent (`r = 0`, the poles of the sphere) integrate to exactly zero. Not covered,
  and not claimed: piecewise or discontinuous fields, surface charges, non-box volumes, differentiation under the integral.
- Electrostatics with the user's numbers (`vector/em_numeric.py`, tool `electromagnetism` actions `field`, `multipole`,
  `boundary_value`, `check_solution`; `VectorInput.action="em_compute"`, `em` = one of four typed problems). Charges,
  positions, densities, box sizes and boundary data come only from the USER; units k_e = 1/(4 pi epsilon_0); Cartesian
  only. Every result is two methods that must agree or nothing is shown: a point-charge field is the Coulomb sum, the
  negative gradient of the symbolic potential and a central difference of the potential as a number; a density field
  is the Coulomb integral for E against the difference quotient of the potential integral, and a field point in or at
  the edge of the source is `unsupported` / `field_point_in_source`; a multipole result states exact moments and
  *measures* the decay of the truncated expansion's error (never a bound); a rectangle boundary-value problem is a
  separated series against a finite-difference relaxation on two grids with a Richardson error, shown only if they
  agree (`solver_disagreement` otherwise) and always labelled a numerical approximation (Poisson only with zero edges);
  `check_solution` compares the exact residual with an independent five-point finite-difference Laplacian and reports
  which requirement fails, and is a check of that candidate, not a uniqueness proof. Do not loosen the agreement
  tolerances (the tests include a 5% perturbed relaxation). Fourier and Laplace transform methods, retarded Green's
  functions, FEM, FDTD and general PDE solving are planned and not implemented: say so, never improvise them.
- Perturbation series in time (`perturbation_series/`, operation and tool `perturbation_series` in the group `motion_series`, generic
  `field_tool` card, `docs/ode.md`): actions `equations` (each order's equation, unsolved), `solve` and `check` (the user's own
  terms: names the first order that fails and never the right term), `method` `regular` or `lindstedt` (solvability rows, limit
  cycles). Small parameter, order and conditions are the USER's, no default. The hierarchy is checked by a Cauchy integral in the
  small parameter of the original equation, a solution by per-order residuals, conditions and residual decay at 60 digits,
  a solvability condition by quadrature. A zeroth order that is not linear with constant coefficients lists the equations and
  solves nothing. Do not loosen the decay test; wrong twins (a sign, a factor, 1e-6) are in `test_perturbation_series.py`.
- Paths the user proposes (`trajectory/`, operation and tool `check_trajectory`, a group of its own, `field_tool` card,
  `POST /v1/compute/trajectory`, `docs/trajectories.md`): q(t) (and p(t)) put into the user's Lagrangian or Hamiltonian. The
  remainder of each equation of motion and the energy by exact substitution AND by central differences of the original L or H
  along the path, the action by two quadratures, and only with `reference` (the user asked) one numerical motion between the
  same ends. The system, momenta, paths, times and numbers are the USER's: missing momenta are a typed refusal that may suggest
  names, and what no user message states is labelled. It never proposes a path, never says "minimum" (a motion makes the action
  stationary) and names a failing equation without writing the right path. Constants with no declared sign are compared where the
  roots are real, and the row says so. When the user gives every number, the numbers decide before any assumed sign. Every size
  is relative (atoms, SI units: no absolute floor). Do not loosen the comparisons; wrong twins (a sign, a frequency, 1e-6) are in
  `test_check_trajectory.py`.
- Ordinary differential equations (`ode/`, tools and endpoints `ode_analyze`, `ode_solve_symbolic`, `ode_solve_numerical`;
  overview `docs/ode.md`). Derivative notation is read only in `ode/reading.py`. A closed form is shown only if it,
  put into the original equation with derivatives taken numerically, leaves a residual at round-off scale (and the
  symbolic leg is reported separately); "no closed form found" never claims none exists, and fewer constants than the
  order is "a family". A numerical run is shown only if initial values, an independent integrator, tolerance
  refinement, the integral-form defect and any verified first integral all pass, and is always an approximation on
  the given interval. A boundary-value result is "a solution", never unique. Series and perturbation results need the
  residual to fall at the claimed order (`_check_residual`-style: do not loosen it; tests include a 0.1% wrong top
  coefficient). Equilibria and stability are local, from the linearisation; non-hyperbolic means "the linearisation
  does not decide"; nothing says globally stable. Never invent initial conditions, parameters, intervals or the small
  parameter: the model asks (a user who hands the numbers of a numerical run over, as for `integrate_motion`, lets it choose;
  the small parameter is never delegated). A system written with names such as `y1` is `format: "text"` (`y1' = y2` or
  `dy1/dt = y2` for a name listed in `unknowns`); in LaTeX a name is one letter with a subscript. Multiple scales, Frobenius series, delay, partial and differential-algebraic equations
  are not implemented and must be refused, not approximated. The reference problems (`ode/benchmark.py`, run by
  `python -m minerva_engine.reference_benchmark`) take their answers from outside the solvers; add one for every new
  method. Diagnostics and `ode`/`ode_stage` events carry counters and fixed vocabulary only.
  A relation along the user's ODE is `check_identity(along=...)` (`ode/relation.py`, `docs/ode.md`): symbolic chain-rule
  leg and an independent integration leg, reported apart; `holds_along` needs a symbolic zero AND numeric agreement,
  `numerically_holds_along` is evidence, `does_not_hold` needs both legs to break it; the ODE comes from the arguments only.

- Approximations (`approx/`, operation `approximation`, tool `approximation`, endpoint `POST /v1/compute/approximation`,
  `docs/approximation.md`): SymPy and the formulas of the literature only **propose**. A candidate is shown only if a
  check that does not use the route that built it agrees (Cauchy estimates, residual decay at high precision, a second
  implementation such as `mpmath.pade` or `numpy.polynomial.Chebyshev.interpolate`, direct summation, quadrature of the
  original integral); otherwise it is `not_verified` and nothing is displayed. Errors are **measurements on sampled
  points**, never bounds, and "tolerance met" means on the sampled points; relative error is formed only away from zeros
  of the function. Evidence is `series_checked`, `numeric_estimate` or `bound_established` (continued fractions of a
  rational only); there is no "computed but not verified" result. The interval, point, period, tolerance, degrees and
  number of modes are the user's: they have no default (the tool schema says "never invent"), a missing one is a
  question (`domain_unspecified`), and the card form posts them through the direct route. The one convention a request
  may omit is stated in the result (`compare` expands Taylor and Padé about the interval midpoint, `piecewise` uses
  pchip). Asymptotic expansions are never called convergent; at a jump a Fourier series is reported with the Gibbs
  overshoot and no uniform convergence; a Padé approximant is not assumed better than Taylor, and a pole it has that the
  function does not is reported (`spurious_pole`, `pole_in_interval`). Interval methods refuse poles, undefined points
  and non-real values. Euler-Maclaurin must beat the plain integral and be consistent with the first neglected term
  against direct summation, and a symbolic upper limit is "checked for N = ...", never proved. Do not loosen
  `falls_at_rate` (slack 1.4), the 10^12 evaluation points of the asymptotic and Padé residual checks, `AGREE` in
  `chebyshev`/`legendre`/`fourier`, or the two-grid stability factor in `interval.py`; their tests include coefficients
  wrong by 1e-9. `strategy.py` is rules over the shape of the request, never a language model. Events and logs carry the
  method name and counters only (`approximation_log.py`).
- Variational calculus (`variational/`, tool and endpoint `variation`, `docs/variational-calculus.md`) works on a jet space
  (`jets.py`: unknown functions and their derivatives are registered jets with a total derivative `D`, never symbols
  recognised by a name suffix). The first variation keeps every integration by parts and the whole boundary form;
  a boundary term is removed only by a *fixed* condition on that very derivative at that very end (fixing `x` does
  not fix `x'`), an undeclared condition is never assumed, and the convention is `EL = sum_k (-1)^k D^k dL/dx^(k)`
  (the negative of `analyze_lagrangian` for n = 1). A result is shown only if finite differences of the *original
  action* along polynomial perturbations that do not vanish at the ends agree with it (`verify.py`); that is numerical
  evidence, never a proof (`symbolic_zero` stays false: SymPy's `euler_equations` is a reported second route). The
  parser hook (`build.JetBinding`) is off for every other operation; `\dddot` and `x^{(k)}` are derivatives only there.
  Interval, endpoint values, parameter values, definitions, trial paths and starting guesses are the user's: the
  model's `VariationArgs` has `analyze|first|second|first_integrals` and one numerical action, `evaluate`, with `paths`
  and `values` from the user's messages (`agent/variation_paths.py`: a path or value no user message states is labelled
  "assumed by the assistant" on the card and in the tool text; a label, never a refusal). Every other number and every other
  numerical action runs from the card form through the direct route (`ToolContext.numeric`). `evaluate` splits a path at its
  corners and singular points (`pathvalue.py`) and shows a value only if two quadratures with different panels and a
  different change of variables at a singular end agree; a jump of a function the integrand differentiates, or of `x'` under an `x''`, is refused (the momentum in `p x' - H` may jump: piece by piece, with a note), a path without a value is named and left out while the others keep theirs, an
  action is called infinite only on measured growth, no principal value is taken, and an undecided end has no value. Do not
  loosen `INTEGRABLE`, `DIVERGENT` or `AGREE_REL`; wrong twins (1e-6 in a rule or a derivative, a missed corner) are in
  `test_variational_paths.py`. Panels for `evaluate` and `curve_motion` are chosen from Arb
  enclosures of the exact integrand (`panels.py`), never from sampling, so a feature of any width inside the interval gets
  panels; what cannot be resolved within the cap is refused. The enclosures choose panels and prove nothing. A function
  without an enclosure rule keeps the sampled panels. `solve` shows a path only if its refinement sequence
  converged and the first variation of the original integrand vanishes along admissible perturbations (method B
  discretises the action, method A solves the derived equations by collocation; they share no discretisation);
  disagreement is reported as two paths. A stationary path is "found from this starting guess", never unique and
  never called a minimum. `classify.py` returns facts only (no member says "minimum"); a limited set of positive
  directions proves nothing, and the sufficient conditions are listed as not established. Do not weaken `fd_table`
  (its tests include a 1e-7 error, an exact quotient and a noise floor), `check_discretisation` or the certification
  of directions. The benchmark corpus is `variational/benchmark.py` (`make bench-variational`; `--check` in tests).
  The integrand may spell the derivative of an unknown `x` of the independent variable `y` as `\frac{dx}{dy}`,
  `\frac{d^2x}{dy^2}`, `x'`, `x''`, `\dot{x}`... (only here; see the LaTeX conventions). Every numerical leg takes its
  sample setting from `verify.regular_numerics`: with symbolic bounds it walks a fixed ladder (sampled, entirely positive,
  entirely negative, reseeds) until the action's quadrature is at round-off, because an interval across a singularity
  (`1/sqrt(y)` at 0) makes every finite-difference comparison inconclusive; the user's numeric bounds are never replaced.
  "Did not pass" is said only for a real disagreement; an inconclusive check is "could not be checked" (still
  `not_verified`, never shown). `VariationReport.input_latex` (the integrand as read) is on every status after a parse.
- Finite sums, products and indexed data (`indexed/`, operation `sums`): the parsers refuse `Sum`, `Product`, `x[i]`, `\sum`,
  `\prod` and `E[...]` unless the operation opts in (`Builder(allow_sums=...)`, default off), and every pointwise checker
  (`verify_equal`, `check_derivative`, `check_antiderivative`, `check_definite`, `verify_equal_nc`, the rule matcher,
  `domain_restrictions`, claims) refuses them through `indexed.guard.contains_indexed`: sampling one number per symbol gives
  every `x[i]` the same value, so `sum x_i^2 = (sum x_i)^2 / n` "agreed". Do not remove those guards or route a sum through
  a sampler. A rewrite is shown only if original and result agree on **explicit instances** (`indexed.instantiate`: the sums
  expanded by us, never `Sum.doit`/`simplify`, at several sizes that always include n >= 2, one fresh symbol per element)
  under the ordinary sampled check and symbolic zero; it is worded "checked for n = ...", never "proved for every n".
  Ranges must be provably non-empty (`range_not_provable` otherwise), indices are bound once (no shadowing, no use outside
  the sum), at most two nested, an infinite sum is read by the `sums` operation only (next paragraph), and `x_{ij}`/`x_{i,j}` are refused as ambiguous.
  `check_identity` routes an equation that contains `\sum`/`\prod` to this same instance checker
  (`identity_check._check_indexed_identity`): agreement is `numerically_equal` worded "checked for N = ..." (never
  `proved_equal`), a disagreement confirmed at an instance is `not_identity` with elements named `x_{1}`; `differentiate`
  of a sum is routed to `sums` `differentiate` (first order, one variable, not the index). Reading rules, all closed:
  `\bar{x}` is the plain symbol `x_bar` unless the call lists `x` in `sample_means`, and then it is the mean over the one
  range of the sums over `x_i` (none or several ranges: `sample_mean_range`); `\text{..}`/`\hat` in a subscript are names;
  `N(x | mu, v)` / `\mathcal{N}(x | mu, v)` is the Gaussian density with VARIANCE `v` (nonnegative provably), any other
  applied form is `named_density_form`, a bare `q(x_i)` is `ambiguous_notation` (never a product), `\sum_x` with no
  bounds is `sum_range_missing`, a primed index is `prime_notation`; an index declared only integer/positive is accepted.
  A numeric range holds at most 64 terms, except in `evaluate_constant` of a sum of rational numbers (no symbol, product,
  nesting or indexed data), which is added up exactly for up to 5000 terms (`build.MAX_CONSTANT_RANGE`) and shown only if
  the same terms added at 60 digits agree; a total of more than 120 digits is given as a decimal (status `unchanged`), never as a fraction.
  Any other un-nested sum or product of plain numbers (logarithms, roots, up to `build.MAX_DECIMAL_RANGE` = 100000 terms) has a decimal only:
  its terms taken forwards at 30 digits and backwards at 60 must agree to 18, else `not_verified`; it is worded as a number, never a closed form.
  A range between two symbols whose order the user stated is written `h = k + d` with `d` a positive integer (the refusal says so).
- Infinite series (`indexed/infinite.py`; `Builder(allow_infinite_sums=...)`, on only for `sums` with `evaluate_constant`, `expand` or
  `check`): one index, alone, no indexed data. Convergence is decided on the terms (limit of `|a(n+1)/a(n)|` below 1, a rational
  term falling at least like `1/n^2`, or an alternating rational term falling to zero); anything else is refused as undecided and
  a divergent series has no value. `|u| < 1` is a condition of the result, established only from the declared assumptions. SymPy
  only proposes the closed form: it is shown only if partial sums of the original terms at sampled parameters inside the region
  agree to 1e-25. It is worded "checked numerically", never proved. Do not add a sum the convergence test does not
  decide or a comparison that evaluates the proposal on both sides; wrong twins are in `test_infinite_sums.py`.
- Expectations (`stats/`, operation `expectation`): `E`, `Var`, `Cov` are unevaluated functions of **declared** random
  variables (`random`); an undeclared symbol is a `parse_error`. Independence is never assumed: `independent` groups are
  the only source of it, a result that used one is `conditional` ("holds given ...") and Minerva never checks the premise,
  and a result is shown only if it agrees with the original on explicit finite joint distributions with exact weights that
  are dependent unless independence was declared (`stats.pmf_check`). Only one independence group is modelled.
- Gradients of matrix functions (`matrix/mexpr.py`, `matrix/gradient.py`; actions `gradient`, `jacobian`, `hessian` of
  `matrix_calculus`, plain-text syntax only): built by differentials (never SymPy's matrix `diff`, which returns 0 for
  `log det`), over the **reals**, and shown only if central differences of the original function at random matrices of the
  declared sizes agree. A symmetric or positive definite variable gets the gradient *within the symmetric matrices*
  (Frobenius), the candidate must itself be symmetric (a directional check cannot tell the unconstrained gradient from its
  symmetric part), and `2G - diag(G)` is a separately verified, labelled alternative; the unconstrained gradient is never
  returned for a symmetric variable. `inv`, `logdet` and the derivative of `det` of a matrix need it declared invertible
  (`invertibility_not_declared`); declarations are checked against explicit entries; products are never reordered; a 1x1
  product is a scalar factor (so is a declared 1x1 matrix such as `beta`, as one factor, when the chain is not conformable with it) and an
  ambiguous grouping is refused; a product whose shapes fit no grouping is still a shape error. A name that is not in `matrices` is a scalar
  symbol (assumptions on it are accepted and, over the reals, change nothing); a name in `matrices` that also carries scalar assumptions is refused
  with the fix (remove it from `matrices`, or drop the assumption), never read as a scalar. `m^T`, `X^{T}`, `(x - m)^\top`, `inv(A)^T` is read as
  `transpose(...)` only after a declared matrix/vector, `inv(...)`/`transpose(...)` or a parenthesised expression that mentions a declared
  matrix, and only when `T` is neither a declared matrix nor a symbol with assumptions (`matrix/transpose_notation.py`; a `Normalization` of kind
  `transpose_notation` on the result's `reading`; inverse: corruption operator `syntax:transpose_notation`, run on gradient calls by
  `test_argument_corruption.py` because the PR-tier benchmark has no gradient reference call); any other `^T` is refused with "write
  transpose(m)". `X.T` after a declared matrix is read as `transpose(X)` the same way (kind `transpose_notation`; any other attribute, `X.shape`, `X.I`, is refused as `matrix_attribute_unsupported` with the supported spellings). LaTeX for the matrix plain-text actions (`gradient`, `jacobian`, `hessian`, `identity`) is read only by a closed, all-or-nothing rule set (`matrix/input_reading.py`, one `matrix_latex` Normalization with the whole text before and after): a declared name's own LaTeX spelling (`\\Sigma_{XX}` for `Sigma_XX`), `X^{-1}` of a declared matrix or a group that mentions one (`inv(...)`; a scalar `s^{-1}` and `e^{-1}` stay powers), `^T`/`^\\top`, `\\operatorname{tr}`/`\\mathrm{tr}`/`\\text{tr}`, `\\det`, `\\log\\det`/`\\log|X|` (`logdet`; a function word takes the one factor after it, `tr A B` is refused as ambiguous), `\\cdot` and two factors side by side (`*`, only where both contain a declared name) and `\\left(`/`\\right)`; anything else (`\\frac`, `\\mathbf`, `_{i}`, an undeclared name) leaves the text as sent and the refusal with the plain-text form (`mexpr.plain_text_form`, a hint, never run) stays; inverses: corruption operators `syntax:matrix_latex`, `syntax:transpose_attribute`. Scalar `log`, `ln` (the same), `exp` and `sqrt` are read in these actions (`mexpr.SFun`) only of a scalar: a number, a scalar symbol, a `tr`/`det`/`logdet` result or a 1x1 product; `log` of any other matrix is refused naming its shape (`logdet(X)` is log |det X|). Over the reals a point where `log` or `sqrt` is outside its domain is skipped by every check (`Singular`), never counted as agreement, so no usable point is `too_few_points`. The closed LaTeX rules also read `\log(...)`, `\ln(...)`, `\exp(...)`, `\sqrt{...}`, `\exponentialE^{...}`/`\mathrm{e}^{...}`, `\frac{a}{b}` (a matrix denominator is still refused by the parser), `name_{12}` as `name_12`, thin spaces, and factors side by side where one is a number or scalar name (two scalars too; a name touching `(` is a call, never a product). A bold spelling of a name the call declares (`\mathbf{x}`, `\boldsymbol{x}`, `\boldsymbol\Lambda`, `\bm{x}`) is that matrix (`read_bold_names` renames the declaration, `variable`, `invertible` and the text, shown as a `matrix_latex` normalization); an undeclared bold name is left and refused. A sum of a scalar (or 1x1 product) and a larger matrix is refused naming the clashing shapes. `I` is never guessed: it becomes `eye(n)` (a shown `identity_symbol` Normalization) only if exactly one declared square size n (1 to 8) makes the expression read with shapes that match, and is otherwise refused as `identity_matrix_size` with the declared sizes (`syntax:identity_symbol`; a declared `I` or an `I` with an assumption is left alone). Index notation (`x_i`, `L_ii`, `A[i, j]`, `sum_i`, `sum_j(...)`) is refused as `index_notation` with the whole-matrix spellings (`transpose(x)*y`, `tr(L)`, `A*x`), never rewritten; an undeclared variable and a sum of different shapes say how to declare a vector (rows n, cols 1) and which shapes clashed (`undeclared_matrix_name`, `matrix_shapes_differ`). A definition list
  or an equation (`Sigma = ..., m = ...`) with "send one expression; define Sigma as a matrix or substitute it". `logdet` means log |det|. The symbolic leg is not run.
  Matrix-valued functions have no gradient here (`non_scalar_gradient`). Python reserved words are names here (`lambda`,
  `in`: `mexpr._KEYWORD`), `eye(n)` is the identity, and text that does not read says where a `*` is missing (`unreadable_message`).
  `assumptions: {"X": ["real"]}` for a declared matrix of a gradient/jacobian/hessian/identity call is dropped by
  `arguments._real_matrices` (a shown normalization: those actions are real already); any other assumption on a matrix stays refused.
- Matrix identities (`matrix/identity.py`, action `identity` of `matrix_calculus`, plain text, one equation `lhs = rhs`):
  whether an equation with `inv`, `transpose`, `tr`, `det`, `logdet`, `eye(n)` holds at random real matrices of the declared
  sizes and structure (`symmetric`, `positive_definite`, `structure` identity/diagonal/orthogonal for an abstract square matrix, or explicit
  entries with symbolic parameters sampled as nonzero reals), at 40 digits, six usable points; a disagreement counts only if it
  survives 80 digits (`not_an_identity`), a point where an inverse does not exist is skipped and never counted (fewer than six:
  `too_few_points`, never agreement), and the result is `evaluated=false`, `result_kind: identity`, never numbered or reused. It is evidence for
  the declared sizes and structure, not a proof (`symbolic_zero` None); 1x1 matrices behave as numbers and the result says so. **A name
  that is neither a declared matrix, a parameter of an explicit entry nor a scalar with an assumption is refused
  (`undeclared_matrix_name`)**: reading an undeclared matrix as a number accepts `S A S = A S S`. An inverse of a declared matrix
  needs it in `invertible` (or positive definite/orthogonal/identity, or numeric entries that show it); a sum or product inside `inv` is checked where it exists.
  `commuting`, `self_commuting` and `depends_on` are refused, not ignored. `structure` is read by `identity` only: every other
  action refuses it (`matrix_structure_unsupported`), and the actions that read LaTeX (`evaluate`, `simplify`, `differentiate`, `integrate`,
  `evolve`) refuse `inv(`, `transpose(`, `\operatorname{inv}`, `^T`, `^{-1}` of a matrix and `\mathbf` with a typed diagnostic
  (`matrix_function_unsupported`) naming `identity` and `gradient`: before this, `inv(Q)*Q` was read as the letters i, n, v and Q and shown
  as "verified". `matrix_calculus` keeps no declaration between calls: a name the conversation declared as a matrix and this call uses
  without declaring is refused (`tools._redeclare_refusal`, `undeclared_matrix_name`) with the matrix to add. A 1x1 product (`H Q H^T`) plus a
  declared 1x1 matrix (`R`) is one number, and `inv`/`transpose`/`tr`/`det` of such a number is read as that number's reciprocal or itself.
  Wrong twins (a sign, a missing inverse, a reordered product, a generic matrix where orthogonal is needed) are in `test_matrix_identity.py`.
- Definitions and larger identities (`matrix/definitions.py`, field `definitions` of `matrix_calculus`, actions `identity`, `gradient`,
  `jacobian`, `hessian` only; other actions refuse it with `matrix_definition_invalid`): a block that is an expression of
  declared matrices (`{"Sigma_hv": "W_h*Sigma_0*transpose(W_v)"}`) is replaced, exactly and in parentheses (one pass, whole
  names only), by its expression before anything is parsed or checked, so the identity is checked for the matrices it really
  names; definitions may use earlier definitions, a cycle, a name that is also in `matrices` or has assumptions, a function word
  (`inv`, `T`, `I`...), an equation or an unreadable/non-conformable expression is refused with the typed code
  `matrix_definition_invalid` (reasons `definition_cycle`, `definition_name_clash`, `definition_name_invalid`,
  `definition_unreadable`). Each use is a shown `matrix_definition` Normalization and the used definitions are listed on the
  result (`definitions`, `assumptions_used`: name, expanded text, shape). `X^T` is read as `transpose(X)` for a declared
  matrix and for a defined name only (closed rule, `transpose_notation`); on any other name it stays refused. `invertible` may
  name a defined matrix (dropped: the inverse of its expression is checked where it exists, singular points skipped). Identity,
  gradient, jacobian and hessian take at most 12 matrices (`MAX_MATRICES`), the exponential/integral/evolution actions 6; beyond
  that the call is refused as invalid arguments naming the limit. A stationarity equation sent to `gradient` is refused as
  `equation_not_expression` with what to send instead (never solved). Wrong twins: `test_matrix_definitions.py`.
- Probability families (`stats/families.py`, operation `statistical_model`, action `moments`): a family is a parameter list
  with constraints, a support and a density, nothing else; no estimator, moment or posterior is stored. Moments come from
  `integrate`/`summation` (a size parameter is fitted from exact sums and verified at further sizes) and are shown only if
  mpmath quadrature or summation of the density agrees at sampled parameters and the density normalises. **Absolute
  convergence is established first** (`Numeric.absolute_moment_exists`: the tails of |x|^k f must shrink), because quadrature
  "agrees" with a divergent integral; such a moment is `convergence_not_established`. Parameter constraints are decided by
  `stats/domain.py`: provably violated is `parameter_invalid`, undecidable (`0 < p < 1` cannot be an assumption) is a premise
  of the result, never silently true: `statmodel._premise_unestablished_constraints` (every action) turns an unestablished
  constraint of a parameter the user GAVE (`Condition.role == "given"`, a prior's hyperparameters included, `parameter: "prior:<name>"`; the posterior check samples only inside the prior's parameter space) into a premise and the result and its steps into
  `conditional` (quoted, never `known_latex`; `run_statistical_model` repeats the rule), so a symbolic Normal variance with
  no positivity declared or a symbolic Bernoulli `p` is conditional. The constraint of a parameter being ESTIMATED
  (`role == "estimated"`) is the estimator's admissibility, never a premise about the input (#233). `Numeric` binds parameters through dummies: a parameter named `beta` shadows mpmath's.
- Statistical derivations (`stats/likelihood.py`, `mle.py`, `fisher.py`, `posterior.py`; operation `statistical_model`):
  **observations and the sample size are read once, by `stats/observations.py: read_count`** (called by `read_model` for every
  action but moments, before any computation): `sample_size` is digits >= 1 or a plain name that is not the data or a
  parameter (else `sample_size_invalid`; never a symbol named `-1`), `data` fixes the count (`sample_size_conflict`,
  `no_observations`), every concrete value must lie in the family's support with its own open or closed ends
  (`Family.support_open`; a fraction for a Poisson count, Beta 0 or 1: `observation_outside_support`), a symbolic bound
  that cannot be decided is an unestablished condition and a bound of an estimated parameter is the estimator's. Fisher
  information uses the same count (iid unless it is exactly 1; only a symbolic count is sampled by its check). Do not
  give a likelihood, estimator or information its own reading of these fields.
  **independence is never assumed** (`iid` must be stated, else `independence_not_declared`, and a result that used it is
  `conditional`); a prior is an assumption of the result and the result says so. Estimators are derived by solving the score
  equations of the expanded log-likelihood (triangular systems only) and shown only if, on explicit data inside the support,
  the score of the **direct** log-likelihood (sum of log densities, central differences) vanishes there, the point is inside
  the parameter space and the Hessian is negative definite (second differences). `global` needs a symbolic proof of concavity
  on the whole parameter space; otherwise `local` (proved at the point, or `measured`, saying so). A candidate estimator may
  not depend on the unknowns it estimates, and a stationary point that is not a maximum is rejected. An estimate outside the
  parameter space for the data is `candidate_inadmissible` (no MLE shown); a family whose support depends on the parameter
  is `regularity_not_satisfied`. Fisher information is -E[Hessian] with derived moments, checked against the variance of the
  score by quadrature (tolerance 1e-9: a 1e-6 error must be rejected). Posteriors are found by kernel matching, never from a
  conjugacy table, and checked against prior x likelihood normalised by quadrature. Do not loosen those tolerances or add a
  hardcoded estimator, information matrix or posterior; `docs/statistics-benchmark.md` and `stat-benchmark` measure them.
- The bivariate Normal (`stats/mvn.py`, `stats/mvn_models.py`, operation and tool `multivariate_normal`, endpoint
  `POST /v1/compute/mvn`, `docs/multivariate-normal.md`, issue #229): a mean and covariance of **two** components the
  user gives (text syntax; nothing defaulted, independence of the components never assumed) and one action (`density`,
  `moments`, `marginal`, `conditional`, `affine`). The covariance must be exactly symmetric (never symmetrised);
  positive definiteness is decided by the leading minors: provably false is `not_positive_definite`, a zero determinant
  is `singular_covariance` (`unsupported`, no pseudoinverse), undecided is an unestablished condition that makes the
  result conditional; a map A without full row rank is `map_singular`. Results are exact algebra (adjugate inverse,
  Schur complement, `A Sigma A^T`) shown only if SciPy quadrature of the printed result **read back** agrees with a
  density built in floating point from the numeric mean and covariance (NumPy inverse and determinant), relative
  1e-9 with an error estimate ten times smaller (a quadrature that cannot reach it is no agreement), at one point for
  a numeric model and at least three sampled points otherwise; worded "numerically checked". Three or more components
  are `dimension_unsupported`: the nested quadrature took minutes per integral in 3-D (measured); do not raise the cap
  without an independent check that fits the time limit. Wrong twins (dropped off-diagonal term, missing determinant,
  1e-6 factors, Sigma_11 for the Schur complement, the other variance, `A Sigma A`) are in `tests/test_mvn.py`.
- Plots (`plot/`, operation `plot`, endpoint `POST /v1/compute/plot`, `docs/plot.md`, issue #235): an expression of one
  variable over a window the user gives (`window_missing` otherwise; every other symbol must be a number:
  `not_numeric`), or a registry family with numeric parameters (read by `statmodel.read_model`; an unestablished
  condition travels as a premise). A plot shows samples and is never a proof. Every sample is evaluated in floating
  point and with mpmath at 30 digits; a disagreement is decided at 60 digits or left a gap (`evaluators_disagree`).
  Non-finite and non-real values are gaps, never joined across, and are listed (`pole`, `undefined`, `non_real`); a jump
  refinement cannot resolve is a pole only if the function leaves the range of its neighbours in between. Only a
  registry family is a density (or mass points if discrete); an expression is never normalised; outside its support a
  density is 0 whatever its formula gives. A window the engine chooses for a family holds all but 1e-6 of the
  probability, and the tail is measured and reported; a window the user gives is used as is.
  In the chat (tool `plot`, its own group `plot`; card `plot`; direct route `/v1/chat/conversations/{id}/tools/plot`)
  nothing a plot shows is evidence: no `known_latex`/`quoted_latex`, no equation number, no `@rN`, evidence reason
  `sampled` (never `verified`, never accepted). The window and numbers are the user's (a missing window is asked); a
  value no user message wrote is labelled "assumed by the assistant". `LinePlot` draws optional segments as separate
  paths; a caller that passes none draws as before.
  Contours (`plot/contour.py`, `PlotInput.contour`, part 3 of #235): a numeric mean and covariance (read by `stats/mvn.py`'s
  `_Model`, so the same refusals) and the probabilities the USER names (no default: `probability_missing`; the tool and the
  card ask). The ellipse enclosing p is Q = c_p = -2 ln(1 - p) at density level (1 - p)/(2 pi sqrt(det S)), axes
  sqrt(c_p lambda_i). It is shown only if three checks independent of the eigen-decomposition pass (vertices have Q = c_p to
  1e-9 by NumPy's inverse; the enclosed probability by quadrature over the periodic spline through the vertices agrees with
  p to 1e-7; the grid equals SciPy's density and peaks at the smallest-Q cell), else `not_verified` and nothing is drawn.
  Do not replace the spline by chords (1e-5 off) or loosen the tolerances; wrong twins are in `test_plot_contours.py`.
- Statistical mechanics (`statmech/`, tool `statistical_mechanics`, endpoint `POST /v1/compute/statmech`, docs
  `docs/statistical-mechanics.md`) builds a canonical partition function and derives every thermodynamic quantity by
  one generic route: differentiate ln Z with the other state variables held fixed. Do not add a per-system or
  per-quantity formula (heat capacity is dU/dT, pressure is -dF/dV at fixed T; the ideal gas result must come out
  of the Hamiltonian). A held-fixed set that is not exactly the other state variables is `ensemble_mismatch`.
  A formula is shown only if every deciding check against the independent oracle (`oracle.py`: direct enumeration
  with log-sum-exp and a tail test, adaptive quadrature with an error estimate, finite differences of the
  *enumerated* quantity) agreed; an undecided symbolic zero is "undecided", never a refutation, and "proved" is
  used only with a symbolic zero. Do not make the oracle reuse the symbolic route, loosen its tolerances or let a
  quadrature without an error estimate pass: the tests include a formula off by 1e-9. Convergence is never
  assumed: an infinite sum needs the ratio test for every beta > 0 (above 1: `divergent`; inconclusive:
  `convergence_not_provable`), an integral must be evaluated by the verified definite integrator under the declared
  assumptions, and the energy must be bounded below so that differentiating under the sum or integral is justified.
  Parametric integration bounds are mapped exactly onto numeric ones with the Jacobian; keep doing that here
  (the integrator now accepts symbolic bounds, but statmech's own exact mapping is what its checks rely on). A classical Hamiltonian is split term by term and a
  term that couples two variables is `not_separable`; no normal-mode change of variables is attempted. The
  phase-space cell and whether copies are indistinguishable are conventions only the user chooses: they have no
  default and are not arguments of the chat tool (they arrive through the card, `ToolContext.statmech_answers`, or, for the
  cell and distinguishability only, from the user's own typed phrase read by `statmech_conventions.read_conventions` and
  quoted in the result's notes), a missing one is `convention_unconfirmed` with the question, and indistinguishable copies are the classical-limit
  `N!` counting, never exact Bose or Fermi statistics. Numerical values and sweeps are the user's too. A series or
  integral without a closed form is `numeric` only, never an identity. The fluctuation-response relation needs
  `dE_i/dh = -A_i` with `A_i` independent of `h` (`coupling_not_linear` otherwise). Text syntax reads `E` as Euler's
  number: a density-of-states energy is `En`. Diagnostics and logs hold stage names, counts and the enumerated
  reasons only, never an energy or expression (`logging.ALLOWED_FIELDS`, a test enforces it); add a corpus case in
  `statmech/benchmark.py` for every new system kind, quantity or refusal. Quantum matrices (at most 4x4, `quantum.py`)
  are never reordered and never assumed to commute: Hermiticity and `[A, H] = 0` are checked and reported, the first
  derivative of ln Z with a coupled parameter is beta times the mean (trace cyclicity), but a second derivative and a
  covariance of non-commuting operators are refused (`operators_do_not_commute`: it is the Kubo-Duhamel covariance,
  not `beta^2 Var`); the oracle is `mpmath.expm`/`eigh`, never the symbolic eigenvalues. The ensemble is never
  substituted (`ensemble_mismatch`): grand canonical needs an occupation system (Bose needs mu provably below every
  level), its state variables include mu and a derivative must hold exactly the others fixed (the oracle enumerates
  occupation numbers; classical counting needs the Gibbs correction `-sum p ln(p n!)` in its entropy), and microcanonical
  counting is exact (generating function checked by two other algorithms) with a finite-difference temperature and a
  *measured* comparison with the canonical ensemble, never assumed equal. An approximation (`approximate`) is never
  an identity: it reports assumptions, parameter, claimed order, validity and a measured error table (a measurement,
  not a bound), its claimed order is a deciding check, and it is `asymptotic`; `high_temperature` is verified with
  `check_series` and refused where ln Z is not analytic at beta = 0, `low_temperature` needs a decided level order,
  `stirling` needs an indistinguishable-copies ln N!, `thermodynamic_limit` needs a chain with a symbolic length.
  Quantum gases (`quantum_gas.py`, methods `sommerfeld`, `fugacity`, `bec` of `approximate`): a power-law density of
  states `A En^a` per internal state, `degeneracy`, `number_density` and `gas_statistics` are the USER's with no default
  (typed refusals); results are shown only if mpmath quadrature of the exact Fermi-Dirac or Bose integrals agrees with the
  truncated series at the claimed order, "checked numerically"; BEC with `a <= 0` is a `divergent` refusal.
  The chain's transfer matrix is verified against brute-force enumeration of every configuration (at most 14 sites).
  Sample points are generic (never exactly zero): closed forms from eigenvalues and derivatives are 0/0 at special
  points. Not supported yet (reported by `analyze`, never guessed): saddle-point and Laplace methods, Legendre
  transforms, mean field, quantum systems beyond 4x4, interacting classical systems and open boundaries.
- Exact numbers from the user's numbers (`numeric/`, operation `numeric`, tool `evaluate_numeric` alone in the group
  `numeric`, card `numeric`): an expression at given values, list summaries, distances and nearest centers, and
  precision/recall/F1/accuracy of a binary confusion matrix. Numbers are integers, decimals (read exactly: 0.1 is
  1/10) or fractions, bounded in count and size by the schema; a value of `evaluate` may also be a closed real constant of
  numbers, roots and pi (`\sqrt{3}`, `compute._constant`), never a symbol or a unit. Every value is exact and shown only if an independent
  second implementation agrees (mpmath at 80 digits on the ORIGINAL parsed expression, never the simplified one; a
  two-pass mpmath variance against the exact one-pass formula; NumPy for median/min/max; F1 as a harmonic mean);
  otherwise `not_verified` and nothing is shown. An undefined point (division by zero, log 0, a denominator the
  parser cancelled while reading) is `undefined_at_values`, never NaN; a value that contradicts a declared assumption
  is refused. Scalar evaluation reports a real sign when the exact result and independent computation agree on it.
  This sign applies to the submitted expression at the given values. The variance kind is the user's
  (both, labelled, when unspecified). Wording: "computed exactly from the
  given numbers", never an identity; only an evaluation's value is numbered (`SINGLE_RESULT`), summary rows and
  metrics are not, and nothing has a result id. Wrong twins for every action are in `test_numeric.py`.
  `evaluate` of a finite `\sum`/`\prod` runs `sums` `evaluate_constant` with the values put in (`SumsInput.values`, not a model
  argument); `evaluate_rows` marks an undefined row (and gives no total over it) and shows the others; a call with only an
  expression and values and no `action` is read as `evaluate`.
  Action `root` (`numeric/roots.py`): one root of an equation or expression of one variable in a bracket the USER gives (no
  default; `invalid_bracket` otherwise). A 1001-point scan must find exactly one sign change (`no_sign_change`, `several_roots`
  with the sub-brackets, a pole is `undefined_at_values`); bisection at high precision is cross-checked against mpmath's
  Illinois method, the sign change at root -/+ a small step is confirmed at 60 and 120 digits and |f(root)| must be tiny
  against the terms. Worded "found numerically in [a, b]", never exact, never numbered, no `known_latex`. Greek names
  (`\theta`, `θ`, `theta`) are one symbol in every name field including ODE `conditions`/`compare_with` (`name_spelling`).
  A convergent improper definite integral with no closed form and no free symbol carries a labelled numerical estimate
  (`integration_strategy/numeric.py`: two unrelated rules, exponentially mapped ends confirmed by QUADPACK), never a formula.
- Tensor support is exactly what `sympy.tensor.tensor` does (monoterm symmetries). Multi-term
  identities (Bianchi) are out of scope for abstract-index tensors and must be reported as such; explicit
  components in coordinates are `geometry/`, where the Bianchi identities are checked numerically.
- User input is never executed: no `eval`/`exec`/`sympify`/`parse_expr`. A text-syntax decimal is read from the digits
  as written (`ast.get_source_segment`), never through a binary float: `14.134725141734693790` keeps all 20 digits. Parsers are
  `latexparse.py` and `textparse.py`, building SymPy trees through `build.Builder`.
- All computation runs in the sandbox (`sandbox.py`): child process, wall-clock timeout, rlimits,
  concurrency cap. Add new operations to `ops.OPERATIONS` and call them via `Engine`.
- LaTeX conventions: two or more digits after an unbraced `^` or `_` (`x^10`, TeX's `x^1 0`) are refused (`unbraced_digits`,
  recoverable; only `\frac12` splits digits). `\gamma` is the Greek letter, a plain symbol (a damping rate); the Gamma function is `\Gamma(x)`, and in
  text syntax `gamma` stays the function (a bare `gamma` there is refused), so a result is re-read from LaTeX, not text.
  `\hbar` and `\ell` are plain symbols too. Everyday notation read in LaTeX: `\binom{n}{k}`, the postfix factorial `n!` and
  double factorial `n!!` (a third `!` is refused; `x^2!` is not guessed), `\lfloor x \rfloor` and `\lceil x \rceil`,
  `\operatorname{floor}`, `\operatorname{B}(a, b)`, `\operatorname{erf}`, `\operatorname{erfc}` and
  `\operatorname{polygamma}(k, x)`, and the generalised hypergeometric function in the form the printer writes it (`{}_{2}F_{1}\left(\begin{matrix} a, b \\ c \end{matrix}\middle| {z} \right)`) or as `{}_2F_1(a, b; c; z)` (`latexparse._hypergeometric_source`: the upper and lower counts must match p and q, at most four each, never padded or guessed), so a result `integrate` prints can be passed to another tool; text syntax has `floor(x)`, `ceil(x)`, `binomial(n, k)`, `Beta(a, b)` and
  `polygamma(k, x)`. The Bessel functions J, Y, I and K are read only as `\operatorname{K}_{\nu}(z)` or `\mathrm{K}_{\nu}(z)` (the order is a required subscript, the argument is in brackets) and
  `\operatorname{besselk}(\nu, z)` (also `besselj`, `bessely`, `besseli`; text `besselk(nu, z)`); a bare `K_{1/2}(z)` stays an undeclared applied function and its refusal names the spelling that is read (`claims.bessel_hint`). K has its branch cut on the negative real axis, so an identity such as `K_{1/2}(z) = \sqrt{\pi/(2z)}\,e^{-z}` is judged true for `z` declared positive and not for a bare complex `z`, where the probe on the cut finds a real disagreement. A bare `floor(` in LaTeX is refused with `\lfloor ... \rfloor`. `\sum` and `\prod` outside the
  `sums` operation are refused with `InputCode.SUM_NOT_READ_HERE` (suggestion `sums`: a pointwise check would give
  every term one value), a prime (`x'`) with `PRIME_NOTATION` (the names that are read, `x_{p}`: a primed letter is
  never guessed to be a new symbol, because it may be a derivative), a Leibniz fraction outside `variation` with
  `DERIVATIVE_NOTATION_NOT_READ` (the tools that read derivatives), a sum's own index in the assumptions with
  `BOUND_INDEX_DECLARED`. A value of `evaluate_numeric` may be a product of plain numbers (`23*1.66e-27`, multiplied
  exactly and shown as read); a number with a unit (`10 Pa`) is refused and says so.
  Lowercase `e` is Euler’s number in both syntaxes. Rename a variable such as charge to `q`. Indexed `e_1` remains a symbol.
  `i`, a bare `E` (an energy) and a bare `I` (a current) are plain symbols (`E(t)` follows the rule of every undeclared
  applied name; in text syntax `E` and `I` stay the constants); `\exponentialE` / `\imaginaryI` / `\pi` are
  constants; `\sin 2x` and `\sin^{-1}` are rejected as ambiguous. So is every argument without brackets that a
  symbol or a number follows (`\cos\omega t`, `\sin k x`, also across `\,`; both spellings are named): a function name, an accented
  letter, a power of e, a differential, a bracket, a fraction, a root and `\cdot` end the argument. `1e-3` as a whole input is the
  exact decimal; digit, `e`, digit inside a formula is refused, never read with Euler's number (`2e^{x}` keeps it). `\sqrt2` is read. `\Re(z)`, `\Im(z)`, `\operatorname{Re}(z)` and
  `\operatorname{Im}(z)` are the real and imaginary parts (text `re(z)`, `im(z)`; `re`/`im` without an argument stay names)
  and print as `\operatorname{Re}` / `\operatorname{Im}`. `\mathrm{Re}` (a Reynolds number) and a bare `Re(` are refused.
  The conjugate is text syntax only (`conjugate(z)`): `\bar{x}` and `\overline{x}` are also means, and a mean read as the
  conjugate of a real `x` would silently be `x`, so both are refused; a printed conjugate (`\overline{z}`) does not read back.
  `\pi` with a subscript (`\pi_c`) is an indexed symbol and a bare `\pi` the constant. `\lvert x \rvert` and
  `\abs{x}` are `|x|`, and a norm (`\lVert`, `\|`) is refused with its own message. `\min(a, b)` and `\max(a, b, c)`
  (also `\operatorname{min}`, and `min(...)`/`max(...)` in text; two to four bracketed arguments, never `\min_x`)
  are `Min`/`Max`, and `\operatorname{sign}`/`sgn` is `sign`. `\tilde{X}`, `\hat{X}` and `\check{X}` (one symbol, an
  optional subscript after it) are the symbols `X_tilde`, `X_hat`, `X_check` that the printer writes back with the
  decoration; `\dot` stays a velocity and `\bar` stays refused. A `\delta(`/`\theta(` that has the same letter used
  plainly elsewhere in the formula is a product, as for any applied name; a letter that only ever appears applied
  keeps the distribution guard. In `evaluate_numeric`, a key of `values` that stands verbatim in the expression and
  that the parser would not read as one symbol (`E1`, `p00`, `E_u(1)`) is made one atomic symbol first (longest key
  first, never inside a longer name); a symbol with no value is still refused.
- LaTeX output has one printer, `minerva_engine.latexprint.to_latex` (never call `sp.latex` directly): the symbols
  `q_dot` / `q_ddot` (what the parser makes of `\dot{q}` / `\ddot{q}`) print as `\dot{q}` / `\ddot{q}`, so they read
  back as the same symbol. Constants
  print as `\mathrm{e}` / `\mathrm{i}` (the parser reads them back as the constants), so a bare `i` in
  output is always a symbol. Handbook `statement_latex` follows the same convention (a test enforces it).
  `\exponentialE` / `\imaginaryI` are input aliases only; KaTeX gets display macros for them. LaTeX that
  KaTeX cannot render is shown as marked source (`data-math-error`), never as a formula. Chat formulas are split by
  `agent/segments.py` (server) and `apps/web/src/lib/inline-math.ts` (client): keep their delimiter rules identical.
- Derivative notation is never a fraction of letters: `\frac{dx}{dy}`, `\frac{d^2x}{dt^2}` and `\frac{d}{dx}` are a
  `ParseError` in every operation (read as letters the d's cancelled and `\frac{dx}{dy}` became x/y, a verified answer
  about another expression); the exceptions are a symbol the caller declared `d` and the `variation` parser, where the
  derivative of an unknown function with respect to the independent variable is that derivative. Text syntax reads `dx`
  as one symbol and is unaffected. `\left[ \right]`, `\left\{ \right\}` and a bare `[...]` group like parentheses, except
  directly after a letter or a number that belongs to a name (`x[2]`, `x_1[2]` would silently be a product; `2[a+b]` groups); `[a, b]` and mismatched pairs are refused. The
  Lagrangian and Hamiltonian readers refuse an equation (`L = T = ...`) and say to send the part after the last `=`.
- A parse error names every problem of its input at once, with the form that would be read: LaTeX that contains
  text syntax lists each `sin(`, bare Greek word or letter subscript (`text_syntax_in_latex`, every cell of a
  geometry grid together), and text without `*` lists each juxtaposed product (`2M`, `m1 (`, `x y`) and each `[`
  used for grouping (`implicit_multiplication`); any other text syntax error is `syntax`. These are diagnostics
  only: text syntax never reads juxtaposition as a product. A declared coordinate the Lagrangian does not use is
  `declared_name_absent` with the read name spelt alike as the suggestion (`x1` → `x_1`).
- Declared coordinates of a Lagrangian (`lagrangian.derive`, so every mechanics tool) are cleaned of LaTeX spelling
  (`\theta_{1}` is `theta_1`). In LaTeX only, a declared name without `_` that the input does not use (`x1`, which
  LaTeX cannot read as one symbol) is read as the one symbol spelt alike whose velocity is also in the input
  (`notation/names.alias_in_latex`), reported as a `declared_name` normalization; two candidates, a candidate
  without a velocity (a mass `m_1` for `m1`), one already declared, or text syntax: refused as before.
- In text syntax `E`, `I`, `pi`, `oo` are reserved constants: never use `E` as a variable name in
  handbook entries (use `En`, `Ef`, ...). In LaTeX a bare `E` and `I` are symbols (`Builder.latex_plain_constants`).
- Two typed refusals instead of a bare parse error (`InputCode.INDEX_EXPRESSION_SUBSCRIPT`, `ARGUMENT_LIST_NOT_READ`): a braced
  subscript with an operator (`a_{n+1}`: a sequence term, see `solve_recurrence`; no renamed spelling is offered, because `a_{np1}` would be unrelated to `a_{n}`, and the refusal is not a respelling retry) and an undeclared
  name applied to several comma-separated arguments (`B(\alpha, \beta)`: only the named forms are read, for the Beta
  function `\operatorname{B}(\alpha, \beta)`); nothing is read as an index or guessed to be a function.

Use the `math-regression` skill when adding or changing any operation or handbook entry. A new operation or
user-visible capability also gets an example in `docs/capabilities.yaml`, then regenerate
`docs/capabilities.md`; behaviour changes show up as a diff there.

## Coding standards

- Python 3.13, type hints everywhere, `mypy --strict` on `src` dirs, Ruff (`E,F,I,B,UP,S,SIM,RUF`), pytest.
  Pydantic models at every boundary. Raise `MinervaMathError` subclasses for user-facing math errors;
  messages must be safe to show to users.
- TypeScript strict (`noUncheckedIndexedAccess`), ESLint (Next config), Prettier, Tailwind tokens from
  `packages/ui/src/theme.css` (no hard-coded colours in components). Keep components small; client
  components only where interaction needs them.
- Logging: structlog JSON with an allow-list of fields (`logging.py`). Never log expressions, emails,
  passwords, tokens, cookies or request bodies. A test enforces this.
- Small, reviewable commits. Tests with every behaviour change. No placeholder implementations.
- Test time limits (CI runners are shared and 2-3x slower than a workstation): a test that expects a result builds its
  limits with `minerva_engine.testing.budget_limits(...)` (60 s, `MINERVA_TEST_TIMEOUT_SECONDS` overrides), never with the
  default `Limits()` (10 s) or a literal of its own; only a test that expects `resource_limit` writes a short limit.
  Do not assert wall-clock durations in a correctness test (a correct answer that arrives late is not a failure) and do
  not wait with a fixed `sleep` for something to start: wait for the event itself. A test above a quarter of its limit
  under load (`uv run pytest -n 8 --dist loadfile --durations=15`) gets a smaller instance of the same property or the
  `extended` marker with a fast twin.
- Verification tests: add a false identity (and its true twin) to `packages/engine/tests/adversarial/corpus.py`, a
  problem with a hand-written oracle and source locator to `minerva_engine/reference/`, a generator to
  `packages/engine/tests/strategies/`. A known unfixed defect is a strict `xfail`/`pending` row with an id in
  `docs/verification-defects.md`; never delete or loosen a row, and never regenerate an expected answer from the code under
  test. Tiers: pull-request tests stay fast (`pr` Hypothesis profile, 8 derandomized examples); slow or random-seed
  searches are marked `extended`.

## Security and open-source rules

- Never commit secrets, real `.env` files, kubeconfigs, tunnel tokens, user data, or deployment-specific
  hostnames/infra details. `.env.example` has placeholders only. Deployment config for the homelab lives in
  the separate `homelab-kubernetes` and `cloudflare-infra` repositories.
- No copyrighted text. Handbook entries state original formulas and cite sources by locator only
  (e.g. `DLMF §4.21`); never paste passages. Provenance must be `original` or `public-domain-fact`.
- Licence: Apache-2.0, provisional. Cadabra 2 (GPL-3.0) and SageMath (GPL) are NOT dependencies; do not
  import, vendor or bundle them without updating `docs/licensing.md` and getting the maintainer's decision.
- Dependencies: prefer well-maintained, permissively licensed libraries; check the licence before adding
  (`docs/licensing.md`), pin via lockfiles (`uv.lock`, `pnpm-lock.yaml`), explain the need in the PR.
  No GPL/AGPL runtime dependencies. Run `pip-audit` / `pnpm audit` (CI does).
- Agents may push their own branches and open pull requests (see "Agent pull requests"). Do not push to
  `main`, tag or publish releases, images or charts, or change repository settings or visibility without the
  maintainer's explicit approval. Use the `oss-publication-review` skill before any release or publication.
- CI runs on self-hosted runners; never let untrusted fork code reach them (see `docs/security-publication.md`).

## Skills

Skills live in `.agents/skills/<name>/SKILL.md` and load only for relevant work. Invoke every applicable
skill before changing that area. See `.agents/skills/README.md` before writing a new one. CI
(`scripts/check_agent_files.py`) fails if a skill is missing from this table.

| Skill | Use for |
| --- | --- |
| [`math-regression`](.agents/skills/math-regression/SKILL.md) | Any change to engine operations, parsers, tensors, handbook entries or compute endpoints. |
| [`chat-trace-triage`](.agents/skills/chat-trace-triage/SKILL.md) | A pasted chat debug report, or a chat answer that looks wrong: replay the tool calls, classify, pin with a test. |
| [`verify-change`](.agents/skills/verify-change/SKILL.md) | Before saying work is done: which checks to run for which paths, in order. |
| [`ui-check`](.agents/skills/ui-check/SKILL.md) | Any change to `apps/` or `packages/ui`: browser check in light and dark at phone width. |
| [`add-dependency`](.agents/skills/add-dependency/SKILL.md) | Adding or upgrading a Python or JavaScript dependency (licence, lockfile, audit). |
| [`db-migration`](.agents/skills/db-migration/SKILL.md) | Changing API database models: Alembic revision, `alembic check`, SQLite and PostgreSQL runs. |
| [`ci-workflows`](.agents/skills/ci-workflows/SKILL.md) | Editing `.github/workflows`: fork safety, SHA pinning, least-privilege permissions. |
| [`oss-publication-review`](.agents/skills/oss-publication-review/SKILL.md) | Before any public push, release, image or chart publication. Inspects only. |

## Agent pull requests

- Agents may push a branch of their own and open a pull request for their work without asking first.
  Push only that branch: never to `main`, never force-push a branch someone else pushed to, and never
  publish, tag or release. Run the `verify-change` checks first; everything pushed is public, so the
  "Security and open-source rules" apply to every commit on the branch.
- State that the PR was authored by a coding agent at the top of the description and fill in the template
  checklist honestly (unchecked means not done). Open it as a draft unless the maintainer has said, for that
  work, that it may merge on its own; then open it ready for review.
- Never edit or remove a human-authored section of a PR description or an existing human comment.
- Enable auto-merge only when the maintainer has said so for that work. It merges only after CI passes; never
  merge by hand, bypass a required check or weaken a check to get there. Without that instruction, merging
  stays with the maintainer.
- Several agents may share one checkout. Before committing, run `git status` and stage only your own
  paths by name (never `git add -A`); for larger work use a worktree on its own branch.

## Adding dependencies

Python: `uv add --package <member> <dep>`; JS: `pnpm --filter <pkg> add <dep>`. Commit the lockfile.
Check licence, maintenance, and whether the standard library or an existing dependency already covers it.

## Keep the README current

Review the root [README](README.md) against every change before marking it complete. In the same PR,
update any affected claims, architecture diagrams, defaults, setup commands, examples, limitations,
links and demo media. Distinguish default behaviour from optional and experimental features. Verify
the affected instructions and examples against the implementation. If the README remains accurate,
explain why in the PR instead of making a cosmetic edit. This also applies to small fixes and follow-ups.

## Definition of done

1. Behaviour implemented with real computation; unsupported cases return an explicit status.
2. Tests: unit + regression (mathematical cases with expected values, negative cases, assumption cases).
3. `ruff`, `mypy`, `pytest`, `eslint`, `tsc`, `vitest` pass; `python -m minerva_knowledge verify` passes.
4. No secrets, user data or copyrighted text added; licence impact of new dependencies checked.
5. [README reviewed](#keep-the-readme-current). Update this file for command or architecture changes and `docs/` for design decisions.
6. UI changes checked in a browser in light and dark themes at phone width.
