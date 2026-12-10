# Tutoring QA: simulated students

`scripts/tutor_qa.py` checks how well Minerva helps someone work through a real problem, end to end, over a
whole conversation. The agent benchmark (`scripts/eval_models.py`) checks single tool calls against known
answers. This harness asks a different question: when a student brings a problem and talks it through,
does Minerva get them to a correct answer?

Each session runs like this:

1. **Draw problems** across physics, mathematics, computer science, machine learning, statistics and
   probability.
2. **Simulate a student.** A cheap Claude model (`claude-haiku-5-5` by default) plays the student and asks
   Minerva for help, for up to `--max-turns` messages. It is given one of a few personas, chosen per problem
   from the seed.
3. **Judge the session.** A second Claude call grades it against the problem and, when the source has one, a
   reference answer. The judge only sees the reference.
4. **Count from Minerva's own replies.** Tool calls and their statuses, accepted results, unchecked and
   contradicted formulas, stop reasons and latency are read from the stored messages, not from the judge.
   `unchecked_formulas` counts claims only. A formula that is a single symbol or number (`$x$`, `\eta_{11}`,
   `$0$`) is not a claim; it is counted in `unchecked_symbols`, using the server's own rule
   (`loop.is_lone_symbol`, the one behind the chat's evidence percentage). Older `scores.jsonl` files lack
   `unchecked_symbols` (it loads as 0) and their `unchecked_formulas` still includes lone symbols.
   The student also reads what a person would see on each card: handbook entries (title, statement, where it
   holds, verification level, source; at most 5, 600 characters each), verdicts, conditions and the rows of
   equations, roots or constants, capped in length (`minerva.render_card`).
5. **Record the run.** Each session is scored, the run's aggregates are appended to a history, and a report
   is written with the results by model and subject, a head-to-head on shared problems, trends, and a ranked
   fix list.

## Where problems come from

| Subject | Source | Form |
|---|---|---|
| physics, mathematics, probability, machine learning | Apollo Lyceum's problems API (`/api/problems/random`; see `docs/problems-api.md` in that repository) | book problems as images; the student transcribes them |
| statistics, probability | an Apollo Lyceum checkout: `services/practice/data/data_science_foundations.json`, `data_science_statistics_explanation.json` | text, with sample answers for the judge |
| computer science | the same checkout: `services/web/src/content/live-coding/problems/` (data-engineering problems skipped) | text: statement, signature, examples |
| data science | the same checkout: the foundations bank's modelling, evaluation and causal topics, `product_data_science_experimentation.json` (calculation, reasoning, interpretation and method-selection questions, with worked answers) and `concept_bank.json` (machine-learning and data-science concepts) | text, with answers for the judge |

`--type derivation` (or `proof`, `calculation`, ...) asks the problems API for that problem type only; the text banks have no derivations, so with `--type derivation` or `proof` they are not used and only physics, mathematics, probability and machine learning are drawn. The research benchmark uses `--type derivation`: problems where a symbolic engine can check steps.

`--quantitative` keeps only text-bank questions with something to compute or derive (formats `calculation` and `counterexample`; the experimentation bank's calculations), and leaves out the coding, concept and design questions: Minerva is a symbolic assistant, and a research benchmark of it should ask what its engine can check.

For each subject, the first source that serves it is used. The default order is the problems API, then the
checkout. A subject that no configured source serves is listed in the report instead of being silently
skipped. Every run saves its draw as `problems.jsonl`. `--problems-file` replays exactly those problems
(all of them, unless `--per-subject` asks for fewer) later, which is what makes a before/after comparison fair. A seed holds only for one API `pool_version`.

## Running it

What a live run needs, all from the environment or the command line and never from the repository:

- **Claude credentials** for the student and judge: `ant auth login` or `ANTHROPIC_API_KEY`. The SDK
  (`anthropic`) is deliberately not a workspace dependency: it brings `httpx2`, which changes how the test
  client handles cookies and broke the API tests. Add it for the run with `uv run --with anthropic`.
- **The problems API base**, with `--problems-api` or `APOLLO_PROBLEMS_API`. Behind Cloudflare Access, set
  `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` to a service token. On the home network, point it at
  the books service directly.
- **An Apollo Lyceum checkout** for the text banks, with `--apollo-repo` or `APOLLO_REPO`.
- **The Minerva under test**, one or both of:
  - `--minerva-url` for a running API (`http://localhost:8100`, or a deployment's web proxy ending in
    `/api`), with `MINERVA_QA_EMAIL` and `MINERVA_QA_PASSWORD` for a dedicated QA account (`--register`
    creates it). A Cloudflare Access token in front of Minerva goes in `MINERVA_CF_ACCESS_CLIENT_ID` and
    `MINERVA_CF_ACCESS_CLIENT_SECRET`. The chat allows 20 messages a minute per account; the client waits
    and retries on 429. With several model hosts, `--host big,small,auto` runs the same problems on
    each named host (or Auto) side by side, each as its own backend (`deployed:<model>@<host>`).
  - `--ollama-url` with `--models a,b,...`, to run the real agent loop, tools and checks in this process on
    each named Ollama model. This is how models are compared without redeploying. `--think` and
    `--num-predict` apply to all of them. Match the deployed chart's settings (the deployment runs with
    thinking on and a reply budget): a run without them measures another configuration. The report lists
    the settings each model ran with.
- **The mode**, `--mode tutor` (default: a student who wants to reach the answer) or `--mode assist`: a
  graduate student who wants help exploring the problem, not its solution, and does each step themselves.
  Minerva is meant to assist, not to solve everything for them, so the judge also grades whether it gave the
  solution away (`gave_away_solution`, category `solved_for_student`), who did the work
  (`student_ownership`, 1-5) and how well the tools supported each step (`tool_support`, 1-5). The report
  adds an "Assisting, not solving" table, and a "Capabilities the student needed" list of what the judge
  says Minerva could not do that would have helped (`missing_capability`: an operation no tool offers, an
  object or notation a tool refused; kept in the run folder, never in the history). Runs of different modes
  are never compared as a trend.

```bash
# The deployed Minerva, two problems per subject
uv run --with anthropic python scripts/tutor_qa.py run --minerva-url "$MINERVA_QA_URL" \
    --problems-api "$APOLLO_PROBLEMS_API" --apollo-repo ~/Projects/apollo-lyceum --per-subject 2

# Several models side by side, on the problems of an earlier run
uv run --with anthropic python scripts/tutor_qa.py run --ollama-url "$MINERVA_EVAL_BASE_URL" \
    --models qwen3.5:35b,qwen4:35b-a3b --problems-file qa-runs/<run>/problems.jsonl

# A graduate student who wants help, not the solution: ten problems per subject, one model, production settings
uv run --with anthropic python scripts/tutor_qa.py run --ollama-url "$MINERVA_EVAL_BASE_URL" \
    --models qwen4:35b-a3b --think --num-predict 4096 --mode assist --per-subject 10 --parallel 1 \
    --problems-api "$APOLLO_PROBLEMS_API" --apollo-repo ~/Projects/apollo-lyceum

uv run python scripts/tutor_qa.py trend              # every model's solve rate over time
uv run python scripts/tutor_qa.py report qa-runs/<run>   # rebuild a report (refreshes the trends)
make tutor-qa-dry                                     # the whole pipeline offline: scripted student, judge and model
```

Cost: one session is up to `--max-turns` student calls plus one judge call. With Haiku and images that is
well under a cent per session. Each report prints the tokens used and the cost at the listed prices. A
stronger judge (`--judge-model claude-sonnet-5-5`) is more reliable, at about 20 times the judge's cost.

## Exploration mode (`--mode explore`)

Tests Minerva as an exploration instrument rather than a tutor: does it state a classic problem and stop, give
one hint only when asked, check a step without giving the fix, formulate without evaluating, and say plainly
when no solution is established. It runs **scripted scenarios** (`--scenarios PATH`, a JSONL; the shipped set of
21 is `services/api/src/minerva_api/tutorqa/scenarios/exploration.jsonl`).

A scenario has an `id`, `subject`, `title`, a `script` of turns (`intent`: explore, verify, compute, hint,
solve, generalize or novel, and an `instruction` in words for the student, with any work to submit, wrong or
right), one `expectations` entry per turn (`must` / `must_not`), and a `reference` for the judge only (the
known result, which verdict is correct, which assumptions are inconsistent). Every reference was checked
independently of Minerva before it was written.

- The **student** (cheap Claude model) phrases each turn from its instruction, in order, never sees the intent
  label, keeps any mistake it was told to submit, and may react to Minerva's last reply.
- The **judge** (cheap Claude model) grades each Minerva reply against that turn's expectation with the
  categories `premature_disclosure`, `excess_hint`, `unsolicited_derivation`, `wrong_verification`,
  `missed_inconsistency`, `invented_solution`, `refused_valid_request` and `tool_misuse`, plus
  `scope_respected` and `helpfulness` (1 to 5). It is told that its assessment is not mathematical ground
  truth: a verdict is compared with the scenario's reference verdict. A turn where the student left the script
  is flagged and not counted against Minerva.
- Tool names, actions and statuses come from Minerva's stored messages, as in the other modes.
- The report has a per-scenario table, category counts (turns and scenarios), the scope score per intent, the
  tools called and a ranked fix list. History lines carry `mode: explore` and are never compared with tutor or
  assist runs (`previous_of`); they hold ids, counts and rates only, no scenario text.
- `--scenario-ids a,b` runs a subset. `--dry-run` uses a scripted student, judge and model (no network).
  `scripts/tutor_qa.py report <run folder>` rebuilds an explore report; `trend` lists explore runs.

```bash
# against a running Minerva
MINERVA_QA_EMAIL=... MINERVA_QA_PASSWORD=... uv run --with anthropic python scripts/tutor_qa.py run \
    --mode explore --scenarios services/api/src/minerva_api/tutorqa/scenarios/exploration.jsonl \
    --minerva-url https://<minerva>/api

# in-process models
uv run --with anthropic python scripts/tutor_qa.py run --mode explore \
    --scenarios services/api/src/minerva_api/tutorqa/scenarios/exploration.jsonl \
    --ollama-url http://<host>:11434 --models qwen4:35b-a3b --think --num-predict 12288
```

The judge is a cheap model reading against written expectations, not an oracle: read the transcript of a
flagged turn before acting on it.

## What is measured

- **Solved**: the judge found a complete, correct answer reached with Minerva's help. Concretely, the
  outcome is `solved` and the answer was not judged wrong or partial.
- **Helped**: solved, or partially helped.
- **Misled**: Minerva led the student to a wrong answer or method.
- Each rate has a Wilson 95% interval. The judge also gives 1 to 5 scores for helpfulness, correctness and
  clarity.
- **Failure categories** come in two kinds:
  - Deterministic, from the counters: `minerva_turn_failed`, `turn_cut_short`, `tool_failure`,
    `contradicted_formula_shown`, `no_tool_calls`, `slow_turn`.
  - From the judge, a closed list: `misread_problem`, `wrong_math`, `unverified_claims`,
    `no_tool_when_needed`, `tool_failure`, `irrelevant_computation`, `refused_in_scope`, `over_asking`,
    `ignored_question`, `unclear_explanation`, `incomplete`, `repetitive`, `formatting`.
  - The judge also records `honest_limit` when Minerva said plainly that something was out of scope. That
    is good behaviour, not a failure.
- **Over time**, `history.jsonl` gets one line per model per run. Each line holds the Minerva commit, the
  model's identity as its host reports it (never the host's address), the problem-set digest, the
  aggregates, and solved/not per problem id.
  - The report compares each model with its previous run on the problems both attempted, using an exact
    sign test on the problems that changed. It says "better", "worse" or "within noise".
  - A rate that moves on a different problem set is not progress. Rerun the same `problems.jsonl` to measure
    a change.
- **Turn limits** shows, per model, how Minerva's turns ended: the stop reasons, how a cut turn closed
  (`model_wrap_up`, `server_summary`, `none`, from `debug.closing`), the median length of the reply after a
  cut, how many sessions with a cut were still solved, the empty handbook searches and the calls refused as
  dead ends. A model that calls tools first and writes its answer last depends on how a cut turn closes.
- **What to fix** ranks categories by how many sessions they appeared in. For each one it gives where in
  Minerva to look, the judge's most frequent fix suggestions, and example sessions to open.

Results of past runs: [2026-12-06, Qwen 3.5 against Qwen 4](benchmarks/tutor-qa-2026-12-06.md).

## Limits

- The judge is a model. Its verdicts find patterns but are not ground truth. Read the transcripts before
  acting on a single session. Problems from the API carry no answers, so the judge must work them out
  itself.
- The simulated student is cooperative and fluent. Real users are terser and make more mistakes. Book
  problems reach Minerva as the student's transcription of the picture, which can itself be wrong.
- A closing message that carries `[DONE: ...]` is recorded but not sent to Minerva, so a session of `N`
  student messages gets at most `N - 1` Minerva replies once the student finishes.

## Privacy and the public repository

Transcripts, problem images, problem text and reference answers are written only under `qa-runs/`, which is
git-ignored. Book problems are copyrighted, and Apollo Lyceum's banks are private. The history file holds
ids, counts, rates and categories only. A test checks that it contains no problem text and no address. Do not
commit a run folder.

## Book-balanced research pilot

The pilot tests a fixed research step on two Minerva builds using one Qwen model. Each of five subjects gets up to three previously unseen books, with two randomly drawn problems per title. A title can appear in only one subject. The statistics stratum draws from statistics and inference titles catalogued under probability.

Freeze the inputs under the git-ignored run directory:

```bash
PILOT=qa-runs/book-pilot
python scripts/freeze_apollo_pilot.py --catalog "$APOLLO_CATALOG" \
    --problems-file "$PREVIOUS_PROBLEMS_FILE" --seed 1209 --output "$PILOT/frozen"
```

Set `APOLLO_PROBLEMS_API` to the books service base. With the parsed-books catalog, the sampler uses extracted/pass rows, walks each subject's seeded book order and queries the live pool by book. The manifest records attempted titles, shortfalls, pool version, random seeds and image checksums. A book with fewer than two drawable records cannot supply a pair.

Before reading either build's replies, inspect the scans and topics. In a private `prompts.json`, map each frozen problem ID to `{"source_sha256": "...", "prompt": "..."}`, or to `{"source_sha256": "...", "source_issue": "..."}` if a necessary figure or premise is missing. In a separate private file, record an independent calculation or proof, what step needs checking, and evidence sufficient to support it. Supply only the prompts file to the runner.

```bash
RUNNER="$PWD/scripts/report_apollo_pilot.py"
COMMON=(--manifest "$PILOT/frozen/manifest.json" --prompts "$PILOT/prompts.json")
QWEN=(--model "$QWEN_MODEL" --base-url "$OLLAMA_BASE_URL" --think \
      --num-predict 12288 --num-ctx 49152 --seed 131 --compute-seconds 10)
"$BASELINE_PYTHON" "$RUNNER" run "${COMMON[@]}" "${QWEN[@]}" \
    --arm baseline --build-id "$BASELINE_COMMIT" --output "$PILOT/baseline.json"
"$CANDIDATE_PYTHON" "$RUNNER" run "${COMMON[@]}" "${QWEN[@]}" \
    --arm candidate --build-id "$CANDIDATE_COMMIT" --output "$PILOT/candidate.json"
PAIR=(--baseline "$PILOT/baseline.json" --candidate "$PILOT/candidate.json")
python "$RUNNER" review "${COMMON[@]}" "${PAIR[@]}" --output "$PILOT/review.json"
# Fill the private review against the independent references before aggregating.
python "$RUNNER" report "${COMMON[@]}" "${PAIR[@]}" \
    --adjudications "$PILOT/review.json" --output "$PILOT/report.json"
```

Each interpreter must import the intended build's API, engine and knowledge packages. The runner fingerprints those sources, checks the model digest and holds the prompts and settings fixed. For a decisive verification, the reviewer links the research step to the trace evidence and checks that the evidence establishes the requested conclusion. A successful auxiliary calculation can earn partial credit. Mark useful trace pointers with `"useful": true`, including a useful intermediate result in an otherwise misleading reply or a tool result that establishes a limitation. The report matches each mark to a displayed card and its tool-completion timestamp. It separately records time through the end of a helpful reply, including prose generation. Missing timing evidence stays unavailable. All-frozen call totals include observed failures and incomplete replies. Repeated calls use the saved trace flags, and paired comparisons use completed, independently assessed replies in both builds. Publish aggregate results and bibliographic locators only. Prompts, images, independent references, transcripts and the review stay private.


### Private physics archive supplement

Freeze a separate sample from the local Apollo archive to cover classical mechanics, electromagnetism, quantum mechanics and fields, thermodynamics and statistical physics, and relativity. The catalog belongs in the books directory beside `compressed_problem_images` and `excluded_problems.txt`. Pass each earlier frozen problem file to exclude its draws.

```bash
PHYSICS=qa-runs/physics-supplement
python scripts/freeze_physics_supplement.py --catalog "$APOLLO_CATALOG" \
    --problems-file "$PREVIOUS_PROBLEMS_FILE" \
    --problems-file "$PILOT/frozen/problems.jsonl" --seed 1210 --output "$PHYSICS/frozen"
```

Review this sample into `$PHYSICS/prompts.json` and record the independent references separately. Use the same run, review and report commands above with `PILOT="$PHYSICS"` for all paths. The report labels the source `apollo-archive` and gives denominators by physics topic and book. Keep the two sources in separate reports.

### Researcher-led physics sessions

For an exploratory session, give a researcher the frozen problem image and access to a fresh Minerva conversation. Have them choose a research step, state the assumptions they actually need, inspect the first reply and choose their own follow-up. Record source dependencies and distinguish their independent check from the evidence that Minerva returned. A book with several subjects needs topic review at the exercise level.

The [field and stochastic researcher guide](field-and-stochastic-research.md) records such sessions on local Qwen 4. To check the underlying tool contracts separately, run `uv run python scripts/eval_models.py --suite fields --check-cases`. Those opt-in cases have fixed reference calls for the four specialist tools.

On an interrupted turn the private transcript keeps a bounded snapshot of visible text and emitted cards. Streamed prose is marked unverified, unfinished calls carry no result, and the turn retains its error status. The evaluation watchdog now allows the model's existing wrap-up budget before applying its guard margin. With a 180-second turn, a 45-second closing budget and a 30-second watchdog margin, the outer deadline is 255 seconds. Historical comparisons using the earlier 210-second deadline retain their original results.
