# Next researcher QA round

**Status: paused after seed 1218.** Resume when the maintainer requests a new round. The last candidate verified the decisive calculation on 3/3 development questions. On three unseen questions it provided useful evidence on 2/3, completed the requested calculation on 1/3, and earned a fully correct reply on 0/3. Use those grades separately when comparing future rounds. [Last paired results and source locators](../benchmarks/researcher-retests-2026-12.md#transfer-to-three-more-physics-books)

## Draw and freeze the sample

1. Read the ignored research guide identified in [AGENTS.md](../../AGENTS.md#researcher-qa-on-this-machine). Check the prior manifests for previously used titles, aliases and problem IDs. Keep access details, scans, prompts, reference solutions and transcripts private.
2. Target **30 problems from 15 previously unused books**. Draw three distinct books each for physics, mathematics, probability, statistics and ML, then two random exercises per book. Use each title in only one subject. Rotate physics subfields across rounds. For statistics, identify inference or statistics texts in the catalog and inspect the sampled topic.
3. Choose and record a new seed. Check live eligibility through Apollo's book filter and use its seeded random endpoint. Record the title, subject, problem ID, image hash, pool version and seed. Record shortfalls, missing figures and dependencies on earlier exercises. If the private guide permits an archive fallback, label it and record the archive digest separately. Preserve the draw when a problem is hard or exposes an unsupported capability. [Book-first sampler](../../scripts/freeze_apollo_pilot.py)
4. Have a low-cost agent act as the researcher. Before seeing model output, the researcher records the question they will ask, the source subpart it covers, their assumptions, an independent reference, and what would count as useful evidence or a misleading answer. Freeze these alongside the manifest.

## Compare what the researcher receives

Give the same frozen prompt to the baseline and candidate in separate fresh conversations through Minerva chat. Pin both build SHAs and hold the live Qwen model digest, settings, seed and budgets fixed. Grade the first turn before any follow-up. Record a researcher-led follow-up separately when they narrow the question, supply another assumption or try a different method. [Paired pilot harness and reporter](../../scripts/report_apollo_pilot.py)

For each book and subject, report the denominator and distinguish a decisive verified result, useful partial evidence, a correctly identified limit, misleading guidance, and a turn that produced no useful result. Grade the **whole reply** separately against the independent reference, including its physical interpretation and qualifications. Record time to first useful result, full wall time, repeated and total calls, and the stop reason. State which source exercises were requested in full.

## Choose the next fix

Start development triage with three questions from the last round. Did the physical premises justify the equation sent to the tool (bright-ring radius)? Did tool discovery consume the turn before a calculation began (quantum recoil)? Did Qwen add an incorrect qualification after a correct result (torus momentum)? Compare a correctly specified direct tool call with a fresh live chat turn on the same research step. Trace replay can reproduce tool behavior; measuring Qwen's choices requires a live turn. [Triage playbook](triage-playbook.md#when-the-card-is-right-and-the-physics-in-the-reply-is-wrong)

Once an unseen failure informs a fix, move it into the development regression set. Measure transfer on another frozen draw from unused books. Batch local fixes and checks before the next CI push, publish per-book findings and supported limits, and accumulate independent draws before estimating reliability across a subject.
