# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈837591 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 60148 | 4/4 | yes | 2519 | 548 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 35413 | 4/4 | yes | 1168 | 467 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 35441 | 4/4 | yes | 1539 | 452 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 35483 | 4/4 | yes | 994 | 522 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 52342 | - | yes | 1038 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28031 | - | yes | 1006 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28212 | - | yes | 471 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 18235 | 4/4 | yes | 985 | 469 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 72453 | 4/4 | yes | 2553 | 1441 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 18069 | 4/4 | yes | 1239 | 1584 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 18059 | 4/4 | yes | 1188 | 1440 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 35196 | 4/4 | yes | 1494 | 1588 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 35223 | 4/4 | yes | 1171 | 1416 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 35209 | 3/4 | yes | 1162 | 2326 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 34853 | 1/1 | yes | 508 | 573 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18776 | 2/2 | yes | 1276 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28593 | 1/1 | yes | 7995 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18791 | 1/1 | yes | 4064 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28133 | 2/2 | yes | 1289 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28041 | 1/1 | yes | 723 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28755 | 1/1 | yes | 675 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18663 | 1/1 | yes | 710 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24694 | 0/2 | yes | 453 | 439 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 31010 | 0/1 | yes | 498 | 520 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34413 | 0/1 | yes | 838 | 511 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35355 | 1/2 | yes | 1144 | 455 |
