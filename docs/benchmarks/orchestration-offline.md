# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈789408 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54620 | 4/4 | yes | 2751 | 534 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31840 | 4/4 | yes | 1067 | 535 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31867 | 4/4 | yes | 1590 | 523 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31910 | 4/4 | yes | 1073 | 526 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46984 | - | yes | 1168 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28238 | - | yes | 1091 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28419 | - | yes | 472 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16449 | 4/4 | yes | 1013 | 508 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65308 | 4/4 | yes | 2344 | 1497 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16282 | 4/4 | yes | 1300 | 1431 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16272 | 4/4 | yes | 1134 | 1460 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31623 | 4/4 | yes | 1140 | 1432 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31650 | 4/4 | yes | 1135 | 1438 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31636 | 3/4 | yes | 1146 | 2281 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31280 | 1/1 | yes | 555 | 605 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18914 | 2/2 | yes | 1867 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28800 | 1/1 | yes | 12467 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18929 | 1/1 | yes | 7198 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28341 | 2/2 | yes | 1876 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28248 | 1/1 | yes | 733 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29060 | 1/1 | yes | 679 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18801 | 1/1 | yes | 674 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24832 | 0/2 | yes | 462 | 447 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29060 | 0/1 | yes | 522 | 552 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34552 | 0/1 | yes | 701 | 462 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35493 | 1/2 | yes | 1083 | 450 |
