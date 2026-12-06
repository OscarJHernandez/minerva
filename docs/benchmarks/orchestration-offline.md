# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈764508 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52853 | 4/4 | yes | 2804 | 493 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31120 | 4/4 | yes | 838 | 485 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31148 | 4/4 | yes | 1293 | 477 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31190 | 4/4 | yes | 835 | 472 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45992 | - | yes | 1042 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27329 | - | yes | 943 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27459 | - | yes | 470 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16049 | 4/4 | yes | 821 | 475 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63860 | 4/4 | yes | 1837 | 1030 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15920 | 4/4 | yes | 924 | 1039 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15910 | 4/4 | yes | 935 | 1035 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30941 | 4/4 | yes | 920 | 1033 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30968 | 4/4 | yes | 920 | 1063 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30954 | 3/4 | yes | 916 | 1630 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30622 | 1/1 | yes | 554 | 544 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18274 | 2/2 | yes | 1146 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27840 | 1/1 | yes | 5062 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18289 | 1/1 | yes | 3024 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27381 | 2/2 | yes | 1155 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27288 | 1/1 | yes | 687 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27719 | 1/1 | yes | 662 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18161 | 1/1 | yes | 677 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22983 | 0/2 | yes | 496 | 496 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28097 | 0/1 | yes | 561 | 583 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32610 | 0/1 | yes | 671 | 470 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33551 | 1/2 | yes | 810 | 483 |
