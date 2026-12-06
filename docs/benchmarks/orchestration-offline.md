# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈748466 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51679 | 4/4 | yes | 2945 | 490 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30490 | 4/4 | yes | 891 | 547 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30517 | 4/4 | yes | 1498 | 605 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30560 | 4/4 | yes | 1083 | 560 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45044 | - | yes | 1231 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26383 | - | yes | 1142 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26512 | - | yes | 565 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15733 | 4/4 | yes | 1009 | 553 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62590 | 4/4 | yes | 2045 | 1116 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15605 | 4/4 | yes | 965 | 1123 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15595 | 4/4 | yes | 1114 | 1107 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30310 | 4/4 | yes | 983 | 1105 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30337 | 4/4 | yes | 955 | 1125 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30323 | 3/4 | yes | 979 | 1712 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 29992 | 1/1 | yes | 582 | 573 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17643 | 2/2 | yes | 1241 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26893 | 1/1 | yes | 6432 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17658 | 1/1 | yes | 3372 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26434 | 2/2 | yes | 1253 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26340 | 1/1 | yes | 740 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26729 | 1/1 | yes | 732 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17530 | 1/1 | yes | 745 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22351 | 0/2 | yes | 536 | 526 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27466 | 0/1 | yes | 604 | 676 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 31979 | 0/1 | yes | 751 | 493 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35773 | 1/2 | yes | 848 | 518 |
