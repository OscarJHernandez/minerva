# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈769155 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53463 | 4/4 | yes | 1097 | 220 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31262 | 4/4 | yes | 548 | 215 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31289 | 4/4 | yes | 754 | 213 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31332 | 4/4 | yes | 534 | 216 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46116 | - | yes | 568 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27370 | - | yes | 438 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27551 | - | yes | 218 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16159 | 4/4 | yes | 554 | 233 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64151 | 4/4 | yes | 1288 | 768 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15993 | 4/4 | yes | 650 | 781 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15983 | 4/4 | yes | 653 | 782 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31044 | 4/4 | yes | 651 | 780 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31071 | 4/4 | yes | 664 | 764 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31058 | 3/4 | yes | 651 | 1318 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30702 | 1/1 | yes | 275 | 274 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18335 | 2/2 | yes | 638 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27933 | 1/1 | yes | 3550 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18351 | 1/1 | yes | 1941 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27473 | 2/2 | yes | 620 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27378 | 1/1 | yes | 395 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27901 | 1/1 | yes | 371 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18222 | 1/1 | yes | 374 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24253 | 0/2 | yes | 216 | 213 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28481 | 0/1 | yes | 266 | 296 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32672 | 0/1 | yes | 386 | 209 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33612 | 1/2 | yes | 515 | 212 |
