# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈770060 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53463 | 4/4 | yes | 1090 | 224 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31262 | 4/4 | yes | 548 | 255 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31289 | 4/4 | yes | 752 | 215 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31332 | 4/4 | yes | 534 | 214 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46116 | - | yes | 506 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27370 | - | yes | 421 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27551 | - | yes | 216 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16159 | 4/4 | yes | 547 | 222 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64151 | 4/4 | yes | 1248 | 747 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15993 | 4/4 | yes | 620 | 748 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15983 | 4/4 | yes | 634 | 746 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31044 | 4/4 | yes | 631 | 747 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31071 | 4/4 | yes | 629 | 768 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31058 | 3/4 | yes | 634 | 1292 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30702 | 1/1 | yes | 269 | 277 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18335 | 2/2 | yes | 616 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27933 | 1/1 | yes | 3489 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18351 | 1/1 | yes | 1967 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27473 | 2/2 | yes | 620 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27378 | 1/1 | yes | 388 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27901 | 1/1 | yes | 365 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18222 | 1/1 | yes | 363 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24253 | 0/2 | yes | 221 | 213 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28481 | 0/1 | yes | 267 | 296 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33133 | 0/1 | yes | 391 | 214 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34056 | 1/2 | yes | 519 | 214 |
