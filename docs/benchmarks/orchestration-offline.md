# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈792940 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 59563 | 4/4 | yes | 1851 | 345 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 35386 | 4/4 | yes | 917 | 336 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 35413 | 4/4 | yes | 1330 | 369 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 35456 | 4/4 | yes | 985 | 412 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46469 | - | yes | 886 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27756 | - | yes | 707 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27937 | - | yes | 377 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16208 | 4/4 | yes | 959 | 404 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64497 | 4/4 | yes | 2238 | 1347 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16079 | 4/4 | yes | 1154 | 1397 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16069 | 4/4 | yes | 1151 | 1397 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31259 | 4/4 | yes | 1138 | 1413 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31287 | 4/4 | yes | 1127 | 1386 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31272 | 3/4 | yes | 1074 | 2241 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30942 | 1/1 | yes | 468 | 458 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18592 | 2/2 | yes | 1146 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28317 | 1/1 | yes | 5777 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18607 | 1/1 | yes | 3514 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27858 | 2/2 | yes | 1137 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27765 | 1/1 | yes | 693 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28231 | 1/1 | yes | 700 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18480 | 1/1 | yes | 674 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24284 | 0/2 | yes | 363 | 385 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28415 | 0/1 | yes | 483 | 527 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32929 | 0/1 | yes | 678 | 360 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33869 | 1/2 | yes | 1096 | 368 |
