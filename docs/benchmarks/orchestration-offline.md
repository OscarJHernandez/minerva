# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈774859 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53415 | 4/4 | yes | 2031 | 417 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31436 | 4/4 | yes | 1055 | 402 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31463 | 4/4 | yes | 1283 | 404 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31506 | 4/4 | yes | 972 | 398 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46463 | - | yes | 945 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27751 | - | yes | 778 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27931 | - | yes | 395 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16207 | 4/4 | yes | 949 | 359 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64490 | 4/4 | yes | 2415 | 1473 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16078 | 4/4 | yes | 1155 | 1387 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16068 | 4/4 | yes | 1207 | 1384 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31256 | 4/4 | yes | 1179 | 1418 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31283 | 4/4 | yes | 1200 | 1597 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31269 | 3/4 | yes | 1203 | 2404 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30938 | 1/1 | yes | 502 | 532 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18589 | 2/2 | yes | 1271 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28314 | 1/1 | yes | 6316 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18605 | 1/1 | yes | 3649 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27853 | 2/2 | yes | 1083 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27759 | 1/1 | yes | 781 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28224 | 1/1 | yes | 660 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18476 | 1/1 | yes | 655 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24281 | 0/2 | yes | 395 | 357 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28412 | 0/1 | yes | 489 | 528 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32926 | 0/1 | yes | 678 | 398 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33866 | 1/2 | yes | 1107 | 357 |
