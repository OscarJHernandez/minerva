# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈778356 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53898 | 4/4 | yes | 2117 | 436 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31479 | 4/4 | yes | 1063 | 420 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31507 | 4/4 | yes | 1521 | 446 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31549 | 4/4 | yes | 1050 | 451 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46441 | - | yes | 1023 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27697 | - | yes | 974 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27877 | - | yes | 526 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16268 | 4/4 | yes | 980 | 436 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64586 | 4/4 | yes | 2341 | 1439 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16102 | 4/4 | yes | 1304 | 1389 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16092 | 4/4 | yes | 1257 | 1462 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31262 | 4/4 | yes | 1187 | 1475 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31289 | 4/4 | yes | 1282 | 1513 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31275 | 3/4 | yes | 1249 | 2501 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30920 | 1/1 | yes | 559 | 626 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18553 | 2/2 | yes | 1218 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28260 | 1/1 | yes | 6525 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18569 | 1/1 | yes | 3522 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27799 | 2/2 | yes | 1214 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27705 | 1/1 | yes | 860 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28298 | 1/1 | yes | 810 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18440 | 1/1 | yes | 777 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24471 | 0/2 | yes | 426 | 433 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28698 | 0/1 | yes | 491 | 555 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34190 | 0/1 | yes | 867 | 423 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35131 | 1/2 | yes | 1057 | 406 |
