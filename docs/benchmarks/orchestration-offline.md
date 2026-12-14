# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈777043 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53812 | 4/4 | yes | 2056 | 429 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31436 | 4/4 | yes | 1052 | 464 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31463 | 4/4 | yes | 1608 | 424 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31506 | 4/4 | yes | 999 | 489 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46377 | - | yes | 956 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27631 | - | yes | 869 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27812 | - | yes | 421 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16247 | 4/4 | yes | 992 | 406 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64499 | 4/4 | yes | 2421 | 1539 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16080 | 4/4 | yes | 1267 | 1469 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16070 | 4/4 | yes | 1267 | 1397 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31218 | 4/4 | yes | 1276 | 1378 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31245 | 4/4 | yes | 1207 | 1471 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31232 | 3/4 | yes | 1180 | 2318 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30876 | 1/1 | yes | 514 | 562 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18509 | 2/2 | yes | 1185 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28194 | 1/1 | yes | 6471 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18525 | 1/1 | yes | 3860 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27734 | 2/2 | yes | 1211 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27639 | 1/1 | yes | 741 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28224 | 1/1 | yes | 742 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18396 | 1/1 | yes | 787 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24427 | 0/2 | yes | 467 | 437 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28655 | 0/1 | yes | 560 | 573 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34147 | 0/1 | yes | 774 | 521 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35089 | 1/2 | yes | 1292 | 440 |
