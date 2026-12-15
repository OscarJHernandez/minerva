# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈786268 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54420 | 4/4 | yes | 2726 | 529 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31740 | 4/4 | yes | 1097 | 521 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31767 | 4/4 | yes | 1523 | 514 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31810 | 4/4 | yes | 1137 | 558 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46833 | - | yes | 1218 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28087 | - | yes | 1015 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28268 | - | yes | 562 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16399 | 4/4 | yes | 1088 | 488 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65107 | 4/4 | yes | 2552 | 1627 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16232 | 4/4 | yes | 1348 | 1410 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16222 | 4/4 | yes | 1198 | 1437 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31522 | 4/4 | yes | 1148 | 1405 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31549 | 4/4 | yes | 1165 | 1478 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31536 | 3/4 | yes | 1380 | 2878 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31180 | 1/1 | yes | 565 | 600 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18813 | 2/2 | yes | 2059 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28650 | 1/1 | yes | 13806 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18829 | 1/1 | yes | 7002 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28190 | 2/2 | yes | 2013 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28095 | 1/1 | yes | 825 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28785 | 1/1 | yes | 779 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18700 | 1/1 | yes | 748 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24731 | 0/2 | yes | 544 | 596 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28959 | 0/1 | yes | 644 | 710 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34451 | 0/1 | yes | 805 | 476 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35393 | 1/2 | yes | 1415 | 506 |
