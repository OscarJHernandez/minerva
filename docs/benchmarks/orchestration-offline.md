# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈786006 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53973 | 4/4 | yes | 2284 | 388 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31802 | 4/4 | yes | 1173 | 422 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31829 | 4/4 | yes | 1521 | 411 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31872 | 4/4 | yes | 948 | 364 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47014 | - | yes | 960 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28300 | - | yes | 1033 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28481 | - | yes | 410 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16390 | 4/4 | yes | 1184 | 543 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65223 | 4/4 | yes | 2504 | 1389 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16261 | 4/4 | yes | 1369 | 1506 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16251 | 4/4 | yes | 1562 | 1471 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31622 | 4/4 | yes | 1259 | 1600 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31649 | 4/4 | yes | 1189 | 1430 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31636 | 3/4 | yes | 1239 | 2909 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31304 | 1/1 | yes | 567 | 532 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18955 | 2/2 | yes | 1148 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28863 | 1/1 | yes | 6291 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18971 | 1/1 | yes | 3711 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28403 | 2/2 | yes | 1240 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28308 | 1/1 | yes | 795 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28785 | 1/1 | yes | 634 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18842 | 1/1 | yes | 638 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24647 | 0/2 | yes | 418 | 360 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29101 | 0/1 | yes | 577 | 541 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33292 | 0/1 | yes | 823 | 395 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34232 | 1/2 | yes | 1688 | 550 |
