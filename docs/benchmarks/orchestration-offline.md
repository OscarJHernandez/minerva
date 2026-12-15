# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈788886 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54592 | 4/4 | yes | 3238 | 489 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31826 | 4/4 | yes | 1057 | 563 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31853 | 4/4 | yes | 1692 | 510 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31896 | 4/4 | yes | 1102 | 697 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46963 | - | yes | 1267 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28217 | - | yes | 926 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28398 | - | yes | 510 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16442 | 4/4 | yes | 1189 | 627 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65280 | 4/4 | yes | 2587 | 1489 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16275 | 4/4 | yes | 1157 | 1461 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16265 | 4/4 | yes | 1285 | 1745 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31608 | 4/4 | yes | 1264 | 1661 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31635 | 4/4 | yes | 1209 | 1595 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31622 | 3/4 | yes | 1617 | 3193 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31266 | 1/1 | yes | 527 | 599 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18900 | 2/2 | yes | 1297 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28779 | 1/1 | yes | 8258 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18915 | 1/1 | yes | 4545 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28319 | 2/2 | yes | 1388 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28227 | 1/1 | yes | 965 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28941 | 1/1 | yes | 722 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18787 | 1/1 | yes | 654 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24818 | 0/2 | yes | 556 | 631 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29046 | 0/1 | yes | 461 | 507 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34537 | 0/1 | yes | 738 | 441 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35479 | 1/2 | yes | 1693 | 663 |
