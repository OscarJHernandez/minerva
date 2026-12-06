# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈757844 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52366 | 4/4 | yes | 2837 | 469 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30900 | 4/4 | yes | 826 | 467 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30928 | 4/4 | yes | 1274 | 467 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30970 | 4/4 | yes | 821 | 466 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45662 | - | yes | 1030 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26999 | - | yes | 934 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27129 | - | yes | 475 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15939 | 4/4 | yes | 820 | 475 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63414 | 4/4 | yes | 1836 | 1021 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15810 | 4/4 | yes | 899 | 1019 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15800 | 4/4 | yes | 902 | 1015 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30721 | 4/4 | yes | 903 | 1036 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30748 | 4/4 | yes | 917 | 1031 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30734 | 3/4 | yes | 907 | 1604 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30402 | 1/1 | yes | 528 | 520 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18054 | 2/2 | yes | 1129 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27510 | 1/1 | yes | 4980 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18069 | 1/1 | yes | 2960 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27051 | 2/2 | yes | 1148 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26958 | 1/1 | yes | 662 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27378 | 1/1 | yes | 643 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17941 | 1/1 | yes | 646 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22763 | 0/2 | yes | 465 | 464 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27877 | 0/1 | yes | 538 | 629 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32390 | 0/1 | yes | 665 | 464 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33331 | 1/2 | yes | 788 | 461 |
