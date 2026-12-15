# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈786800 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54453 | 4/4 | yes | 2642 | 521 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31757 | 4/4 | yes | 1239 | 632 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31785 | 4/4 | yes | 1824 | 553 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31827 | 4/4 | yes | 1135 | 628 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46858 | - | yes | 1600 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28113 | - | yes | 1261 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28294 | - | yes | 636 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16407 | 4/4 | yes | 1244 | 495 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65141 | 4/4 | yes | 2656 | 1649 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16241 | 4/4 | yes | 1352 | 1673 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16231 | 4/4 | yes | 1779 | 1649 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31540 | 4/4 | yes | 1234 | 1436 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31567 | 4/4 | yes | 1247 | 1793 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31553 | 3/4 | yes | 1829 | 2737 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31197 | 1/1 | yes | 707 | 737 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18831 | 2/2 | yes | 2117 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28675 | 1/1 | yes | 13193 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18846 | 1/1 | yes | 7315 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28216 | 2/2 | yes | 2229 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28122 | 1/1 | yes | 843 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28826 | 1/1 | yes | 859 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18718 | 1/1 | yes | 797 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24749 | 0/2 | yes | 582 | 561 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28976 | 0/1 | yes | 659 | 715 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34468 | 0/1 | yes | 927 | 598 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35409 | 1/2 | yes | 1527 | 527 |
