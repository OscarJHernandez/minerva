# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈765596 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52919 | 4/4 | yes | 2828 | 488 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31158 | 4/4 | yes | 837 | 481 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31185 | 4/4 | yes | 1312 | 497 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31228 | 4/4 | yes | 910 | 491 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46046 | - | yes | 1058 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27385 | - | yes | 963 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27514 | - | yes | 478 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16067 | 4/4 | yes | 870 | 479 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63933 | 4/4 | yes | 1880 | 1070 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15939 | 4/4 | yes | 943 | 1064 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15929 | 4/4 | yes | 929 | 1064 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30978 | 4/4 | yes | 930 | 1071 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31005 | 4/4 | yes | 942 | 1057 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30991 | 3/4 | yes | 944 | 1646 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30660 | 1/1 | yes | 549 | 565 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18311 | 2/2 | yes | 1173 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27895 | 1/1 | yes | 5158 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18326 | 1/1 | yes | 3046 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27436 | 2/2 | yes | 1181 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27342 | 1/1 | yes | 676 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27763 | 1/1 | yes | 679 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18198 | 1/1 | yes | 678 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23019 | 0/2 | yes | 499 | 475 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28134 | 0/1 | yes | 557 | 587 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32647 | 0/1 | yes | 682 | 479 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33588 | 1/2 | yes | 808 | 477 |
