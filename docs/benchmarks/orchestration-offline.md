# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈790074 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54663 | 4/4 | yes | 3557 | 553 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31862 | 4/4 | yes | 853 | 549 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31889 | 4/4 | yes | 1403 | 548 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31932 | 4/4 | yes | 835 | 561 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47016 | - | yes | 1144 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28270 | - | yes | 1104 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28451 | - | yes | 552 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16459 | 4/4 | yes | 855 | 560 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65351 | 4/4 | yes | 1853 | 1087 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16293 | 4/4 | yes | 931 | 1087 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16283 | 4/4 | yes | 936 | 1082 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31644 | 4/4 | yes | 940 | 1084 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31671 | 4/4 | yes | 930 | 1097 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31658 | 3/4 | yes | 927 | 1594 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31302 | 1/1 | yes | 568 | 602 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18935 | 2/2 | yes | 1661 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28833 | 1/1 | yes | 8883 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18951 | 1/1 | yes | 4962 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28373 | 2/2 | yes | 1624 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28278 | 1/1 | yes | 684 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29118 | 1/1 | yes | 671 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18822 | 1/1 | yes | 669 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24853 | 0/2 | yes | 573 | 546 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29081 | 0/1 | yes | 567 | 588 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34572 | 0/1 | yes | 690 | 545 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35514 | 1/2 | yes | 827 | 559 |
