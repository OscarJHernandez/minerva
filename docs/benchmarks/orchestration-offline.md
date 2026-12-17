# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈790074 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54663 | 4/4 | yes | 3540 | 566 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31862 | 4/4 | yes | 874 | 571 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31889 | 4/4 | yes | 1349 | 531 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31932 | 4/4 | yes | 869 | 525 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47016 | - | yes | 1108 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28270 | - | yes | 1047 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28451 | - | yes | 518 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16459 | 4/4 | yes | 815 | 523 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65351 | 4/4 | yes | 1834 | 1059 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16293 | 4/4 | yes | 915 | 1067 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16283 | 4/4 | yes | 900 | 1058 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31644 | 4/4 | yes | 906 | 1044 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31671 | 4/4 | yes | 917 | 1045 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31658 | 3/4 | yes | 895 | 1563 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31302 | 1/1 | yes | 545 | 577 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18935 | 2/2 | yes | 1579 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28833 | 1/1 | yes | 8573 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18951 | 1/1 | yes | 4968 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28373 | 2/2 | yes | 1662 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28278 | 1/1 | yes | 706 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29118 | 1/1 | yes | 688 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18822 | 1/1 | yes | 694 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24853 | 0/2 | yes | 564 | 554 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29081 | 0/1 | yes | 572 | 600 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34572 | 0/1 | yes | 702 | 552 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35514 | 1/2 | yes | 835 | 544 |
