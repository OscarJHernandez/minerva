# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈753451 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52002 | 4/4 | yes | 8124 | 1008 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30658 | 4/4 | yes | 1479 | 740 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30686 | 4/4 | yes | 1980 | 685 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30728 | 4/4 | yes | 1663 | 1626 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45299 | - | yes | 2632 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26637 | - | yes | 2485 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26674 | - | yes | 1707 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15818 | 4/4 | yes | 1756 | 868 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62930 | 4/4 | yes | 2998 | 1779 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15689 | 4/4 | yes | 1614 | 1476 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15679 | 4/4 | yes | 1466 | 2149 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30479 | 4/4 | yes | 2060 | 2721 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30507 | 4/4 | yes | 1842 | 2106 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30492 | 3/4 | yes | 1975 | 2642 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30162 | 1/1 | yes | 894 | 864 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17812 | 2/2 | yes | 1865 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27147 | 1/1 | yes | 8274 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17827 | 1/1 | yes | 3750 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26688 | 2/2 | yes | 1617 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26595 | 1/1 | yes | 1016 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26994 | 1/1 | yes | 1307 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17700 | 1/1 | yes | 1344 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22521 | 0/2 | yes | 858 | 802 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27635 | 0/1 | yes | 935 | 938 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32149 | 0/1 | yes | 1141 | 728 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35943 | 1/2 | yes | 1336 | 770 |
