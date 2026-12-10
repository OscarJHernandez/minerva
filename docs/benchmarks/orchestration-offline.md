# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈772875 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53536 | 4/4 | yes | 3209 | 890 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31298 | 4/4 | yes | 1854 | 546 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31325 | 4/4 | yes | 2118 | 552 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31368 | 4/4 | yes | 1464 | 524 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46171 | - | yes | 1421 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27425 | - | yes | 1274 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27606 | - | yes | 556 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16178 | 4/4 | yes | 1457 | 545 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64224 | 4/4 | yes | 3294 | 1817 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16011 | 4/4 | yes | 1541 | 1980 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16001 | 4/4 | yes | 1765 | 2106 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31080 | 4/4 | yes | 1600 | 1877 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31107 | 4/4 | yes | 1548 | 2050 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31094 | 3/4 | yes | 1787 | 3059 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30738 | 1/1 | yes | 673 | 726 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18372 | 2/2 | yes | 1758 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27987 | 1/1 | yes | 8257 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18387 | 1/1 | yes | 4686 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27527 | 2/2 | yes | 1897 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27435 | 1/1 | yes | 1102 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27978 | 1/1 | yes | 1117 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18259 | 1/1 | yes | 1295 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24290 | 0/2 | yes | 597 | 630 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28518 | 0/1 | yes | 685 | 854 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34009 | 0/1 | yes | 1333 | 829 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34951 | 1/2 | yes | 1374 | 558 |
