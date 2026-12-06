# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈746604 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51629 | 4/4 | yes | 2250 | 480 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30428 | 4/4 | yes | 1153 | 487 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30455 | 4/4 | yes | 1959 | 481 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30498 | 4/4 | yes | 1350 | 535 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 44951 | - | yes | 1526 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26290 | - | yes | 1007 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26327 | - | yes | 603 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15703 | 4/4 | yes | 1309 | 492 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62474 | 4/4 | yes | 2742 | 1865 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15574 | 4/4 | yes | 1532 | 2049 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15564 | 4/4 | yes | 1711 | 1674 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30248 | 4/4 | yes | 1464 | 1735 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30275 | 4/4 | yes | 1736 | 1864 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30261 | 3/4 | yes | 1457 | 2604 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 29930 | 1/1 | yes | 650 | 818 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17581 | 2/2 | yes | 1606 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26802 | 1/1 | yes | 9686 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17597 | 1/1 | yes | 4200 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26341 | 2/2 | yes | 1362 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26247 | 1/1 | yes | 957 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26637 | 1/1 | yes | 773 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17468 | 1/1 | yes | 807 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22290 | 0/2 | yes | 526 | 550 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27404 | 0/1 | yes | 648 | 771 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 31918 | 0/1 | yes | 1160 | 548 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35712 | 1/2 | yes | 1588 | 496 |
