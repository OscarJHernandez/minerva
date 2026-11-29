# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈746553 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51586 | 4/4 | yes | 3128 | 482 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30428 | 4/4 | yes | 928 | 499 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30455 | 4/4 | yes | 1419 | 529 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30498 | 4/4 | yes | 912 | 481 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 44951 | - | yes | 1064 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26290 | - | yes | 1025 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26327 | - | yes | 513 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15703 | 4/4 | yes | 870 | 515 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62466 | 4/4 | yes | 1939 | 1106 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15574 | 4/4 | yes | 958 | 1060 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15564 | 4/4 | yes | 960 | 1094 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30248 | 4/4 | yes | 1194 | 1114 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30275 | 4/4 | yes | 928 | 1073 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30261 | 3/4 | yes | 1018 | 1631 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 29930 | 1/1 | yes | 544 | 613 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17581 | 2/2 | yes | 1211 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26802 | 1/1 | yes | 5415 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17597 | 1/1 | yes | 3070 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26341 | 2/2 | yes | 1195 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26247 | 1/1 | yes | 717 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26637 | 1/1 | yes | 770 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17468 | 1/1 | yes | 710 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22290 | 0/2 | yes | 510 | 484 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27404 | 0/1 | yes | 660 | 617 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 31918 | 0/1 | yes | 689 | 464 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35712 | 1/2 | yes | 871 | 527 |
