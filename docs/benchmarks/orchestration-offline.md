# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈743699 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51586 | 4/4 | yes | 3003 | 516 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30428 | 4/4 | yes | 930 | 534 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30455 | 4/4 | yes | 1474 | 539 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30498 | 4/4 | yes | 960 | 563 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 44951 | - | yes | 1236 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26290 | - | yes | 1036 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26327 | - | yes | 519 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15703 | 4/4 | yes | 935 | 534 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62466 | 4/4 | yes | 2106 | 1187 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15574 | 4/4 | yes | 1033 | 1170 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15564 | 4/4 | yes | 1059 | 1173 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30248 | 4/4 | yes | 1036 | 1164 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30275 | 4/4 | yes | 1029 | 1134 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30261 | 3/4 | yes | 997 | 1757 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 29930 | 1/1 | yes | 572 | 567 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17581 | 2/2 | yes | 1210 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26802 | 1/1 | yes | 5424 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17597 | 1/1 | yes | 3154 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26341 | 2/2 | yes | 1187 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26247 | 1/1 | yes | 693 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26637 | 1/1 | yes | 694 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17468 | 1/1 | yes | 675 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22290 | 0/2 | yes | 565 | 533 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27404 | 0/1 | yes | 558 | 704 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 31918 | 0/1 | yes | 722 | 473 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 32858 | 1/2 | yes | 800 | 469 |
