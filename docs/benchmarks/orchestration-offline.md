# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈750398 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51811 | 4/4 | yes | 3093 | 554 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30556 | 4/4 | yes | 852 | 503 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30584 | 4/4 | yes | 1405 | 570 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30626 | 4/4 | yes | 998 | 535 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45146 | - | yes | 1217 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26483 | - | yes | 1107 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26521 | - | yes | 574 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15767 | 4/4 | yes | 935 | 560 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62726 | 4/4 | yes | 2602 | 1300 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15638 | 4/4 | yes | 1070 | 1229 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15628 | 4/4 | yes | 1012 | 1170 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30377 | 4/4 | yes | 1243 | 1213 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30404 | 4/4 | yes | 1091 | 1192 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30390 | 3/4 | yes | 973 | 1805 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30058 | 1/1 | yes | 656 | 586 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17710 | 2/2 | yes | 1392 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26994 | 1/1 | yes | 5548 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17725 | 1/1 | yes | 3199 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26535 | 2/2 | yes | 1210 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26442 | 1/1 | yes | 733 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26842 | 1/1 | yes | 721 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17597 | 1/1 | yes | 730 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22419 | 0/2 | yes | 529 | 510 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27533 | 0/1 | yes | 620 | 639 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32046 | 0/1 | yes | 736 | 537 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35840 | 1/2 | yes | 894 | 505 |
