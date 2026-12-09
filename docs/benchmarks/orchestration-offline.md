# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈766071 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53118 | 4/4 | yes | 1326 | 257 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31118 | 4/4 | yes | 577 | 242 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31146 | 4/4 | yes | 830 | 240 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31188 | 4/4 | yes | 588 | 231 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45989 | - | yes | 544 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27276 | - | yes | 697 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27457 | - | yes | 232 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16048 | 4/4 | yes | 607 | 244 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63857 | 4/4 | yes | 1471 | 834 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15919 | 4/4 | yes | 688 | 804 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15909 | 4/4 | yes | 670 | 821 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30939 | 4/4 | yes | 667 | 824 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30967 | 4/4 | yes | 702 | 938 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30952 | 3/4 | yes | 698 | 1531 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30622 | 1/1 | yes | 306 | 311 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18272 | 2/2 | yes | 694 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27837 | 1/1 | yes | 3953 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18287 | 1/1 | yes | 2196 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27378 | 2/2 | yes | 657 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27285 | 1/1 | yes | 424 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27807 | 1/1 | yes | 400 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18160 | 1/1 | yes | 416 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23964 | 0/2 | yes | 239 | 236 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28418 | 0/1 | yes | 294 | 319 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32609 | 0/1 | yes | 412 | 223 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33549 | 1/2 | yes | 544 | 224 |
