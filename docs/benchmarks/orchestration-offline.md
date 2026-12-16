# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈789946 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54655 | 4/4 | yes | 2681 | 498 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31858 | 4/4 | yes | 1060 | 511 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31885 | 4/4 | yes | 1594 | 460 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31928 | 4/4 | yes | 998 | 520 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47010 | - | yes | 1141 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28264 | - | yes | 962 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28445 | - | yes | 483 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16457 | 4/4 | yes | 1011 | 503 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65343 | 4/4 | yes | 2398 | 1516 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16291 | 4/4 | yes | 1198 | 1521 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16281 | 4/4 | yes | 1237 | 1528 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31640 | 4/4 | yes | 1321 | 1592 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31667 | 4/4 | yes | 1323 | 1590 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31654 | 3/4 | yes | 1450 | 2709 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31298 | 1/1 | yes | 570 | 615 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18931 | 2/2 | yes | 2104 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28827 | 1/1 | yes | 13695 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18947 | 1/1 | yes | 7125 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28367 | 2/2 | yes | 2022 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28272 | 1/1 | yes | 754 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29104 | 1/1 | yes | 707 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18818 | 1/1 | yes | 695 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24849 | 0/2 | yes | 495 | 454 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29077 | 0/1 | yes | 500 | 566 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34568 | 0/1 | yes | 702 | 502 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35510 | 1/2 | yes | 1166 | 482 |
