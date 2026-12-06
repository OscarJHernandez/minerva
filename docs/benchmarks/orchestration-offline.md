# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈751111 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51853 | 4/4 | yes | 2738 | 459 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30580 | 4/4 | yes | 802 | 462 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30608 | 4/4 | yes | 1272 | 455 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30650 | 4/4 | yes | 792 | 456 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45182 | - | yes | 985 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26519 | - | yes | 931 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26557 | - | yes | 531 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15779 | 4/4 | yes | 800 | 458 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62774 | 4/4 | yes | 1795 | 1015 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15650 | 4/4 | yes | 903 | 1013 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15640 | 4/4 | yes | 901 | 1022 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30401 | 4/4 | yes | 901 | 1018 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30428 | 4/4 | yes | 901 | 1015 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30414 | 3/4 | yes | 901 | 1586 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30082 | 1/1 | yes | 525 | 528 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17734 | 2/2 | yes | 1136 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27030 | 1/1 | yes | 4917 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17749 | 1/1 | yes | 2920 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26571 | 2/2 | yes | 1131 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26478 | 1/1 | yes | 653 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26877 | 1/1 | yes | 642 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17621 | 1/1 | yes | 657 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22443 | 0/2 | yes | 468 | 453 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27557 | 0/1 | yes | 526 | 552 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32070 | 0/1 | yes | 651 | 453 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35864 | 1/2 | yes | 780 | 459 |
