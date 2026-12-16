# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈789928 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54655 | 4/4 | yes | 2732 | 510 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31858 | 4/4 | yes | 1303 | 546 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31885 | 4/4 | yes | 1713 | 520 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31928 | 4/4 | yes | 1053 | 531 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47010 | - | yes | 1101 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28264 | - | yes | 1066 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28445 | - | yes | 529 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16457 | 4/4 | yes | 1433 | 646 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65343 | 4/4 | yes | 2513 | 1559 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16291 | 4/4 | yes | 1205 | 1535 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16281 | 4/4 | yes | 1282 | 1523 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31640 | 4/4 | yes | 1253 | 1598 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31667 | 4/4 | yes | 1254 | 1587 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31654 | 3/4 | yes | 1356 | 2573 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31298 | 1/1 | yes | 546 | 638 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18931 | 2/2 | yes | 2083 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28827 | 1/1 | yes | 13072 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18947 | 1/1 | yes | 7460 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28367 | 2/2 | yes | 2077 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28272 | 1/1 | yes | 796 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29086 | 1/1 | yes | 755 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18818 | 1/1 | yes | 771 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24849 | 0/2 | yes | 518 | 528 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29077 | 0/1 | yes | 528 | 595 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34568 | 0/1 | yes | 825 | 624 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35510 | 1/2 | yes | 1592 | 550 |
