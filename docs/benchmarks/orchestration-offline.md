# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈754095 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52129 | 4/4 | yes | 3151 | 517 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30678 | 4/4 | yes | 898 | 565 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30705 | 4/4 | yes | 1448 | 573 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30748 | 4/4 | yes | 952 | 535 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45326 | - | yes | 1139 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26665 | - | yes | 1164 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26702 | - | yes | 645 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15827 | 4/4 | yes | 1027 | 631 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62973 | 4/4 | yes | 2090 | 1259 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15699 | 4/4 | yes | 1121 | 1321 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15689 | 4/4 | yes | 1205 | 1269 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30498 | 4/4 | yes | 1144 | 1273 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30525 | 4/4 | yes | 1088 | 1467 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30511 | 3/4 | yes | 1238 | 1985 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30180 | 1/1 | yes | 705 | 707 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17831 | 2/2 | yes | 1594 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27175 | 1/1 | yes | 7988 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17846 | 1/1 | yes | 5070 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26716 | 2/2 | yes | 1741 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26622 | 1/1 | yes | 945 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27011 | 1/1 | yes | 857 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17718 | 1/1 | yes | 930 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22539 | 0/2 | yes | 673 | 674 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27654 | 0/1 | yes | 744 | 721 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32167 | 0/1 | yes | 937 | 581 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35961 | 1/2 | yes | 950 | 569 |
