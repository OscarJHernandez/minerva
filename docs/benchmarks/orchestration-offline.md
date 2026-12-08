# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈784624 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53910 | 4/4 | yes | 2103 | 424 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31766 | 4/4 | yes | 1123 | 387 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31794 | 4/4 | yes | 1447 | 396 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31836 | 4/4 | yes | 968 | 389 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46961 | - | yes | 912 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28247 | - | yes | 876 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28428 | - | yes | 429 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16372 | 4/4 | yes | 962 | 363 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65152 | 4/4 | yes | 2379 | 1331 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16243 | 4/4 | yes | 1183 | 1444 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16233 | 4/4 | yes | 1141 | 1371 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31586 | 4/4 | yes | 1210 | 1421 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31613 | 4/4 | yes | 1152 | 1576 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31600 | 3/4 | yes | 1314 | 2456 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31268 | 1/1 | yes | 556 | 539 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18920 | 2/2 | yes | 1141 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28809 | 1/1 | yes | 6222 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18935 | 1/1 | yes | 3652 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28349 | 2/2 | yes | 1082 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28257 | 1/1 | yes | 715 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28733 | 1/1 | yes | 679 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18807 | 1/1 | yes | 638 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24611 | 0/2 | yes | 410 | 417 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28742 | 0/1 | yes | 500 | 532 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33256 | 0/1 | yes | 850 | 442 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34196 | 1/2 | yes | 1252 | 402 |
