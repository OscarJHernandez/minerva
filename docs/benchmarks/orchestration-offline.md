# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈764405 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52848 | 4/4 | yes | 5687 | 759 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31118 | 4/4 | yes | 1750 | 710 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31145 | 4/4 | yes | 2301 | 708 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31188 | 4/4 | yes | 1459 | 757 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45986 | - | yes | 1548 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27325 | - | yes | 1397 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27454 | - | yes | 720 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16047 | 4/4 | yes | 1550 | 790 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63853 | 4/4 | yes | 3534 | 2223 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15919 | 4/4 | yes | 2014 | 2506 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15909 | 4/4 | yes | 2141 | 2416 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30938 | 4/4 | yes | 2024 | 2157 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30965 | 4/4 | yes | 1907 | 2191 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30951 | 3/4 | yes | 2137 | 3275 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30620 | 1/1 | yes | 837 | 878 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18271 | 2/2 | yes | 2056 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27835 | 1/1 | yes | 10855 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18286 | 1/1 | yes | 5260 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27376 | 2/2 | yes | 1866 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27282 | 1/1 | yes | 1035 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27703 | 1/1 | yes | 994 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18158 | 1/1 | yes | 1055 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22979 | 0/2 | yes | 714 | 646 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28094 | 0/1 | yes | 935 | 859 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32607 | 0/1 | yes | 1026 | 773 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33548 | 1/2 | yes | 1543 | 783 |
