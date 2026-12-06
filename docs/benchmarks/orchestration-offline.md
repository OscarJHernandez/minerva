# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈765120 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52891 | 4/4 | yes | 2863 | 496 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31142 | 4/4 | yes | 859 | 497 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31169 | 4/4 | yes | 1360 | 508 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31212 | 4/4 | yes | 863 | 500 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46022 | - | yes | 1114 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27361 | - | yes | 1015 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27490 | - | yes | 475 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16059 | 4/4 | yes | 876 | 550 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63901 | 4/4 | yes | 1946 | 1095 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15931 | 4/4 | yes | 980 | 1122 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15921 | 4/4 | yes | 986 | 1091 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30962 | 4/4 | yes | 1002 | 1103 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30989 | 4/4 | yes | 951 | 1066 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30975 | 3/4 | yes | 936 | 1666 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30644 | 1/1 | yes | 573 | 563 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18295 | 2/2 | yes | 1222 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27871 | 1/1 | yes | 5416 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18310 | 1/1 | yes | 3065 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27412 | 2/2 | yes | 1210 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27318 | 1/1 | yes | 708 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27739 | 1/1 | yes | 696 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18182 | 1/1 | yes | 683 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23003 | 0/2 | yes | 502 | 501 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28118 | 0/1 | yes | 582 | 594 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32631 | 0/1 | yes | 701 | 501 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33572 | 1/2 | yes | 843 | 487 |
