# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈768147 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53004 | 4/4 | yes | 2915 | 473 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31212 | 4/4 | yes | 820 | 479 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31239 | 4/4 | yes | 1315 | 484 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31282 | 4/4 | yes | 829 | 479 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46127 | - | yes | 1041 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27415 | - | yes | 953 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27595 | - | yes | 475 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16095 | 4/4 | yes | 830 | 480 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64042 | 4/4 | yes | 1858 | 1049 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15966 | 4/4 | yes | 931 | 1042 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15956 | 4/4 | yes | 911 | 1037 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31032 | 4/4 | yes | 921 | 1027 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31059 | 4/4 | yes | 914 | 1036 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31045 | 3/4 | yes | 910 | 1620 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30714 | 1/1 | yes | 538 | 538 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18365 | 2/2 | yes | 1160 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27978 | 1/1 | yes | 5057 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18381 | 1/1 | yes | 2996 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27517 | 2/2 | yes | 1160 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27423 | 1/1 | yes | 665 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27859 | 1/1 | yes | 669 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18252 | 1/1 | yes | 658 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24057 | 0/2 | yes | 484 | 481 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28188 | 0/1 | yes | 544 | 560 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32702 | 0/1 | yes | 670 | 473 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33642 | 1/2 | yes | 794 | 474 |
