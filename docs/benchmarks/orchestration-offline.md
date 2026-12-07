# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈767741 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53004 | 4/4 | yes | 2819 | 470 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31212 | 4/4 | yes | 823 | 467 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31239 | 4/4 | yes | 1292 | 471 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31282 | 4/4 | yes | 817 | 472 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46127 | - | yes | 1024 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27415 | - | yes | 930 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27595 | - | yes | 468 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16095 | 4/4 | yes | 820 | 470 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64042 | 4/4 | yes | 1834 | 1039 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15966 | 4/4 | yes | 914 | 1030 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15956 | 4/4 | yes | 919 | 1035 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31032 | 4/4 | yes | 915 | 1034 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31059 | 4/4 | yes | 910 | 1040 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31045 | 3/4 | yes | 915 | 1611 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30714 | 1/1 | yes | 539 | 537 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18365 | 2/2 | yes | 1150 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27978 | 1/1 | yes | 5018 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18381 | 1/1 | yes | 3143 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27517 | 2/2 | yes | 1271 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27423 | 1/1 | yes | 725 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27859 | 1/1 | yes | 730 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18252 | 1/1 | yes | 727 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23651 | 0/2 | yes | 529 | 511 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28188 | 0/1 | yes | 606 | 632 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32702 | 0/1 | yes | 721 | 500 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33642 | 1/2 | yes | 846 | 490 |
