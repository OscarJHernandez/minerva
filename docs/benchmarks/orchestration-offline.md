# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈765968 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52893 | 4/4 | yes | 4038 | 526 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31138 | 4/4 | yes | 977 | 490 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31165 | 4/4 | yes | 1326 | 628 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31208 | 4/4 | yes | 867 | 488 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46016 | - | yes | 1045 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27303 | - | yes | 1064 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27484 | - | yes | 486 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16057 | 4/4 | yes | 865 | 507 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63893 | 4/4 | yes | 1920 | 1066 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15929 | 4/4 | yes | 935 | 1049 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15919 | 4/4 | yes | 1244 | 1393 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30958 | 4/4 | yes | 1299 | 1485 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30985 | 4/4 | yes | 1268 | 1526 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30971 | 3/4 | yes | 1552 | 2783 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30640 | 1/1 | yes | 931 | 662 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18291 | 2/2 | yes | 1583 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27865 | 1/1 | yes | 6687 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18306 | 1/1 | yes | 4345 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27406 | 2/2 | yes | 1524 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27312 | 1/1 | yes | 894 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27760 | 1/1 | yes | 837 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18178 | 1/1 | yes | 808 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23982 | 0/2 | yes | 496 | 604 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28114 | 0/1 | yes | 593 | 642 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32627 | 0/1 | yes | 818 | 525 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33568 | 1/2 | yes | 1040 | 547 |
