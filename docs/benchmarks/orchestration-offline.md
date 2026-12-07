# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈765682 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52899 | 4/4 | yes | 2801 | 484 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31142 | 4/4 | yes | 820 | 481 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31169 | 4/4 | yes | 1302 | 480 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31212 | 4/4 | yes | 825 | 472 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46024 | - | yes | 1024 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27310 | - | yes | 932 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27491 | - | yes | 474 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16060 | 4/4 | yes | 820 | 477 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63903 | 4/4 | yes | 1853 | 1009 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15931 | 4/4 | yes | 897 | 1024 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15921 | 4/4 | yes | 905 | 1017 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30962 | 4/4 | yes | 925 | 1042 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30989 | 4/4 | yes | 919 | 1049 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30976 | 3/4 | yes | 930 | 1623 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30644 | 1/1 | yes | 548 | 532 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18295 | 2/2 | yes | 1153 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27873 | 1/1 | yes | 5037 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18311 | 1/1 | yes | 2993 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27413 | 2/2 | yes | 1163 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27318 | 1/1 | yes | 668 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27754 | 1/1 | yes | 659 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18182 | 1/1 | yes | 661 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23581 | 0/2 | yes | 483 | 471 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28118 | 0/1 | yes | 549 | 567 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32632 | 0/1 | yes | 673 | 477 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33572 | 1/2 | yes | 794 | 465 |
