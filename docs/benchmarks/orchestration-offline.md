# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈766088 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52899 | 4/4 | yes | 3041 | 489 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31142 | 4/4 | yes | 850 | 478 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31169 | 4/4 | yes | 1329 | 480 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31212 | 4/4 | yes | 864 | 513 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46024 | - | yes | 1087 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27310 | - | yes | 945 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27491 | - | yes | 470 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16060 | 4/4 | yes | 846 | 496 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63903 | 4/4 | yes | 1912 | 1087 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15931 | 4/4 | yes | 982 | 1116 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15921 | 4/4 | yes | 1044 | 1117 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30962 | 4/4 | yes | 944 | 1082 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30989 | 4/4 | yes | 930 | 1064 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30976 | 3/4 | yes | 949 | 1750 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30644 | 1/1 | yes | 673 | 735 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18295 | 2/2 | yes | 1642 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27873 | 1/1 | yes | 6587 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18311 | 1/1 | yes | 3211 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27413 | 2/2 | yes | 1176 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27318 | 1/1 | yes | 687 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27754 | 1/1 | yes | 700 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18182 | 1/1 | yes | 712 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23987 | 0/2 | yes | 525 | 528 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28118 | 0/1 | yes | 627 | 628 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32632 | 0/1 | yes | 784 | 712 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33572 | 1/2 | yes | 1245 | 670 |
