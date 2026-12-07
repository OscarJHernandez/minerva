# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈765682 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52899 | 4/4 | yes | 3103 | 705 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31142 | 4/4 | yes | 1659 | 649 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31169 | 4/4 | yes | 2522 | 592 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31212 | 4/4 | yes | 1588 | 663 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46024 | - | yes | 1659 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27310 | - | yes | 1416 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27491 | - | yes | 690 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16060 | 4/4 | yes | 1779 | 722 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63903 | 4/4 | yes | 4335 | 2704 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15931 | 4/4 | yes | 2110 | 2717 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15921 | 4/4 | yes | 2126 | 2478 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30962 | 4/4 | yes | 2006 | 2836 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30989 | 4/4 | yes | 1883 | 2456 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30976 | 3/4 | yes | 2059 | 4521 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30644 | 1/1 | yes | 911 | 981 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18295 | 2/2 | yes | 2104 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27873 | 1/1 | yes | 11274 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18311 | 1/1 | yes | 5967 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27413 | 2/2 | yes | 1875 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27318 | 1/1 | yes | 1105 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27754 | 1/1 | yes | 1147 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18182 | 1/1 | yes | 1067 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23581 | 0/2 | yes | 764 | 560 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28118 | 0/1 | yes | 705 | 852 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32632 | 0/1 | yes | 1720 | 662 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33572 | 1/2 | yes | 1730 | 692 |
