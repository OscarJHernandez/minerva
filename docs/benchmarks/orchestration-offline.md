# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈764497 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52853 | 4/4 | yes | 2550 | 425 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31120 | 4/4 | yes | 833 | 429 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31148 | 4/4 | yes | 1181 | 433 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31190 | 4/4 | yes | 751 | 422 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45992 | - | yes | 930 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27329 | - | yes | 846 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27459 | - | yes | 430 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16049 | 4/4 | yes | 761 | 500 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63860 | 4/4 | yes | 1825 | 1025 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15920 | 4/4 | yes | 937 | 1054 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15910 | 4/4 | yes | 897 | 1029 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30941 | 4/4 | yes | 910 | 1033 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30968 | 4/4 | yes | 894 | 984 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30954 | 3/4 | yes | 894 | 1549 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30622 | 1/1 | yes | 496 | 500 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18274 | 2/2 | yes | 1085 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27840 | 1/1 | yes | 4788 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18289 | 1/1 | yes | 2812 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27381 | 2/2 | yes | 1096 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27288 | 1/1 | yes | 656 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27708 | 1/1 | yes | 648 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18161 | 1/1 | yes | 642 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22983 | 0/2 | yes | 456 | 443 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28097 | 0/1 | yes | 521 | 534 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32610 | 0/1 | yes | 631 | 455 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33551 | 1/2 | yes | 785 | 473 |
