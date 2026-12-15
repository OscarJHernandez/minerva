# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈778876 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53932 | 4/4 | yes | 2411 | 601 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31496 | 4/4 | yes | 1270 | 527 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31523 | 4/4 | yes | 1770 | 492 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31566 | 4/4 | yes | 1091 | 442 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46468 | - | yes | 1092 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27722 | - | yes | 1011 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27903 | - | yes | 453 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16277 | 4/4 | yes | 1335 | 605 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64620 | 4/4 | yes | 2614 | 1441 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16110 | 4/4 | yes | 1285 | 1506 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16100 | 4/4 | yes | 1192 | 1407 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31279 | 4/4 | yes | 1373 | 1826 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31306 | 4/4 | yes | 1299 | 1605 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31292 | 3/4 | yes | 1275 | 3015 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30936 | 1/1 | yes | 739 | 743 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18570 | 2/2 | yes | 1668 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28284 | 1/1 | yes | 6893 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18585 | 1/1 | yes | 3919 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27825 | 2/2 | yes | 1155 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27732 | 1/1 | yes | 736 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28332 | 1/1 | yes | 670 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18457 | 1/1 | yes | 691 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24488 | 0/2 | yes | 418 | 407 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28716 | 0/1 | yes | 540 | 704 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34208 | 0/1 | yes | 889 | 434 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35149 | 1/2 | yes | 1435 | 413 |
