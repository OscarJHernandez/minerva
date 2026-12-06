# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈753464 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51938 | 4/4 | yes | 3444 | 561 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30662 | 4/4 | yes | 1034 | 550 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30689 | 4/4 | yes | 1475 | 509 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30732 | 4/4 | yes | 1060 | 561 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45304 | - | yes | 1336 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26642 | - | yes | 1258 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26678 | - | yes | 508 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15820 | 4/4 | yes | 1307 | 526 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62936 | 4/4 | yes | 2137 | 1300 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15691 | 4/4 | yes | 1168 | 1204 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15681 | 4/4 | yes | 966 | 1103 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30482 | 4/4 | yes | 985 | 1102 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30509 | 4/4 | yes | 1204 | 1327 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30496 | 3/4 | yes | 1036 | 1669 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30164 | 1/1 | yes | 561 | 548 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17815 | 2/2 | yes | 1182 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27153 | 1/1 | yes | 5587 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17831 | 1/1 | yes | 3259 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26693 | 2/2 | yes | 1221 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26598 | 1/1 | yes | 721 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26988 | 1/1 | yes | 760 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17702 | 1/1 | yes | 702 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22524 | 0/2 | yes | 523 | 500 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27638 | 0/1 | yes | 592 | 612 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32152 | 0/1 | yes | 714 | 508 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35946 | 1/2 | yes | 856 | 507 |
