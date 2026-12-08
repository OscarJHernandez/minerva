# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈791947 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54369 | 4/4 | yes | 2597 | 380 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32000 | 4/4 | yes | 1000 | 387 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32027 | 4/4 | yes | 1509 | 419 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32070 | 4/4 | yes | 903 | 388 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47311 | - | yes | 989 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28597 | - | yes | 797 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28778 | - | yes | 407 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16489 | 4/4 | yes | 1266 | 361 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65619 | 4/4 | yes | 2413 | 1332 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16360 | 4/4 | yes | 1200 | 1377 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16350 | 4/4 | yes | 1162 | 1516 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31820 | 4/4 | yes | 1120 | 1460 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31847 | 4/4 | yes | 1271 | 1652 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31834 | 3/4 | yes | 1198 | 2395 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31502 | 1/1 | yes | 438 | 522 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 19153 | 2/2 | yes | 1056 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 29160 | 1/1 | yes | 6320 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 19169 | 1/1 | yes | 3475 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28700 | 2/2 | yes | 1061 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28605 | 1/1 | yes | 693 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29083 | 1/1 | yes | 658 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 19040 | 1/1 | yes | 771 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24845 | 0/2 | yes | 367 | 422 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29299 | 0/1 | yes | 492 | 558 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33490 | 0/1 | yes | 651 | 347 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34430 | 1/2 | yes | 1149 | 389 |
