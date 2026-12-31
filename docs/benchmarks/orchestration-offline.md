# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈774306 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54217 | 4/4 | yes | 2422 | 476 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31364 | 4/4 | yes | 973 | 476 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31391 | 4/4 | yes | 1447 | 487 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31434 | 4/4 | yes | 971 | 482 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46270 | - | yes | 1022 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27661 | - | yes | 942 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27842 | - | yes | 479 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16211 | 4/4 | yes | 966 | 478 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64356 | 4/4 | yes | 2253 | 1410 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16044 | 4/4 | yes | 1126 | 1417 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16034 | 4/4 | yes | 1132 | 1410 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31147 | 4/4 | yes | 1132 | 1411 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31174 | 4/4 | yes | 1123 | 1408 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31160 | 3/4 | yes | 1125 | 2399 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30804 | 1/1 | yes | 515 | 584 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18529 | 2/2 | yes | 1879 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28235 | 1/1 | yes | 12282 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18549 | 1/1 | yes | 6650 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27764 | 2/2 | yes | 1872 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27669 | 1/1 | yes | 717 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28563 | 1/1 | yes | 671 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18416 | 1/1 | yes | 674 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24182 | 0/2 | yes | 484 | 468 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28174 | 1/1 | yes | 510 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33087 | 0/1 | yes | 707 | 466 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34029 | 1/2 | yes | 973 | 464 |
