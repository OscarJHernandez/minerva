# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈750635 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51825 | 4/4 | yes | 3325 | 515 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30564 | 4/4 | yes | 933 | 532 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30592 | 4/4 | yes | 1368 | 503 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30634 | 4/4 | yes | 877 | 509 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45158 | - | yes | 1245 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26495 | - | yes | 1004 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26533 | - | yes | 510 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15771 | 4/4 | yes | 854 | 502 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62742 | 4/4 | yes | 1959 | 1134 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15642 | 4/4 | yes | 990 | 1094 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15632 | 4/4 | yes | 970 | 1113 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30385 | 4/4 | yes | 1246 | 1389 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30412 | 4/4 | yes | 1392 | 1131 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30398 | 3/4 | yes | 1007 | 1869 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30066 | 1/1 | yes | 581 | 578 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17718 | 2/2 | yes | 1275 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27006 | 1/1 | yes | 5564 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17733 | 1/1 | yes | 3346 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26547 | 2/2 | yes | 1227 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26454 | 1/1 | yes | 684 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26853 | 1/1 | yes | 704 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17605 | 1/1 | yes | 700 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22427 | 0/2 | yes | 528 | 522 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27541 | 0/1 | yes | 621 | 608 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32054 | 0/1 | yes | 848 | 508 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35848 | 1/2 | yes | 1090 | 626 |
