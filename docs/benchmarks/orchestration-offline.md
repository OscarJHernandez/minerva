# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈795403 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 55431 | 4/4 | yes | 1474 | 276 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32336 | 4/4 | yes | 578 | 283 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32363 | 4/4 | yes | 857 | 279 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32406 | 4/4 | yes | 581 | 276 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47727 | - | yes | 601 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28270 | - | yes | 555 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28451 | - | yes | 279 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16697 | 4/4 | yes | 578 | 283 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 66299 | 4/4 | yes | 1365 | 833 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16530 | 4/4 | yes | 689 | 853 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16520 | 4/4 | yes | 691 | 831 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32118 | 4/4 | yes | 678 | 868 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32145 | 4/4 | yes | 669 | 823 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32132 | 3/4 | yes | 671 | 1371 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31776 | 1/1 | yes | 306 | 351 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18935 | 2/2 | yes | 1134 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28833 | 1/1 | yes | 7593 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18951 | 1/1 | yes | 4113 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28373 | 2/2 | yes | 1169 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28278 | 1/1 | yes | 440 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29118 | 1/1 | yes | 413 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18822 | 1/1 | yes | 402 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24853 | 0/2 | yes | 286 | 370 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29081 | 0/1 | yes | 323 | 388 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34008 | 0/1 | yes | 434 | 276 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34950 | 1/2 | yes | 561 | 389 |
