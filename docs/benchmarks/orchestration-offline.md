# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈801547 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 55827 | 4/4 | yes | 2463 | 494 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32534 | 4/4 | yes | 940 | 459 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32561 | 4/4 | yes | 1471 | 454 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32604 | 4/4 | yes | 953 | 470 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 48024 | - | yes | 1037 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28567 | - | yes | 889 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28747 | - | yes | 468 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16795 | 4/4 | yes | 986 | 496 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 66695 | 4/4 | yes | 2251 | 1425 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16629 | 4/4 | yes | 1131 | 1430 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16619 | 4/4 | yes | 1173 | 1362 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32316 | 4/4 | yes | 1078 | 1352 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32343 | 4/4 | yes | 1102 | 1359 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32330 | 3/4 | yes | 1098 | 2237 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31974 | 1/1 | yes | 541 | 603 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 19133 | 2/2 | yes | 1872 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 29130 | 1/1 | yes | 12097 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 19149 | 1/1 | yes | 6322 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28669 | 2/2 | yes | 1784 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28575 | 1/1 | yes | 696 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29415 | 1/1 | yes | 664 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 19020 | 1/1 | yes | 656 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 25029 | 0/2 | yes | 462 | 442 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29278 | 1/1 | yes | 485 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34321 | 0/1 | yes | 681 | 450 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35263 | 1/2 | yes | 1033 | 450 |
