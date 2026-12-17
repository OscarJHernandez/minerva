# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈796564 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 55510 | 4/4 | yes | 1541 | 304 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32375 | 4/4 | yes | 648 | 306 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32403 | 4/4 | yes | 978 | 322 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32445 | 4/4 | yes | 636 | 327 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47785 | - | yes | 655 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28329 | - | yes | 596 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28510 | - | yes | 297 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16716 | 4/4 | yes | 620 | 297 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 66378 | 4/4 | yes | 1452 | 914 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16550 | 4/4 | yes | 723 | 892 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16540 | 4/4 | yes | 718 | 898 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32158 | 4/4 | yes | 730 | 886 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32185 | 4/4 | yes | 719 | 899 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32171 | 3/4 | yes | 717 | 1464 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31816 | 1/1 | yes | 328 | 359 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18975 | 2/2 | yes | 1193 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28891 | 1/1 | yes | 8031 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18990 | 1/1 | yes | 4313 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28432 | 2/2 | yes | 1199 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28338 | 1/1 | yes | 462 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29178 | 1/1 | yes | 491 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18862 | 1/1 | yes | 497 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24870 | 0/2 | yes | 347 | 309 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29120 | 1/1 | yes | 330 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34048 | 0/1 | yes | 476 | 332 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34989 | 1/2 | yes | 1006 | 301 |
