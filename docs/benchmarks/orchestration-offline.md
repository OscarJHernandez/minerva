# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈757085 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52327 | 4/4 | yes | 2727 | 476 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30874 | 4/4 | yes | 802 | 461 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30902 | 4/4 | yes | 1230 | 459 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30944 | 4/4 | yes | 784 | 454 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45623 | - | yes | 992 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26961 | - | yes | 907 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27091 | - | yes | 456 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15926 | 4/4 | yes | 786 | 454 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63362 | 4/4 | yes | 1745 | 1027 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15797 | 4/4 | yes | 872 | 1012 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15787 | 4/4 | yes | 933 | 1072 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30695 | 4/4 | yes | 878 | 999 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30723 | 4/4 | yes | 874 | 999 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30708 | 3/4 | yes | 877 | 1545 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30378 | 1/1 | yes | 517 | 512 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18028 | 2/2 | yes | 1139 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27471 | 1/1 | yes | 5173 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18043 | 1/1 | yes | 2980 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27012 | 2/2 | yes | 1156 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26919 | 1/1 | yes | 654 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27340 | 1/1 | yes | 644 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17916 | 1/1 | yes | 675 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22737 | 0/2 | yes | 474 | 596 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27851 | 0/1 | yes | 553 | 578 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32365 | 0/1 | yes | 699 | 482 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33305 | 1/2 | yes | 813 | 489 |
