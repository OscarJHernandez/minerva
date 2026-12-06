# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈764681 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52829 | 4/4 | yes | 2634 | 443 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31106 | 4/4 | yes | 779 | 445 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31134 | 4/4 | yes | 1219 | 444 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31176 | 4/4 | yes | 778 | 446 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45971 | - | yes | 970 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27309 | - | yes | 880 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27439 | - | yes | 443 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16042 | 4/4 | yes | 776 | 444 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63833 | 4/4 | yes | 1748 | 983 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15913 | 4/4 | yes | 872 | 985 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15903 | 4/4 | yes | 874 | 997 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30927 | 4/4 | yes | 872 | 984 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30955 | 4/4 | yes | 871 | 979 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30940 | 3/4 | yes | 874 | 1538 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30610 | 1/1 | yes | 505 | 504 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18260 | 2/2 | yes | 1138 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27819 | 1/1 | yes | 4732 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18275 | 1/1 | yes | 2808 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27360 | 2/2 | yes | 1077 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27267 | 1/1 | yes | 626 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27702 | 1/1 | yes | 649 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18148 | 1/1 | yes | 617 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 23546 | 0/2 | yes | 451 | 441 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28083 | 0/1 | yes | 510 | 529 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32597 | 0/1 | yes | 620 | 442 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33537 | 1/2 | yes | 755 | 437 |
