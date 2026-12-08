# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈775717 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53388 | 4/4 | yes | 2887 | 481 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31468 | 4/4 | yes | 813 | 474 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31495 | 4/4 | yes | 1305 | 474 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31538 | 4/4 | yes | 825 | 471 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46513 | - | yes | 1032 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27799 | - | yes | 961 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27980 | - | yes | 487 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16223 | 4/4 | yes | 847 | 481 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64555 | 4/4 | yes | 1841 | 1054 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16094 | 4/4 | yes | 934 | 1044 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16084 | 4/4 | yes | 919 | 1030 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31288 | 4/4 | yes | 912 | 1040 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31315 | 4/4 | yes | 921 | 1025 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31302 | 3/4 | yes | 918 | 1595 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30970 | 1/1 | yes | 548 | 543 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18621 | 2/2 | yes | 1165 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28362 | 1/1 | yes | 5144 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18637 | 1/1 | yes | 3040 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27902 | 2/2 | yes | 1143 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27807 | 1/1 | yes | 662 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28255 | 1/1 | yes | 656 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18508 | 1/1 | yes | 656 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24313 | 0/2 | yes | 479 | 468 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28444 | 0/1 | yes | 538 | 558 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32958 | 0/1 | yes | 658 | 471 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33898 | 1/2 | yes | 788 | 477 |
