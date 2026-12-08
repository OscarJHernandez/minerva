# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈775705 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53388 | 4/4 | yes | 2774 | 460 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31468 | 4/4 | yes | 792 | 460 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31495 | 4/4 | yes | 1243 | 456 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31538 | 4/4 | yes | 788 | 451 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46513 | - | yes | 1000 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27799 | - | yes | 902 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27980 | - | yes | 457 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16223 | 4/4 | yes | 822 | 456 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64555 | 4/4 | yes | 1762 | 1002 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16094 | 4/4 | yes | 883 | 1000 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16084 | 4/4 | yes | 878 | 995 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31288 | 4/4 | yes | 892 | 1003 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31315 | 4/4 | yes | 900 | 1013 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31302 | 3/4 | yes | 890 | 1553 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30970 | 1/1 | yes | 519 | 503 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18621 | 2/2 | yes | 1136 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28362 | 1/1 | yes | 4864 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18637 | 1/1 | yes | 2893 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27902 | 2/2 | yes | 1119 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27807 | 1/1 | yes | 642 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28243 | 1/1 | yes | 640 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18508 | 1/1 | yes | 638 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24313 | 0/2 | yes | 468 | 458 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28444 | 0/1 | yes | 528 | 551 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32958 | 0/1 | yes | 645 | 457 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33898 | 1/2 | yes | 778 | 454 |
