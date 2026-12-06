# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈746439 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 51725 | 4/4 | yes | 2748 | 466 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 30520 | 4/4 | yes | 813 | 464 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 30548 | 4/4 | yes | 1279 | 476 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 30590 | 4/4 | yes | 811 | 477 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45092 | - | yes | 1036 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 26429 | - | yes | 934 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 26467 | - | yes | 472 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 15749 | 4/4 | yes | 807 | 504 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 62654 | 4/4 | yes | 1829 | 1025 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15620 | 4/4 | yes | 905 | 1035 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15610 | 4/4 | yes | 962 | 1200 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30341 | 4/4 | yes | 1076 | 1019 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30368 | 4/4 | yes | 904 | 1012 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30354 | 3/4 | yes | 902 | 1586 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30022 | 1/1 | yes | 527 | 520 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 17674 | 2/2 | yes | 1118 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 26940 | 1/1 | yes | 5008 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 17689 | 1/1 | yes | 2940 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 26481 | 2/2 | yes | 1120 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 26388 | 1/1 | yes | 650 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 26776 | 1/1 | yes | 637 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 17561 | 1/1 | yes | 635 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22383 | 0/2 | yes | 464 | 457 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 27497 | 0/1 | yes | 544 | 548 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32010 | 0/1 | yes | 664 | 453 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 32951 | 1/2 | yes | 780 | 460 |
