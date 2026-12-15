# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈837058 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 60115 | 4/4 | yes | 2208 | 476 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 35396 | 4/4 | yes | 1130 | 441 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 35423 | 4/4 | yes | 1511 | 474 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 35466 | 4/4 | yes | 1090 | 509 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 52317 | - | yes | 1046 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28005 | - | yes | 1057 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28186 | - | yes | 572 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 18227 | 4/4 | yes | 1033 | 546 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 72419 | 4/4 | yes | 2429 | 1567 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 18060 | 4/4 | yes | 1340 | 1789 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 18050 | 4/4 | yes | 1197 | 1416 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 35178 | 4/4 | yes | 1131 | 1540 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 35205 | 4/4 | yes | 1244 | 1535 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 35192 | 3/4 | yes | 1252 | 2441 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 34836 | 1/1 | yes | 513 | 639 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18759 | 2/2 | yes | 1296 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28567 | 1/1 | yes | 7008 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18774 | 1/1 | yes | 4188 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28108 | 2/2 | yes | 1471 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28014 | 1/1 | yes | 740 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28712 | 1/1 | yes | 657 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18646 | 1/1 | yes | 746 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24677 | 0/2 | yes | 502 | 419 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 30993 | 0/1 | yes | 467 | 526 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34396 | 0/1 | yes | 785 | 623 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35337 | 1/2 | yes | 1217 | 493 |
