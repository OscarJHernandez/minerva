# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈774225 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54217 | 4/4 | yes | 3201 | 622 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31364 | 4/4 | yes | 1325 | 641 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31391 | 4/4 | yes | 1959 | 641 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31434 | 4/4 | yes | 1313 | 655 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46270 | - | yes | 1341 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27661 | - | yes | 1259 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27842 | - | yes | 629 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16211 | 4/4 | yes | 1326 | 630 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64356 | 4/4 | yes | 3125 | 2000 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16044 | 4/4 | yes | 1588 | 2015 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16034 | 4/4 | yes | 1556 | 2004 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31147 | 4/4 | yes | 1547 | 1975 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31174 | 4/4 | yes | 1543 | 1959 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31160 | 3/4 | yes | 1553 | 3496 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30804 | 1/1 | yes | 755 | 829 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18529 | 2/2 | yes | 2779 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28224 | 1/1 | yes | 17441 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18545 | 1/1 | yes | 9255 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27764 | 2/2 | yes | 2656 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27669 | 1/1 | yes | 1035 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28563 | 1/1 | yes | 938 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18416 | 1/1 | yes | 918 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24182 | 0/2 | yes | 659 | 633 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28108 | 1/1 | yes | 704 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33087 | 0/1 | yes | 1106 | 627 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34029 | 1/2 | yes | 1413 | 614 |
