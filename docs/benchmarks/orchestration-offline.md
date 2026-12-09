# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈795858 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54567 | 4/4 | yes | 1984 | 410 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32132 | 4/4 | yes | 988 | 400 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32160 | 4/4 | yes | 1365 | 365 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32202 | 4/4 | yes | 936 | 446 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47510 | - | yes | 915 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28796 | - | yes | 852 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28977 | - | yes | 623 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16555 | 4/4 | yes | 1085 | 385 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65884 | 4/4 | yes | 2334 | 1346 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16426 | 4/4 | yes | 1125 | 1387 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16416 | 4/4 | yes | 1243 | 1389 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31953 | 4/4 | yes | 1205 | 1519 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31980 | 4/4 | yes | 1220 | 1428 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31966 | 3/4 | yes | 1135 | 2366 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31634 | 1/1 | yes | 430 | 463 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 19286 | 2/2 | yes | 1114 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 29358 | 1/1 | yes | 6475 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 19301 | 1/1 | yes | 3733 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28899 | 2/2 | yes | 1139 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28806 | 1/1 | yes | 820 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29282 | 1/1 | yes | 751 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 19173 | 1/1 | yes | 684 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24978 | 0/2 | yes | 483 | 420 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29432 | 0/1 | yes | 486 | 583 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33622 | 0/1 | yes | 708 | 416 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34563 | 1/2 | yes | 1181 | 438 |
