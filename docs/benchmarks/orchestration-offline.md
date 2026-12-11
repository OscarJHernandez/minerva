# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈774883 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53668 | 4/4 | yes | 1229 | 227 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31364 | 4/4 | yes | 554 | 219 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31391 | 4/4 | yes | 785 | 242 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31434 | 4/4 | yes | 520 | 214 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46269 | - | yes | 500 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27523 | - | yes | 455 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27704 | - | yes | 227 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16211 | 4/4 | yes | 580 | 239 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64355 | 4/4 | yes | 1329 | 762 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16044 | 4/4 | yes | 610 | 771 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16034 | 4/4 | yes | 661 | 911 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31146 | 4/4 | yes | 646 | 732 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31173 | 4/4 | yes | 627 | 775 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31160 | 3/4 | yes | 619 | 1266 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30804 | 1/1 | yes | 267 | 291 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18437 | 2/2 | yes | 620 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28086 | 1/1 | yes | 3584 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18453 | 1/1 | yes | 2085 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27626 | 2/2 | yes | 646 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27531 | 1/1 | yes | 397 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28116 | 1/1 | yes | 372 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18324 | 1/1 | yes | 368 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24355 | 0/2 | yes | 228 | 222 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28583 | 0/1 | yes | 277 | 297 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34075 | 0/1 | yes | 401 | 222 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35017 | 1/2 | yes | 519 | 220 |
