# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈788818 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54655 | 4/4 | yes | 1280 | 237 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31858 | 4/4 | yes | 514 | 237 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31885 | 4/4 | yes | 750 | 240 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31928 | 4/4 | yes | 515 | 236 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47010 | - | yes | 512 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28264 | - | yes | 465 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28445 | - | yes | 249 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16457 | 4/4 | yes | 531 | 246 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65343 | 4/4 | yes | 1231 | 751 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16291 | 4/4 | yes | 616 | 764 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16281 | 4/4 | yes | 603 | 751 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31640 | 4/4 | yes | 603 | 758 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31667 | 4/4 | yes | 608 | 768 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31654 | 3/4 | yes | 607 | 1238 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31298 | 1/1 | yes | 257 | 294 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18931 | 2/2 | yes | 987 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28827 | 1/1 | yes | 6698 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18947 | 1/1 | yes | 3592 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28367 | 2/2 | yes | 991 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28272 | 1/1 | yes | 373 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29104 | 1/1 | yes | 351 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18818 | 1/1 | yes | 348 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24849 | 0/2 | yes | 241 | 233 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29077 | 0/1 | yes | 255 | 281 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34004 | 0/1 | yes | 365 | 234 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34946 | 1/2 | yes | 491 | 235 |
