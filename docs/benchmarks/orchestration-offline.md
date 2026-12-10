# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈772906 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53536 | 4/4 | yes | 1242 | 247 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31298 | 4/4 | yes | 581 | 245 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31325 | 4/4 | yes | 836 | 235 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31368 | 4/4 | yes | 582 | 237 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46171 | - | yes | 548 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27425 | - | yes | 456 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27606 | - | yes | 230 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16178 | 4/4 | yes | 575 | 238 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64224 | 4/4 | yes | 1384 | 833 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16011 | 4/4 | yes | 669 | 812 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16001 | 4/4 | yes | 691 | 819 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31080 | 4/4 | yes | 690 | 818 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31107 | 4/4 | yes | 677 | 804 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31094 | 3/4 | yes | 674 | 1385 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30738 | 1/1 | yes | 290 | 300 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18372 | 2/2 | yes | 668 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27987 | 1/1 | yes | 3723 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18387 | 1/1 | yes | 2068 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27527 | 2/2 | yes | 662 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27435 | 1/1 | yes | 407 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28009 | 1/1 | yes | 379 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18259 | 1/1 | yes | 384 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24290 | 0/2 | yes | 233 | 225 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28518 | 0/1 | yes | 276 | 306 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34009 | 0/1 | yes | 404 | 222 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34951 | 1/2 | yes | 543 | 231 |
