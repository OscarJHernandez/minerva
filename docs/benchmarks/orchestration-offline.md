# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈795275 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 55423 | 4/4 | yes | 1519 | 273 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32332 | 4/4 | yes | 577 | 281 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32359 | 4/4 | yes | 841 | 284 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32402 | 4/4 | yes | 588 | 279 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 47721 | - | yes | 593 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28264 | - | yes | 553 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28445 | - | yes | 278 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16695 | 4/4 | yes | 582 | 284 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 66291 | 4/4 | yes | 1334 | 825 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16528 | 4/4 | yes | 676 | 848 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16518 | 4/4 | yes | 665 | 831 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32114 | 4/4 | yes | 669 | 832 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32141 | 4/4 | yes | 660 | 833 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32128 | 3/4 | yes | 680 | 1365 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31772 | 1/1 | yes | 296 | 339 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18931 | 2/2 | yes | 1133 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28827 | 1/1 | yes | 7417 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18947 | 1/1 | yes | 3983 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28367 | 2/2 | yes | 1083 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28272 | 1/1 | yes | 429 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29104 | 1/1 | yes | 392 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18818 | 1/1 | yes | 399 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24849 | 0/2 | yes | 281 | 278 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29077 | 0/1 | yes | 293 | 317 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34004 | 0/1 | yes | 409 | 264 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34946 | 1/2 | yes | 540 | 274 |
