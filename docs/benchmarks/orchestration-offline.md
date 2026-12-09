# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈766856 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53316 | 4/4 | yes | 1133 | 222 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31188 | 4/4 | yes | 553 | 232 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31215 | 4/4 | yes | 783 | 232 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31258 | 4/4 | yes | 569 | 226 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46006 | - | yes | 540 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27260 | - | yes | 530 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27441 | - | yes | 226 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16123 | 4/4 | yes | 562 | 228 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64004 | 4/4 | yes | 1326 | 794 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15956 | 4/4 | yes | 653 | 780 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15946 | 4/4 | yes | 647 | 775 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30971 | 4/4 | yes | 646 | 776 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30998 | 4/4 | yes | 655 | 774 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30984 | 3/4 | yes | 677 | 1370 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30628 | 1/1 | yes | 374 | 327 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18262 | 2/2 | yes | 739 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27822 | 1/1 | yes | 3838 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18277 | 1/1 | yes | 2129 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27363 | 2/2 | yes | 641 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27270 | 1/1 | yes | 400 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27792 | 1/1 | yes | 387 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18149 | 1/1 | yes | 386 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24082 | 0/2 | yes | 231 | 220 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28408 | 0/1 | yes | 276 | 300 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32598 | 0/1 | yes | 399 | 219 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33539 | 1/2 | yes | 524 | 221 |
