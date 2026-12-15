# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈789306 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 54613 | 4/4 | yes | 2807 | 588 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31837 | 4/4 | yes | 1177 | 574 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31865 | 4/4 | yes | 1643 | 543 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31907 | 4/4 | yes | 1077 | 533 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46978 | - | yes | 1251 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28233 | - | yes | 1060 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28414 | - | yes | 563 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16447 | 4/4 | yes | 1157 | 577 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65301 | 4/4 | yes | 2678 | 1727 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16281 | 4/4 | yes | 1322 | 1717 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16271 | 4/4 | yes | 1317 | 1590 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31620 | 4/4 | yes | 1243 | 1574 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31647 | 4/4 | yes | 1331 | 1619 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31633 | 3/4 | yes | 1387 | 2619 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31277 | 1/1 | yes | 658 | 629 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18911 | 2/2 | yes | 2053 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28795 | 1/1 | yes | 13435 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18926 | 1/1 | yes | 7078 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28336 | 2/2 | yes | 2060 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28242 | 1/1 | yes | 796 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29052 | 1/1 | yes | 744 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18798 | 1/1 | yes | 798 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24829 | 0/2 | yes | 551 | 531 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29056 | 0/1 | yes | 637 | 706 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34548 | 0/1 | yes | 763 | 483 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35489 | 1/2 | yes | 1192 | 475 |
