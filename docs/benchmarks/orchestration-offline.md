# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈778884 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53932 | 4/4 | yes | 2416 | 568 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31496 | 4/4 | yes | 1206 | 507 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31523 | 4/4 | yes | 1696 | 517 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31566 | 4/4 | yes | 1479 | 640 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46468 | - | yes | 1285 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27722 | - | yes | 1033 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27903 | - | yes | 569 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16277 | 4/4 | yes | 1149 | 595 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64620 | 4/4 | yes | 2953 | 1773 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16110 | 4/4 | yes | 1348 | 1459 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16100 | 4/4 | yes | 1318 | 1422 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31279 | 4/4 | yes | 1160 | 1389 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31306 | 4/4 | yes | 1354 | 1657 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31292 | 3/4 | yes | 1249 | 2614 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30936 | 1/1 | yes | 572 | 646 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18570 | 2/2 | yes | 1374 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28284 | 1/1 | yes | 7024 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18585 | 1/1 | yes | 4064 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27825 | 2/2 | yes | 1474 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27732 | 1/1 | yes | 783 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28340 | 1/1 | yes | 720 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18457 | 1/1 | yes | 775 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24488 | 0/2 | yes | 493 | 765 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28716 | 0/1 | yes | 792 | 824 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34208 | 0/1 | yes | 717 | 422 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35149 | 1/2 | yes | 1458 | 476 |
