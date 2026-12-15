# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈778876 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53932 | 4/4 | yes | 2301 | 628 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31496 | 4/4 | yes | 1159 | 458 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31523 | 4/4 | yes | 1560 | 567 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31566 | 4/4 | yes | 1639 | 493 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46468 | - | yes | 1133 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27722 | - | yes | 929 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27903 | - | yes | 440 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16277 | 4/4 | yes | 976 | 415 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 64620 | 4/4 | yes | 2334 | 1527 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16110 | 4/4 | yes | 1235 | 1460 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16100 | 4/4 | yes | 1762 | 1777 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31279 | 4/4 | yes | 1394 | 1387 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31306 | 4/4 | yes | 1238 | 2138 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31292 | 3/4 | yes | 1413 | 2922 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30936 | 1/1 | yes | 517 | 524 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18570 | 2/2 | yes | 1549 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28284 | 1/1 | yes | 6273 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18585 | 1/1 | yes | 4050 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27825 | 2/2 | yes | 1565 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27732 | 1/1 | yes | 960 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28332 | 1/1 | yes | 930 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18457 | 1/1 | yes | 832 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24488 | 0/2 | yes | 596 | 588 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28716 | 0/1 | yes | 682 | 708 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34208 | 0/1 | yes | 926 | 508 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35149 | 1/2 | yes | 1161 | 409 |
