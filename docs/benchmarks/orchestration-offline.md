# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈784624 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 53910 | 4/4 | yes | 2098 | 464 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31766 | 4/4 | yes | 985 | 395 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31794 | 4/4 | yes | 1325 | 409 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31836 | 4/4 | yes | 1036 | 372 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 46961 | - | yes | 1052 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28247 | - | yes | 820 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28428 | - | yes | 393 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16372 | 4/4 | yes | 1105 | 428 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 65152 | 4/4 | yes | 2240 | 1376 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16243 | 4/4 | yes | 1214 | 1446 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16233 | 4/4 | yes | 1181 | 1396 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 31586 | 4/4 | yes | 1105 | 1419 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 31613 | 4/4 | yes | 1191 | 1346 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 31600 | 3/4 | yes | 1180 | 2376 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31268 | 1/1 | yes | 553 | 465 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18920 | 2/2 | yes | 1182 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 28809 | 1/1 | yes | 6379 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18935 | 1/1 | yes | 4110 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28349 | 2/2 | yes | 1216 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28257 | 1/1 | yes | 857 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 28733 | 1/1 | yes | 736 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18807 | 1/1 | yes | 682 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 24611 | 0/2 | yes | 415 | 376 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28742 | 0/1 | yes | 555 | 531 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 33256 | 0/1 | yes | 732 | 386 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 34196 | 1/2 | yes | 1258 | 432 |
