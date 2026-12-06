# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈764198 tokens in, ≈2202 out · 5 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 52835 | 4/4 | yes | 2809 | 502 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 31110 | 4/4 | yes | 867 | 506 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 31138 | 4/4 | yes | 1286 | 478 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 31180 | 4/4 | yes | 828 | 466 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 45977 | - | yes | 997 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 27314 | - | yes | 909 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 27444 | - | yes | 469 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16044 | 4/4 | yes | 818 | 470 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 63840 | 4/4 | yes | 1823 | 1069 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 15915 | 4/4 | yes | 924 | 1044 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 15905 | 4/4 | yes | 931 | 1049 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 30930 | 4/4 | yes | 928 | 1061 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 30957 | 4/4 | yes | 930 | 1051 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 30944 | 3/4 | yes | 942 | 1652 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 30612 | 1/1 | yes | 568 | 560 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 18264 | 2/2 | yes | 1194 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 27825 | 1/1 | yes | 5086 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 18279 | 1/1 | yes | 2945 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 27365 | 2/2 | yes | 1158 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 27273 | 1/1 | yes | 664 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 27697 | 1/1 | yes | 653 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 18151 | 1/1 | yes | 631 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 22973 | 0/2 | yes | 480 | 476 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 28086 | 0/1 | yes | 543 | 562 |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 32600 | 0/1 | yes | 630 | 471 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 33540 | 1/2 | yes | 796 | 446 |
