# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈801316 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 55827 | 4/4 | yes | 37181 | 9313 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32534 | 4/4 | yes | 7858 | 5398 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32561 | 4/4 | yes | 14571 | 1708 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32604 | 4/4 | yes | 9161 | 4551 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 48024 | - | yes | 7694 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28567 | - | yes | 12935 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28747 | - | yes | 3774 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16795 | 4/4 | yes | 5147 | 4659 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 66695 | 4/4 | yes | 16159 | 6017 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16629 | 4/4 | yes | 3800 | 5591 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16619 | 4/4 | yes | 6737 | 6178 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32316 | 4/4 | yes | 3157 | 4071 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32343 | 4/4 | yes | 3238 | 4019 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32330 | 3/4 | yes | 3126 | 6223 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 31974 | 1/1 | yes | 2917 | 1252 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 19133 | 2/2 | yes | 7089 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 29130 | 1/1 | yes | 42255 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 19149 | 1/1 | yes | 26181 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28669 | 2/2 | yes | 6016 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28575 | 1/1 | yes | 3174 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29415 | 1/1 | yes | 4269 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 19020 | 1/1 | yes | 2203 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 25029 | 0/2 | yes | 1428 | 1327 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29278 | 1/1 | yes | 1661 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34206 | 0/1 | yes | 2838 | 1382 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35147 | 1/2 | yes | 5306 | 1121 |
