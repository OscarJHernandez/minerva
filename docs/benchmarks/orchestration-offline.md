# Offline orchestration suite

The real agent loop, tools and claim check with a replayed model (no network). Tokens are estimates (`budget.estimate_tokens`, deliberately pessimistic); timings are one run on one machine.

26/26 trajectories end mathematically correct · 60 model calls · 36 tool calls (2 invalid, 1 unknown names) · ≈804536 tokens in, ≈2202 out · 4 unbacked claims

| Trajectory | Category | Model calls | Tool calls (ok) | Routed | Without a model call | Tokens in | Evidence | Math ok | Tool ms | Claim ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wedge-original-failure | notation | 4 | 3 (1) | 0 | 2 refused | 56254 | 4/4 | yes | 3067 | 622 |
| wedge-xdot-first-call | notation | 2 | 1 (1) | 0 | - | 32747 | 4/4 | yes | 1629 | 605 |
| wedge-wrong-format-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 32775 | 4/4 | yes | 2353 | 598 |
| wedge-shape-errors-repaired | recovery | 2 | 1 (1) | 0 | 1 adjusted | 32817 | 4/4 | yes | 1329 | 628 |
| ambiguous-spelling-is-refused-then-fixed | notation | 3 | 2 (1) | 0 | - | 48343 | - | yes | 1311 | - |
| equivalent-failed-call-is-not-rerun | recovery | 3 | 2 (0) | 0 | 1 refused | 28567 | - | yes | 1215 | - |
| unsupported-is-not-retried | recovery | 3 | 2 (0) | 0 | 1 refused | 28747 | - | yes | 609 | - |
| wedge-routed-xdot | notation | 1 | 1 (1) | 1 | - | 16902 | 4/4 | yes | 1533 | 712 |
| pendulum-original-failure | notation | 4 | 3 (2) | 0 | 1 refused | 67122 | 4/4 | yes | 3181 | 2058 |
| pendulum-routed-latex | lagrangian | 1 | 1 (1) | 1 | - | 16736 | 4/4 | yes | 1518 | 1869 |
| pendulum-routed-text-velocities | notation | 1 | 1 (1) | 1 | - | 16726 | 4/4 | yes | 1496 | 1895 |
| pendulum-model-calls-with-text | notation | 2 | 1 (1) | 0 | - | 32530 | 4/4 | yes | 1523 | 1895 |
| pendulum-assignment-and-greek | notation | 2 | 1 (1) | 0 | 1 adjusted | 32557 | 4/4 | yes | 1578 | 1874 |
| pendulum-wrong-sign-stays-unbacked | lagrangian | 2 | 1 (1) | 0 | - | 32543 | 3/4 | yes | 1497 | 3042 |
| cyclic-oscillator | conserved | 2 | 1 (1) | 0 | - | 32188 | 1/1 | yes | 639 | 742 |
| simplify-with-functions-prefix | algebra | 2 | 1 (1) | 0 | - | 19133 | 2/2 | yes | 2823 | - |
| simplify-text-syntax-then-fix | notation | 3 | 2 (2) | 0 | 1 re-read | 29130 | 1/1 | yes | 16555 | - |
| simplify-text-syntax-recovered | recovery | 2 | 1 (1) | 0 | 1 re-read | 19149 | 1/1 | yes | 9077 | - |
| unreadable-arguments-then-valid | recovery | 3 | 2 (1) | 0 | - | 28669 | 2/2 | yes | 2580 | - |
| tool-call-written-as-prose | recovery | 3 | 1 (1) | 0 | - | 28575 | 1/1 | yes | 966 | - |
| unknown-tool-is-refused | recovery | 3 | 2 (1) | 0 | - | 29415 | 1/1 | yes | 893 | - |
| integrate-antiderivative | calculus | 2 | 1 (1) | 0 | - | 19020 | 1/1 | yes | 880 | - |
| matrix-expansion-noncommuting | matrix | 2 | 1 (1) | 0 | - | 25029 | 0/2 | yes | 789 | 602 |
| ode-first-order | ode | 2 | 1 (1) | 0 | - | 29278 | 1/1 | yes | 639 | - |
| vector-divergence-product | vector | 2 | 1 (1) | 0 | - | 34321 | 0/1 | yes | 943 | 586 |
| vector-distributional-divergence | vector | 2 | 1 (1) | 0 | - | 35263 | 1/2 | yes | 1342 | 594 |
