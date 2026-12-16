# Finite Markov chains

Tool `markov_chain` (engine `minerva_engine/stats/markov.py`, endpoint `POST /v1/compute/markov-chain`, group `statistics`). Cards use the generic `field_tool` card.

## What the user supplies (no defaults)

State names (at most 12), the time model (`discrete`: transition matrix P with rows summing to 1; `continuous`: generator Q with rows summing to 0 and nonnegative off-diagonal rates), every matrix entry (integers, decimals, fractions, read exactly, or a text formula in parameters the user declares with open rational intervals in `parameters`), and per action: `targets` (hitting time), `steps` and optional `initial` (n-step), `elapsed_time` (continuous n-step).

## Actions and how each result is verified

A primary exact route (SymPy on the user's entries) proposes the result. It is shown only if a route that shares no code with it agrees.

| Action | Primary route | Checks |
| --- | --- | --- |
| `classify` | Tarjan SCC; closed classes by edge test; period by BFS levels (gcd of `level[u]+1-level[v]` over class edges) | boolean matrix-power closure for classes; return-time gcd from `A^k` diagonal up to `3 n^2` steps |
| `stationary` | exact solve of `pi P = pi, sum = 1` (or `pi Q = 0`) on each closed class | exact substitution; NumPy SVD null vector (1e-8); a 4000-step Cesaro average (2e-3) for periodic classes |
| `absorption` | `N = (I - Q_TT)^{-1}`, `B = N R`, `t = N 1` (embedded jump chain for continuous time) | exact substitution into the first-step equations and row sums; Neumann series `sum Q^k` by doubling |
| `hitting_time` | linear system on the states that reach the target with probability 1 | exact substitution; Neumann series; the infinite set by graph search against boolean closure |
| `n_step` | exact integer binary exponentiation (right to left) | left-to-right exponentiation, row sums, float matrix power; step-by-step `mu P^k` for small n. Continuous: `mpmath.expm` against uniformization (numerical only, labelled) |

Unique stationary distribution is stated only when there is exactly one closed class; otherwise the extreme distributions are listed and the rest are convex combinations. Infinite expected hitting times are shown as infinite with the reason (the target is not reached with probability 1).

## Symbolic parameters

Parameters range over open boxes the user gives. Entries must be rational functions; each row must sum to 1 (or 0) identically; the nonnegativity of entries and agreement of every numerical route are checked at six rational points of the box, and the nonzero pattern must be identical at all of them. The result is conditional on the box, on every nonzero entry staying nonzero, and on the printed denominators; it is checked at points, not proved for all parameter values. Symbolic `n_step` is limited to n <= 32; symbolic continuous `n_step` is unsupported.

## Refusals

Rows not summing to 1 or 0 (the row is named), negative entries (or a negative rate), a diagonal of Q that is positive, more than 12 states (`resource_limit`), an undeclared symbol or unreadable entry (`parse_error`), unknown target, a chain with no transient state for `absorption` (`unsupported`), `n` above 10^6 or exact entries beyond 20,000 digits, and `exp(Qt)` with `Lambda t` above 500 (`resource_limit`).

## Not covered

Infinite or countable state spaces, time-inhomogeneous chains, continuous-time periods (none exist), mixing times, quasi-stationary laws, and proofs for all parameter values.

## Wrong twins in the tests

`packages/engine/tests/test_markov.py`: the stationary law of P^T, a 1e-6 perturbation of pi, period 1 for a bipartite chain, absorption from a swapped block, hitting times off by one, uniformization of Q^T.
