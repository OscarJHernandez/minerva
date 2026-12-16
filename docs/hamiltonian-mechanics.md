# Hamiltonian mechanics

Tool `hamiltonian_mechanics` (group `mechanics`), engine module `minerva_engine/hamiltonian.py`, endpoint
`POST /v1/compute/hamiltonian-mechanics`, card type `field_tool`.

The coordinates `q_i`, the momenta `p_i` (same count, at most four pairs), the Hamiltonian or Lagrangian, a map or
generating function, the energy and every parameter value are the user's. Nothing has a default and the model never
picks one. Conventions are fixed and stated on the card: `{q, p} = 1`, `H = sum p qdot - L`,
`J = (1/2 pi) closed integral of p dq`, `omega = dE/dJ`, `K = H + dF/dt`.

A result is shown only if a check that shares no code with the route that built it agrees. The tool never writes
"proved" for a numerical comparison: only checks that end in an exact symbolic zero carry the `[symbolic zero]` tag,
and only those make the evidence `symbolic_zero`.

## Actions

| Action | What it returns | How it is checked |
|---|---|---|
| `equations` | Hamilton's equations and `dH/dt = dH/dt` (partial) | `flow.hamilton_check`: finite differences of H against the symbolic rates at sample points |
| `legendre` | `L -> H` or `H -> L` | the round trip, and an `mpmath.findroot` solve of `p = dL/dqdot` that does not use the symbolic solution |
| `poisson_bracket` | `{F, G}`, and with `check_conserved` the conservation of F | a finite-difference bracket; `{F, H} + dF/dt` symbolic zero plus numeric points |
| `canonical_check` | verdict for a map `(Q, P)` or a generating function `F1..F4`, with `K` | exact fundamental brackets, finite-difference `M^T J M = J`, and for a generating function scipy flows in both coordinate sets |
| `action_angle` | `J(E)`, `omega`, the period, the orbit type | period by quadrature of `dq/qdot` equals `2 pi / omega`; `J` against an independent double-precision quadrature |

## Refusals (typed reasons)

- `singular_legendre`: the Hessian of L in the velocities is singular. `legendre_not_unique`: `p = dL/dqdot` has
  several solutions (for example a relativistic Lagrangian); nothing is guessed.
- `generating_not_invertible`: the relations of the generating function cannot be solved uniquely for the new
  variables and back (for instance `F1 = (m w x^2 / 2) cot(X)`, whose inverse has two branches).
- A map that scales the symplectic form by a constant (`Q = x, P = 2 p`) is reported as not canonical with the
  factor, never accepted.
- `not_a_libration`: `E - V` does not change sign at exactly two real turning points. A rotation is accepted only if
  the user says the coordinate is an angle with period `2 pi` (`coordinate_is_angle`).
- More than one degree of freedom, a time-dependent H or an H not even in `p` for `action_angle`.
- The time symbol equal to a coordinate or momentum is refused with the typed `time_symbol_is_coordinate`.

## Limits worth stating

- The orbit type is decided from the sign of `E - V` at the turning points plus a finite probe: it is evidence, not a
  global proof of boundedness.
- `J(E)` has a closed form only when SymPy finds it, the energy is declared positive and it agrees with quadrature at
  three energies; otherwise the value is numerical and labelled so. `omega` is `dE/dJ` by a fourth-order difference.
- Perturbation theory, WKB and angle variables of several degrees of freedom are not covered.

## Wrong twins

`test_hamiltonian.py` feeds each check a wrong candidate: the sign of `{q, p}`, `H = p qdot + L`, `Q = x, P = 2 p`,
a `J` without the `1/2 pi`, an `omega` off by `1e-6`, and a `K` without `dF/dt`. Each must be rejected.

Handbook entries: `mech.hamilton.*`, `mech.poisson.*`, `mech.canonical.*`, `mech.action_angle.*`, `mech.liouville`
(`packages/knowledge/src/minerva_knowledge/data/entries/hamiltonian.yaml`).
