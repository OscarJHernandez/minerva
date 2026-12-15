# Quantum operator algebra

The chat tool `quantum_operators` (group `quantum`, endpoint `POST /v1/compute/quantum-operators`, engine package
`minerva_engine.quantum`) works with the operator algebra of quantum mechanics. The model only calls the tool; every result
is computed by the engine and shown only if a second route that shares no code with the first agrees. A failed check gives
`not_verified` and nothing is displayed. Every choice that belongs to the user (the relation, the spin, the axis, the angle,
the mass, the frequency, the quantum numbers) is an argument with no default.

## Actions

| Action | What it does | Independent check |
| --- | --- | --- |
| `commutator` | Normal-orders `[A, B]` (or the anticommutator) under a stated relation: `canonical` (`[x_j, p_k] = i hbar delta_jk`), `boson` (`[a, a^dagger] = 1`), `angular_momentum` (`[J_i, J_j] = i hbar eps_ijk J_k`, `J_pm = J_x pm i J_y`, `J^2` the Casimir) or `pauli`. | canonical: both sides act on a generic function, a Gaussian and a polynomial times a Gaussian with `p = -i hbar d/dx`; boson: truncated Fock matrices on the subspace the truncation cannot reach; angular momentum: exact spin matrices for j = 1/2, 1, 3/2, 2; Pauli: exact 2x2 matrices. |
| `ladder` | A polynomial in `a`, `a^dagger`, `N` (or `x`, `p` of an oscillator with a given mass and frequency) acting on `|n>`, or one matrix element `<m|O|n>`. `n` may be symbolic for an action and must be an integer for an element. | Fock matrices, and Gauss-Hermite quadrature of `psi_m (O psi_n)` with `a`, `a^dagger` as differential operators; `x`, `p` additionally exactly on `psi_0..psi_3`. |
| `angular_momentum` | The matrices of `J_x, J_y, J_z, J_+, J_-, J^2` for a given j (at most 4), or one element `<j m'|O|j m>`. | Commutators, `J^2 = j(j+1) hbar^2`, Hermiticity, `J_+|j j> = 0`, numerical eigenvalues and agreement with `sympy.physics.quantum.spin`. |
| `spin` | `pauli` (Pauli matrices and products), `rotation` (the rotation of a spinor by an angle about a unit axis), `expectation` (of `n . S` in a spinor), `singlet_triplet` (two spins 1/2). | Rotation against `mpmath.expm` of the generator; expectation against a numerical eigen-decomposition; the two-spin states against exact Kronecker-built `S^2`. |
| `clebsch_gordan` | One coefficient `<j1 m1; j2 m2|J M>` or the whole table of a coupling. | The proposal is the Racah formula; it must equal an exact lowering construction from the top state with the Condon-Shortley sign, plus exact orthogonality and completeness. |

## Conventions

- Normal order: canonical, all `x` before all `p`; boson, `a^dagger` left of `a`; angular momentum, Cartesian order x, y, z.
- `|j m>` bases list `m` from `+j` down to `-j`; `J_pm|j m> = hbar sqrt(j(j+1) - m(m pm 1)) |j m pm 1>`.
- Condon-Shortley: coefficients are real and `<j1 j1; j2 (J - j1)|J J>` is positive; the coupling order is `j1` then `j2`.
- A spin rotation by an angle `theta` is `cos(theta/2) - i sin(theta/2) n . sigma`: the half angle is what the check tests.
- `hbar` is a positive symbol unless the call gives it a value.

## Evidence

An exact route (symbolic zero of the difference of both sides, or exact rational matrices) is reported as such for canonical,
angular-momentum and Pauli commutators, the angular-momentum matrices, Clebsch-Gordan coefficients, and the Pauli and
singlet/triplet spin results. The boson commutator, the ladder action and the rotation and expectation of spins are
`numerically checked`, never proved.

## Not covered

- Perturbation theory and WKB are separate tools in the same group.
- j above 4 is `resource_limit`; so are total degrees above 8, more than 3 indices and more than 3000 terms.
- Non-polynomial functions of an operator (`exp(a)`, `sqrt(N)`) are `non_polynomial`; an operator outside the chosen relation is refused.
- Mixed angular-momentum families in one commutator (`J` with `S`) are refused (`mixed_angular_momenta`): their commutator is the user's to state.
- The angular-momentum check runs on spins up to 2, so it is faithful for a polynomial of degree below 2j + 1 = 5 in the generators; the degree cap of 8 is bounded by the other relations.
- A coupling that breaks the triangle rule, a non-unit axis (`conditions_not_satisfied`) and a missing argument are refused with a reason.
