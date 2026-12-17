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

- Perturbation theory is the `quantum_perturbation` tool (below). WKB is the tool `wkb`, described below.
- j above 4 is `resource_limit`; so are total degrees above 8, more than 3 indices and more than 3000 terms.
- Non-polynomial functions of an operator (`exp(a)`, `sqrt(N)`) are `non_polynomial`; an operator outside the chosen relation is refused.
- Mixed angular-momentum families in one commutator (`J` with `S`) are refused (`mixed_angular_momenta`): their commutator is the user's to state.
- The angular-momentum check runs on spins up to 2, so it is faithful for a polynomial of degree below 2j + 1 = 5 in the generators; the degree cap of 8 is bounded by the other relations.
- A coupling that breaks the triangle rule, a non-unit axis (`conditions_not_satisfied`) and a missing argument are refused with a reason.

## Perturbation theory (`quantum_perturbation`)

The user gives H0 and V and chooses the level. Nondegenerate calculations default to second order. H0 and V are finite matrices (up to 12 by 12, H0
diagonal) or an operator on a standard basis: the harmonic oscillator number states (V a polynomial in x, or in a and
a-dagger, with the user's mass and frequency) or the infinite square well (V a polynomial in x of degree at most 8 or one interior point interaction, with the
user's mass and width). Results are formal series in the coupling; convergence is not claimed.

| Action | Result | Independent check |
|---|---|---|
| `nondegenerate` | Energies and normalized kets through second order, or third with `order=3` | Numerical eigenvalues through second order and coefficientwise Schrödinger and normalization residuals through the requested order. Point interactions use derivative matching. |
| `degenerate` | first order splitting and the good basis, from V diagonalised inside the degenerate subspace (at most 4 states, matrices only) | exact split slopes of the branches (Richardson in lambda), residual falling at the next order, good states unit eigenvectors of V |
| `time_dependent` | first order amplitude c_f(T) = (1/(i hbar)) integral of V_fi(t) exp(i omega_fi t) dt, omega_fi = (E_f - E_i)/hbar, and P = |c_f|^2 | numerical Schroedinger integration (DOP853) at two couplings: the relative error of P must fall as the coupling squared |

Conventions and limits:

- The nondegenerate action refuses a degenerate level (`degenerate_level`); the degenerate action refuses a nondegenerate one (`not_degenerate`).
- Scalars are positive symbols, `hbar` is positive, `t` and `x` are real; `I` is the imaginary unit. Scalar names may not be reserved names (`x`, `p`, `a`, `L`, `J`, `S`, `sigma`, `i`, `pi`), so call a width `W`, not `L`.
- `time_dependent` needs `values` (including `hbar`) for every symbol, since the check integrates numerically. If the closed form of the time integral is singular (resonance), the integral is recomputed at the stated values.
- Polynomial square well: E^(1) is exact. E^(2) is a numerical sum of 4000 terms whose partial sums at 500, 1000, 2000 and 4000 terms must show shrinking differences, checked against a 150-state sine basis diagonalisation. No closed form is claimed, and every scalar needs a value.
- Evidence is `numerically checked`, never proved.

Not offered: Fermi's golden rule (a continuum of final states has no independent numerical check here, and the tool does not state a rate it cannot verify), hydrogen and other bases with a continuum, degenerate perturbation theory on the oscillator or the well, higher orders than the third, and time-dependent perturbation theory on the well basis (`time_dependent_basis`).

### Normalized states

Write $u_0=|n\rangle$ and expand the eigenvector as $\sum_r \lambda^r u_r$ with real positive overlap
with the reference state. At order $r$, form $b_r=Vu_{r-1}-\sum_{s=1}^{r-1} E^{(s)}u_{r-s}$.
Projecting onto $n$ gives $E^{(r)}=\langle n|b_r\rangle$. For every $k\ne n$, divide
$\langle k|b_r\rangle$ by $E_n^{(0)}-E_k^{(0)}$. The remaining component is
$\langle n|u_r\rangle=-\tfrac12\sum_{s=1}^{r-1}\langle u_s|u_{r-s}\rangle$.
The card shows signed intermediate energy terms and individual two-step paths. A vanishing total
energy shift can coexist with mixing. Matrix labels start at 1, oscillator labels at 0.

A polynomial well uses the first 150 sine functions for the normalized states and cubic energy.
The separate second-order energy estimate extends to level 4000. Use `intermediate_levels` to
select up to eight displayed energy terms without changing either cutoff.

### Single point interaction

For $V=g\delta(x-a)$ on $[0,L]$, set `basis="square_well"`, `delta_position="W/2"`,
`delta_strength="g"`, `width="W"` and declare the symbols. Omit `potential`.
The fraction $a/L$ must simplify to a rational interior point with denominator at most 1000.
The strength has dimensions energy times length. Use `-g` for attraction with positive $g$.

Here $V_{mn}=g\phi_m(a)\phi_n(a)$. The reduced Green function sums over the entire sine basis.
With $f=a/L$ and $z=k^2$ in units of $\hbar^2/(2mL^2)$, remove the target pole from
$-\sin(k f)\sin(k(1-f))/(k\sin k)$ before expanding. A separate check matches the two
sine solutions continuously at $a$ with derivative jump $2m\lambda g\psi(a)/\hbar^2$.
It compares the energy and sampled normalized projections at seven couplings. At a node,
the jump vanishes identically and the unperturbed eigenfunction remains a solution.
This does not cover higher-dimensional point interactions, derivatives of delta or multiple spikes.

# WKB (semiclassical) analysis

The chat tool `wkb` (group `quantum`, endpoint `POST /v1/compute/wkb`, engine module `minerva_engine.quantum.wkb`) treats
one one-dimensional potential V(x). The potential (text or LaTeX), the mass, hbar (a symbol or a number), the energy, the
levels, the numbers in `values` and the number of hard walls are the user's; none has a default and a missing one is a
question. It never computes in the model: SymPy only proposes a closed form, and a result is shown only if an independent
route agrees.

## Actions

| Action | What it gives | Checked by |
|---|---|---|
| `quantization` | Bohr-Sommerfeld levels, the action integral of p dx equal to (n + mu) pi hbar. `hard_walls` (0, 1 or 2, required) sets the Maslov index mu = 1/2, 3/4, 1. A closed form E_n when the action inverts (oscillator, |x|, power laws, bouncing ball), otherwise numbers at the user's values. | Quadrature of the action at each E_n (mpmath tanh-sinh at 30 digits against QUADPACK); a finite-difference spectrum of the same potential, with the per-level relative error and whether it shrinks with n. |
| `tunneling` | The exponent 2/hbar times the integral of sqrt(2m(V - E)) between the turning points of one barrier, T ~ exp(-exponent), and the Gamow factor for a Coulomb barrier. | Two quadratures of the exponent; the exact transmission by a transfer matrix over a fine piecewise-constant potential (ln T within a stated allowance of the exponent, which is the leading exponential order only); halving hbar doubles the exponent. |
| `wavefunction` | The WKB wavefunction in an allowed or forbidden region, with the connection formulas at a simple turning point stated as conditions. | A symbolic zero test that the Schrodinger residual equals hbar^2 times the second derivative of p^(-1/2) times the phase (so it is of order hbar^2), and nested numerical differentiation at hbar and hbar/2. |

## Conventions and wording

- The Maslov index follows the walls among the finite ends of `domain`: the count must equal `hard_walls`, otherwise the call is refused. The infinite well with two walls gives the exact levels (n + 1)^2 pi^2 hbar^2 / (2 m L^2).
- For a tunneling call a finite end of `domain` inside the barrier is the barrier's end and V is taken as 0 outside the domain (the energy must then be positive).
- Level errors against the finite-difference spectrum are a measurement that is compared with a limit and must not grow with n, never a bound. The tunneling result is the leading exponential order; the prefactor is not part of the claim. Numerical agreement is "numerically checked"; only the wavefunction residual is a symbolic zero.
- A closed form with no numbers given is checked at sampled parameter values, and the card says so.

## Refused

Several wells or barriers (`multi_well`, `multiple_barriers`), non-simple turning points (`degenerate_turning_point`), energies above the barrier or with no allowed region, wells that do not confine, a hard-wall count that does not match the domain (`walls_mismatch`), and barriers whose exponent is below 3 (`barrier_not_opaque`), where WKB says nothing useful.

## Wrong twins

`packages/engine/tests/test_wkb.py` feeds every check a wrong rule and requires it to fail: n instead of n + 1/2, the wrong Maslov index with hard walls, a missing factor 2 in the tunneling exponent, sqrt(2m(E - V)) in the forbidden region, and values off by 1e-6.

## Not covered

Perturbative corrections to WKB, uniform (Langer) or Airy-matched connection across a degenerate turning point, periodic or multi-barrier resonance conditions, the tunneling prefactor, and potentials in more than one dimension.
