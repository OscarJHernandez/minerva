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
| `nondegenerate` | Energies and kets through second order, or up to fourth with `order` | Every coefficient against the eigenpairs of H0 + lambda V solved at couplings of relative size 1e-12 with about 135 digits, and the Rayleigh quotient of the truncated state (2n+1 theorem). Point interactions use derivative matching. |
| `degenerate` | first order splitting and the good basis, or orders 2 to 4 with `order` (level of at most 4 states, matrices or the 2D isotropic oscillator) | every branch energy, zeroth order state and state coefficient against the exact eigenproblem at 130 digits, and split slopes in floating point |
| `terms` | one order laid out: each path of matrix elements over signed denominators, and each subtraction, for the energy or for one state coefficient (`component`) | the paths summed again numerically, and the total against the checked series |
| `time_dependent` | first order amplitude c_f(T) = (1/(i hbar)) integral of V_fi(t) exp(i omega_fi t) dt, omega_fi = (E_f - E_i)/hbar, and P = |c_f|^2 | numerical Schroedinger integration (DOP853) at two couplings: the relative error of P must fall as the coupling squared |

Conventions and limits:

- The nondegenerate action refuses a degenerate level (`degenerate_level`); the degenerate action refuses a nondegenerate one (`not_degenerate`).
- Scalars are positive symbols, `hbar` is positive, `t` and `x` are real; `I` is the imaginary unit. Scalar names may not be reserved names (`x`, `p`, `a` except in a matrix, `L`, `J`, `S`, `sigma`, `i`, `pi`), so call a width `W`, not `L`.
- `time_dependent` needs `values` (including `hbar`) for every symbol, since the check integrates numerically. If the closed form of the time integral is singular (resonance), the integral is recomputed at the stated values.
- Two-dimensional isotropic oscillator: with V a polynomial in x and y (or x_1 and x_2), `level` is n_x + n_y (at most 3) and the kets are |n_x, n_y>. V links a state to finitely many others, so the tool lists every state the order needs (at most 24) and solves that matrix: nothing is truncated. For V = xy the levels agree with the exact frequencies sqrt(1 +- lambda).
- Polynomial square well: E^(1) is exact. E^(2) is a numerical sum of 4000 terms whose partial sums at 500, 1000, 2000 and 4000 terms must show shrinking differences, checked against a 150-state sine basis diagonalisation. No closed form is claimed, and every scalar needs a value.
- Evidence is `numerically checked`, never proved.

Not offered: Fermi's golden rule (a continuum of final states has no independent numerical check here, and the tool does not state a rate it cannot verify), hydrogen and other bases with a continuum, degenerate perturbation theory on the well, oscillators in three dimensions or with unequal frequencies, orders above the fourth, a degenerate level split at an order higher than the requested one, and time-dependent perturbation theory on the well basis (`time_dependent_basis`).

### Normalized states

Write $u_0=|n\rangle$ and expand the eigenvector as $\sum_r \lambda^r u_r$ with real positive overlap
with the reference state. At order $r$, form $b_r=Vu_{r-1}-\sum_{s=1}^{r-1} E^{(s)}u_{r-s}$.
Projecting onto $n$ gives $E^{(r)}=\langle n|b_r\rangle$. For every $k\ne n$, divide
$\langle k|b_r\rangle$ by $E_n^{(0)}-E_k^{(0)}$. The remaining component is
$\langle n|u_r\rangle=-\tfrac12\sum_{s=1}^{r-1}\langle u_s|u_{r-s}\rangle$.
The card shows signed intermediate energy terms and individual two-step paths. A vanishing total
energy shift can coexist with mixing. Matrix labels start at 1, oscillator labels at 0.

`normalization="intermediate"` fixes $\langle n|\psi\rangle=1$ instead, so the component along $n$
is zero at every order. The energies are the same in both. A state coefficient means nothing without its normalization,
so the card always names it.

A polynomial well uses the first 150 sine functions for the normalized states and the cubic and quartic energies.
The separate second-order energy estimate extends to level 4000. Use `intermediate_levels` to
select up to eight displayed energy terms without changing either cutoff.

### Degenerate levels beyond first order

With `order` 2 to 4 the first order matrix $W$ is diagonalised, and a level it leaves degenerate goes on to the
effective matrix of the next order, $W^{(2)}_{ij}=\sum_{q\notin D}V_{iq}V_{qj}/(E_D-E_q)$, and so on. The card shows each
effective matrix, the branch energies, and the zeroth order states with the order that fixed them. A branch separated
at order $m$ has state corrections through order $N-m$. Branches that still coincide at order $N$ get no state.

### Checking your own coefficients

`claims` takes the user's results, for example `{"E4": "-30885/128", "c3_2": "g^3/D^3"}` (`c3_2` is the third order
coefficient of basis level 2; the branches of a degenerate level are separated by commas). Each gets "agrees",
"differs" or "not compared". Neither the card nor the model receives the right value. An exact claim must agree exactly up to
round-off, a rounded decimal in all its digits. A coefficient that is right in the other normalization is told so.

### Worked examples

These run in `packages/engine/tests/test_perturbation_examples.py`, where the reference never comes from the tool.
Units are $\hbar=m=\omega=L=1$ unless a symbol is shown; the coupling is the coefficient of $V$.

| System | Orders 1, 2, 3, 4 of the energy from Minerva | Reference |
|---|---|---|
| Two levels $0, D$ coupled by $g$ | $0,\ -g^2/D,\ 0,\ g^4/D^3$ | $\tfrac12(D-\sqrt{D^2+4g^2})$ expanded; states from the rotation angle $\tan 2\theta=2g/D$ |
| 3 by 3, and 4 by 4 with two close pairs, every level | exact rationals | characteristic polynomial solved as a power series |
| Oscillator, $V=cx$, ground state | $0,\ -c^2/2,\ 0,\ 0$ | completed square; states from the coherent state |
| Oscillator, $V=x^2/2$, ground state | $1/4,\ -1/16,\ 1/32,\ -5/256$ | $\tfrac12\sqrt{1+\lambda}$; states from the squeezed vacuum |
| Oscillator, $V=x^3$, $n=0$ | $0,\ -11/8,\ 0,\ -465/32$ | Schrödinger equation in $x$ solved with polynomials; $E^{(2)}=-(30n^2+30n+11)/8$ and the first order of $x^4$ below: Landau and Lifshitz, Quantum Mechanics, §38 |
| Oscillator, $V=x^3$, $n=1$ | $0,\ -71/8,\ 0,\ -5625/32$ | the same |
| Oscillator, $V=x^4$, $n=0$ | $3/4,\ -21/8,\ 333/16,\ -30885/128$ | the same polynomial method; orders beyond the first: Bender and Wu, Phys. Rev. 184, 1231 (1969) |
| Oscillator, $V=x^4$, $n=1$ | $15/4,\ -165/8,\ 3915/16,\ -520485/128$ | the same |
| Box $[0,1]$, $V=x$, $n=1$ | $1/2,\ -0.00219452292,\ 0,\ 1.77680886\cdot10^{-7}$ | exact levels from Airy functions (60 digits); $E^{(2)}=(\pi^2-15)/(24\pi^4)$ |
| Box, $V=\delta(x-1/2)$, $n=1$ | $2,\ -2/\pi^2$, and closed forms | exact levels of $\tan(k/2)=-k/g$ |
| Rotor $m^2$, $V=\cos\varphi$, $m=\pm1$ | $0,\ (-1/12,\ 5/12),\ 0,\ (5/3456,\ -763/3456)$ | Mathieu characteristic values, DLMF §28.6 |
| Rotor, $m=0$ | $0,\ -1/2,\ 0,\ 7/32$ | the same |
| 2D oscillator, $V=xy$, first excited level | $\pm1/2,\ -1/4,\ \pm1/16,\ -5/64$ | normal modes $\sqrt{1\pm\lambda}$ |
| Hydrogen $n=2$, linear Stark, your 4 by 4 matrix | $\pm3qFb,\ 0,\ 0$ at first order, zero above it inside the level | Landau and Lifshitz, §77 |

Coefficients wrong by one part in a million, a flipped denominator and a missing normalization term are rejected in
the same file. The $x^4$ coefficients grow factorially: the series is asymptotic and the tool says nothing about its sum.

### Single point interaction

For $V=g\delta(x-a)$ on $[0,L]$, set `basis="square_well"`, `delta_position="W/2"`,
`delta_strength="g"`, `width="W"` and declare the symbols. Omit `potential`.
The fraction $a/L$ must simplify to a rational interior point with denominator at most 1000.
The strength has dimensions energy times length. Use `-g` for attraction with positive $g$.

Here $V_{mn}=g\phi_m(a)\phi_n(a)$. The reduced Green function sums over the entire sine basis.
With $f=a/L$ and $z=k^2$ in units of $\hbar^2/(2mL^2)$, remove the target pole from
$-\sin(k f)\sin(k(1-f))/(k\sin k)$ before expanding. A separate check matches the two
sine solutions continuously at $a$ with derivative jump $2m\lambda g\psi(a)/\hbar^2$.
It compares the energy and sampled projections at nine couplings. At a node,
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
