# Discovering conserved quantities

`discover_invariants` (tool `find_conserved_quantities`, endpoint `POST /v1/compute/conserved`, workbench page
`/workbench/conserved`) takes a Lagrangian or a Hamiltonian and returns the conserved quantities it can establish, which
of them are functionally independent, and exactly what it searched. It does not know any physical system: the
Kepler problem, oscillators and the rest are regression benchmarks, never special cases.

## Method

1. **Equations of motion.** Lagrangian: Euler–Lagrange solved for the accelerations (`lagrangian.derive`), confirmed
   by numerical differentiation of L. Hamiltonian: `dq/dt = ∂H/∂p`, `dp/dt = −∂H/∂q`, confirmed by numerical
   differentiation of H (`flow.hamilton_check`); H must be regular (invertible Hessian in the momenta). Both become one
   first-order *flow* (`flow.Flow`), and `dI/dt = {I, H} + ∂I/∂t` is the total derivative along it.
2. **A ladder of families.** `I = Σ cᵢ φᵢ`, with φ = (function of the coordinates) × (monomial of degree ≤ d in the
   velocities or momenta) × tʲ. The coordinate functions are powers q^a (negative only for a coordinate that occurs in a
   denominator of the flow), cos/sin up to a harmonic for an angle, and powers of a cyclic coordinate. A coordinate is
   an *angle* if declared, if the equations contain it only through cos and sin, or if it is cyclic: conservation does
   not depend on periodicity, so trigonometric functions of a cyclic coordinate are always a legitimate family. The
   ladder is a fixed schedule (degree, power, power, cyclic power, degree, harmonics, power, degree, power, cyclic power,
   t, t), each step skipped if the family would exceed the unknown cap (a refused degree step is retried with a smaller
   power bound). It is deterministic and does not depend on the model.
3. **Exact determining equations.** The derivative of every basis function is cleared of denominators and expanded once
   (cached across families, with cos²+sin²=1 reduced); the coefficients of each monomial are linear equations in `cᵢ`,
   solved by an exact nullspace over the rational functions of the parameters. No floating point.
   `tan`, `cot`, `sec` and `csc` of an angle (in the equations of motion and in the known constants) are first written
   as ratios of its cos and sin (`discovery._reciprocal_trig`, a closed rule of four heads, issue #191); their
   denominators are cleared like the others. The equations every candidate is verified on are unchanged, so Kepler in
   spherical coordinates, whose azimuthal equation has `tan(theta)`, is searched instead of `unsupported`.
4. **No trivial discoveries.** The nullspace is taken modulo the algebra of the constants already known (cyclic momenta,
   energy, rotations) or found: products of up to four of them, including combinations of higher degree that cancel down
   into the family. Directions are taken one at a time, simplest first, so `x − p t/m` is reported and its multiples are
   not.
5. **Verification.** Every direction is verified on the equations of motion, symbolically and at random numerical
   points. A failure is dropped and counted (`cause: verification_failed` when nothing else was found).
6. **Independence** (`independence.py`). The Jacobian of the constants with respect to the phase variables is evaluated
   exactly at rational points (angles through `cos = (1−u²)/(1+u²)`), a *proved lower bound* of the generic rank. Exact
   polynomial relations among the constants are found by a nullspace over their monomials; a relation whose gradient does
   not vanish bounds the rank from above (implicit function theorem). When the bounds meet the rank is proved; otherwise
   the report says which part is. Sampling is never used as proof.

## Completeness

A family's result is complete **within that family**: the nullspace is its whole solution space. Nothing is claimed
outside it. The report lists the families searched, those refused for size (`unexplored`), the stop reason
(`ladder_exhausted`, `unknown_cap`, `time_budget`, `maximal_independent_set`, `unsupported`) and, when nothing new was
found, a `cause` that separates an exhausted ansatz from an unsupported function class, a verification failure and a
resource limit. Parameters are generic symbols: constants that exist only at special values (resonant frequency ratios)
are found only when those values are given, and the report says so.

Budgets: `quick` (8 s, 150 unknowns, stops once the maximum number of independent constants is reached), `standard`
(30 s, 350), `thorough` (90 s, 600, adds powers of t for autonomous systems; time-dependent systems always get them).
The seconds are the only part that depends on the machine: a search the clock ends says so (`time_budget`). Generated
pages and tests give the same families more time (`Limits.search_time_factor`, 1 in the app).
Advanced callers can pin one family (`degree`, `power_bound`, `harmonics`, `time_degree`).

**Four coordinates** (issue #152). The search takes up to four coordinates with the same budgets, unknown caps and
sandbox seconds as before; nothing was raised. A four-coordinate family is searched only when it fits the cap: the
isotropic oscillator in four Cartesian coordinates searches 80 unknowns at `quick` and 80 + 240 at `standard` (the
power bound 2, 1215 unknowns, is listed as not searched, so the four single energies are outside the searched
families). A system whose smallest family is already over the cap (every coordinate in a denominator: 5 x 3^4 = 405
unknowns at `standard`) is `resource_limit`, with that family and its size as the reason, and nothing is searched.
Measured on a shared workstation (load ~7): the fixed cost before the ladder (derive, numerical check of the
equations, Noether constants) is 0.1 s for the oscillator and 2.5 s for Schwarzschild (a third of the quick budget is 2.67 s: close, worth
watching under CI load); the oscillator at `standard`
takes 10 s, 5.8 s of it in the relation search of the independence analysis (rank 7, proved), peak 223 MB. The
relation search of the independence analysis has its own deadline (the exact Jacobian rank does not): when it ends
first, every constant is still shown (each verified) and the rank is the proved lower bound, never estimated from a
smaller system.

**Routh reduction first** (issue #152 with #153, `discovery._discover_reduced`). A Lagrangian with more than three
coordinates and a cyclic one (L does not contain it: a symbolic zero) is not searched whole. Its cyclic coordinates are
reduced by `routh.reduce`, which verifies the reduction itself (the Routhian `R = L - Σ p_c ċ` as printed and read back,
against the motion of L; each held momentum verified conserved). If that check fails the result is `not_verified` and
nothing is searched. If the reduction does not apply (a momentum not linear in the cyclic velocities, a singular block,
no coordinate left, a name clash with `p_c`) the whole system is searched as before and a note says why. Otherwise:

1. the Routhian is a Lagrangian of the remaining coordinates, with each held momentum `p_c` a parameter; its flow is built
   like any other (equations confirmed by numerical differentiation of R, its own known constants verified on it);
2. the ladder runs on the reduced system, so **the families are families of the reduced system**, in its variables,
   and the products of its known constants are factored out there (with the momenta as parameters);
3. each constant found is mapped back (`p_c` replaced by `dL/dċ` in the original variables, `_held_values`) and shown
   only if `Flow.verify` passes on the **whole** system (symbolic zero and numerical points); one that fails is
   dropped and counted (`reduction.rejected_on_full_system`, a note, `lift_verified` events);
4. the constants reported are the whole system's known constants (cyclic momenta, energy, rotations, each verified on
   it) and the lifted ones; functional independence is computed on the whole system (rank at most `2n - 1` of the
   whole system), never estimated from the reduced one, with the same deadline as before.

The report carries the reduction (`reduction`: cyclic and remaining coordinates, the Routhian, each held momentum and
its value, the restrictions where the momenta determine the cyclic velocities, the reduction's own verification), and
notes that say what was held fixed and that the families are those of the reduced system. A constant that is
polynomial in the original velocities can stop being polynomial once a momentum is a parameter: for Schwarzschild,
`J^2 = r^4 θ̇^2 + p_φ^2 / sin^2 θ` needs `sin θ` in a denominator, which no family has, so it is outside the searched
families (the note says so without naming it). Three or fewer coordinates, Hamiltonians and four coordinates with no
cyclic one are searched exactly as before; budgets, unknown caps and sandbox seconds are unchanged.

Measured (load ~4): Schwarzschild in four coordinates, reduced by t and phi, returns `p_t`, `p_φ` and the energy
function, each verified on the whole system, rank 3 proved: 5.4 s at `quick` (4 families, all of the quick ladder;
its deadline is 6.8 s) and 10.5 s at `standard` (7 families, peak 204 MB). The whole system's smallest family (405
unknowns) is never built. A four-coordinate system with no cyclic coordinate (every coordinate in a denominator) is
still `resource_limit` at `standard` with that family and its size as the reason, and so is one whose only cyclic
coordinate the reduction refuses (`p_w = ẇ^3`).

## Not supported (reported, never guessed)

Square roots and other non-rational equations of motion (Cartesian Kepler is `unsupported` until an adjoined algebraic
element `ρ² = x²+y²` is implemented), logarithms, non-polynomial time dependence, singular Hessians, more than four
coordinates (typed refusal `too_many_coordinates`), arbitrary Killing-tensor PDEs. The symmetries of a metric are a separate tool: `geometry` with
`killing_vectors` searches the Killing equation exactly within a stated family (lowered components; at most 300 unknowns
per linear system) and `geodesic_constants` builds the conserved charges of the geodesics from the vectors found, each
checked by `Flow.verify` on the geodesic Lagrangian `g(v, v)/2` (any number of coordinates up to the geometry limit of
four); Killing tensors are not searched there either. Naming a constant (Laplace–Runge–Lenz, Fradkin) is left to the model after
the search; nothing in the search uses a name.

## Logging

The sandboxed search returns `events`: `invariant_search.started`, `family_generated`, `determining_equations`,
`nullspace_computed`, `candidate_found`, `verification_completed`, `independence_checked`, `family_expanded`,
`completed`, each with counters and fixed labels only (family code, unknowns, equations, matrix shape, rank, nullity,
stage milliseconds, accepted/rejected, stop reason, peak memory). The API logs them one line each with the request id as
the trace id (`search_log.py`, allow-listed fields). Expressions never reach the server log; they stay in the card kept
with the user's private conversation.

## Benchmarks

`packages/engine/tests/bench` builds Hamiltonians with independently known invariants, entirely in SymPy and sharing no
code with discovery: curated systems (free particle, oscillators incl. resonant 1:2 and 1:3, separable quartic,
inverse-square, central quartic, Cartesian Kepler) and systems constructed by design (separable sums, functions of
commuting invariants), each with seeded random exact parameters. A seeded exact symplectic map built from elementary
factors (point, shear, scaling, swap) is applied to H and to the invariants; at generation the map is checked
against the canonical brackets of the coordinates and `{I, H} = 0` is verified exactly for every transformed invariant.
Each reference invariant carries a descriptor (momentum degree, power range, terms) and its minimal families, found by
exact linear algebra (not assumed). Minerva is given the Hamiltonian and the variable names only
(`EngineInput`).

- `tests/test_discovery_generated.py` (CI, fixed seeds, `fixtures/fixed_seed.json`): fixtures regenerate byte for byte;
  every reported constant has `{I, H} = 0` (no false claims); no trivial combination is reported; every reference that
  lies in a searched family is recovered (invariant spaces compared by exact linear algebra, never by text); symmetry-
  breaking controls reject the invariants whose bracket became nonzero and still find the survivors; unsupported
  families are reported without inventing results; discovery commutes with separable canonical maps; resonant and
  generic parameters differ as they should. `fixtures/pending.json` records references not recovered and why; a case
  that starts passing fails the suite until it is removed.
- `scripts/bench_invariants.py`: `check` (drift), `run`, `compare` (adaptive against the fixed-parameter
  `search_invariants` on the verified Legendre transform, written to [invariant-benchmark.md](invariant-benchmark.md)),
  `sweep --seeds N` (larger randomized evaluation, offline), `promote base:seed:steps:mixing` (a failing case becomes a
  permanent fixed-seed regression, marked pending with its observed misses). Misses are classified as
  `insufficient_ansatz`, `missing_function_family`, `solver_failure`, `verification_failure`, `parameter_degeneracy`,
  `resource_exhaustion` or `unclassified`, so the next technique to improve is visible.

Linear canonical maps keep polynomial Hamiltonians polynomial. Systems whose invariants have denominators that mix
coordinates after a mixing map (inverse-square terms) leave the searched families; they are reported as
`missing_function_family`. Nonlinear canonical maps are an extension of the generator, not implemented.
