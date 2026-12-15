# Evaluation matrix

One row per registered agent tool: what independently checks its mathematics, which evaluation exercises the
model's use of it, what that evidence cannot show, and the rule for a regression. A test
(`services/api/tests/test_reliability_docs.py`) fails if a registered tool has no row.

Layers, from cheapest to dearest:

| Layer | Runs | What it shows | What it cannot show |
| --- | --- | --- | --- |
| Engine oracles (`packages/engine/tests`, `minerva_engine/reference/`, domain `benchmark.py`) | every PR | the result agrees with a route that shares no code with the one that built it | that the model chose the tool |
| Adversarial and property tests | PR (derandomized), nightly (extended) | false candidates stay rejected, true twins stay accepted | cases nobody thought of |
| Reference calls of the agent benchmark (`cases.yaml`, `cases_reliability.yaml`) | every PR (`test_evaluation.py`) | the benchmark's ground truth still matches the engine | model behaviour |
| Offline orchestration (`scripts/eval_offline.py`, replayed model) | every PR (`--check`) | the real loop and tools, tool names, notation, routing, evidence, tokens, for a *scripted* model | that a real model behaves so |
| Corruption (`scripts/eval_corruptions.py`) | every PR (`test_argument_corruption.py`) | a known model mistake in a reference call gives the clean result or a typed refusal | mistakes not in the operator list |
| Fault injection (`test_fault_injection.py`) | every PR | a stalled or failing host, a dead or hung sandbox child, a client that leaves, concurrent turns: bounded turn, one stop reason, nothing falsely verified | provider behaviour on the wire |
| Failure fixtures (`tests/fixtures/failures`, `test_failure_fixtures.py`) | every PR | a recorded failure class stays classified and handled | new failures |
| Live model (`scripts/eval_models.py`) | by hand (`model-eval.yml`) | pass rate, tool choice and latency of a real model on this host | anything about the code on its own: runs are noisy |

A scripted or replayed run is not evidence about a real model, and a live run is not evidence about the engine.

## What a live run is scored on

`passed` is the conjunction of every check of a case and stays the headline number. Next to it each run carries five
dimensions that say *what* went wrong (`CaseResult` in `agent/evaluation/score.py`, summarised per run set in the report
as "Dimensions"; completion has always been its own metric):

| Dimension | True when | Not the same as |
| --- | --- | --- |
| operation_ok | an accepted tool was used with arguments that say what the user asked (no tool-selection, argument or parse failure) | `tool_selected` (only the *first* call) |
| math_ok | no false or contradicted statement, no correct statement marked contradicted, and the card is the expected one where the case states one | the reply being well worded |
| evidence_ok | nothing false shown as verified; the restriction, the stop after a failed verification and the reuse of a result were respected | `math_ok`: a right answer can still lack its evidence |
| efficient | no call beyond what the case needs and no repeated call | failing: waste never fails a case by itself |
| consistent | every turn of a multi-turn case passed (None for one turn) | |

`accept:` lists other tools that answer correctly, each with its own `args`, `expect_card` and `reference`
(checked against the engine by `--check-cases`). Unlike `also_ok` (acceptable, never looked at), an alternative is
checked like the expected tool, and a run passes if any accepted tool met its own checks; a correct answer through
an accepted alternative is no longer a tool-selection failure. A case without `accept` scores exactly as before, and
the field is left out of the case digest while empty.

`claim_marks:` (a case or a follow-up; issue #172) pins the mark a displayed formula of the reply must carry and,
optionally, the `evidence_rule` the claim checker recorded for it (`debug.claims`): `[{formula, status,
evidence_rule}]`, the formula compared as `wrong_formulas` are. A verified mark where another is pinned is a
`verification` failure, any other difference a `claim_checker_false_positive`. It is for deterministic
conversations (`test_conserved_quantity_multiturn.py`); no live case needs a model to produce a particular
mistake. Like `accept`, it is left out of the case digest while empty, in a follow-up too.

`--compare` states, for every change in passes, whether it is within the run-to-run noise: the spread (population
standard deviation) of the passes per repeat on each side, a limit of twice the larger spread and at least one case. With
one repeat on a side the noise cannot be measured and nothing is called larger than it. Cases that are unstable across
repeats are marked in the lists of improved and worse cases.

## Per tool

Cases: benchmark cases that expect the tool; refs: those with a reference call that the PR tests run against the
engine. "Oracle" is the independent check named in `AGENTS.md`.

| Tool | Group | Cases / refs | Oracle | Limits | Regression rule |
| --- | --- | --- | --- | --- | --- |
| `simplify` | core | 22 / 19 | numeric sampling plus symbolic zero, targeted probes | sampling is evidence, not proof | adversarial corpus row (false identity and true twin) |
| `check_identity` | identity (keyword group) | 2 / 2 | the claim checker's gates, then sampled points plus targeted probes and a symbolic zero; a witness is confirmed at 60 and 120 digits | a disagreement is shown only with its exact point; a relation, matrix, vector, distribution or sum is never called true or false | adversarial pairs in `test_identity_check.py` |
| `check_inequality` | identity (keyword group) | 3 / 3 | a symbolic proof with its method named (exact real-root isolation, monotone pieces with SymPy limits cross-checked numerically, an exact Gram matrix, positive-coefficient forms); a witness is an exact rational point inside the domain confirmed at 60 and 120 digits (or an exact zero against a strict inequality); a dense sample runs after a proof as a cross-check | the domain is the user's (an interval or a stated sign per symbol; a symbol with neither is `inequality_domain_missing`, never defaulted); `proved` only with a symbolic proof, otherwise "no violation found; evidence, not proof"; a pole or a non-real point is skipped, never a counterexample; a failure only at an irrational point is `not_verified`; integers, matrices and more than four variables are refused | wrong twins in `test_inequality_check.py` (a square that vanishes, a failure on a tiny sub-interval beside an endpoint, one only for large |x|, strict against non-strict on a closed end, a proof that needs the domain, a 1e-9 shift of a bound), a proof/witness disagreement injected, the clock cut; `test_check_inequality_tool.py`; corruption reference calls of the three cases |
| `check_equation_step` | identity (keyword group) | 3 / 3 | exact solution sets only: irreducible factors over the rationals, exact real-root isolation (`Poly.intervals`, rational interval arithmetic for a sign or a bound), exact squaring with the recorded sign condition for one square root, positive arguments for logarithms, exact cells for one parameter; a lost or extra solution is confirmed by substitution into both equations | the domain is the user's (`real`, `complex` or an interval; none is `domain_missing`, never defaulted); the lost or extra value is withheld unless the user asked to see it (`show_witness`); a periodic or transcendental equation, several roots, a complex domain with a root or logarithm, several parameters and a change of unknown are `not_verified`/`unsupported` with the reason; a clock cut or size cap is `not_verified`, never equivalent; this compares solution sets, not expressions | wrong twins in `test_equation_step.py` (squaring, dividing, multiplying by a denominator, a log's domain, x^3 = 1 over R and C, a parameter, multiplicity, an interval domain, a forced clock cut, periodic refused) and a property test that drops a factor of a product of linear factors; `test_check_equation_step_tool.py` (values withheld, evidence); corruption reference calls of the three cases |
| `find_identities` | core | 6 / 4 | rule application re-verified by the engine | retrieval only proposes | benchmark case |
| `isolate_variable` | core | 3 / 3 | back-substitution and root count | no systems, no periodic inverses | reference case |
| `solve_polynomial` | core | 3 / 3 | substitution and numerical roots | degree 3+ symbolic is unsupported | reference case |
| `differentiate` | core | 10 / 10 | independent numerical derivative, real and imaginary direction | partial derivative only | wrong-candidate test |
| `series` | core | 2 / 2 | Cauchy-integral coefficients and remainder decay | finite real point, no poles | wrong-by-1e-9 test |
| `integrate` | core | 15 / 14 | numerical derivative (antiderivative), quadrature (definite), exact comparison test and endpoint-aware quadrature (improper) | "no closed form" is not "none exists"; a divergent integral has no value; a principal value is never the integral | reference problem |
| `creative_telescoping` | core | 3 / 3 | exact certificate check plus quadrature | hyperexponential integrands only | benchmark case |
| `substitute` | core | 3 / 3 | whole-expression re-verification, restrictions carried | a premise is never checked | reference case |
| `rewrite_part` | core | 1 / 1 | whole-expression re-verification through the rule matcher | one step chosen by the user | reference case |
| `search_handbook` | core | 5 / 3 | entries are machine-checked at their level | "no entry matched" is an answer | handbook `verify` |
| `get_entry` | core | 1 / 1 | the same | `stated` entries are never applied | handbook `verify` |
| `load_tools` | core | none (offline suite) | not mathematical | loads groups only | offline trajectories |
| `analyze_lagrangian` | mechanics | 6 / 4 | numerical differentiation of L, confirmed equations | at most the stated coordinate count | reference case, corruption sweep |
| `routh_reduce` | mechanics | 1 / 1 | momenta verified conserved; R read back and checked on motions of L (Euler-Lagrange residual, -dR/dp, R = L - Σ p ċ); symbolic leg reported apart | only coordinates the caller names; linear momenta, nonsingular block; p_c stays a symbol | wrong twins (sign, dropped 1/f, 1e-6, +C, +f(t), +dF/dt); reference problem; reliability case `schwarzschild-routh-reduction-by-time` |
| `effective_potential` | reduction | none yet (see #206) | plane shown consistent by computation; Routh verification; two numerical legs on the full geodesic equations (equation on g(v, v) = kappa, r_ddot = -V_eff'/2); symbolic leg reported apart | the normalisation is the user's; explicit metric, no declared functions; one radial coordinate | wrong twins (dropped f, sign, 1e-6); reference problems; offline suite pending a case |
| `evaluate_numeric` | numeric | none yet | each value exact (SymPy rationals or fractions) and confirmed by an independent second computation (mpmath at 80 digits from the parsed expression; a two-pass variance; NumPy for order statistics); disagreement is `not_verified` | the user's own numbers only, never invented; population or sample variance is the user's choice (both reported when unstated); undefined points refused; at most 500 numbers, 50 points | wrong twins (off by 1e-30, sample vs population variance, upper median, squared Manhattan distance, F1 as an arithmetic mean); `test_numeric.py`, `test_numeric_tool.py`; corruption EXEMPT (no benchmark case yet) |
| `complex_plane` | complex | none yet | pictures are samples, never evidence; poles, zeros and branch points are proposed by SymPy and confirmed by ring sampling and a monodromy test; a contour integral is shown only if quadrature agrees with 2 pi i times the sum of winding-weighted residues (exact only when every residue is exact), otherwise labelled checked numerically or a numerical estimate | the user's function, window and contour only; branch convention stated; contour through a singular point, a cut crossing and unverified residues refused | wrong twins in `test_complex_plane.py`; reference problems in `reference/complex_plane.py`; `test_complex_plane_tool.py`; corruption EXEMPT (no benchmark case yet) |
| `solve_recurrence` | recurrence | none yet | rsolve only proposes; the recurrence iterated (or its linear system solved, two-point conditions) at sampled parameters, 31 indices at 80 digits; a family's constants independent (Casoratian); symbolic residual reported apart | linear, constant coefficients, one integer index, order <= 4; conditions and parameter relations are the user's (none: the general family); restrictions where the form changes, that case solved separately | wrong twins (a root's sign, 1e-6, a missing particular solution, the p = q formula at p != q); `test_recurrence.py`, `test_recurrence_tool.py`; corruption EXEMPT (no benchmark case yet) |
| `time_derivative` | mechanics | 2 / 2 | central difference along random motions | no accelerations in the input | wrong-candidate test; multi-turn case `kepler-discovery-then-derivative-of-a-relation-among-the-constants` and `test_conserved_quantity_multiturn.py` |
| `expand_motion` | mechanics | 2 / 2 | `check_series` on every expansion | no stability claims | reference case |
| `perturbation_solve` | mechanics | 1 / 1 | residual decay at the claimed order | one coordinate, no damping | wrong-frequency test |
| `integrate_motion` | mechanics | 1 / 1 | second integrator, time reversal, conserved quantities | numbers are the user's | reference case |
| `find_conserved_quantities` | mechanics | 2 / 2 | `Flow.verify` on the equations of motion | within the explored families only | discovery benchmark; first turn of `kepler-discovery-then-derivative-of-a-relation-among-the-constants` |
| `search_invariants` | mechanics | none | the same verification, fixed ansatz | no reference call (`corruption.EXEMPT`) | invariant benchmark |
| `ode_analyze` | ode | 2 / 2 | independent method checks | local, from the linearisation | `reference_benchmark` problem |
| `ode_solve_symbolic` | ode | 3 / 3 | residual with numerical derivatives | "no closed form found" is not "none" | `reference_benchmark` problem |
| `ode_solve_numerical` | ode | 3 / 3 | second integrator, refinement, integral defect | an approximation on the interval | `reference_benchmark` problem |
| `variation` | variation | 4 / 3 | finite differences of the original action | numerical evidence, never a proof | `variational/benchmark.py` |
| `matrix_calculus` | matrix | 8 / 5 | `mpmath.expm`, quadrature, central differences on random matrices; action `identity`: both sides at random real matrices of the declared sizes and structure, a disagreement confirmed at 80 digits | never assumes commuting or invertible; an undeclared name is refused, never read as a number; `identity` is evidence for the declared sizes, not a proof | `matrix-benchmark`, wrong-merge tests, a wrong twin for every accepted identity (`test_matrix_identity.py`) |
| `vector_calculus` | vector | 8 / 8 | independent Cartesian numerical evaluation | nothing assumed smooth | `vector/benchmark.py` |
| `electromagnetism` | vector | 5 / 5 | two methods that must agree, exact-solution consistency | premises are the user's | `vector/benchmark.py` |
| `geometry` | geometry | 2 / 0 | numerical recomputation and identity legs | Levi-Civita only; no reference call | `geometry/benchmark.py` |
| `tensor_canonicalize` | geometry | 2 / 2 | monoterm symmetries only | multi-term identities out of scope | reference case |
| `spacetime_kinematics` | relativity | 1 / 1 (fields suite) | inverse boost, invariant intervals, proper-time clock readings and equal-time worldline intersections | collinear inertial frames, continuous piecewise-inertial trajectories; distance needs an explicit simultaneity slice | `collinear-clock-event-inverse`, engine/API tests |
| `lda_collapsed` | statistics | — | exact Dirichlet moment integrals and normalized integrated joint probabilities for every candidate topic | aligned corpus and assignment rows, positive rational priors, valid token position when supplied | factorial simplex oracle, reassignment invariance, typed refusals, compute API and agent tool regression |
| `poisson_counts` | statistics | 1 / 1 | PGF normalization and exact coefficients checked by convolution and an independent recurrence | positive integer weights, nonnegative rates and an explicit independence premise for multiple active counts | `weighted-independent-poisson-counts`, engine/API tests and joint-law counterexample |
| `stochastic_process` | stochastic | — | linear Itô transition and forward-equation checks | scalar linear drift, state-independent diffusion, deterministic start | benchmark case and engine tests |
| `field_quantization` | quantum_fields | — | canonical inversion and Euclidean kernel identities within the supplied mode system | finite quadratic regulators | benchmark case and engine tests |
| `free_field_kernel` | quantum_fields | — | causal and distributional identities in the stated convention | free scalar or Feynman-gauge photon in mixed representation | benchmark case and engine tests |
| `gaussian_functional` | quantum_fields | — | exact Gaussian moments and independent finite expansions | finite kernels and supported insertions only | benchmark case and engine tests |
| `statistical_mechanics` | statmech | 10 / 10 | enumeration and quadrature oracle, including scale and temperature changed together or independently | conventions are the user's | `statmech/benchmark.py` |
| `expectation` | statistics | 1 / 1 | explicit finite joint distributions | one independence group | reference case |
| `hypothesis_test` | statistics | — | independent reference statistic and null-tail calculation | finite variants under stated sampling premises, exact or approximate calibration | `test_hypothesis_api.py` and engine hypothesis tests |
| `logistic_regression` | statistics | none yet | Bernoulli factors and symbolic score checked against a stable direct likelihood and finite differences | explicit finite design, binary outcomes, real coefficients and stated independence | `test_logistic_regression.py`, `test_logistic_regression_api.py` |
| `linear_gaussian` | statistics | none yet | Exact rational prediction and conditioning checked by independent Cholesky and whitened QR routes | explicit Gaussian model and independent noise, at most eight input and output components, positive-definite prior and conditioning noise, positive-semidefinite prediction noise | `test_linear_gaussian.py`, `test_linear_gaussian_api.py` |
| `multivariate_normal` | statistics | 1 / 1 | SciPy quadrature of the printed density, moments, marginal, conditional and affine image | the user's mean and 2 x 2 covariance only (a zero off-diagonal entry is the user's claim); exact symmetry and positive definiteness checked first | reliability cases `bivariate-normal-density-marginal-conditional`, `bivariate-normal-covariance-missing-is-asked` |
| `plot` | plot | 2 / 2 | none: samples of a curve, each evaluated twice (float and mpmath at 30 and 60 digits); gaps are listed, never joined; a picture is not a result and carries no verified formula | the window, every number of a family and the value of every other symbol are the user's (a missing one is a question); a plot shows samples and is not a proof | reliability cases `plot-function-on-the-users-window`, `plot-window-missing-is-asked` |
| `minimal_polynomial` | algebraic | 1 / 1 | the number evaluated by mpmath from its own expression (vanishing stable at 60 and 120 digits), irreducibility by an independent factorisation, a second algorithm when it runs; a product is compared with the elementary symmetric functions of the numbers | a number with a symbol, a decimal, `pi`, `cos 1` or a logarithm is refused with a reason; vanishing is numerical evidence, never a proof; too large is `resource_limit` | reliability case `minimal-polynomial-four-cosines-not-a-rational-quartic`, `test_algebraic.py` wrong twins |
| `galois_group` | algebraic | 4 / 4 | resolvents of every labelled transitive subgroup computed from the roots at two precisions and rounded to integers, a Tschirnhaus transformation when a resolvent has a repeated root, the discriminant criterion and SymPy's `galois_group` as a second algorithm | degree 6 or more, a reducible polynomial (each factor's group is listed), a symbol or a non-rational coefficient are refused with a reason; numerical evidence, never a proof; no number and no `@rN`. Optional `view` (set only when asked): `correspondence` (fixed-field minimal polynomials, two precisions, squarefree, irreducible; else a row `not_verified`), `frobenius` (about 300 primes; a pattern outside the group is `not_verified`; shares are statistics), `radicals` (formulas verified at 60 and 120 digits, explicit only for degrees 2 to 4) | reliability cases `galois-group-of-a-cubic-from-the-tool`, `galois-fixed-field-of-a3-from-the-tool`, `galois-frobenius-cyclic-cubic-from-the-tool`, `galois-radicals-of-a-cubic-from-the-tool`, `test_galois.py` and `test_galois_views.py` wrong twins |
| `group_theory` | groups | 2 / 2 | every structural claim of a finite group (order at most 720) recomputed by a second route: multiplication tables against SymPy's permutation product, classes, centre, derived subgroup, subgroup lists and normality against independent routes, Burnside counts against a brute-force orbit count, an isomorphism or homomorphism checked on every pair | outside order 720, Cayley table above 24 elements, graph above 48, unnamed groups are described by order only; exhaustive computation, never a proof for other groups; the counts of groups of order n are looked up (OEIS A000001) except where a derivation is marked derived; no number and no `@rN` | reliability cases `group-subgroups-of-s3-from-the-tool` and `cube-face-colourings-from-the-tool`, `test_groups.py` wrong twins |
| `linear_algebra` | ml | none yet | eigen, spectral, SVD, QR, LU and Cholesky rebuilt exactly from their factors and compared at 60 digits; projections, least squares and PCA checked by their defining equations | matrices up to 6 x 6 with exact entries; PCA divisor and ridge penalty are the user's | `test_linear_algebra.py` wrong twins |
| `optimisation` | ml | none yet | stationarity, KKT and duality by exact substitution; iterates recomputed independently | polynomial objectives; start points, step sizes and step counts are the user's | `test_optimisation.py` |
| `information_theory` | ml | none yet | exact symbolic logs confirmed by 60-digit sums; identities exact only with a symbolic zero | exact probabilities summing to one; log base is the user's; infinite KL refused | `test_information.py` |
| `bayesian_computation` | bayes_time | none yet | EM monotonicity, detailed balance and leapfrog reversibility on the given numbers | data, priors, proposals, step sizes and seeds are the user's; a simulation is labelled | `test_bayes_computation.py` |
| `time_series` | bayes_time | none yet | autocovariances, ARMA quantities and Kalman steps by an independent recursion | ARMA orders up to 2, state dimension up to 2, up to 8 steps | `test_time_series.py` |
| `causal_inference` | causal | none yet | graph criteria by an independent d-separation check; estimators recomputed from the table | the graph and every identifying assumption are the user's premises | `test_causal.py` |
| `ranking` | ranking | none yet | metrics, MM, SGD, bandit and off-policy values recomputed by a second route | every convention is the user's; no MLE when the comparison graph is not strongly connected | `test_ranking.py` |
| `classifier` | ml_models | none yet | decision rules, duals and metrics checked by a second route | loss matrices, smoothing, margins, k and tie rules are the user's | `test_classifiers.py` |
| `tree_ensemble` | ml_models | none yet | impurities, gains and boosting weights checked by direct recomputation | criteria, regularisation and losses are the user's | `test_trees.py` |
| `neural_network` | ml_models | none yet | gradients by central differences; optimiser steps recomputed | weights, learning rates and epsilons are the user's | `test_neural.py` |
| `transformer` | transformer | none yet | attention, counts and losses recomputed by an independent route; gradients by central differences | only the user's numbers and conventions; counts are estimates, not measurements | `test_transformer.py` |
| `limit` | limit | 4 / 4 | SymPy's `limit`, a series' leading term or the integral of a Riemann sum's limit shape only propose; the ORIGINAL expression is evaluated by mpmath at 12 scales x 24 points at 150 and 250 digits (the error shrinks at a measured, consistent rate; a divergent value grows monotonically without slowing) or, for a Riemann sum, partial sums at N = 25 to 3200 at 30 and 50 digits are extrapolated (Richardson, exponents measured) to within an uncertainty below 1e-9; a two-sided limit needs both sides | numerical evidence ("checked numerically"), never a proof; the measured rate and error are measurements, not bounds; a slowly convergent or divergent limit and an oscillating one are not verified; only Riemann sums among sums | core cases `limit-two-sided-finite`, `limit-riemann-sum`, `limit-one-sided-limits-differ`, `limit-oscillation-is-never-verified`; `test_limit.py` wrong twins (off by 1e-6, wrong sign, one side given as both, `sin(1/x)`, `sin(pi/x)` on round points, wrong Riemann scaling); corruption sweep |
| `integral_transform` | transforms | 0 / 0 (no case yet) | SymPy only proposes; mpmath quadrature of the defining integral at sampled points (Laplace at real s); a candidate is checked against the defining relation only | numerical evidence, never a proof; order, lower terminal and kind are the user's and never defaulted; with a candidate the correct result is never shown; non-integrable singularities and derivatives above order 4 refused | `test_integral_transform_tool.py`, engine `integral_transform` tests |
| `curve_motion` | curves | 0 / 0 (no case yet) | a descent time shown only if quadrature of the formulation and the integrated equation of motion agree to 1e-8; `time_integral` is only formulated | the curve, potential, metric and endpoints are the user's; isochrony is evidence on sampled starts, not a proof; compare ranks the listed candidates only and never calls one optimal | `test_curve_motion_tool.py`, engine `curve_motion` tests |
| `classic_problem` | exploration | 28 / 0 (scope suite, no reference calls) | none: it resolves the name the user gave and serves stored text (statement, references, hints, solution) of the classic-problem collection; computes nothing and cannot list or propose problems | what is disclosed is gated by the server from the user's own messages (explore, hint, verify, compute, solve; negations do not count); a reply that matches a disclosure marker not yet earned is re-asked once and then replaced; see `docs/exploration-problems.md` | scope suite `cases_scope.yaml` (`--suite scope`); offline gates in `test_scope.py` |
| `statistical_model` | statistics | 2 / 2 | quadrature, direct log-likelihood scores | independence never assumed | `stat-benchmark` |
| `sums` | statistics | none | explicit instances at several sizes | no reference call (`corruption.EXEMPT`); not proved for every n | adversarial corpus |
| `distribution` | distributions | 3 / 2 | test-function pairing | notation confirmed by the user | pairing tests (1e-6 error) |
| `dimensional_analysis` | units | 2 / 2 | rebuilt groups found dimensionless | coherent SI only | reference case |
| `check_units` | units | 2 / 2 | exact dimension arithmetic | no unit conversion | reference case |
| `approximation` | approximation | 6 / 6 | second implementation, residual decay | errors are measurements, not bounds | `approx/benchmark.py` |

## Rules for changing this matrix

- A new tool needs a row, a reference call in the benchmark or a reason in `corruption.EXEMPT`, and a regression
  rule that names a test that fails when the tool is wrong.
- Numbers in the "Cases / refs" column come from `cases.yaml` and `cases_reliability.yaml`; update them when
  cases change (the case-set digest changes too: say so when comparing runs).
- Never regenerate an expected answer from the code under test.
