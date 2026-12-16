# Dirac algebra, tree-level QED and one-loop integrals

The chat tool `dirac_algebra` (group `qft`, endpoint `POST /v1/compute/dirac-algebra`, engine package
`minerva_engine.qft`) does the algebra of quantum field theory that is done by hand in a first course: traces and
contractions of gamma matrices, spin sums, the Fierz rearrangement, spin-averaged squared amplitudes of tree-level QED,
and the standard one-loop integrals. The model only calls the tool; the engine computes.

Every result has two routes that share no code, reported as separate checks:

- an **exact symbolic route** (SymPy) that only proposes the result;
- an **independent numeric route**: explicit 4x4 matrices in both the Dirac and the Weyl representation (and Jordan-Wigner
  matrices for d = 2, 6, 8 when d is symbolic), random momenta, explicit sums over every summed index, explicit
  spinors from the free Dirac equation, explicit transverse polarisation vectors, or quadrature of the defining integral.

A result is shown only if every check passes (`not_verified` and nothing shown otherwise). Wording is "checked
numerically"; `symbolic_zero` is never claimed. A 1e-6-perturbed candidate, a dropped sign, a wrong d-dependence, a missing
spin average, a wrong-signature spin sum and a Passarino-Veltman coefficient off by a factor are all rejected by the tests
(`packages/engine/tests/test_qft_dirac.py`, `test_qft_tree_loops.py`, `test_qft_loops3.py`).

## Conventions are the user's

`signature` (`+---` or `-+++`), `clifford` (`{gamma, gamma} = 2 c g`, `c` = `+` or `-`) and, for gamma-5 traces,
`epsilon_convention` (`epsilon^{0123} = +1` or `-1`) have no default; a missing one is a typed refusal
(`convention_missing`). With `gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3` the numeric route fixes the sign of
`tr(gamma5 gamma^0 gamma^1 gamma^2 gamma^3)` independently of the epsilon convention, so a flipped epsilon flips the result.

Spinors, Fierz identities and every tree-level action need `sigma * c = +1`, that is `(+---, +)` or `(-+++, -)`; the other
two pairings are `unsupported` with that reason. Plain traces work in all four. Gamma-5 traces are four-dimensional
only: in `d != 4` the tool refuses with `gamma5_scheme` and chooses no scheme.

## Actions

| Action | What it does | Independent check |
| --- | --- | --- |
| `trace` | Trace of a product of slashed momenta, free indices, `gamma5` (d = 4). | Explicit matrices, both representations, explicit index sums. |
| `contract` | Contractions such as `gamma^mu gamma^nu gamma_mu` in `d` dimensions (`tr 1 = 4`). | Explicit matrices at d = 2, 4, 6, 8 for symbolic d, compared as a polynomial in d. |
| `spin_sum` | `sum u ubar` and `sum v vbar` for a given mass. | Trace of `(c pslash - m)(c pslash + m)` and explicit spinors. |
| `fierz` | The 4-d Fierz table of the S, V, T, A, P basis for commuting or anticommuting spinors. | Explicit spinors; the anticommuting branch also checks the Grassmann sign. |
| `amplitude_squared` | Spin-summed or averaged `|M|^2` for `ee_to_mumu` and `compton`, in `s, t, u`. | Explicit amplitudes over all spin and polarisation configurations at random rotated and boosted kinematics; `s + t + u = sum m^2`. |
| `crossing` | `emu_to_emu` from `ee_to_mumu` and `ee_to_gammagamma` from `compton`, with the sign. | The crossed process is computed from its own explicit amplitudes. |
| `ward_identity` | `k_mu M^mu = 0` for Compton and `ee_to_mumu`. | Numeric over every spin and transverse polarisation, plus a symbolic zero. |
| `feynman_parameters` | Combine up to three denominators; the shifted loop momentum and `Delta`. | Symbolic with 4-component vectors, numeric at random points, and the simplex integral against the product. |
| `loop_integral` | `master` formula, `tadpole` `A0` and `bubble` `B0` in `d` or `4 - 2 eps`. | Euclidean quadrature at non-integer d, explicit Cartesian quadrature at d = 1, 2, the epsilon-expansion remainder, and a direct 4-d integral for the finite part of `B0`. |
| `passarino_veltman` | `B_1`, `B_00`, `B_11` of the bubble in terms of `A0` and `B0`. | The Feynman-parameter integrals at non-integer d with random masses and a spacelike `p^2`. `p^2 = 0` is refused. |
| `three_point` | Scalar triangle `C0` (3 `masses`, 3 `invariants` `p1^2, (p2-p1)^2, p2^2`) at `4 - 2 eps`: the Feynman-parameter form, a value for numbers, the zero-momentum closed form. | `Delta` from explicit 4-component vectors; the representation against the Wick-rotated loop-momentum integral; the value by Gauss-Legendre against adaptive quadrature; the closed form against quadrature. |
| `four_point` | Scalar box `D0` (4 masses, 6 invariants in Denner's order). | As for `C0`. |
| `triangle_reduction` | `C_1, C_2` (`tensor_rank` 1) and `C_00, C_11, C_12, C_22` (rank 2) in terms of `C0`, `B0`, `B1`, exact in `d`. | The contracted equations exactly in d; the coefficients against the tensor integrals done directly in Feynman parameters at d = 3.3 and 3.7, random Euclidean kinematics and the user's numbers; `C_12` from both columns. |
| `qed_vertex` | The one-loop QED vertex: `Delta`, the `(p+p')^mu` coefficient of the numerator, `F_2(q^2)` as a one-dimensional integral, and `F_2(0) = alpha/(2 pi)`, computed from the parameter integral. Peskin and Schroeder's conventions (`+---`, clifford `+`) only. | The prefactor against the Wick-rotated scalar triangle; the numerator against explicit Dirac matrices and on-shell spinors; the value against adaptive quadrature over the simplex. |

`C0`, `D0` and `F_2` are UV-finite and given at `4 - 2 eps` (the O(eps) terms dropped). A value is given only where
`Delta > 0` on the whole Feynman-parameter simplex, decided exactly for rational input: above a threshold the imaginary
part is not checked, so the point is refused. `C0` takes one massless propagator when the integral is finite: Delta vanishes only at that corner of the simplex
and `m_j^2 - s_ij > 0` for both neighbours (`classify_massless`; the zero-momentum value uses confluent divided
differences, `C0(0,0,0; 0,m,m) = -1/m^2`), and is then checked like a massive one. A massless line next to an
on-shell neighbour (soft or collinear divergence), two massless lines, a zero of Delta inside a face, symbolic
kinematics that are not all spacelike, and every massless line of `D0`, `triangle_reduction` and `qed_vertex` are
refused (`massless_propagator_needs_regulator`): a small mass, for a photon a photon mass, is the user's choice and is
never picked. A single on-shell neighbour is probably finite but is left refused (undecided here). Missing data
(`masses`, `invariants`, `momentum_squared`, `process`) and undeclared scalars are recoverable refusals that list every
missing name of the call at once (`invariants` for `C0`/`D0`/`qed_vertex`, `momentum_squared` for the bubble and
`passarino_veltman`); a missing convention (`signature`, `loop_dimension`, ...) stays a question. `dimension` takes
`4` or `d`; the regulator `4-2eps` is `loop_dimension`. `triangle_reduction` refuses a vanishing
Gram determinant. `F_2` needs no infrared regulator; `F_1` (infrared divergent with a massless photon) is not computed.
Wrong twins (a sign, a missing factor 2, `1/(d-1)` for `1/(d-2)`, 1e-6) are in `test_qft_loops3.py`.

## Declared limits

`spin_average` and the masses are the user's (a declared name or `0`). Wick rotation is a premise of the master formula and
is stated; scaleless integrals are set to zero in dimensional regularisation. Not covered: gluon and non-abelian
amplitudes, polarised cross sections, loops beyond one, tensor integrals above rank two, tensor box integrals, complex
(above-threshold) values of `C0` and `D0`, `F_1` of the vertex, and a choice of gamma-5 scheme in `d` dimensions. Fierz and tree-level amplitudes are four-dimensional.

Handbook entries (`physics.qft`, sections `dirac_algebra`, `spin_sums`, `tree_level`, `loops`) are `stated`: they record the
formulas, cite Peskin and Schroeder by chapter, and are never applied or machine-checked.
