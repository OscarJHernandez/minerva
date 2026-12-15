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
(`packages/engine/tests/test_qft_dirac.py`, `test_qft_tree_loops.py`).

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

## Declared limits

`spin_average` and the masses are the user's (a declared name or `0`). Wick rotation is a premise of the master formula and
is stated; scaleless integrals are set to zero in dimensional regularisation. Not covered: gluon and non-abelian
amplitudes, polarised cross sections, loops beyond one, tensor integrals above rank two, three-point functions, and a
choice of gamma-5 scheme in `d` dimensions. Fierz and tree-level amplitudes are four-dimensional.

Handbook entries (`physics.qft`, sections `dirac_algebra`, `spin_sums`, `tree_level`, `loops`) are `stated`: they record the
formulas, cite Peskin and Schroeder by chapter, and are never applied or machine-checked.
