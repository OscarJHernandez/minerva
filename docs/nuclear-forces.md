# Nuclear forces: one- and two-pion exchange

`nuclear_forces` (engine `qft/nuclear/`, group `nuclear`, endpoint `POST /v1/compute/nuclear-forces`) derives the
long-range nucleon-nucleon potential of heavy-baryon chiral perturbation theory and checks every result by a second
route that shares no code with the first. It covers the leading and subleading two-pion exchange in the static limit
(no 1/M corrections), with the c_1, c_3, c_4 couplings of the subleading pion-nucleon Lagrangian.

## Conventions (stated with every result)

- Metric +---, nucleon rest frame, pion fields in the exponential parametrisation `u = exp(i tau.pi / 2F)`.
- `F` is the pion decay constant in the 92 MeV normalisation; `f_pi = sqrt(2) F` (about 130 MeV) is converted, never mixed.
- `L = N^dag [i D_0 + g_A S.u + c_1 <chi_+> + c_3 u.u + c_4 [S^mu, S^nu] u_mu u_nu] N` (the c_4 term without a factor 1/4).
- All pions incoming at a vertex; `q = p' - p` is the momentum transfer; `V = -M`.
- Loop functions `L(q)` and `A(q)` as printed with the result; polynomial (contact) terms of dimensional
  regularisation are not determined and are dropped.

## Actions

| action | what it gives | how it is checked |
|---|---|---|
| `spin_isospin` | whether an operator identity in `\sigma_1, \sigma_2, \tau_1, \tau_2` and declared vectors holds | exact 16 x 16 matrix algebra (a symbolic zero), and numerically in random unitary frames with another tensor order |
| `channel` | `sigma1.sigma2`, `tau1.tau2`, `L.S` and `S_12` in a partial wave (`1S0`, `3P2-3F2`, ...) | closed formulas against explicit Clebsch-Gordan states and angular quadrature |
| `vertices` | pi N N, Weinberg-Tomozawa (LO) and c_i (NLO) Feynman rules | expanded from the Lagrangian; the exponential and sigma-model parametrisations must agree; Bose symmetry |
| `one_pion_exchange` | `V(q)` and, with `coordinate_space`, `V(r)` with the tensor force and the contact term | operator built from the derived vertices equals the closed form exactly; Hankel transforms by oscillatory quadrature |
| `two_pion_exchange` | `W_C, V_S, V_T` (NLO) or `V_C, W_S, W_T` (NNLO), spectral functions, `V(r)` | the planar box, crossed box, triangles and football built from the derived vertices, `l_0` integrals by residues, loop integrals by quadrature: the third derivative in `q^2` of each coupling monomial must equal the closed form's (this removes the undetermined polynomial); spectral functions continued at 40 digits; `V(r)` against the spectral integral |

`order` (`NLO` or `NNLO` for two-pion exchange, `LO` or `NLO` for vertices) has no default: ask.

## What is not claimed

- Iterated one-pion exchange is not subtracted separately: the planar box is the irreducible part (pion poles only).
- No 1/M corrections, no Delta isobar, no N3LO, no regulators, no low-energy constants' values.
- A false `spin_isospin` identity is an answer ("does NOT hold"), never a formula to restate.

## References (locators only)

- Kaiser, Brockmann and Weise, Nucl. Phys. A 625 (1997) 758, section 4 (closed forms and r-space forms).
- Epelbaum, Prog. Part. Nucl. Phys. 57 (2006) 654, section 3.
- Bernard, Kaiser and Meissner, Int. J. Mod. Phys. E 4 (1995) 193 (the c_i normalisation).

Wrong twins (a changed coefficient, a sign, the c_4 factor 2, a dropped term, the spectral sign, a wrong S_12 value)
are in `packages/engine/tests/test_nuclear_forces.py`.
