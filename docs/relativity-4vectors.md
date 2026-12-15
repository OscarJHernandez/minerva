# Special relativity in three dimensions: `four_vectors`

The chat tool `four_vectors` (group `relativity`, endpoint `POST /v1/compute/four-vectors`, `minerva_engine.four_vectors`)
covers what the collinear 1+1 tool `spacetime_kinematics` does not: boosts with an arbitrary 3-velocity, composition of
non-collinear boosts, invariants, Mandelstam variables, decays and thresholds. Units are c = 1; components are contravariant,
ordered (t or E, x, y, z); a boost velocity is the velocity of the new frame relative to the old and `x' = Lambda x`. Velocities, momenta
and masses are the user's; masses may be positive symbols declared in `scalars` (decay and threshold). The metric
signature (`+---` or `-+++`) is the user's choice and has no default where a Minkowski product is formed.

| Action | Result | Second route |
| --- | --- | --- |
| `boost` | The matrix `Lambda(beta)` (`gamma`, `-gamma beta_i`, `delta_ij + (gamma - 1) beta_i beta_j / beta^2`), optionally applied to a four-vector. | `Lambda^T eta Lambda = eta` entrywise exactly in the chosen signature, `Lambda(-beta) Lambda(beta) = 1`, det 1, the invariant of the vector unchanged. |
| `compose` | The velocity of the third frame relative to the first, its Lorentz factor, and the Thomas-Wigner rotation angle (zero for collinear velocities). | The product of the matrices equals `Lambda(w) R`: `w` from the matrix equals the closed velocity-addition formula, `R` is a pure rotation (time untouched, `R^T R = 1`, det 1), `cos(theta)` equals the closed formula, the axis is along `v1 x v2`. |
| `product` | `a . b` in the chosen signature. | Unchanged by a fixed generic boost; equals the sign times `t t' - x x' - y y' - z z'`. |
| `invariant_mass` | `M^2` and `M` of two to eight four-momenta. | `(sum E)^2 - |sum p|^2` without the metric, a boost-frame recomputation, and the rest-frame energy. |
| `mandelstam` | `s`, `t`, `u` of `p1 p2 -> p3 p4`. | `s + t + u = sum m^2`, `t` also from `(p2 - p4)^2`, boost invariance. Momentum conservation is checked exactly first; otherwise `conditions_not_satisfied`. |
| `decay` | `p*`, `E1`, `E2` and the four-momenta of a two-body decay at rest. | `E1 + E2 = M`, `E^2 - p^2 = m^2` exactly, and `mpmath.findroot` on `sqrt(m1^2 + p^2) + sqrt(m2^2 + p^2) = M`. A parent lighter than the daughters is refused; for symbols `M >= m1 + m2` is a stated premise. |
| `threshold` | Threshold energy and kinetic energy for fixed-target production. | `s` of the lab four-vectors at the threshold equals `(sum m_f)^2`; the kinetic-energy form of the same formula. |

All inputs of `boost`, `compose`, `product`, `invariant_mass` and `mandelstam` are exact numbers (integers, fractions, algebraic
numbers); a symbol there is refused. A speed of c or more is `conditions_not_satisfied`. Collinear velocity addition is
never used for non-collinear boosts: the composed velocity is read from the matrix product.

Wrong twins in the tests: `gamma` replaced by `1/gamma` (fails `Lambda^T eta Lambda = eta`), componentwise and collinear
addition of perpendicular velocities (differ from the composed velocity), the opposite signature (the sign of every product flips),
momentum that is not conserved, and a decay below threshold.

## Not covered

Spin and polarisation, Thomas precession as a rate (the rotation after two boosts is given, not an angular velocity), accelerated frames,
general relativity (see `geometry`), cross sections and matrix elements, and decays to more than two bodies.
