# Feynman rules and diagrams

`feynman_diagrams` (group `quantum_fields`, `POST /v1/compute/feynman-diagrams`) guides perturbation theory of a
real-scalar or Yukawa Lagrangian. It lists what was asked and nothing else: no amplitude, propagator or loop integral
is evaluated.

You give the declared fields (`real_scalar`, `dirac_fermion`), the coupling names and the interaction terms of the
Lagrangian as you write them in LaTeX (`-\frac{\lambda}{4!}\phi^4`, `-g\bar\psi\psi\phi`). The normalisation is read from
the term, never assumed: with `-\frac{\lambda}{4}\phi^4` the vertex factor is `-6 i lambda`. Free parts are canonical.
A fermion term must contain one `\bar\psi` and one `\psi`; terms of degree below 3 are not covered.

Actions:

- `vertices`: the Feynman rule of each term, `i x coefficient x prod n_a!` over its identical fields.
- `diagrams`: every distinct diagram for the correlator you name, with symmetry factor, loops, vertex and
  propagator counts by field, sign, number of Wick contractions, a plain-text adjacency list and a standard name where one
  exists. `external` (use `[]` for a vacuum diagram), `order` in each coupling, `select` (`connected`, `normalized` = no
  vacuum bubbles, `all` = the numerator with vacuum bubbles, `one_particle_irreducible`) and `amputated` have no default.
- `count`: the number of Wick contractions of each diagram and their total.

Verification. The enumeration writes down every complete Wick pairing (including the `1/n!` of the Dyson expansion),
groups them by graph isomorphism and records the pairing count and the Grassmann sign. A second route then recomputes,
from each graph alone: the symmetry factor as the order of its automorphism group; the pairing count as
`(prod n_t! x prod (prod_a n_ta!)^n_t) / |Aut|`; the total against the closed form (`(m-1)!!` per scalar species, `p!` per
Dirac species); that no two diagrams are isomorphic; and the sign as `(-1)^(closed fermion loops)` times the parity of
the open-line matching. A disagreement is `not_verified` and nothing is shown. More than 12 fields (external operators
plus vertex legs) is `resource_limit`.

Pins (values from Peskin and Schroeder section 4.4 and Srednicki chapters 9 and 10, rechecked by enumeration): tree
4-point `-i lambda`; one-loop 4-point three bubbles with factor 1/2; vacuum figure eight 1/8, melon 1/48, double
bubble 1/16; connected 2-point at order lambda squared: sunset 1/6, double scoop 1/4, chain of two tadpoles 1/4.
Yukawa: fermion self-energy has one scalar and one fermion line and `(-ig)^2`; the vertex correction has one scalar,
two fermion lines and `(-ig)^3`.
The grouping of external points in a bubble label follows the order you listed them (it is the s, t or u channel only
under your kinematic convention). Tests: `packages/engine/tests/test_feynman_diagrams.py`.
