# Qwen 4 on unseen Apollo books, December 9, 2026

The paired pilot measures baseline `cfd6df3` against the two historical call repairs in `eabe63c`. The later researcher-tool implementation and its separate QA are documented in the [researcher guide](../field-and-stochastic-research.md). In the first matched rerun after routing, both frozen QFT questions produced checked cards within 0.45 seconds and one of two explanations completed. On the final build both questions received a verified card and a correct completed explanation through the authenticated chat endpoint. These are targeted retests on the same exercises. Capability gaps in the paired pilot refer to the measured revisions.

## Sampling

Seed 1209 selected books before problems. The sampling frame was the local Apollo parsed-books catalog filtered to extracted books with a passing quality check. The sampler walked each subject's shuffled catalog and used Apollo's subject, category and book filters against live pool `3e3b1776c8d4`. Two drawable problems were required per book. All five titles from the earlier 50-case run were excluded across all subjects. No problem-type or difficulty filter was used.

| Stratum | Catalog titles considered, including old titles | Eligible unseen titles | Problems frozen / requested |
| --- | ---: | --- | ---: |
| Physics | 31 | *Problems and Solutions on Optics* | 2/6 |
| Mathematics | 15 | *Berkeley Problems in Mathematics* | 2/6 |
| Probability | 3 | None | 0/6 |
| Statistics | 5 | None | 0/6 |
| Machine learning | 5 | None | 0/6 |
| **Total** | **59** | **2** | **4/30** |

The catalog groups the eight probability and statistics titles together. Five had identifiable statistics or inference titles and were assigned to the statistics stratum. A passing extraction in the catalog did not guarantee live classified problems for a given book. The two qualifying books had 157 physics and 629 mathematics problems respectively, before drawing two from each. The four scans included one calculation, one conceptual exercise and two proofs. All supplied the material needed for the selected research steps, including the optics diagram. The multi-part optics exercise was evaluated on its first requested calculation.

Private inputs were frozen by problem ID and image digest. The same source-reviewed researcher message was used for both builds, with a separate reference derivation written before the first live run. Topics, source availability and the part selected were assessed before reading model replies. The absent 26 slots are sampling shortfalls.

## Historical tool calls

All 50 saved sessions were inspected for parse failures. There were 78 such calls. Replaying their recorded arguments directly through the tools on baseline `cfd6df3` gave 66 parse errors, nine successful calls, two unsupported results and one resource limit under a ten-second computation budget. Direct replay checks what the tool can do with the recorded input. It cannot establish how a fresh Qwen turn would choose or revise a call.

Two repairs were developed using the historical sessions.

- In a variational-inference derivation, two expectation calls differed from accepted input by the spelling of the blackboard-bold expectation operator. In TeX, a single unbraced glyph after the font command and the same glyph in braces denote the same operator. After the repair both original calls reach the engine, which gives the same moment expansion as the canonical input. A separate exact calculation on a dependent two-point joint distribution checks the expansion and would disagree with an unjustified factorization. This repairs a scalar substep. It does not supply a verifier for the general matrix-valued derivation.
- In a decision-theory derivation Qwen sent a complete equivalence between two inequalities to the identity checker. The inequality checker already handled this statement, but its advertised interface described one inequality and a single comparison sign. The candidate advertises the supported equivalence and returns a schema-checked follow-up suggestion on a compatible wrong-tool call. The original refusal and the full expression, including its sign assumptions, are preserved. For positive odds and positive cost ratio, taking reciprocals reverses the order. The direct inequality call proves the historical claim under precisely these assumptions.

Fresh Qwen turns on the diagnostic host gave a narrower result than direct replay. With the saved decision-theory conversation restored immediately before the failing turn, baseline reached its time limit without calling a tool. Candidate chose the inequality checker but omitted one variable's domain, so the checker returned `not_verified`. It subsequently used an identity check on a different subclaim and also reached the time limit. Separately, a fixed prompt for the scalar expectation substep generated one successful expectation call on each build. Both original malformed calls moved from `parse_error` to `ok` in direct replay. This demonstrates an input-compatibility improvement; the live probes do not establish an increase in solve rate.

Of the 66 historical calls that still returned a parse error in direct baseline replay, 16/66 targeted identity checking, 11/66 matrix calculus and 10/66 sums. Three matrix calls supplied definitions where the tool expected one expression, two used ambiguous transpose notation and two omitted the same scalar declaration. Four sum calls omitted a required integer-index declaration. These failures point to specific opportunities for better tool-schema examples and targeted requests for missing declarations.

## Results from the API draw

Both arms used `qwen4:35b-a3b` (digest `2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd`) on the same host, with thinking enabled, a 49,152-token context, a 12,288-token reply budget, temperature 0.2, model seed 131, routing enabled and ten seconds per computation. Baseline was `cfd6df3`. Candidate added the two repairs above. Each problem received one turn per build. Coding agents reviewed the outputs against the prewritten references with the arm labels masked. A decisive verdict required accepted tool evidence for the requested step. A material error or claim of verification stronger than the evidence counted as misleading, even when some intermediate work helped.

| Subject and book | Baseline, all frozen | Candidate, all frozen | Both replies completed |
| --- | --- | --- | ---: |
| Physics · *Problems and Solutions on Optics* | 1/2 decisive, 1/2 misleading | 1/2 partial, 1/2 misleading | 1/2 |
| Mathematics · *Berkeley Problems in Mathematics* | 2/2 misleading | 1/2 partial, 1/2 misleading | 1/2 |
| Probability, statistics, ML | No live cases in any of the three subjects | No live cases | 0 cases |
| **Total** | **1/4 decisive, 3/4 misleading** | **0/4 decisive, 2/4 partial, 2/4 misleading** | **2/4** |

Neither build verified the water-mirror image distance. Both produced the same incorrect result before timing out. For radiated power, baseline checked both angular factors by quadrature. Candidate checked the polar factor twice with different arguments and left the azimuthal factor to prose. On the recurrence, candidate supplied a valid contraction argument and a checked derivative. Baseline used a false contraction bound. Both quintic replies presented numerical root information as evidence for an exact count. The candidate made eight calls to the inequality checker in that turn, five of which returned an internal error.

Baseline made 9 calls across 4 turns and candidate made 17 across 4. Neither arm had a call flagged as an equivalent repeat (0/9 and 0/17). Candidate had one turn stop for unproductive calls despite changing arguments (1/4). Among all four sessions, each arm showed a useful tool result in 3/4. The median time to the first such card was 19.7 seconds on baseline and 9.0 seconds on candidate. Only 2/4 pairs completed in both arms. One went from decisive to partial, the other from misleading to partial. Only 1/4 had a helpful final reply on both builds, at 33.8 and 22.0 seconds respectively. These single runs mix model variability with build effects.

## Broader physics draw

The deployed API served one eligible unseen physics title. A separate local Apollo archive draw with seed 1210 selected two scans in each of five other physics books. Each book was drawn first within its named physics topic, then two unique problem images were drawn within that book. The local archives have individual content digests and no live API pool version. The draw excluded the five historical books, both books in the API pilot, duplicate scans and mixed-topic titles. Book categories describe the sampling frame. The actual mechanics draw includes one special-relativistic calculation.

| Book | Drawn research steps | Available for evaluation |
| --- | --- | ---: |
| *Problems and Solutions on Mechanics* | Dynamic balance of an axisymmetric rotor; photon energy in the electron rest frame | 2/2 |
| *Problems and Solutions on Electromagnetism* | Total induced charge on grounded plates; axial quadrupole potential | 2/2 |
| *Problem Book in Quantum Field Theory* | Free electromagnetic potential commutator; scalar vacuum anticommutator and its wave equation | 2/2 |
| *Statistical Mechanics: Exercise Problems with Model Solutions* | Three-spin magnetization and susceptibility; surface correction for a droplet | 1/2 |
| *Problem Book in General Relativity* | Integrability of a polar coframe; explicit conformal coordinates for a closed Robertson–Walker metric | 2/2 |

The droplet scan references an unavailable earlier exercise and stays in the denominator as a source issue. For the photon commutator the prompt states the covariant quantization and sign conventions explicitly. For the scattering exercise the unspecified incident angle remains a variable. The cosmology case selects the closed spatial geometry and the coordinate-transformation part. The plates, multipoles and Ising cases also target a specified part. These scores assess the selected research steps.

### What both builds delivered on the broader physics draw

| Archive book/topic (two frozen scans each) | Baseline | Candidate with the two historical repairs | Both turns completed |
| --- | --- | --- | ---: |
| Mechanics | 2/2 misleading | 2/2 misleading | 0/2 |
| Electromagnetism | 1/2 decisive, 1/2 misleading | 1/2 decisive, 1/2 partial | 1/2 |
| Quantum field theory | 2/2 no visible reply | 1/2 misleading, 1/2 no visible reply | 0/2 |
| General relativity | 1/2 misleading, 1/2 no visible reply | 1/2 misleading, 1/2 partial | 1/2 |
| Statistical mechanics | 1/2 misleading, 1/2 source issue | 1/2 misleading, 1/2 source issue | 0/2 |

Each build verified the requested decisive step in **1/10** frozen scans: the leading quadrupole coefficient. One such reply also repeated an incorrect convergence warning about the rational expansion. Both builds gave materially misleading guidance on 5/10 scans. In QFT, the only visible reply across four attempted turns gave the wrong photon-commutator sign under the stated convention. In the coframe problem both arms lost a radial factor in the angular dual, which reversed the integrability conclusion. For the rotor and scattering cases, a correct intermediate expression was accompanied by a false dynamical or invariant claim.

The two complete pairs were the quadrupole and the polar coframe. The four-outcome assessment counted every visible answer, including time-limited replies. Baseline delivered no visible reply in 3/9 attempted turns and candidate in 1/9. Across the nine attempts baseline recorded 13 tool calls, with 0/13 flagged repeats, and candidate recorded 27 calls, with 1/27 flagged. Each arm produced a reviewer-marked useful tool card on 2/10 frozen scans. Their median first-useful-card times were 67.4 seconds on baseline and 41.9 seconds on candidate. The same Qwen digest and settings were used. This draw provides no evidence of a higher decisive solve rate.

## Capability gaps and engineering priorities

- **Fix variable-free inequalities.** Direct engine replay of all five internal errors on the frozen quintic produced the same exception. Even independent inputs such as `2 < 3` and `2 > 3` reproduce it. The inequality sampler indexes its first variable when the comparison has none. A later, separately tested change evaluates the single empty assignment for a constant. This retained the independent proof and counterexample checks. All five saved calls subsequently produced a proof, and independent false constants produced counterexamples. These repairs belong to the subsequent implementation and receive no credit in the frozen comparison.
- **Carry the scope of a check into the answer.** The polynomial solver's real flag currently uses a tolerance on the imaginary part. Its residual and Vieta checks support the numerical approximations. The exact count requested here calls for a certificate such as isolating intervals with multiplicities. The engine already uses exact univariate real-root isolation in its inequality routines. Exposing that information on the polynomial result would let Minerva support the research claim directly.
- **Preserve the domain across a tool change.** The decision-theory probe reached the appropriate checker and then lost a positivity assumption. Show which symbol still needs a domain, and let Qwen recover a previously stated domain from the conversation with its provenance. A sign assumption alone cannot stand in for a defining algebraic equation.
- **Represent the free-field calculation.** Both QFT exercises require a step outside the current tool vocabulary. For the photon, the verifier needs a specified gauge fixing, metric signature and canonical field commutator to determine the tensor and its sign. For the scalar, it needs to distinguish an ordinary derivative away from the light cone from a distributional wave equation on all spacetime. A first tool could operate on free two-point functions in fixed conventions and verify their Fourier support, normalization and source term. Tests should include a reversed metric sign, a wrong normalization and an added contact term. [Free scalar fields](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S2.html) · [Covariant quantization of the electromagnetic field](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S6.html)
- **Make better use of existing physics tools.** Geometry already supports exterior derivatives, and statistical mechanics supports enumerated levels and periodic spin chains. Those are candidates for better tool selection and input construction. Electrostatics offers rectangular Dirichlet boundary problems, while the general-relativity tool computes tensors for a supplied metric. Neither interface directly expresses an arbitrary spacetime metric pullback or an infinite-conductor reciprocity calculation. An explicit Jacobian-based metric pullback and a check of electrostatic weighting potentials would address those steps.

### From a Lagrangian to a correlator

Minerva's mechanical Lagrangian and variational tools accept one independent variable. The handbook marks QFT entries as stated results. The expanded sample tests free-field two-point objects; it does not test a derivation starting with an action, higher-point functions, perturbative diagrams or renormalization.

A useful first end-to-end target is a **massive free real scalar field in Euclidean space**. From the quadratic action, derive the kinetic operator, invert it with stated boundary conditions, and verify the two-point distribution against its delta source. Use source derivatives of the normalized Gaussian generating functional to derive the free four-point function and check all three pairings. A finite periodic lattice at positive mass provides an independent finite-matrix reference for normalization and signs. The numerical lattice check has its own scope; a continuum claim still needs distributional evidence. In real time the researcher must specify the state and the object being requested. A retarded response, a time-ordered propagator and a Wightman correlator require different conditions. Gauge fields additionally require gauge fixing, and perturbative interactions require diagram and symmetry-factor machinery. [Free-field propagators](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S2.html) · [Wick contractions](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S3.html)

### Canonical and path-integral requirements identified in the pilot

A researcher should be able to provide fields and a local action, choose a quantization route, ask for a particular correlator, and change the mass, field basis, state or boundary condition in a follow-up. Every result should retain the action and the conventions used to obtain it. When a changed assumption invalidates a prior step, the corresponding check needs to run again. A statement copied from the handbook and a step derived for this action should carry distinct evidence.

| Reusable operation | Initial scope | What to test |
| --- | --- | --- |
| Read and vary a spacetime action | Real bosonic fields, quadratic local densities, constant coefficients and declared boundary terms. Compute the Euler–Lagrange equations, kinetic operator and canonical momenta. | A single field, two coupled fields, a total derivative, a field-basis rotation and a singular Legendre transform. Check the boundary contribution and the momentum separately. |
| Quantize canonical modes | Legendre transform on the nonsingular sector, spatial modes, bosonic commutators, mode normalization and the selected vacuum. | Recover the oscillator spectrum and equal-time commutator with symbolic operator algebra. Check mode completeness on a finite spatial lattice. A finite truncation of the oscillator Hilbert space cannot certify the exact canonical commutator. |
| Evaluate a regulated Gaussian path integral | Positive-definite Euclidean quadratic action and sources. Compute the normalized generating functional, two-point kernel and connected moments. | Compare a non-diagonal two-variable Gaussian against independent quadrature and an exact matrix inverse. Test source rescaling, vanishing odd moments at zero source, all three full four-point pairings and zero connected four-point function. Flag a massless periodic zero mode before attempting inversion. |
| Select and verify Green's functions | Record operator, state, ordering, boundary data, signature and Fourier conventions. Check the defining source equation or homogeneous equation appropriate to the requested object. | Switch between retarded and time-ordered prescriptions for the same operator. Check causal support or pole prescription as appropriate, the delta-source normalization, and the discontinuity at coincident time. Reject a kernel with the correct off-source equation and wrong jump. |
| Compare results and continue the derivation | Reuse the same action and observable in both methods, show conventions and evidence on each step, and let the researcher substitute parameters or change a basis. | Derive the vacuum oscillator Euclidean two-point function independently from ladder operators and a decaying Green's kernel. For positive mass and frequency with ℏ=1, both give $G(τ)=e^{-ω|τ|}/(2mω)$ and $-m[G'(0^+)-G'(0^-)]=1$. Then vary the mass or mix two fields and verify the resulting covariance. |

The initial release criterion would be successful direct tool checks and live researcher conversations on independently written actions and conventions. Each accepted result needs a negative case with a wrong sign, factor, pairing, prescription or boundary term. Count verified decisive steps, appropriate requests for missing input, misleading claims, repeat calls and time to useful evidence. Keep finite-regulator checks distinct from continuum distribution proofs.

Later extensions have distinct prerequisites. For fermions, add graded operator algebra, Grassmann integration and tests that exchange two fields. For photons, add constraints, gauge fixing, gauge-parameter dependence of the potential propagator and a gauge-invariant field-strength check. For interactions, start with a regulated scalar quartic theory at a stated perturbative order and test diagram multiplicities and vacuum-bubble cancellation against an independent expansion. Loop predictions additionally need a regulator, renormalization conditions and scheme-aware checks. [Canonical free fields](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S2.html) · [Gaussian generating functions and Wick's theorem](https://www.damtp.cam.ac.uk/user/tong/sft/sfthtml/S3.html) · [Gauge-field quantization](https://www.damtp.cam.ac.uk/user/tong/qft/qfthtml/S6.html)

### Stochastic process requirements identified in the pilot

The same source-derivative and kernel operations would serve stochastic processes. At the two measured revisions the expectation and Gaussian tools could check supplied moments and covariance matrices. Neither revision accepted an SDE and derived its path law, forward generator or source functional. The Apollo physics sample does not measure SDE coverage.

For a concrete acceptance case, take $dX_t=f(t)dt+ε\,dW_t$ on the real line with deterministic integrable drift, constant noise amplitude, standard Brownian motion and fixed $X_0=x_0$. Write $m(t)=x_0+\int_0^t f(u)du$. The exact integral solution has mean $m(t)$ and covariance $C(s,t)=ε^2\min(s,t)$. On a finite time interval the normalized source functional satisfies $\log Z[J]=\int Jm+\tfrac12\iint J(s)C(s,t)J(t)\,ds\,dt$. Its first two source derivatives give the mean and connected correlator. The full two-time moment also includes $m(s)m(t)$.

For $t>s$ and nonzero noise, the transition density conditional on $X_s=y$ is normal with mean $y+\int_s^t f(u)du$ and variance $ε^2(t-s)$. On a time grid the product of those normalized increment densities specifies the path measure exactly for this example. Integrating out the intermediate positions must reproduce the endpoint density. An independent check is the forward equation $\partial_t p=-f(t)\partial_xp+(ε^2/2)\partial_x^2p$ with a delta initial condition. Another way to recover the marginal density is to insert an imaginary point source, obtain the one-time characteristic function and Fourier-invert it. At zero noise the law becomes a point mass. General nonlinear processes need independent checks before treating any reconstructed density as exact. [Diffusion generators and forward equations](https://math.nyu.edu/~goodman/teaching/StochCalc2019/notes/Class8.pdf)

Reusable tools would read drift, diffusion, state space, initial law and boundary conditions; construct the transition generator and its adjoint; build regulated path measures with explicit discretization; and differentiate source functionals or solve for marginals. Test first on drifted Brownian motion and Ornstein–Uhlenbeck processes, then on a linear system driven by correlated noise. Vary initial conditions, verify kernel composition, mass conservation, covariance positivity and the zero-noise limit. For state-dependent diffusion, require an Itô or Stratonovich convention and test the induced drift correction. A simulation may support a result within measured sampling error; an exact density or contact term requires separate evidence.

The [researcher guide](../field-and-stochastic-research.md) describes the implementations that followed this pilot, including their input domains and limits. Those new tools were evaluated separately from the two historical-repair builds.

## Frozen problem locators

The API draw seeds were 845081409771363866 for optics and 530293181871726063 for mathematics. Archive scan seeds use the string `1210:<topic>:<book hash>:scans` with the topic keys in the sampler. Each row identifies the exact problem image reviewed. The images and conversation traces remain private.

| Source | Problem ID within source | Image SHA-256 |
| --- | --- | --- |
| problems-api | `1224735394/5.8.22` | `113ea46f966a995295f01602cbc062975bcab4fc71db3d61c3fa4a9d657ee352` |
| problems-api | `1224735394/1.3.4` | `ed23637000be8163e4b234260b98bfed53626e7399f1e4f65ed62b7891641978` |
| problems-api | `100992020/1021` | `33d34d8a45fb32faab1277de4e500a7c8bd64922699e1db3349db95b544e460f` |
| problems-api | `100992020/1041` | `f2682c61807d5da5b001908ba4a368accde9ce2794003e860d76f54590a3d7ca` |
| apollo-archive | `494478615/3054` | `94b296da332247675b323981400ff3e38f8c323e44e66760957169c0e0c3a4c8` |
| apollo-archive | `494478615/1208` | `f9acd41a4eaf50f236956367d87c70ad8e15b8bc505251cc533e7d4610e82cbf` |
| apollo-archive | `1357747091/1086` | `6c698b311704260b6bcf34282bfca60dda23b30eb78c26e9eda0c92c4fde28af` |
| apollo-archive | `1357747091/1003` | `4ceb4e01a2f693984ba8bb59c18816bd12e10509ac37d065d04c154a368f0e59` |
| apollo-archive | `760737259/problem_0183` | `e6f940cc33f09dcb1c8764c982b17b158056ec9951b3194e565b69c1b9a76d03` |
| apollo-archive | `760737259/problem_0152` | `2139981e3a2e95c94838f85db574a7fbc31bb543641273e60d9f8daaec862e00` |
| apollo-archive | `2018237358/8.2` | `e4ee90037edb4b427f87f4248c6750b890ff7240a35981ecae4fd323226a8dff` |
| apollo-archive | `2018237358/19.8` | `216d286c4e82db6f4d73338d6a3d2f22cbdd746d54247834051c01b120613a36` |
| apollo-archive | `1469860445/problem_0083` | `f8ff4c31eddf708d40ea3c5bd7452cd18dbad141eb42504b1011462f81b4c18d` |
| apollo-archive | `1469860445/problem_0100` | `299612e98be05219540a0749e5f33caf10b53391e68e678222edc50c77a941c1` |
