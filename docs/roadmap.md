# Roadmap

Minerva is a research assistant. A successful response answers the requested question, identifies
the assumptions on which it depends and lets the researcher inspect or reproduce the calculation.
See the [capability catalog](capabilities.md) for current limits.

## Research priorities

[Research reliability and tool discovery](reliability/tool-discovery.md) records the current
coverage, reproducible checks and open questions.

- **P0 · Evidence and evaluation integrity.** The scorer now checks arguments and card on the same
  call and reports unsupported verification language separately. The source audit distinguishes
  missing citations from independently reviewed claims. Continue reviewing the remaining statements
  against their cited editions and checking complete replies for wrong quantities, signs and domains.
- **P1 · Research context and EM.** Explicit scope labels, a fresh evidence context after a declared
  premise change, and four oriented SI cases are available. Next, broaden the geometry and material
  cases using independent checks. Track dependencies so changed premises can invalidate only affected
  results. Keep assumptions and stopping points visible.
- **P2 · Tool discovery.** Every tool has a reference call and every specialist has an additional
  paraphrase. The rankers disagree across prompt styles and the compact local selector failed all
  out-of-scope controls. Keep the current production selector. Use the [paired Qwen 4 trial](reliability/hybrid-answers.md)
  to identify failures in the [combined shortlist](reliability/tool-fusion.md). Replicate with
  independent requests, repeated seeds, negative controls and online selector latency before rollout.

## Done in milestone 1

- Sandboxed SymPy engine, strict LaTeX/text parsers, verified simplification
- Rule application with condition checking; ~100 handbook entries with per-entry verification
- FTS5 retrieval; FastAPI service; accounts and private history
- Workspace, handbook browser, static landing page; Docker Compose; CI; Helm chart draft

## Domain backlog

1. **Handbook breadth** (see `handbook-outline.md`): transforms (Fourier, Laplace), linear algebra, vector
   calculus, differential equations, more probability (distribution tables, generating functions), group theory; physics chapters in depth. Tooling to import
   entries from openly licensed sources with provenance tracking; per-entry review status.
2. **Numerical mechanics beyond the first version** (Lagrangian systems are solved and verified today, see
   `architecture.md`): generalised forces (damping, driving), constraints, a stiff solver, sweeping initial
   conditions, Hamiltonian/symplectic integration for long runs, field Lagrangians (PDEs), exporting data.
   The adaptive search for conserved quantities (`discover_invariants`) covers rational Lagrangians and Hamiltonians,
   with powers of t; next: square roots (Cartesian Kepler, as an adjoined algebraic element), Killing-tensor
   structure labels, nonlinear canonical maps in the benchmark generator and symmetries up to a total derivative.
3. **More operations in the workspace:** integrals, limits, numeric evaluation, each with
   the same verification discipline (differentiate-back for integrals, interval/sample checks for limits).
   Antiderivatives and definite integrals are done (`integrate`: candidate from SymPy; antiderivatives are
   accepted only if a numerical derivative matches, definite values only if independent quadrature agrees).
   Next: improper integrals with interior singularities (split at the pole), integrals with several
   variables, and the workbench handbook link ("this is entry int.gaussian").
   Derivatives are done (`differentiate`, any order up to 10, mixed partials, every step checked numerically).
   Taylor series are done (`series`, order up to 12, coefficients and remainder order checked independently).
   Equations of motion about an equilibrium are done (`expand_motion`: expansion to degree 12, linearisation,
   normal modes for up to two coordinates) and perturbative solutions (`perturbation_solve`: Poincaré–Lindstedt,
   one coordinate, checked by residual order and against the verified numerical integrator). The card has a form for the
   comparison numbers. Next: multiple scales for damping and driving (needs generalised forces first), and
   several coordinates.
   Matrix calculus is done (`matrix_calculus`: ordered products of matrix exponentials, the product rule, merging
   only under declared commutation, closed forms for invertible matrices, Sylvester reduction and block-matrix
   exponentials for integrals, the Frechet derivative of exp(X(t)) when X and X' do not commute, time-dependent
   matrices A(t), Duhamel integrals, and evolution operators dU/dt = A(t)U: a closed form when the generator
   commutes with itself, a verified numerical solution on a span the user gives otherwise; every result checked
   on random matrices and benchmarked in `docs/matrix-benchmark.md`). Next: time-ordered exponentials with
   truncated Dyson and Magnus expansions, higher derivatives of the exponential, integrals of time-dependent
   matrices, matrix-valued functions beyond the exponential, and integrals of sums of such terms as one equation.
   The workbench has a "Matrices" mode (declarations, plain text or LaTeX, saved runs that reopen with their declarations).
   Dirac delta and Heaviside calculus is done for one real variable (`distribution`: scaling, simple real roots of
   polynomial arguments, integration against deltas with an explicit limit convention, derivatives of steps; exact
   conditions plus a test-function pairing, benchmarked in `docs/distribution-benchmark.md`). Next: derivatives of
   the delta and their sifting, deltas of non-polynomial arguments, products of steps, Heaviside-windowed integrals,
   Fourier and Laplace transforms of distributions, and a retriever that reads the structure of the argument
   (recall@1 of the handbook identities is 7 %). Several variables: one family is done, the point source of the Coulomb
   kernel in three dimensions (`vector_calculus`, action `distributional`: `div(r/r^3) = 4 pi delta`, `lap(1/r) = -4 pi
   delta`, translation, scaling, Gauss's law for a point charge; `docs/singular-fields.md`). Everything else of several
   variables (other singular fields, several sources, derivatives and products of the 3D delta) is not supported.
   Later for derivatives: `\frac{d}{dx}` notation and undefined functions `f(x)` in the input, implicit
   differentiation, and mixed partials in the workbench form (the API and chat already take them).
4. **Statistical mechanics, remaining methods.** Done ([statistical-mechanics.md](statistical-mechanics.md)):
   canonical partition functions of levels, level families, densities of states, separable classical systems,
   Hermitian matrices and periodic chains; grand canonical particles with Bose, Fermi or classical counting;
   microcanonical counting; held-fixed derivations, thermal averages and fluctuation-response; numerical
   evaluation and sweeps; high- and low-temperature expansions, Stirling and the thermodynamic limit of a chain,
   each with a measured error. Next: saddle-point and Laplace methods (needs a provable unique interior maximum),
   Legendre transformations, mean-field self-consistency, larger or open chains, matrix-valued density matrices,
   Bose condensation as an explicit limit, and a workbench view that carries one problem through several
   derivations side by side.
5. **Tensor algebra in the UI:** declare tensors and symmetries, canonicalize, show unsupported
   multi-term identities explicitly.

## Integrals

Done: creative telescoping for hyperexponential integrals with a parameter (`docs/creative-telescoping.md`) and a
deterministic strategy engine behind `integrate` (`docs/integration-strategies.md`). Next, in order of value:

* Holonomic integrands (sums of hyperexponential terms, special functions such as Bessel and Airy functions in the
  integrand) and Ore-algebra operators, possibly through an optional out-of-process backend (`ore_algebra` is GPL: see
  `licensing.md`).
* Zeilberger's algorithm for hypergeometric sums and recurrences, using the same `Telescoper` protocol with a shift operator.
* Faster certificate search (Koutschan-style guessing and tighter degree bounds) and conditionally convergent
  oscillatory integrals in the boundary analysis.
* More strategies that share the verification discipline: Feynman parameters for products of denominators, contour
  integrals, principal values.

## Variational calculus

Done: functionals of several functions with derivatives up to order four on fixed intervals, with the first
variation (every integration by parts, the complete boundary form, natural conditions), numerical action
evaluation, finite-difference verification, stationary paths by two independent methods, and the second variation
(`docs/variational-calculus.md`, benchmarked in `docs/variational-benchmark.md`). Next, in order of value:

* Jacobi fields and conjugate points, so that a *sufficient* condition for a local minimum can be checked
  (today only necessary conditions and certified negative directions are reported).
* Moving endpoints and variable integration domains (transversality conditions), and endpoint terms coupling
  the two ends, such as periodic conditions.
* Algebraic unknowns (Lagrange multipliers, phase-space forms) in `solve`, and orders above two.
* Field functionals `S[φ] = ∫ L(φ, ∂_μ φ, x) d^d x`: the jet space already has a tuple of independent variables and
  the stages carry a flux, but there is no PDE machinery yet.

## Dimensional analysis follow-ups

Done: Pi groups, missing-quantity report with handbook constants, equation unit check (chat tools).
Next: recognise named groups (Reynolds, Froude, Mach) from a handbook table; a workbench form for the same
analysis without a model; unit conversion and prefixes; searching three or more constants.

## Advanced tensor algebra and Cadabra integration

- Backend interface hardening: a `SymbolicBackend` protocol with capability discovery.
- Cadabra 2 as an **optional, out-of-process** backend with a narrow text protocol; no Cadabra in default
  images (see `licensing.md`). Verification of Cadabra results by independent numeric component evaluation
  where possible (explicit index ranges), otherwise labelled unverified.
- Multi-term identities (Bianchi, Schouten) and gamma-matrix algebra via Cadabra.

## Vector calculus and electromagnetism

Done: vector calculus in Cartesian, cylindrical and spherical coordinates (`vector_calculus`; chat and
API): gradient, divergence, curl, Laplacians, products, directional and partial derivatives, Jacobians and
conversion, with an independent Cartesian finite-difference check and smoothness never assumed
(`docs/vector-benchmark.md`). Next, in order:

- Done: vector identities as handbook data and controlled derivations (apply an identity, substitute a premise,
  apply an operator to both sides, derive toward a target).
- Done: Maxwell's equations in SI as premises the user adopts, potentials and gauges, the wave equations,
  continuity, Poynting, gauge invariance, Poisson and Laplace, labelled conditional on the premises they use.
  Next there: wave equations for the potentials (Lorenz gauge), Maxwell's equations in matter, interface
  conditions (needs the integral theorems).
- Done: line, surface and volume integrals and the gradient, divergence and Stokes theorems with explicit domains
  (coordinate boxes and parametrised curves and surfaces). Next there: piecewise fields and surface charges, volumes
  that are not boxes, and interface conditions by a pillbox argument.
- Done: analytical and numerical electrostatics with the user's numbers (point charges, densities over a box,
  multipoles, Dirichlet problems on a rectangle, a check of a candidate solution), each as two methods that must
  agree. Fourier and Laplace methods, Green's functions beyond the free-space kernel, FEM and FDTD stay out of scope.
- Done: the electromagnetic field tensor in the geometry module (dA, divergence, invariant, Hodge dual). 
- Done: a vector mode in the workbench (declared fields, one step at a time, premises the user ticks, results saved and
  reopened). Not built: a part picker for paths and a saved chain of vector steps; a result can only be offered as the
  expression of the next step.

## Differential geometry

Done: coordinate-based geometry with SymPy (`geometry`: metric, Christoffel symbols, curvature, invariants,
symbolic geodesics, covariant derivatives, index operations, declared functions of the coordinates), in chat, the
API and the workbench, with a reproducible benchmark. Next, in order of value:

- Numerical geodesics (needs initial conditions the user chooses; reuse the verified integrator).
- Conformal and coordinate changes as an operation (transform a metric and check the tensor laws).
- Weyl tensor, geodesic deviation, Killing vector search (a finite ansatz, as `search_invariants`).
- A tensor input for connections other than Levi-Civita (torsion, non-metricity), reported as such.
- More than four coordinates, if the expression-growth measurements allow it.
- Optional SageManifolds backend for abstract manifolds, charts and atlases, only as an out-of-process backend
  with the same licensing approach as Cadabra (GPL; see `licensing.md`). Not needed for anything above.

## Mathematical RAG

- Structural retrieval: expression-tree and operator-pattern indexes beyond the current feature tokens.
  Done for chains: rules are also indexed by their right-hand side, and `simplify` searches verified chains of
  identities toward a goal (`transform.py`). Next: pattern-aware ranking (recall at 1 is 29%), more cases from real use,
  and the identities a chain needs that the handbook lacks (see the pending flow in `docs/handbook-benchmark.md`).
- Semantic retrieval behind the `Retriever` protocol (embedding model on local hardware), combined with FTS5.
- Retrieval quality evaluation set: started (45 identity cases, `docs/handbook-benchmark.md`); grow it with
  cases from real use, and add cases for text search and the chat agent. Never let retrieval affect
  correctness: candidates always pass through the engine.
- More generated families on the same pipeline (`generate.py`): derivatives and antiderivatives (needs an
  independent numeric derivative check first, since the current one compares against SymPy itself),
  definite integrals with parameter ranges, series from term templates.
- Import from permissively licensed formula collections (for example Fungrim, MIT): needs a maintainer
  decision on provenance and notices in `docs/licensing.md`, a converter that parses without executing,
  and parser support for the functions involved (zeta, Bessel, elliptic, ...).

## Quantum field theory

- Handbook chapters (propagators, Feynman rules, Ward identities) as `stated` entries first, promoted to
  checked entries as the backend can verify them.
- Index and Dirac/gamma algebra through Cadabra; Feynman-parameter integrals checked numerically.

## Optional LLM (Ollama)

Done: an `LLMClient` with an Ollama-compatible endpoint configured by environment (`MINERVA_LLM_*`, Helm
`api.llm.*`, docker compose), off by default; a tool-calling agent loop; formulas the model writes that no
tool produced are marked unchecked; `scripts/eval_models.py` and `docs/model-evaluation.md`. The model never
computes or decides. See `docs/self-hosting.md`.

Open: other model hosts behind the same interface, normalising informal input to LaTeX for the user to
confirm, and raising the evaluation pass rate (the latest live reliability run passed 39 of 54 runs; see `docs/benchmarks/reliability-live-after-pr74.md` and `docs/reliability/overview.md`).

## Platform

- Shared rate limiting, account deletion/export, email verification and password reset.
- Kubernetes deployment and Cloudflare Tunnel (prepared in `deploy/helm`). Per-request tracing and the agent benchmark exist ([observability.md](observability.md)); metrics export and dashboards are not planned until a need is shown.
- Playwright end-to-end tests in CI; accessibility audit of the math editor.

## Agentic CI (deferred, needs an LLM API budget)

Patterns seen in other open source agentic repositories (see `agentic-development.md`). None runs until
there is budget for an API key; each needs a repository secret and a read-only token.

- Claude review of pull requests from this repository's branches, on a GitHub-hosted runner. Never for
  forks, never with write permissions on the repository contents.
- `@claude` mentions restricted to maintainers; issue triage on open that only adds labels.
- Weekly skills audit that opens a pull request when `AGENTS.md` or a skill drifts from the code.
- An evaluation that asks models what `AGENTS.md` teaches and fails a pull request that lowers the score.
- CodeQL for Python, JavaScript and Actions once the repository is public.
