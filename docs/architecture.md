# Architecture

A chat turn starts in the Next.js web app. Its FastAPI backend [routes explicit requests](#tool-selection)
or gives the language model a set of mathematical tools. With local Ollama, the conversation and tool calls stay on hardware you control.
OpenRouter is an optional cloud provider. The workbench calls the same backend directly.

For example, when you ask which identity applies to an expression, the handbook proposes candidates
from its YAML entries using a SQLite FTS5 index and structural features. The sandboxed Python engine
matches a rule, checks its conditions, and uses SymPy to verify the rewrite. The API returns the
tool's result and checks to the browser as a card. It also gives the model a summary to explain.
In the Docker stack, PostgreSQL stores accounts, conversations, and derivation history.

## Dependencies

The Python API uses two Minerva packages. `minerva-knowledge` depends on `minerva-engine` to check
handbook entries. Both Next.js apps use `@minerva/ui` for shared math rendering and styling.

| Component | What powers it | Source |
| --- | --- | --- |
| Symbolic computation | SymPy handles symbolic algebra. mpmath checks results at high precision. SciPy supplies numerical solvers and quadrature, with NumPy arrays. python-flint uses FLINT/Arb ball arithmetic for certified enclosures. Pydantic defines the data models. The manifest also declares Lark. Minerva reads user input with its own restricted text and LaTeX parsers. | [Engine manifest](../packages/engine/pyproject.toml) |
| Handbook | PyYAML reads the entries, Pydantic validates their schema, and Python’s SQLite FTS5 index retrieves candidates by text and mathematical structure. Entries carry their sources and verification levels. | [Knowledge manifest](../packages/knowledge/pyproject.toml) |
| API and agent | FastAPI serves the HTTP API through Uvicorn. Pydantic validates requests, pydantic-settings loads configuration, HTTPX connects to model providers, and structlog records events. Ollama runs the local model. OpenRouter is opt-in. | [API manifest](../services/api/pyproject.toml) |
| Accounts and history | SQLAlchemy manages records, Alembic migrates the schema, and psycopg connects to PostgreSQL. SQLite also supports local development. argon2-cffi hashes passwords and email-validator validates account addresses. | [API manifest](../services/api/pyproject.toml) |
| Web app and public site | Next.js runs on Node.js and uses React and react-dom. MathLive edits formulas and KaTeX renders them. Inter and Newsreader ship locally through `@fontsource-variable/inter` and `@fontsource-variable/newsreader`. The app uses `server-only` to guard server modules. | [Web](../apps/web/package.json) · [Site](../apps/site/package.json) · [Shared UI](../packages/ui/package.json) |
| Deployment | Docker Compose starts the app, API, PostgreSQL and an nginx server for the static site. The Helm chart supports Kubernetes installations. Ollama runs separately for local chat and optional hybrid handbook search. | [Compose services](../docker-compose.yml) · [Deployment guide](../deploy/README.md) |

### Build and test tools

| Task | Dependencies | Source |
| --- | --- | --- |
| Build and check Python | uv manages the workspace, Hatchling builds packages, Ruff lints and formats, and mypy checks types with types-PyYAML. | [Workspace](../pyproject.toml) · [Build backend](../packages/engine/pyproject.toml) |
| Test Python | pytest runs tests, pytest-xdist distributes them, pytest-cov measures coverage, Hypothesis generates cases, and HTTPX exercises the API. | [Test dependencies](../pyproject.toml) |
| Build and check the frontend | pnpm manages packages. TypeScript uses `@types/node`, `@types/react`, `@types/react-dom` and `@types/katex`. Tailwind CSS (`tailwindcss`) builds styles through PostCSS and `@tailwindcss/postcss`. ESLint uses eslint-config-next, and Prettier formats the workspace. | [Workspace](../package.json) · [Web](../apps/web/package.json) · [UI](../packages/ui/package.json) |
| Test the browser UI | Vitest runs component tests using jsdom and `@vitejs/plugin-react`. Testing Library supplies `@testing-library/react`, `@testing-library/user-event` and `@testing-library/jest-dom`. Playwright (`@playwright/test`) drives Chromium for end-to-end tests. | [Component tests](../apps/web/package.json) · [Browser tests](../e2e/package.json) |

For exact versions of direct and transitive packages, see the [Python lockfile](../uv.lock) and
[JavaScript lockfile](../pnpm-lock.yaml). System images, CI checks, optional research QA tools and
licences are documented in the [Dockerfiles](../deploy/docker/), [CI workflow](../.github/workflows/ci.yml),
[QA guide](tutor-qa.md) and [licence inventory](licensing.md).

## A. Symbolic computation (`packages/engine`)

- **Parsing** (`latexparse.py`, `textparse.py`, `build.py`). SymPy's own LaTeX parser returned
  ambiguous trees for common inputs (for example `\sin^2 x + \cos^2 x`), and `sympify` uses `eval`.
  Minerva therefore parses LaTeX with a small recursive-descent grammar and text with Python's
  `ast` module under a strict whitelist, building SymPy objects through `Builder`, which also
  enforces size, depth, digit-count and exponent limits *before* SymPy evaluates anything.
- **Sandbox** (`sandbox.py`). Every operation runs in a child process from a pre-warmed
  `forkserver`, with a wall-clock timeout, `RLIMIT_CPU`/`RLIMIT_AS` (Linux), a concurrency
  semaphore and kill-on-timeout. Failures surface as `resource_limit`, never as guesses.
- **Operations** (`ops.py`, `service.py`):
  - `simplify`: SymPy `simplify`, then `verify_equal` (numeric sampling that respects assumptions,
    plus a symbolic zero test). Statuses: `ok`, `unchanged`, `not_verified`, `parse_error`,
    `resource_limit`, `internal_error`. The API and the chat tool no longer call it directly: they call
    `transform` (below), which includes it as one of its moves.
  - `transform` (`transform.py`, `Engine.transform`): a bounded search for a chain of rewrites toward a goal
    (`simplify`: fewest operations; `expand`; `factor`; `rewrite` in a given set of functions). Moves are the
    handbook rules proposed by retrieval (each at every place it matches, from `ops.rule_rewrites`; read right
    to left only if the right side binds every variable and is not a bare number or symbol) and SymPy's
    `simplify`/`expand`/`factor`/`cancel`, labelled as SymPy moves. A move enters the search only after
    `verify_equal(..., symbolic=False)` agrees at assumption-respecting points; rules whose conditions are not
    provable are reported (`blocked`), never applied. Beam width 4 (cap 6), depth 4 (cap 6), 8 verifications per
    state, a visited set, a size cap on intermediate results, a stop after two levels without a better cost, and
    the 0.7 x timeout budget rule of `op_identities`. Expanding or factoring may not introduce functions other
    than the input's (and their companions: sin/cos, sinh/cosh). The chain that is reported is re-verified step
    by step and end to end with the symbolic zero test added, and the two kinds of evidence are reported
    separately. Statuses: `ok`, `unchanged` (nothing verified is better; says that this does not show that none
    exists), `conditions_not_satisfied` (the only improving identities are blocked), `unsupported`,
    `parse_error`, `resource_limit`.
  - `series` (`series.py`): Taylor polynomial about a finite real point, order 1 to 12, from `sympy.series`.
    Shown only if both checks pass, computed from the original function with mpmath at 80 digits at random
    values of every other symbol: (1) the coefficients against a Cauchy-integral estimate (64-node trapezoid
    rule on circles; trusted at the first radius where the estimates at r and r/2 agree, so a pole inside a
    circle is never mistaken for agreement, tolerance per coefficient so a wrong high-order term cannot hide on
    a small circle), and (2) the remainder |f - P| falling at least as h^(order+1) along real (and, for a
    variable that may be complex, imaginary) directions. A pole, branch point, logarithm or `|x|` is
    `unsupported`; a failed leg is `not_verified` and shows no formula. The measured-error table is a
    measurement at a few distances for expressions with no other symbols, not a bound.
  - `integrate` (`integrate.py`): `sympy.integrate` proposes an antiderivative; it is accepted only if a
    40-digit numerical derivative of it (real and, for a complex variable, imaginary direction) agrees with
    the integrand at assumption-respecting points. `Piecewise` results are checked branch by branch
    (equality cases are substituted into both sides; a case that cannot be sampled gives `not_verified`).
    A leftover `Integral` is `unsupported` ("no closed form found; this does not prove none exists").
    `simplify(F' - f) == 0` is reported separately as extra evidence. With both bounds (numbers, `oo`,
    `-oo`) it computes a definite integral instead and verifies it by independent adaptive quadrature
    (mpmath, 30 digits) at sampled parameter values, not by the fundamental theorem, which fails for a pole
    inside the interval. A quadrature with a large error estimate, or a non-finite or huge integrand on an
    interior grid, never counts as agreement; SymPy's convergence conditions that the declared assumptions
    do not imply give `conditions_not_satisfied`; divergent or undefined results show no value.
  - `matrix_calculus` (`matrix/`, `Engine.matrix_calculus`): evaluate, simplify, differentiate, integrate or
    evolve an expression in declared, noncommuting matrices (an abstract size or explicit entries) and their
    exponentials. A matrix may depend on the variable (`depends_on`, or visible in explicit entries; `A(t)` is
    never read as `t` times `A`).
    `expressions.py` turns the parsed SymPy tree (declared names are noncommutative symbols) into a normal form
    (sum of scalar x ordered product of matrices and exponentials of sums of scalar multiples of matrices) and
    rejects everything else as `unsupported`; dimensions are checked on every product and sum. `methods.py` is a
    deterministic registry tried in a fixed order: `evaluate_explicit`, `exp_explicit`, `exp_merge_commuting`, `exp_derivative`,
    `exp_frechet_derivative` (`frechet.py`: d/dt exp(X) as the Frechet integral when X and X' are not known to
    commute, never rewritten as X' exp(X)), `evolution_commuting` and `evolution_numeric` (`evolution.py`:
    dU/dt = A(t)U, U(t0) = I, the closed form exp(integral of A) only for a generator that commutes with itself
    at all times, else a verified numerical solution on a span the user gives),
    `integrate_polynomial`, `exp_integral_invertible`, `duhamel` (`duhamel.py`: e^{(as+b)A} M e^{(-as+d)A} ds, a
    closed form when M commutes with A, else the block-matrix form; its Sylvester equation is singular and never
    solved), `sylvester_reduction` (the equation
    `aPX + cXQ = F(b) - F(a)` for `X = int e^{(at+b)P} C e^{(ct+d)Q}`, solved when the Kronecker operator is
    provably invertible), `block_exponential` (Van Loan: `X` from one block-matrix exponential, no invertibility
    or diagonalisability) and, last, the equation alone. Each method states its pattern, requirements and limits
    and verifies its own result with `verify.py` (numeric leg decides; exact series leg reported separately).
    The language model only fills in the declarations and explains the card; handbook `method.matrix.*` entries
    (stated) document the techniques and are retrieved by the features the engine emits (`matrix:*`). Every
    result carries `MatrixDiagnostics` (methods tried and what each answered, sizes, where commutation came from,
    stage times, precision, tolerance, largest residual, fallback and failure codes, `trace_id`) and never any
    name, entry, expression or bound; the API passes its `request_id` (in chat, plus the tool call id) as the trace id.
  - `geometry` (`geometry/`, `Engine.geometry`, `POST /v1/compute/geometry`, chat tool `geometry`): metric,
    inverse, determinant, Christoffel symbols, Riemann/Ricci/Einstein tensors, Ricci scalar, Kretschmann and
    Ricci-squared invariants, symbolic geodesic equations, covariant derivatives and index raising/lowering of
    a tensor field, in explicit coordinates (at most 4) with real coordinates and optional declared functions
    of them (`Builder.functions`, `strict_calls`). `setup.py` parses and validates (square, symmetric,
    non-degenerate); `compute.py` runs memoised, timed stages with size and deadline guards before every
    uninterruptible `simplify`; `numeric.py` is a second, independent route (lambdified metric at 50 digits,
    central differences, formulas written again); `verify.py` decides what is shown: a quantity needs all its
    numeric legs (agreement with the numerical recomputation, metric compatibility, curvature symmetries and
    Bianchi identities, a divergence-free Einstein tensor, Euler-Lagrange equations for geodesics through
    `lagrangian.derive_expr`), while symbolic legs (for example `R_{abcd}` from second derivatives of the metric)
    are reported separately. Conventions, assumptions, signature (only if decided), restrictions (`domain.py`)
    and per-stage diagnostics are part of the result. The geometry travels with each request; nothing is stored
    server-side, so tool calls stay replayable. `killing.py` adds `killing_vectors` (an exact nullspace search of
    the Killing equation within a stated family of lowered components, each vector shown only if the Lie
    derivative of the metric by central differences vanishes) and `geodesic_constants` (the charges built from
    them, each checked by `Flow.verify` on the geodesic Lagrangian). `geometry/benchmark.py` is the reproducible benchmark
    (`docs/geometry-benchmark.md`, `docs/benchmarks/geometry.json`).
  - `ode` (`ode/`, `Engine.ode_analyze`, `ode_solve_symbolic`, `ode_solve_numerical`, `POST /v1/compute/ode/*`, chat tools of the
    same names): reading of derivative notation (`reading.py`, the only place it is interpreted), exact classification and
    ranked methods (`analyze.py`), closed forms (`symbolic.py`), SciPy initial- and boundary-value solvers
    (`numerical.py`, `boundary.py`), Taylor and perturbation solutions (`approximation.py`), equilibria and phase plane
    (`qualitative.py`) and cross-method comparison (`compare.py`). `verification.py` holds the checks and imports nothing
    from the solvers it judges. Overview and limits: `docs/ode.md`; reference problems: `ode/benchmark.py`.
- `creative_telescoping/` finds and proves telescoping relations for parameterised integrals: `integrand.py`
  (eligibility from rational logarithmic derivatives), `search.py` (the ansatz ladder behind a `Telescoper`
  protocol), `certificate.py` (exact proof plus vetoing numerical legs), `boundary.py` (convergence and boundary terms from
  the declared assumptions), `ode.py` and `evaluate.py` (the equation, its checked solution, constants from verified
  initial values) and `benchmark.py`. Endpoint `POST /v1/compute/telescoping`; chat tool `creative_telescoping`; workbench
  page `/workbench/telescoping`. See `docs/creative-telescoping.md`.
- `integration_strategy/` sits behind `integrate`: `detect.py` (techniques from the expression tree), `transforms.py`
  (substitution, parts, trigonometric rewrites, partial fractions, parity, reflection, Frullani, Schwinger, parameter
  differentiation), `explore.py` (bounded exploration, every candidate verified against the original integrand),
  `numeric.py` (a labelled estimate) and `benchmark.py`. See `docs/integration-strategies.md`.
- `approx/` approximates an expression by a simpler one in the regime the user names. `operation.py` dispatches on a
  `method`; `strategy.py` is the deterministic `auto` (rules over the shape of the request, at most three methods tried,
  every rule reported). Symbolic: `expand.py` (Taylor, Laurent, asymptotic, perturbation), `leading.py` (leading terms,
  limits), `multivar.py`, `composed.py` (integral, root and inverse-function expansions), `laplace.py`. Numerical on an
  interval: `interval.py` (the reference function on two disjoint grids, domain scan, error measurement), `pade.py`,
  `chebyshev.py`, `legendre.py`, `fourier.py`, `piecewise.py`, `compare.py` (candidates and the simplest that meets a
  tolerance). Numbers and sums: `cfrac.py`, `sums.py` (Euler-Maclaurin, acceleration). Each result is decided by a check
  that does not use the route that built it. Endpoint `POST /v1/compute/approximation`; chat tool `approximation`
  (the card's form posts the user's numbers through the direct route); workbench page `/workbench/approximation`.
  See `docs/approximation.md`.
- `variational/` is the general variational calculus: `jets.py` (the jet space and its total derivative), `setup.py`
  (strict reading of a functional), `firstvar.py` (integration by parts, Euler-Lagrange expressions, boundary
  coefficients), `boundary.py`, `verify.py` (finite-difference checks of the original action), `action.py`,
  `pathvalue.py` (paths with corners, pieces or a singular end) and `paths.py` (trial paths), `secondvar.py` and `classify.py`, `hermite.py` and `cheb.py` (the two stationary-path
  methods), `stationary.py`, and `benchmark.py`. Endpoint `POST /v1/compute/variation`; chat tool `variation`
  (it evaluates the action along paths and values from the user's messages, labelled when no message states them; every
  other number reaches it only through the card's direct route); workbench mode that saves each action as a derivation
  step. See `docs/variational-calculus.md`.
  - `statmech` (`statmech/`, `Engine.statmech`, `POST /v1/compute/statmech`, chat tool `statistical_mechanics`):
    partition functions and thermodynamics of explicit systems: a list of levels, a level family (finite or
    infinite sums, proved convergent by the ratio test), a density of states (the verified definite integrator),
    a separable classical Hamiltonian, a Hermitian matrix (spectral decomposition, operators never assumed to
    commute), particles with Bose, Fermi or classical-counting statistics (grand canonical), and a periodic chain
    (transfer matrix); optionally N independent copies, and microcanonical counting of microstates. One generic
    route derives the quantities: differentiate ln Z (or ln Xi) with a validated held-fixed set. Thermal averages,
    fluctuation-response relations, numerical evaluation with sweeps, and approximations that report their
    assumptions, order, validity and a measured error (high- and low-temperature expansions, Stirling, the
    thermodynamic limit of a chain) follow. `oracle.py`, `quantum.py`, `grand.py`, `micro.py` and `lattice.py`
    each hold a second, independent route (direct enumeration with log-sum-exp and a tail test, adaptive
    quadrature with an error estimate, `mpmath.expm`/`eigh`, occupation-number enumeration, brute force over every
    chain configuration, fourth-order finite differences of the enumerated quantity); `canonical.py` decides what is
    shown (a formula needs every numeric check to agree; a symbolic zero is reported separately). The phase-space
    cell, indistinguishable copies and numerical values are the user's: they are not arguments of the chat tool and
    arrive through the card (`/tools/statistical_mechanics`). Refusals carry one of an enumerated list of reasons.
    `statmech/benchmark.py` is the closed-form corpus (`docs/statmech-benchmark.md`,
    `docs/benchmarks/statmech.json`); see [statistical-mechanics.md](statistical-mechanics.md).
  - `differentiate` (`differentiate.py`): `sympy.diff` one order at a time, for one to four variables
    and a total order up to 10 (mixed partials included). Every step is compared with a 40-digit
    central finite difference of the previous expression at assumption-respecting random points;
    a complex variable is checked along the real and the imaginary direction, so `|z|`, `re`, `im`
    and conjugates come back `unsupported` ("declare the variable real") instead of as a formula
    that only looks like a derivative. There is no symbolic-zero leg: no independent symbolic test
    of a derivative exists, and the report says so. A derivative that fails the check is
    `not_verified` and never shown; one that grows past the size cap is `resource_limit`. Input
    expressions are whatever the parsers accept (no undefined functions `f(x)`, integrals or `d/dx`
    notation). A derivative that contains a Dirac delta or step (second derivative of `|x|`) is
    `unsupported`: the pointwise check compares 0 with 0 away from the jump and proves nothing about
    a delta. Such results belong to `distribution`.
  - `apply_rules`: for each candidate rule, match its left-hand side against every subexpression
    (with a `rest` wildcard for sums/products), reject matches that invent structure, check the
    rule's conditions against the declared assumptions, rewrite, and verify the rewrite.
  - `tensor_canonicalize`: `sympy.tensor.tensor` Butler-Portugal canonicalization (monoterm
    symmetries only).
  - `dimensions.py`: units as exact exponent vectors over the SI base units (base units, a fixed table of
    coherent derived units, named quantity kinds; no conversion) and dimensional consistency of equations
    (used by handbook checks and the `check_units` tool).
  - `pi_groups.py` (`dimensional_analysis`, `check_units`): dimensionless groups as the null space of the
    dimension matrix, each re-checked by rebuilding it as an expression and taking its dimension. With an
    unknown it reports `determined`, `up_to_function` or `missing`; for `missing` it gives the dimension the
    absent quantity must carry (verified by re-solving with it appended) and the handbook constants, alone or in
    pairs, that close the gap. It does not determine the function of the groups, dimensionless constants, or
    whether the list of quantities is complete.
  - `lagrangian.py` (`analyze_lagrangian`): `derive` builds the Euler–Lagrange equations, momenta and (for an
    invertible mass matrix) the accelerations with SymPy; `check_equations` then confirms every equation by
    nested numerical differentiation of the lambdified L along random cubic paths (`verify.euler_lagrange_check`,
    mpmath, no SymPy differentiation), and an unconfirmed equation makes the whole report `not_verified`.
    `find_conserved` finds cyclic coordinates, energy and rotations of coordinate pairs and verifies each on
    the equations of motion.
  - `invariants.py` (`search_invariants`): constants of motion beyond the Noether families. The ansatz
    C = Σ f_α(q) q̇^α (|α| ≤ D; f a product of powers q^a, |a| ≤ P, and for declared angles 1, cos, sin up to a
    harmonic) turns dC/dt = 0 on the equations of motion into a linear system for the coefficients over the field
    of the parameters (exact, no floats; cos²+sin²=1 is reduced). The nullspace modulo the known constants
    (cyclic momenta, energy, rotation charges, 1 and their products in the ansatz) is reported, and each
    candidate is checked again with the same `verify_constant` as `find_conserved` (symbolic zero and numeric
    points); anything that fails is dropped. It reports the exact family searched and that finding none proves
    nothing beyond it. Autonomous Lagrangians with rational accelerations only (square roots are `unsupported`),
    at most 3 coordinates and 500 unknowns (`resource_limit` above).
  - `flow.py`, `discovery.py`, `independence.py` (`discover_invariants`): the adaptive generalisation, for a
    Lagrangian or a Hamiltonian; see [conserved-quantities.md](conserved-quantities.md). `invariants.py` stays as the
    fixed-ansatz baseline.
  - `motion.py` (`integrate_motion`): numerical solution of those accelerations for given parameter values,
    initial conditions and time span, optionally for 2–6 values of one parameter. Pure-Python float adaptive
    Dormand–Prince 5(4) (relative tolerance 1e-12; no SciPy). A run keeps its trajectory only if (1) a fixed-step
    RK4 run with a step of a quarter of the primary's smallest accepted step in each segment agrees at every
    sample (1e-6, relative to each component's range), (2) integrating back from the end recovers the start
    (1e-6), and (3) every constant of motion verified by `find_conserved` drifts by less than 1e-6. Otherwise the
    run is `not_verified` and carries no data (chaotic or stiff motion over a long span, singularities);
    exceeding the step cap or the time budget is `resource_limit`. Parameters and initial values must respect
    the declared assumptions; a missing or unknown parameter is a `parse_error`; a singular mass matrix is
    `unsupported`. Stored series are rounded to 10 significant digits and capped at about 20 000 numbers.
    A bare LaTeX application like `V(r)` in a Lagrangian is ambiguous. Use `V\cdot(r)` for multiplication,
    or write the potential explicitly in the declared coordinates. Grouped LaTeX products such as
    `m(x^2+y^2)` remain multiplication, so use an explicit potential formula for a compound argument as well.
    The mechanics tool returns the Lagrangian as read alongside the checked results.
    In chat, when the user explicitly names an arbitrary function or potential, its application is refused
    even with a compound argument in any tool call that takes a Lagrangian. For radial rotation, the reply
    can check the structural identities of the stated transformation.
    Not covered: field Lagrangians, generalised forces (damping, driving not derived from L), constraints,
    stiff solvers, sweeping initial conditions.
  - `distributions/` (`distribution`: simplify, integrate or differentiate with `DiracDelta` and `Heaviside`).
    Pointwise sampling cannot see a delta (it is 0 at every sample point), so every other operation
    refuses distribution input as `unsupported` (`ops.parse_expression`), `verify_equal` never passes it, and
    the claim checker leaves such statements `unverified`. Input uses explicit names
    (`\operatorname{DiracDelta}(x-a)`, `DiracDelta(x)` in text). `\delta(...)` and `\theta(...)` stay symbols
    everywhere except in this operation, where the user is asked once ("is that a Dirac delta?", reason
    `notation_unconfirmed`) and the answer (`notation`) comes from the card's buttons or the workbench, never from
    the model; a confirmed reading then takes exactly the path of the explicit names. Two legs,
    reported separately: (1) the exact conditions of each identity, decided symbolically from the declared
    assumptions (`normal_form.py`): the variable and every symbol in an argument is real; `\delta(g(x))` for a
    polynomial `g` needs all real roots in closed form, each provably simple (`g'(x_i)` nonzero), a scale factor
    provably nonzero (sign decided or `|a|` kept), the multiplier defined and continuous at the root, each root
    provably inside, outside or (with an explicit `endpoint` convention) on the limits. Repeated roots are
    `singular_root`, undecided conditions `assumptions_insufficient`, a delta on a limit without a convention
    `integration_domain_ambiguous`, other forms `unsupported_distribution`. (2) An independent pairing
    (`pairing.py`): the input is regularised (Gaussian for the delta, erf for the step), integrated against
    six Gaussian-windowed test functions with a fixed quadrature at three halving widths and Richardson
    extrapolated; the limit must equal the action of the result, with delta positions taken from a numerical
    root finder. Failure is `not_verified` and nothing is shown. Wording: "equal as distributions", never
    "proved" or "sampled". The pairing is supporting evidence. Each step cites a handbook entry of verification
    level `distributional` (`data/entries/distributions.yaml`, no `rule`: the pointwise rule search never
    applies them). Stage events (parsed, identities identified, transformation selected, assumptions
    evaluated, verification attempted, accepted or rejected, completed) travel in the result's
    `diagnostics` because the sandbox child cannot log; the API turns them into allow-listed log lines (trace id,
    operation, stage, status, duration, enumerated reason) and never logs expressions. Benchmark:
    `docs/distribution-benchmark.md`.
  - For spherical fields $h(r)\hat{\mathbf r}/r^2$ and potentials $u(r)/r$,
    [the radial profile check](../packages/engine/src/minerva_engine/vector/radial_weak.py)
    builds smooth functions from sums, products, integer powers, exponentials, sines and cosines.
    Reciprocals require a denominator known to be nonzero on $[0,\infty)$.
    [The distributional calculation](../packages/engine/src/minerva_engine/vector/singular_fields.py)
    checks the ordinary derivative away from zero and the limiting flux separately. The point
    coefficients are $4\pi h(0)$ for divergence and $-4\pi u(0)$ for the Laplacian.
    [Independent quadrature](../packages/engine/src/minerva_engine/vector/weak.py) compares both
    contributions with the input field using four smooth test functions supported in the unit ball.
    The cutoff and its derivatives vanish at the boundary, so the checks also apply to growing fields.
    Two finite-radius flux checks and the classical finite-difference check must agree as well.
  - `spacetime.py` (`spacetime_kinematics`, `POST /v1/compute/spacetime-kinematics`) checks collinear
    Lorentz transformations of named `(t, x)` events. The direction is the signed target velocity in
    source coordinates, and a named event sets the target origin. The inverse check uses null
    coordinates. Ordered event pairs carry their interval and frame-specific ordering, with elapsed
    inertial clock time only for a timelike or coincident pair. Piecewise inertial worldlines use
    explicit before and after velocities at named joins. A distance intersects both lines on one
    frame's simultaneity slice and independently checks the intersections with the transformed slopes.
    A request for the slice after both joins uses the last join in that frame. The report echoes the
    two input velocities for each worldline and names the selected segments, corresponding velocities,
    and whether both are at rest in the measuring frame. Optional
    ideal-clock offsets are zeroed at each line's join and checked against the interval on its selected
    segment. Unknown order may be reported for a comparison; an ambiguous segment refuses the slice.
  - `vector/` (`vector_calculus`: gradient, divergence, curl, scalar and vector Laplacian, dot, cross and triple
    products, directional and partial derivatives, Jacobians and conversion of explicit fields, in Cartesian,
    cylindrical and spherical coordinates). A vector expression is an ordinary SymPy tree (`expressions.py`):
    vector fields are noncommutative symbols, the operators are inert heads (`Grad`, `Div`, `Curl`, `Lap`, `Dot`,
    `Cross`, `Pd`, `Adv`, `Pos`, `Unit`) that never evaluate, and `kind_of` types every node, so the product of two
    vectors or a gradient of a vector is a `parse_error` (`parse.py` extends the strict scalar parser; `\nabla`
    acts on the one factor after it). Fields are declared (`FieldDecl`: arbitrary functions of the coordinates, and
    of `t` if the user says so, or explicit components in text syntax); every symbol must be a coordinate, `t`, a
    declared field or a declared constant. Two routes, kept apart: the exact result (`lower.py`) uses scale factors
    and the orthonormal frame; the independent check (`numeric.py`) evaluates the *input* at Cartesian points by
    nested central differences in mpmath on random smooth fields, finding the frame by differencing the map
    `x(q)`, so a dropped scale factor cannot agree with it. The result is shown only if that check passes and is
    worded "numerically checked": the evaluated result carries no symbolic proof. The chat tool labels the
    final vector with the parsed expression. For nested cross products it can also report direct inner crosses
    of named explicit vectors, each independently checked within the request's remaining budget. A bounded request
    for a component check can close directly from these verified values when the requested grouping, vector
    components and assumptions match the call. Questions that ask for an explanation continue through the model.
    Smoothness is never assumed:
    derivatives of an abstract field are *jets* (one plain symbol per ordered word of derivatives), merged only for
    fields the user declared `c2`/`smooth`; a result that would need `d/dx d/dy f = d/dy d/dx f` is
    `conditions_not_satisfied` with `blocked`. The axis and origin are reported as restrictions. Benchmark:
    `docs/vector-benchmark.md`; outside oracles in `docs/reference-benchmark.md`.
    Controlled steps (`steps.py`) extend the same operation: the handbook's vector identities (`math.vector_calculus`)
    are proposed to a typed matcher (`rules.py`), applied at a chosen part and accepted only if the exact component
    residual of the *whole* expressions before and after is zero and the Cartesian reading agrees (`context.py`); a
    field equation supplied by the user is a premise and makes the result conditional; `derive` is a bounded search.
    Electromagnetism (`em.py`) builds on that: Maxwell's equations are handbook field equations (dimensional level, units
    only) that a user adopts as premises; a named derivation (wave equations in vacuum, charge conservation, Poynting's
    theorem, gauge invariance, Poisson and Laplace) is a set of routes found by the same search, each identity step
    verified, combined algebraically, then evaluated on exact solutions of the premises (plane waves, fields from random
    potentials with their sources). A result that used a premise is conditional on it and is never called an identity.
    Integrals (`integrals.py`) take a domain the user gives (a parametrised curve or surface, a coordinate box) and an
    explicit field: each value is an exact pull-back integrated by SymPy against an independent quadrature of the input
    read in Cartesian coordinates; the gradient, divergence and Stokes theorems are reported as two separately computed
    sides with their hypotheses marked established, checked (a finite scan) or not established, and a pole on the domain
    refuses the theorem.
  - `indexed/` and `stats/` (operations `sums`, `expectation`, `statistical_model`; benchmark
    `docs/statistics-benchmark.md`). Finite sums, products, indexed data (`x[i]`) and `E`/`Var`/`Cov` are read only when
    an operation opts in (`Builder(allow_sums=..., random_variables=...)`); every pointwise checker refuses them
    (`indexed/guard.py`), because one sample per symbol gives every `x[i]` the same value. `sums` verifies a rewrite on
    explicit expansions at several sizes (`indexed/instantiate.py`), `expectation` on explicit finite joint
    distributions that are dependent unless independence is declared (`stats/pmf_check.py`), and a result that used a
    declared independence is `conditional`. `statistical_model` derives moments (integration/summation, with
    absolute convergence established first), the log-likelihood and score, maximum-likelihood estimators (triangular
    score systems, checked against a direct numerical log-likelihood, `global` only with a proof of concavity),
    Fisher information (as -E[Hessian], checked against the variance of the score) and posteriors (kernel matching, no
    conjugacy table), from a registry that holds only parameters, constraints, support and density
    (`stats/families.py`). Single-parameter posterior updates take an explicit prior. With a known Normal
    mean and an inverse-gamma prior on the variance, use `estimate: ["v"]` and likelihood parametrization
    `variance`. For the standard deviation, use `estimate: ["sigma"]` with likelihood parametrization `sd`
    and set `parametrization: sqrt` in the `inverse_gamma` prior. This carries the prior through
    `v = sigma^2` with Jacobian `2 sigma`. Both prior forms use positive shape `alpha` and scale `beta`
    in `exp(-beta/v)`. The engine reports the normalized posterior density and positive support after
    independent quadrature of the normalizing constant and density. A Normal variance update can also report its
    checked standard-deviation marginal. With both mean and variance unknown and a conjugate joint prior,
    select `normal_inverse_gamma` with `m0`, `kappa0`, `alpha` and `beta`, use the Normal variance
    parametrization, and list both `mu` and `v` in `estimate`. The joint prior gives the mean a conditional
    Normal variance `v/kappa0`. Supply the finite numeric observations. Completing the square gives the
    joint posterior and independent integration checks the Student t mean, inverse-gamma variance and
    transformed standard-deviation marginals.

    When both mean and variance are unknown, a finite sample with `estimate: ["mu", "v"]` accepts
    an explicit `normal_inverse_gamma` prior. Its four parameters describe the conditional Normal
    mean `m0`, conditional variance `v/kappa0`, and inverse-gamma shape `alpha` and scale `beta`.
    The result includes the marginal Student t for the mean and the positive-support marginals for
    the variance and standard deviation.

    Chat also reads an explicit finite declaration of this model when the data vector, iid Normal
    model, inverse-gamma shape and scale, conditional Normal mean and variance multiplier, and
    positive-square-root convention are all supplied. It passes those values to `statistical_model`.
    A changed prior convention, missing independence or unrecognized qualifier leaves the choice
    with the agent.

    Hypothesis tests have two entry points. A standalone request to derive a single named test routes
    to its cited handbook record (`test.<name>`). The authenticated compute endpoint and chat tool
    `hypothesis_test` run finite observations in the sandbox, under explicitly confirmed sampling
    premises. The statistic, reference distribution, calibration and intermediate quantities travel with
    the result. Supported variants and input conventions are in [Deriving statistical tests](hypothesis-tests.md).

    `linear_gaussian` handles one affine prediction or measurement update under a specified Gaussian
    prior and independent, zero-mean Gaussian noise. With at most eight input and output components,
    it reads explicit integer, decimal and fraction entries. Use strings to preserve the exact spelling
    of long decimals and fractions. Prediction accepts positive semidefinite process noise, including
    zero. Conditioning needs positive-definite prior and noise covariance. The sandbox computes exact
    means and covariances. An independent square-root or whitened least-squares factorization checks
    them numerically before the API or chat returns a result.

    `logistic_regression` derives the Bernoulli likelihood, its logarithm and the score from a
    finite binary design. Supply one real coefficient per column and state independence for several
    observations. An intercept needs an explicit column. Exact row derivatives are checked before
    an independent finite-difference comparison against the stable log likelihood.

    Matrix functions gain `gradient`, `jacobian` and `hessian` (`matrix/mexpr.py`,
    `matrix/gradient.py`): differentials over the reals, checked by central differences, with the symmetric-matrix
    convention stated.
- **Extension point:** a future Cadabra or SageManifolds backend implements the same operations
  behind the engine interface, in its own process (see `docs/licensing.md`).

## B. Knowledge base (`packages/knowledge`)

- Source of truth: YAML (`data/chapters.yaml`, `data/entries/*.yaml`), validated by Pydantic models
  (`models.py`). Adding content is adding YAML.
- Entry kinds: identities (with `rule`), derivatives, integrals, series, symmetries, equations,
  constants, theorems. Each declares a `verification` level, and `checks.py` runs the matching
  checker for every entry in the test suite, so a wrong entry cannot be merged and an entry cannot
  claim more than it was checked for. `stated` entries are literature records, never applied.
- Retrieval (`kb.py`): a `Retriever` protocol with an `Fts5Retriever` (SQLite FTS5, BM25 over title,
  keywords, tags, text, plus structural feature tokens such as `f:log` or `op:square` derived from each
  rule's left-hand side). The optional [hybrid retriever](#handbook-search) combines text matches with Ollama embeddings.
  Retrieval only **proposes**; the engine decides.
- `identities.find_identities` orchestrates: features (sandbox) → candidates (FTS5) → apply (sandbox).
  `identities.simplify_expression` / `transform_expression` do the same for chains: candidates come from
  both sides of each rule (`SearchQuery.sides="both"`, an `rhs_features` FTS5 column that ordinary search
  ignores) plus a second round for the functions those rules can introduce; the engine runs the search and
  every cited rule is returned with its handbook entry (`entries`). If the search itself is hard-stopped,
  `simplify_expression` falls back to SymPy's simplification alone and says so.
  The matcher (`engine/ops.py`) discards matches that invent roots, reciprocals or `I`, and matches that
  bind a variable used only as `n*w` (like the `a` in `sin(2*a)`) to a fraction of the input.
- Generated entries (`generate.py`): `data/entries/generated_*.yaml` are written by
  `python -m minerva_knowledge generate` from seeds in `generate.py`; edit the seed, never the YAML.
  A candidate is written only if it round-trips through the text parser, validates, is not a duplicate,
  passes its own check (`symbolic` only with a symbolic zero) and the engine applies it to its own
  left-hand side. The test suite fails when the committed files differ from a fresh generation.
- Benchmark (`benchmark.py`, `data/benchmark/identity_cases.yaml`, `transform_cases.yaml`): hand-written
  expression → expected/forbidden identities, retrieval rank/recall/MRR over the same cases, and multi-step
  cases (goal, accepted forms, rules that must or must not appear, SymPy-simplify-only baseline), run with
  `python -m minerva_knowledge benchmark`; results and limits in `docs/handbook-benchmark.md`.
- Matrix benchmark (`matrix_benchmark.py`, `data/benchmark/matrix_cases.yaml`): hand-written matrix calculus cases
  (existing behaviour, Frechet derivatives, Duhamel integrals, evolution operators, known-unsupported cases, limits)
  → status, method, result kind, `evaluated`; reports coverage per group, verification success, method-selection
  accuracy, median/p95/max time, resource limits, residuals and the observed order of the RK4 cross-check, with
  `python -m minerva_knowledge matrix-benchmark [--repeat N] [--trace] [--convergence] [--section L --out F]`;
  baseline and after in `docs/matrix-benchmark.md`.

### Handbook search

Chat and the handbook page share a knowledge base. Choosing a chat tool and finding a handbook entry
are separate decisions. For instance, a request for the Schwarzschild curvature can go straight to
the geometry tool. It does not need a handbook hit.

| Request | How Minerva finds candidates | What establishes the result |
| --- | --- | --- |
| Search by topic | SQLite FTS5 ranks words with BM25. Optional hybrid search also compares the question with entry embeddings. | Each entry has a source and a verification level. A high search rank says nothing about validity. |
| Find an identity for an expression | The engine extracts features such as function names and powers. FTS5 matches these against indexed rules, even when hybrid search is enabled. | The sandbox matches the rule, checks its conditions and verifies the rewrite. |

The API uses FTS5 by default. With an embedding model configured, it builds entry vectors in the
background. For eligible text queries it combines lexical and semantic scores by default, with
reciprocal rank fusion available as an alternative. While vectors are loading or if the embedding
host fails, search falls back to FTS5. See the [API setup](../services/api/src/minerva_api/embedding.py),
[ranking code](../packages/knowledge/src/minerva_knowledge/dense.py) and [retrieval evaluation](retrieval-benchmark.md).

#### Enable hybrid text search with Docker Compose

Install an embedding model on an Ollama host reachable from the API container. Set
`MINERVA_EMBED_MODEL` in `.env` to its installed name. Set `MINERVA_EMBED_BASE_URL` to that host's
base URL, or leave it empty to reuse `MINERVA_LLM_BASE_URL` if it already points to Ollama.

The base Compose file does not forward these two variables. Add the following to a local
`compose.hybrid.yaml` alongside `docker-compose.yml`.

```yaml
services:
  api:
    environment:
      MINERVA_EMBED_MODEL: ${MINERVA_EMBED_MODEL:?Set an Ollama embedding model}
      MINERVA_EMBED_BASE_URL: ${MINERVA_EMBED_BASE_URL:-}
```

Start the API with both files and include both on subsequent Compose runs that recreate it.

```sh
docker compose -f docker-compose.yml -f compose.hybrid.yaml up -d api
```

The embedding host receives handbook entry text and eligible search queries. Use a local host to keep
that data on your machine. A chat model is optional for handbook search.

## C. The conversational agent (`services/api/src/minerva_api/agent/`)

The main interface is a chat. The language model plans, asks clarifying questions, searches the handbook
and explains; it never computes and never decides correctness.

### Tool selection

The [API defaults](../services/api/src/minerva_api/settings.py) enable deterministic routing
(`MINERVA_AGENT_ROUTING=true`) and automatic groups (`MINERVA_LLM_TOOLSET=auto`). They control
different decisions. Routing proposes a specific first call. Group selection determines which
tool definitions the model sees when it plans. The workbench bypasses both decisions.

1. **Try a direct call.** The [router](../services/api/src/minerva_api/agent/routing.py) checks for
   an explicit operation and enough information to supply its arguments. It can reuse a previous
   result when the reference is unambiguous. A keyword alone cannot trigger a calculation.
2. **Plan when needed.** If the router has no proposal or the tool returns an outcome the rule
   cannot accept, the [agent loop](../services/api/src/minerva_api/agent/loop.py) lets the model
   plan. In automatic mode, [tool groups](../services/api/src/minerva_api/agent/toolsets.py) grow
   with the conversation. Keywords in user messages, previous specialist calls and `load_tools`
   requests activate groups. The model can request another group, ask for missing assumptions or
   call a tool. Calling a registered specialist directly also activates its group.
3. **Validate and execute.** Routed and model-proposed calls both resolve references and pass
   through [tool validation](../services/api/src/minerva_api/agent/tools.py). A calculation can
   run directly in the engine. A rewrite can first retrieve candidate identities using structural
   features. A [handbook topic search](#handbook-search) returns sources with their verification
   levels. Search rank alone cannot establish that a rule applies.
4. **Return evidence.** The API sends the tool's card to the browser. The agent can use the tool
   summary to plan another step or explain the result. The API checks formulas in the explanation
   against available evidence. A failed check or an unresolved condition remains visible.

#### Experimental tool ranking

The [selector experiment](reliability/tool-fusion.md) ranks tool descriptions independently of
the production router. It combines lexical and semantic rankings with keyword groups and a model
vote. The [evaluation harness](../services/api/src/minerva_api/agent/evaluation/hybrid.py) can
replay suggestions to measure the effect of exposing one additional group. Configuring handbook
embeddings does not enable this experiment.

```mermaid
flowchart TD
    Query[Evaluation prompt] --> Rank[Rank tool descriptions<br/>BM25, LSA and MiniLM]
    Query --> Signals[Keyword groups<br/>and Qwen vote]
    Rank --> Fusion[Combine weighted scores]
    Signals --> Fusion
    Fusion --> List[Shortlist up to three tools]
    List --> Gate{Clear lead and<br/>similarity check?}
    Gate -->|Yes| Suggest[Suggest one tool]
    Gate -->|No| Abstain[Abstain from a single choice]
```

On 161 authored specialist prompts, the intended tool ranked first 148 times and in the top
three 159 times. These counts measure tool ranking. The [paired chat evaluation](reliability/hybrid-answers.md)
separately measures whether changing the available tools improved answers.

### Chat execution

- **Loop** (`loop.py`): the agent can make additional tool calls until it answers or reaches a
  step or time limit. Local Ollama and optional OpenRouter provide the chat model.
- **Tools** (`tools.py`): `search_handbook`, `get_entry`, `simplify`, `differentiate`, `integrate`, `series`, `matrix_calculus`, `geometry`, `ode_analyze`, `ode_solve_symbolic`, `ode_solve_numerical`, `find_identities`, `substitute`, `rewrite_part`, `isolate_variable`, `tensor_canonicalize`, `dimensional_analysis`,
  `check_units`, `solve_polynomial`, `statistical_mechanics`, `analyze_lagrangian`, `search_invariants`, `find_conserved_quantities`, `expand_motion`, `perturbation_solve`, `perturbation_series`, `check_trajectory` and `integrate_motion`. Each is a
  pure computation. `integrate_motion` reuses the engine's request model as its schema, and the prompt tells the model never to
  choose parameter values, initial conditions or time spans itself. The Lagrangian card has a form for them that
  posts to `POST /v1/chat/conversations/{id}/tools/integrate_motion`: the model is not involved (it works with
  `MINERVA_LLM_MODE=off`), the user's numbers go to the engine untouched, and the result is stored as an assistant
  message with the card and a trace step, so later turns see it. A tool returns a `Card` that the interface renders from the tool's own output, plus a compact
  text for the model. Bad or unknown calls become an error result the model can read, never an exception.
- **Honesty** (`segments.py`): after each turn, every formula in the model's prose is compared with the formulas
  that tool results and handbook entries of the conversation contain. Others are shown as *unchecked*.
  Equations the model writes are then tested (`engine/claims.py`): an equation is marked *contradicted*
  only if its sides differ by a nonzero constant; one that is merely false at generic points stays *unchecked*
  (it may be an equation to solve). One with a symbol on one side only or a time derivative (a definition,
  coordinate change, constraint or equation of motion) is a relation, which sampling cannot judge, so it stays
  *unchecked* with a note, unless definitions stated earlier in the conversation decide it
  by substitution (the note names them).
  An equation that mentions a matrix (declared by a tool call, as `noncommutative`, or in words) or uses transpose
  notation is never sampled: it stays *unchecked* (see AGENTS.md, "Claims about matrices").
- **Storage:** conversations and messages (per user, private); each assistant message stores its ordered blocks
  (prose and cards) and the tool trace so later turns have the same context.
- **Trace and debug report:** every agent request has a `trace_id` (header `X-Trace-ID`, every stream event, the stored
  message, the log). The loop records typed, content-free events (`agent/tracing.py`: `agent.started`, `llm.request`,
  `llm.response`, `tool.started`, `tool.completed`, `verification.completed`, `agent.retry`, `agent.stopped`,
  `agent.completed`) with monotonic timings, token counts when the host reports them, and a stop reason. Each stored
  assistant message carries `trace` (tool name, the arguments the model sent and the ones after `@rN` references were
  replaced, the text it read back, status, duration, an `evidence` record, an error category) and `debug` (trace id,
  model, prompt fingerprint, per-call timings, the events, how each equation the model wrote was tested). Failed turns
  are stored too. With "Debug mode" on, the chat shows a timeline and copies a Markdown report ending in a JSON block;
  `scripts/replay_trace.py` re-runs the recorded tool calls, or a whole turn with `--llm` (a follow-up with its stored
  context, rebuilt by the same `agent/turn_context.py` the chat route calls), and the `chat-trace-triage`
  skill says how to classify the result. This is conversation content: it is shown and stored only with the
  conversation, under its access and deletion rules. The server log holds no content at any setting: `chat_turn` and
  the events carry identifiers, counts, durations and fixed vocabulary. See [observability.md](observability.md).
- **Reliability of the loop:** a turn ends with an explicit stop reason; an identical call is not run twice; a model call
  that fails before any output is retried once; unusable tool calls get one correction; verified results can be reused
  as `@rN` instead of being retyped; a formula is marked verified only if a verified result produced it (the user's own
  input, handbook entries that are only stated and identities that were not applied are marked *quoted*).
  Matrix calculus results add `MatrixDiagnostics` (methods tried, stage times, tolerance, residual, fallback and failure codes) without names or entries; the engine takes its `trace_id` from the active trace (or, for `POST /v1/compute/matrix`, the request id), and the log fields it adds are enums and numbers only.
- **Input layer and recovery** (see [agent-reliability.md](agent-reliability.md)): between what a model sends and
  what the engine runs there is deterministic code, from closed lists, with no guessing. A call's arguments are
  repaired in shape (`agent/arguments.py`), cleaned of transport damage (`agent/mathinput.py`,
  `engine notation/transport.py`), and the engine reads derivative spellings of declared coordinates through one reader
  (`notation/derivatives.py`) or refuses with a typed `InputCode`. The result tells the model what was read
  (`input:`/`input cleaned:` lines) or why not (one `diagnostic:` JSON line; only the code is logged). The loop then
  applies `agent/recovery.py`: one re-run with the other strict parser when the text is of the other syntax, a canonical
  call key so an equivalent call that ran or failed is not run again, and a budget of consecutive failures per tool.
  Verification is never touched. `scripts/eval_corruptions.py` applies every known model mistake to every benchmark
  reference call and requires the clean result or a typed refusal.
- **Models:** `MINERVA_LLM_MODE` is `off`, `ollama` (your own host: `MINERVA_LLM_BASE_URL`, `MINERVA_LLM_MODEL`) or
  `scripted` (deterministic stand-in for tests and UI work, development only). `scripts/eval_models.py` measures a
  model's tool-calling and honesty through the real loop on a fixed benchmark (`agent/evaluation/`: cases as data, scoring,
  failure classes, JSON and Markdown reports, baseline comparison; see [observability.md](observability.md)); interpretation
  in `docs/model-evaluation.md`.
- **Transport:** `POST /v1/chat/conversations/{id}/messages` streams server-sent events (`text`, `tool_call`, `card`,
  `message`, `error`, `done`).
- **Browser continuity:** chat loads and streamed events are bound to the conversation view that started them; a
  late response cannot update a newly opened conversation. Unsent text drafts live in browser `sessionStorage`,
  separated by account and conversation, and are cleared at logout. Image uploads stay in memory. In the workbench,
  LaTeX and text syntax remain separate drafts; changing formats does not convert an expression.
- **Add image** (`vision.py`, `POST /v1/chat/formula-image`): the composer can read formulas from a picture. The
  browser shrinks and re-encodes it (dropping EXIF); the API checks size and magic bytes, and a vision model
  (`MINERVA_LLM_VISION_MODEL`, same Ollama host; empty hides the button) **transcribes** it to LaTeX and nothing
  more. `Engine.read_formulas` (sandbox) parses each candidate strictly and returns how Minerva reads it, without
  simplifying. The user confirms or edits in a panel and the formulas enter the draft as `$...$`; from then on they
  are ordinary user text. The picture is held in memory for the request only: never stored, never logged (the
  log line has status, duration and user id). Transcription quality depends on the model and is not scored yet.
  On a phone, "Take photo" is a second hidden file input (`accept="image/*" capture="environment"`: the platform's
  native camera; no `getUserMedia`, `Permissions-Policy` unchanged). A photo is shown with Retake / Use photo first and
  nothing is read or sent until Use photo; a chosen file (gallery, paste, drop) goes straight to the panel. Both
  buttons exist only when the server reads images. HEIC/HEIF is refused with a message (no decoder is shipped) and a
  cancelled camera changes nothing; the chat draft is never touched. Capture behaviour on real phones is not yet verified.

### Workbench continuity

The expression inspector parses with the same sandboxed engine as compute. It can show how the engine reads an
input and proposes a format conversion only when the two parses produce the same expression and record the same
denominators. For example, `x**2 + pi` can switch to LaTeX, while a fraction that cancels as it is read stays in
its source format if printing it would lose an exclusion.

Start a new calculation from a saved step or use **Continue in workbench** on a supported scalar chat result.
For example, after simplifying `(x**2-1)/(x-1)`, differentiating the result preserves the source exclusion
of `x = 1` on the saved derivative. Operations that need to enforce a restricted domain, such as integration,
are refused when the continuation cannot enforce it. Chat handoffs resolve the result from the account's
stored conversation. A series handoff operates on its Taylor polynomial. For a blocked handbook match,
**Review assumptions** shows which concrete symbols need declarations before running the calculation again.

Workbench drafts use the same account-scoped tab storage as chat. Workbench mode search and recent-history
search operate on the options and saved items already loaded in the browser.

### Controlled transformation steps

`steps.py` (choose a part, rewrite it), `substitute.py` (user relations), `isolate.py` (solve for a variable) and
`ncverify.py` (noncommuting symbols) add operations that do **one** thing the user chose, as opposed to the search
in `transform.py`. They reuse the parsers, `verify_equal`, `domain_restrictions` and the rule matcher
(`ops.rule_rewrites`, with its `_unmet` and `_invents_structure` filters); nothing here has its own matcher.

- **Parts.** A part is a path through the expression tree (plus, for a sum or product, a subset of its terms or
  factors) together with the LaTeX it was chosen as. A stale choice is refused. Replacing rebuilds the ancestors of the
  node, so one occurrence changes where `xreplace` would change every equal one.
- **Evidence.** A step is `identity` (holds for all values) or `conditional` (holds given the user's relations, which are
  *premises*: Minerva checks that a replacement reproduces the original expression, never that the relation is true).
  A substitution is verified by congruence: replacing the occurrences by a placeholder `P` gives `T(P)`; `T(l)` must be the
  original expression (verified), and `T(r)` is built by exact substitution, so `l = r` gives original = result.
- **Isolate.** Every solution is substituted back into the original equation at sampled parameter values where its
  conditions hold. Completeness is a separate check: the numerator's numerical roots must be exactly the solutions (less
  those a denominator removes), or, when the unknown occurs once, the same peeling run on a free symbol must return a random
  value of the unknown (wide values included, so a dropped `2πik` family is seen).
- **Noncommuting symbols** are a declaration (`noncommutative`), accepted only by substitute, rewrite and subterms on polynomial
  expressions. `Engine._run` refuses them for every other operation (`unsupported`), and `Builder` refuses them unless told
  otherwise. Identities are checked on random matrices whose size follows the degree (Amitsur–Levitzki).
- **Diagnostics.** Every result carries `Diagnostics`: phase durations, candidate counts, rejection reason codes, the
  verification method and outcome. They are numbers and enum values only, so they go into the server log by default.
  `MINERVA_DEBUG_COMPUTE=true` (development only) additionally returns the *rejected candidates* in the response; they are
  never logged or saved.
- **Benchmark.** `docs/transformations-benchmark.md`: hand-worked cases, scored for the existing operations (baseline) and the
  new ones; `make bench` measures latency locally.

## API (`services/api`)

FastAPI with OpenAPI docs at `/docs`. Auth: Argon2id passwords, random session tokens stored as HMAC
digests, `HttpOnly` `SameSite=Lax` cookie, same-origin check on unsafe methods, per-process rate
limits. Endpoints: `/v1/auth/*`, `/v1/compute/{simplify (with `goal`, `target`),differentiate,integrate,series,matrix,identities,tensor/canonicalize}`,
`/v1/compute/apply-identity`, `/v1/compute/{substitute,rewrite,subterms,isolate}` (controlled steps, see above), `/v1/derivations`, `/v1/reference/*` (public, read-only), `/v1/history`.
History rows contain user mathematics and are private to the account. A Workbench derivation is a
`derivations` row plus the calculations saved with its id; each step may name the step it continued
(`parent_id`). The server never accepts a result from the client: steps are written by the compute
endpoints, and `apply-identity` recomputes and re-verifies the rewrite from the handbook rule. The
client continues a step from its `result_text` (text syntax), because engine LaTeX does not always
read back as the same expression. Logging uses an allow-list of fields (no inputs, emails or tokens).

## Web (`apps/web`, `apps/site`, `packages/ui`)

- `apps/web`: Next.js 16 App Router. `src/proxy.ts` forwards `/api/v1/*` to the API at runtime
  (`MINERVA_API_URL`), redirects `/` to `/login` without a session cookie (convenience only, the API
  is the authority) and sets a nonce-based CSP. MathLive for input, KaTeX for output.
- `apps/site`: static export served by nginx, pre-rendered math, no cookies or analytics. Public URLs
  are build arguments (`NEXT_PUBLIC_APP_URL`, `NEXT_PUBLIC_REPO_URL`).
- `packages/ui`: theme tokens (light/dark) and the `Math` component.
- Derivative cards lead with the engine's checked zero on the supplied equations of motion when
  available. This is separate from the unrestricted total derivative: its equation number and copy
  actions stay with that original formula inside the full-derivative disclosure. Nonzero substituted
  expressions retain the engine's caveat that they were not separately sampled. Long formulas are
  collapsed, never truncated or simplified by the browser; definitions and verification details can be
  expanded. Display math scrolls from its beginning so oversized centered KaTeX cannot hide leading terms.
- Every chat card displays inherited restrictions and unverified-input provenance supplied by the agent
  loop, independently of the model's prose, in three kinds: inherited conditions; an equation the model wrote
  (never verified: checking the computation does not establish it); and a list component (the original tool's
  verification and restrictions were not carried forward). The suffix that tells the last two apart is shared
  with `agent/refs.py` through `packages/ui/fixtures/input-provenance.json`. The UI only displays stored fields.

## Deployment shape

Separate hostnames for the landing site and the app. The Helm chart in `deploy/helm/minerva` carries no
secrets or hostnames; they are supplied by values and repository secrets. Cluster, runner and
Cloudflare configuration live in separate infrastructure repositories.
