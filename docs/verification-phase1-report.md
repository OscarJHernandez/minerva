# Verification upgrade, phase 1: engineering report

Phase 1 of the "advanced mathematical verification and exploration" proposal. An independent review cut the
proposal into phases. Phase 1 holds the three pieces with the best value for effort that check a *user's* claim
and do not solve anything for them. Abel and fractional calculus, Laplace transforms and convolution, travel
time, first integrals and Lagrange multipliers are built on a separate branch and are not repeated here.

## Implemented capabilities

| Capability | Where | What it decides |
| --- | --- | --- |
| Equation-step equivalence | `equation_step.py`, tool `check_equation_step`, `POST /v1/compute/equation-step`, card `equation-step-card.tsx`, `docs/equation-steps.md` | Whether a step from one equation to another keeps the solution set on the user's domain: `equivalent`, `forward_only` (solutions introduced, e.g. squaring), `backward_only` (solutions lost, e.g. dividing by x), `neither`, `conditional` (depends on a parameter value), `domain_missing`, `not_verified`, `unsupported`, with a closed reason category |
| Improper integrals and principal values | `improper.py` (a gate in `integrate.py`), `integrate(kind=, target=, convergence_only=)`, `docs/improper-integrals.md` | Convergence at every singular point and infinite end: `converges_absolutely`, `converges_conditionally`, `diverges`, `pv_only`, `not_verified`. The Cauchy principal value is a separate `kind`, labelled as such everywhere, and is refused for poles of order 2 or more and at infinite ends. Reversed bounds keep their sign, and a zero-width interval is 0 |
| Certified point enclosures | `certified.py` (python-flint/Arb), evidence class `certified_enclosure` (scope `point`) | Arb balls at exact points. A ball that excludes 0 certifies that the two sides differ, or the sign, at that point. A ball that contains 0 certifies nothing. Attached to counterexamples in `check_identity`, `check_inequality` and the counterexample search. `check_identity` also uses it to refute a difference below the sampling noise floor (V-019) |

## Libraries and architecture

- New dependency: `python-flint>=0.9,<0.10`. The wrapper is MIT; FLINT, GMP and MPFR are LGPL-3.0+, dynamically linked
  through wheels (`docs/licensing.md`).
- **Trap:** with SymPy 1.14, installing python-flint switches `GROUND_TYPES` from `python` to `flint`, which changes
  existing polynomial code paths. `SYMPY_GROUND_TYPES=python` is pinned in the engine and API packages, the sandbox
  child, the root `conftest.py`, `scripts/bench_invariants.py`, the API Dockerfile and the Helm chart. Tests assert it
  in-process and in the sandbox child.
- No new infrastructure. One new chat tool, in the identity group. `integrate` gained three arguments, and the core
  request token cap test moved from 9000 to 9200 to fit them.

## Verification methods

- Equation steps are decided only by exact routes, never by sampling: a solution set has measure zero. The routes are
  the domain of each equation as written (denominators recorded before SymPy cancels them), factoring over Q, over
  Q(alpha) for algebraic coefficients or over Q(i), exact real-root isolation on the user's interval, exact
  substitution of witnesses and certified signs. Lost or introduced values are computed, but they are shown only with
  `show_witness`.
- Improper integrals: exact location of singular points, then a leading term `C|x-c|^a |log|x-c||^b` with a symbolic
  ratio-limit cross-check, the comparison test and the Dirichlet test for oscillatory tails. A value is shown only
  when endpoint-aware quadrature agrees. Convergence is never concluded from quadrature.
- Arb lowers the SymPy tree from a whitelist, reads decimals as exact rationals, doubles the precision from 64 to 4096
  bits and restores `ctx.prec`. A cap, a timeout, a branch cut or a missing backend gives a typed refusal and never
  falls back to mpmath under a certified label.

## Independent QA

Three rounds of independent QA agents tested the code against hand-written oracles, corrupted inputs and wrong
twins. Each fix round was followed by a new QA pass.

| Round | Wrong positive verdicts | Other defects | Main findings |
| --- | --- | --- | --- |
| 1 | 4 | 8 | Cancelled poles lost, so `1/x = 1/x -> x = x` and `x^2/x = 0 -> x = 0` were called equivalent. Reversed integral bounds lost their sign. `sin(pi) = 10^-300` was accepted as numerically equal (pre-existing). `\left(` was read as `\le` |
| 2 | 0 | 5 | Decidable cases refused safely (parameter in a denominator, algebraic coefficients, constant equations). `∫₀⁰ 1/x` was called divergent |
| 3 | 0 | 1 major, 6 minor (all safe refusals or wording) | None needed a fix in this phase. They are listed under remaining limitations |

The full suite also caught a statmech regression: the gate changed the status of a divergent partition integral.
statmech now reads the typed `diverges` verdict.

## Benchmarks before and after

| Input | Before (main) | After |
| --- | --- | --- |
| ∫₀¹ 1/x | unsupported ("Minerva does not verify divergence") | diverges (comparison test) |
| ∫₀^{1/2} 1/(x log²x) | not_verified | converges absolutely, 1/log 2 |
| ∫₀^{1/2} 1/(x log x) | unsupported | diverges |
| ∫₁^∞ sin x / x | not_verified | converges conditionally, π/2 − Si(1) |
| ∫₋₁² 1/x | unsupported | typed question; with `kind=principal_value`: ln 2, labelled pv_only |
| `sin(x) = sin(x) + 10^-300` | numerically_equal (false accept) | not_identity, certified at a point |

- Verification report: 266 adversarial cases (264 before), no new false accepts, one new strict xfail (V-019:
  `verify_equal` itself still reads a 10^-300 difference as noise).
- All committed benchmarks pass `--check`: reference, statmech, corruption (0 different verified results), offline
  orchestration, capabilities and integration strategies. In integration strategies, an odd integrand whose
  half-range integral diverges is now refused as `not_verified` with the diverges verdict (it was `unsupported`).
- Performance, measured locally with the same harness on both branches: `check_identity` takes 161 ms on average
  against 124 ms before (six identities, three repeats). The cost is the Arb confirmation of counterexamples.
  `integrate` takes 102 ms against 98 ms. Peak parent memory is unchanged at 170 MB.

## Remaining limitations

- Equation steps: univariate, at most one parameter. A parameter inside a denominator together with `x` (`x/(x-a) = 2`)
  gives `not_verified`. A square root cancelled by the parser (`sqrt(x) sqrt(x) = x`, `sqrt(x^2) = x`) is refused
  (E-001, E-002, strict xfail). Periodic and transcendental equations are refused. `x^0 = 1 -> 1 = 1` is decided, but
  its message wrongly says the unknown occurs in neither equation.
- Improper integrals: only singular points that can be located exactly, and only leading terms of the form
  power × log power. PV only for simple interior poles on a finite interval. The zero-width PV is labelled
  `converges_absolutely`. statmech refusals of convergent densities that are not convergent for every beta remain
  (V-021, pre-existing).
- Arb: point scope only, with no box or integral enclosures. It is wired into witness confirmation only. Pre-existing
  issues are untouched: `internal_error` when `nroots` does not converge for inputs with 10^20 coefficients, and a
  timeout on `sin^2 + cos^2 = 1 + 10^-300`.
- Not run: vitest (the local Node is 20 and the repo needs 24, so CI runs it), a browser check of the three cards, and
  live evaluations on the local open-weight model.
- Next phases: staleness of `@rN` results, Jacobi-proposed negative directions, asymptotic `target` claims and Arb
  integration; then Volterra and Fredholm checks, coordinate-invariance claims and moving endpoints; field
  variational calculus needs its own design document first.

## Reproduce

```bash
uv sync
uv run pytest packages/engine/tests/test_equation_step.py packages/engine/tests/test_improper.py packages/engine/tests/test_certified.py \
  services/api/tests/test_check_equation_step_tool.py services/api/tests/test_integrate_improper_tool.py services/api/tests/test_certified_evidence.py
uv run pytest -n 6
uv run python scripts/verification_report.py --check
uv run python scripts/eval_corruptions.py --check
uv run python scripts/eval_offline.py --check
uv run python scripts/eval_models.py --check-cases
uv run python -m minerva_engine.reference_benchmark --check
uv run python -m minerva_engine.statmech.benchmark --check
```
