# Ordinary differential equations

Minerva reads an ordinary differential equation (or a first-order-reducible system), classifies it with exact
tests, ranks the methods that can be tried, runs the one the user chooses, and shows a result only when checks
that do not use the producing route pass. The language model orchestrates: it never computes and never decides
whether a result is correct. Package: `packages/engine/src/minerva_engine/ode/`.

## Entry points

| Operation | Engine | HTTP | Agent tool |
| --- | --- | --- | --- |
| Reading, classification, ranked methods, equilibria and linearisation | `Engine.ode_analyze` | `POST /v1/compute/ode/analyze` | `ode_analyze` |
| Closed form, Taylor series, perturbation expansion | `Engine.ode_solve_symbolic` | `POST /v1/compute/ode/solve` | `ode_solve_symbolic` |
| Initial-value and boundary-value problems, numerically | `Engine.ode_solve_numerical` | `POST /v1/compute/ode/numeric` | `ode_solve_numerical` |

All three run in the sandbox. The workbench has a "Differential equations" mode; chat cards for the numerical
and symbolic tools have forms that post the user's numbers straight to
`/v1/chat/conversations/{id}/tools/<tool>`. Examples with real output: [capabilities.md](capabilities.md).

## Reading the equation

Derivative notation is interpreted in one place (`reading.py`): `y'`, `y''`, `\dot y`, `\ddot y`,
`\frac{d^n y}{dt^n}`, `y^{(n)}`, `diff(y, t, n)`, `y_dot`. Nothing else in Minerva reads these, and the claim
checker leaves a statement with a derivative `unverified`. The reading is returned with every analysis
(unknowns, independent variable, order, parameters, normalised equations) so it can be inspected.

Refused as `unsupported` or `parse_error`: delayed or composed arguments (`y(t-1)`, `y(2t)`), partial
derivatives, derivatives of expressions, an independent variable that cannot be named, more than 8 unknowns,
order above 10. Conditions are accepted as `y(0) = 1`, `y'(0) = 0` or structured. A symbol that appears only in
a condition becomes a parameter.

## A relation along the solutions

`check_identity` with `along` (`ode/relation.py`) asks whether `d/dt (F) = G`, or that `F` is conserved, holds *along
the solutions of the ODE the user stated*: the adiabatic invariant `d/dV (T V^{R/C_v}) = 0` given
`C_v T' = -R T / V`, or `d/dt (q^2/2C) = -\dot q^2 R` given `\dot q = -q/(RC)`. The ODE is read by the reader above
(one equation per unknown, higher orders reduced by solving for the highest derivative); derivatives of the unknowns in
`F` and `G` are replaced by it. Two legs are reported apart: the chain rule `D F = dF/dt + sum dF/dx_i f_i` with the ODE
substituted and the residual `D F - G` (only a symbolic zero is a proof; otherwise an exact state where it is not zero,
confirmed at 60 and 120 digits, is a witness), and SciPy DOP853 integration from random admissible starting points
(parameters keep their declared signs) comparing `F(t1) - F(t0)` with the integral of `G` (relative tolerance 1e-8; it
never differentiates). Verdicts: `holds_along` (symbolic zero and numeric agreement), `numerically_holds_along`
(numeric agreement without a symbolic zero: evidence), `does_not_hold` (both legs break it), `undecided` (the legs
contradict each other or the numeric leg could not run: a symbolic zero alone is not shown as a result). Refused with typed
codes `along_*`: no derivative operator, an operator not applied to one parenthesised expression, an unknown the ODE
lacks, more unknowns than equations (underdetermined: take one variable as the independent one), more equations,
an ODE not solvable for its highest derivatives, partial derivatives. The ODE is never invented.

## Analysis and method ranking

Classification is decided by exact tests, not by names: order, linearity, constant coefficients, homogeneity,
autonomy, whether the highest derivative can be solved for (confirmed at sample points), and position-only
second order (`y'' = a(y)`, which has an energy integral). First-order classes (separable, linear, exact,
Bernoulli, homogeneous) come from SymPy's `classify_ode`, mapped to a fixed list. The problem is labelled
general, initial-value, boundary-value, incomplete or overdetermined.

Each method in the ranked list carries what it needs and what limits it. "Applicable" means "can be tried", never
"will succeed"; a method that does not apply is listed with its reason. Stiffness is not predicted: the
numerical integrator is chosen from measurements during the run.

When several methods are applicable and the message names none, the assistant lists them in this order and asks which
to run; the server refuses a solver call until the user chooses (error category `needs_user_choice`). Three messages need
no menu (`agent/choice.py`). One names a method: closed form, numerically, series, perturbation, phase plane or
equilibria. One names a textbook way to the closed form, such as separation of variables, an integrating factor, a
Laplace transform, variation of parameters or undetermined coefficients: Minerva then finds the closed form by its own
route and checks it by substitution; it does not promise the steps of that method. One asks to solve an initial-value
problem whose values are stated: the closed form runs and the other methods are named in one line. A numerical run, a
series or a perturbation expansion is never started on the last two grounds, and a method that the message rules out
("do not use ...") or only asks about ("is it separable?", "which methods ...") is not a choice. The card's sections run each method with the user's own
numbers.

## Methods, checks, limits

| Method | What it needs | Shown only if | Limits |
| --- | --- | --- | --- |
| Closed form (`dsolve`) | nothing numeric | the candidate put into the original equation leaves a residual at the round-off scale (derivatives by mpmath finite differences at random points, two tranches, at least 4 points); conditions checked separately | Deadline and size cap. "No closed form found" never says none exists. An unevaluated integral is a representation (`evaluated=false`). Fewer constants than the order is "a family", not "the general solution". Singular solutions are not searched |
| Implicit closed form | as above | the curve is solved numerically near each sample and the slope matches the equation | Order at most 2 |
| Numerical IVP (SciPy RK45, DOP853, Radau, BDF, LSODA; `auto`) | every parameter, every initial value, the end time | initial values reproduced; a second, independent integrator agrees (Minerva's own Dormand–Prince, or BDF for stiff runs); a tighter tolerance changes the answer by less; the integral-form defect is small; a verified first integral does not drift | At most 12 states, 20 000 numbers, 400 samples, evaluation and time budgets. Always an approximation on the given interval; blow-up and step collapse are reported, not smoothed over |
| Boundary-value (`solve_bvp`) | every parameter, both boundary conditions | boundary conditions hold; the residual on a fine grid is small; a refined mesh agrees; shooting from the left end reaches the right-end value | A solution, not claimed unique. Guesses: zero, linear, one |
| Taylor series | all initial values, a regular point | the residual falls like h^(N+1-n) when the step is halved twice; conditions hold | A singular point is `unsupported` (no Frobenius). The error table is a measurement, not a bound |
| Perturbation | the small parameter named by the user | regular: order-by-order solution whose residual falls like ε^(N+1). With an equilibrium: Poincaré–Lindstedt (existing `perturbation_solve`) | Scalar equations, order at most 4; secular terms are flagged and validity is not claimed for all times. Multiple scales is **not implemented**. For the equations of each order, systems, or the user's own terms, see `perturbation_series` below |
| Equilibria and linearisation | autonomous system, at most 3 states | each equilibrium substituted back; the Jacobian matches a numerical Jacobian; eigenvalues match the characteristic polynomial | "Equilibria found", complete only for one polynomial equation. Classification is local, from the linearisation; a zero real part is "the linearisation does not decide". Nothing says "globally stable" |
| Phase plane | two states, a window the user chooses | direction field on a 15x15 grid; trajectories are verified numerical runs | Autonomous only |
| Cross-method comparison | a verified closed form and a numerical run | the closed form is evaluated on the numerical grid | The difference is a measurement, not a bound |

## Perturbation series, order by order

`perturbation_series` (engine `perturbation_series/`, tool in the `motion_series` group, `POST /v1/compute/perturbation-series`)
builds `x(t) = x_0(t) + \lambda x_1(t) + ...` for one to three equations of motion, or for a Lagrangian. The small
parameter, the order (at most 6) and the initial conditions are the user's, with no default.

| Action | Result | Shown only if |
| --- | --- | --- |
| `equations` | the equation and initial conditions of each order, unsolved, for the user to solve | the coefficients of the original equation, read by a Cauchy integral around a small circle in `\lambda` on random smooth functions, agree |
| `solve` | each `x_k(t)`, with secular terms marked | each order leaves a zero residual, the conditions hold order by order, and the residual of the sum in the original equation falls like `\lambda^{N+1}` |
| `check` | whether the user's own `x_k` hold, and the first order that fails | the same checks on the user's terms. The right term is not given |

`method: lindstedt` uses `\tau = \omega t` and expands `\omega` too. Each order lists its solvability condition (no
`\cos\tau` or `\sin\tau` forcing), which fixes `\omega_k` and, for a limit cycle such as van der Pol's, the amplitude.
The projection onto the resonant harmonics is repeated by quadrature. `compare` measures the difference from a
numerical integration, only with numbers the user gave.

Orders are solved with an exact algebra of `t^n e^{at}`, so the zeroth order must be linear with constant
coefficients. Otherwise the equations are listed and nothing is solved. Refused with a reason: `\lambda` on the
highest derivative (a boundary layer), terms without a power series (`|v|v`, `\sqrt{\lambda}`), an incomplete set of
initial conditions, Lindstedt for a system, a driven or damped oscillator or one not started from rest, and more
than one limit cycle. Multiple scales and averaging are not implemented. Three coupled nonlinear equations, or
many symbolic constants, can reach the time limit; the equations of each order are still returned.

## Green's functions of a linear second-order operator

`green_function` (engine `ode/green.py`, tool in the `ode` group, `POST /v1/compute/green-function`) builds the
Green's function of `L y = a2(x) y'' + a1(x) y' + a0(x) y`. The convention is fixed and returned with the result:
`L_x G(x, s) = delta(x - s)`, so `u(x) = int G(x, s) f(s) ds` solves `L u = f` and `dG/dx` jumps by `1 / a2(s)`
across `x = s` (with `L = -d^2/dx^2` the jump is `-1`).

Everything is the user's and has no default: the three coefficients (write `0` for one that vanishes), the ends
`[a, b]`, and for each end a homogeneous Dirichlet, Neumann or Robin condition (`alpha y + beta y' = 0`); or, for
`kind=initial_value`, the starting point `a` of the causal function (`G = 0` for `x < s`, `u(a) = u'(a) = 0`).

How it is built and checked:

* `dsolve` proposes two homogeneous solutions; each is accepted only if `L y` is an exact symbolic zero.
* `u1` satisfies the left condition, `u2` the right one, `G = u1(x_<) u2(x_>) / (a2 W)` with `W = u1 u2' - u1' u2`
  (causal: `[u1(s) u2(x) - u1(x) u2(s)] / (a2(s) W(s))`).
* If `u1` also satisfies the right condition the homogeneous problem has a nontrivial solution and there is **no
  Green's function**: it is refused as `zero_mode` and the solution is named (also when a declared parameter value
  makes it so; a parameter that can make it so is listed as a condition, e.g. `sin(k L) != 0`).
* Shown only if checks that share no code with the construction pass, at parameter values sampled from the
  declared assumptions (mpmath, 30 digits): (i) the quadrature `u(x) = int G f ds` for `f = 1, s, s^2` satisfies
  `L u = f` (finite differences of the quadrature) and the boundary conditions (or `u(a) = u'(a) = 0`); (ii) the
  derivative of each printed branch jumps by `1 / a2(s)` and `G` is continuous (zero, for the causal one); (iii) for
  a formally self-adjoint operator (`a1 = a2'`) with real data, `G(x, s) = G(s, x)`. These are numerical evidence;
  nothing is called proved.

Refusals carry a reason: missing end or boundary condition, a leading coefficient that vanishes or changes sign
on the interval, no pair of homogeneous solutions found (which does not say none exists), a zero mode, an interval
that is not ordered. Not covered: inhomogeneous or non-separated (periodic) boundary conditions, singular
Sturm-Liouville endpoints, distributions as sources, higher order and systems. Wrong twins (a missing `1/W`, swapped
branches, a wrong jump sign, a 1e-6 error) are in `packages/engine/tests/test_green_function.py`.

## What is never done

- No initial condition, parameter value, interval or small parameter is invented. The model must ask, and the
  tool refuses to run without the numbers. The one exception is a user who tells the assistant to choose the numbers
  of a *numerical run* ("you choose", "something reasonable"): it may, it lists the values, and the card says "Values
  chosen by the assistant at your request". Numbers that are in none of the user's messages are labelled too. The small
  parameter of a perturbation is never delegated.
- A system written with names such as `y1`, `y2` is sent with `format: "text"`: `y1' = y2`, `diff(y1, t)` or
  `dy1/dt = y2` (the last only for a name listed in `unknowns`, because otherwise it is a product of letters). In LaTeX
  a name is one letter with an optional subscript (`y_1`); `y1` there is refused with that advice.
- A candidate that fails a check is dropped, not shown with a warning. The statuses are the usual ones: `ok`,
  `conditional`, `not_verified`, `unsupported`, `parse_error`, `resource_limit`.
- Numerical agreement is evidence, not proof; text says "proved" only for a symbolic zero.
- Diagnostics and logs hold counters and fixed vocabulary only, never an equation or a value.

## Not implemented

Delay, partial and stochastic equations; differential-algebraic systems; Frobenius series at singular points;
multiple scales; Laplace and Green's-function solvers; stability of the full nonlinear system; more than three
states in the qualitative analysis; bifurcation analysis. They are refused with a reason; they are not
approximated.

## Benchmark

`python -m minerva_engine.reference_benchmark [--check]` includes 23 ODE problems whose answers come from outside
the solvers (closed forms evaluated with mpmath, `mp.odefun`, `mp.expm`, Airy functions, published Robertson and
Lorenz values, a quarter-period integral, a conserved quantity), plus refusal cases. A wrong answer or a lost one
fails CI. Report: [reference-benchmark.md](reference-benchmark.md). Tests that doctor the engine's result and
require the judge to call it wrong: `packages/engine/tests/test_ode_benchmark.py`.
