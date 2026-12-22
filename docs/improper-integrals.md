# Improper integrals: convergence and the Cauchy principal value

`integrate` (tool, endpoint `POST /v1/compute/integrate`, `Engine.integrate`) takes three optional arguments for
definite integrals that are not ordinary Riemann integrals: `kind` (`ordinary`, `improper`, `principal_value`),
`target` (a value the user claims) and `verdict_only` (the user asks only whether it converges; the chat tool and the
HTTP body spell it `convergence_only` and pass it to the engine's `verdict_only`). Code:
`packages/engine/src/minerva_engine/improper.py`, wired into `integrate.py` as a gate in front of the existing routes.

## What it decides

1. **Singular points are located exactly** (bases of negative or fractional powers, logarithm arguments, `tan`,
   `cot`, `sec`, `csc` as ratios of `sin` and `cos`, infinite bounds). A point that cannot be located exactly gives
   `not_verified`, never a guess.
2. **Each end of each piece is classified** by an exact leading term `C |x - c|^a (log)^b` (at infinity
   `C x^a (log x)^b`) and the comparison test: near a finite point it converges iff `a > -1`, or `a = -1` and
   `b < -1`; at infinity iff `a < -1`, or `a = -1` and `b < -1`. A symbolic limit of the ratio to the comparison
   function cross-checks the leading term. Oscillatory tails (`g(x) sin(px + q)`) use the Dirichlet test, and a
   non-decaying amplitude fails the Cauchy criterion. A symbolic exponent is decided only for a parameter the user
   declared real. When the declared signs of the parameters make every term of the tail a decaying exponential times
   powers (`\lambda^2 x e^{-\lambda x}` with `\lambda` positive), the tail converges absolutely; with the sign undeclared
   nothing is decided.
3. **Verdict**: `converges_absolutely`, `converges_conditionally`, `diverges`, `pv_only`, `not_verified`.
   `pv_only` means the ordinary integral diverges but a principal value exists; it is always shown next to the
   ordinary verdict.
4. **Turning points** (an integrand `1/sqrt(E - V(x))`): the multiplicity of the root of `E - V` is computed exactly;
   a simple root converges, a double root diverges (the pendulum at the separatrix). A multiplicity that depends on
   a parameter is `not_verified` (V-018 below).

## Principal value

Only for simple interior poles on a finite interval, and only when the user said `principal_value`. Orders of 2
or more are refused (`pv_not_defined_higher_order_pole`), infinite ends are refused. The value is
`int (f - sum R/(x - c)) + sum R ln((b - c)/(c - a))` with residues `R` taken as exact two-sided limits that must
agree. It is labelled "Cauchy principal value (not the value of the integral)" on the card, in the tool text and in
every equation row; it gets no `@rN` handle and no equation number.

An interior non-integrable singularity with no `kind` is a typed question (`improper_kind_missing`): Minerva does
not choose between "diverges" and "principal value" for the user.

## Values

Newton-Leibniz across a pole is blocked: `int_{-1}^{1} x^-2 dx` is never `-2`. A value is shown only if an
independent endpoint-aware quadrature agrees (mpmath tanh-sinh with every singular point as an endpoint, an
exponential substitution for logarithmic singularities, `quadosc` for oscillatory tails; the principal value by
symmetric excision). A divergent integral has no value and shows none (`not_verified`).

## Reversed bounds

Convergence is classified on the sorted interval, and every value, principal value and target comparison carries the
orientation sign: `\int_\infty^1 x^{-2} dx = -1`, `\int_1^0 x^{-1/2} dx = -2`, the principal value of `1/x` from 2 to -1 is
`-\ln 2`. Equal bounds give 0, also for an integrand that is singular at that point (`\int_0^0 1/x\,dx = 0`; the
principal value over `[1, 1]` of `1/(x-1)` is 0): a zero-width interval has measure 0, so nothing is classified.

## A claimed value

`target` is the user's number. The result says `confirmed`, `differs` or `not_confirmed`. When it differs, the true
value is not revealed unless the user asked for it; `verdict_only` never shows one.

## Not covered

Orders of principal value at several simultaneous singularities of mixed kind, Hadamard finite parts, improper
integrals over a parameter family (the multiplicity must not depend on the parameter), and non-real integrands.
