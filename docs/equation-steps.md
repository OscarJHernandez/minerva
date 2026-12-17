# Equation steps: is the step from one equation to another valid?

Tool `check_equation_step` (group `identity`), `Engine.check_equation_step`, `POST /v1/compute/equation-step`,
module `packages/engine/src/minerva_engine/equation_step.py`, card `equation_step`.

## Equation equivalence is not expression equality

`check_identity` asks whether two **expressions** agree as functions, and deliberately never judges a relation between
equations. This tool asks whether two **equations** have the same **set of solutions** on a domain. They differ:
`(x^2-1)/(x-1)` and `x+1` are equal as expressions away from 1, but `(x^2-1)/(x-1) = 2` has no solution (the only
candidate, `x = 1`, is the pole) while `x + 1 = 2` has `x = 1`.

The question is directional. Squaring both sides keeps every solution and can add some; dividing by an expression that
vanishes somewhere can lose some. Solution sets have measure zero, so **sampling can never decide this**: every verdict
comes from an exact symbolic route, and everything else is `not_verified`.

## Inputs, all the user's

| Input | Meaning |
| --- | --- |
| `before`, `after` | one equation each (LaTeX or plain text) |
| `variable` | the one unknown (univariate only in phase 1) |
| `domain` / `interval` | `real`, `complex`, or an interval of the unknown. **Never defaulted**: none is the verdict `domain_missing` (x^3 = 1 and x = 1 agree over the reals and not over the complex numbers). Interval ends are rational numbers. |
| `parameters` | the one other symbol, declared (`real`, `positive`, `negative`, `nonnegative`, `nonpositive`, `nonzero`). An undeclared symbol is `not_verified`, never assumed. |
| `multiplicity` | default false: `x^2 = 0` and `x = 0` are equivalent; with true a root's multiplicity counts and `x^2 = 0` to `x = 0` is `backward_only` with reason `multiplicity_changed` |
| `show_witness` | default false. The lost or extra solution VALUE is computed and confirmed but returned (and shown) only when true; the model sets it only if the user asked to see it |

## Verdicts (closed)

`equivalent` (same solution set), `forward_only` (every solution of `before` solves `after`; `after` may have extras),
`backward_only` (every solution of `after` solves `before`; solutions were lost), `neither`, `conditional` (depends on
the parameter; the cases are listed with an exact condition each), `domain_missing`, `not_verified`, `unsupported`.
Only `equivalent`, `forward_only`, `backward_only` and `neither` are evidence of kind `symbolic_zero`.

Reason categories (closed): `squared_both_sides`, `divided_by_possibly_zero`, `multiplied_by_possibly_zero`,
`cancelled_common_factor`, `domain_changed`, `branch_restriction`, `noninvertible_substitution`,
`multiplicity_changed`, `parameter_degenerate`, `other`. The result names the offending factor only if it is
literally a subexpression of the user's own equations (`divided by x - 1`); a factor the user never wrote is not named,
because naming it would give away the lost root.

## What is decided exactly

Each equation `lhs = rhs` becomes `F = lhs - rhs = 0`.

* **Rational**: `F = P/Q`. The solutions are the roots of `P` on the domain that are not zeros of any denominator
  appearing in the user's expression (a factor that cancels still excludes its zero). Roots are compared per irreducible
  factor over the rationals (`factor_list`); a real domain isolates real roots exactly (`Poly.intervals`) and decides a
  bound or a sign with exact rational interval arithmetic refined by bisection; a complex domain compares factors.
  An identically zero numerator means the whole domain minus the excluded points.
* **One square root** (real domain or interval): `A + B sqrt(u) = 0` is squared to `A^2 - B^2 u = 0` with the recorded
  conditions `u >= 0` and `A B <= 0`; a point where `sqrt(u)` is not real is not a solution.
* **Logarithms alone**: `sum c_i log(u_i) = 0` becomes `prod u_i^(n_i) = 1` with every `u_i > 0`.
* **One parameter**: the parameter line is cut at every real root of the coefficients, discriminants, resultants and
  interval-end values of the polynomials involved; the verdict is decided exactly at one rational point of every cell
  and at every rational critical value (the zeros of a denominator that contains only the parameter are critical
  values too). If they differ, the verdict is `conditional` and each case is listed. An irrational critical value
  that cannot be tested exactly is `not_verified`. A parameter value that makes a written denominator zero makes that
  equation undefined for the value (no solutions at all) and is compared as such: `x/a = 1 -> x = a` is
  `forward_only` at `a = 0` and equivalent elsewhere, so `conditional`; both undefined is `equivalent` there.
* **Exact constants** (no parameter): a constant factor common to every coefficient (`e x = e`, `pi x = pi^2`,
  `sqrt(2) x = 2`) is cleared exactly (a positive constant keeps every root and sign). Otherwise, in a real domain or
  an interval, each polynomial is factored over the field its coefficients generate: a linear factor has its root
  `-b/a` exactly, a higher factor must have rational coefficients (up to a scalar) and then its real roots are
  isolated exactly over the rationals (`x^2 = 2 -> x = sqrt(2)` loses `-sqrt(2)`). Roots are compared by a minimal
  polynomial zero test (and by a certified evaluation for the sign), never by floats. A higher factor with an
  irrational coefficient (`x^2 = sqrt(2)`), a transcendental constant that is not a common factor, `multiplicity`
  and a complex domain are `not_verified`. Over the complex numbers a Gaussian rational constant (`a + b i`) is
  decided by comparing the monic irreducible factors over `Q(i)` (`x^2 = -1 -> x = i` is `backward_only`); over the
  reals a complex constant stays `not_verified`.

A witness is confirmed by substitution into both equations (exact for a rational value, 60 and 120 digits otherwise);
a disagreement between the exact comparison and the substitution is `not_verified`, never a verdict.

## What is not decided

Periodic and transcendental equations (`sin x = 0`, `e^x = 2`), several different radicals, cube or higher roots, a root
or logarithm over the complex numbers (branches), a logarithm mixed with other terms, several parameters, irrational
coefficients that are not covered by "exact constants" above, a change of unknown (substitution: `noninvertible_substitution`, `unsupported`), equations that hold on a
whole interval with a root or logarithm. A clock cut or size cap is `not_verified` (`incomplete`), never `equivalent`.
`sqrt(x^2)` style identities are `Abs` in SymPy and are `not_verified` (known limit E-002, strict xfail). Where an equation is defined is read from
the expression as written, not from SymPy's simplified tree: the parsers record every denominator and the base of
every negative power as they read it (`denominators`), so `x/x = 1`, `x^2/x = 0` and `1/x = 1/x` all exclude 0 and
`1/x = 1/x -> x = x` is `forward_only` (0 is introduced). A written denominator that is not a rational function of the
unknown (or the root of one) and was cancelled is `not_verified`. A square root that the parser cancels
(`sqrt(x)*sqrt(x)` read as `x`) loses its radicand condition; when no root is left after parsing the step is
`not_verified`, but a cancelled root next to a surviving one is not detected (documented limitation; `sqrt(x)*sqrt(x) = x -> x = x`
is E-001, a strict xfail row in `docs/verification-defects.md`).

An equation in which the unknown disappears (`x/x = 1 -> 1 = 1`) is a constant equation: every point of the domain
or none. When the unknown occurs in neither equation as written and no other symbol does, the two truth values are
compared (`1 = 1 -> 2 = 2` and `2 = 3 -> 2 = 3` are equivalent, `1 = 1 -> 2 = 3` loses every solution). `e` is Euler's number. Use a different name for a parameter. An interval with an infinite end that is closed is
refused; a closed interval `[2, 2]` is the single point 2 and is a valid domain (a half-open one with equal ends is empty and refused). With `multiplicity` and equal solution sets, the message and `reason = multiplicity_changed` say only that a
root's multiplicity moved (`backward_only`: lower in the second equation, `forward_only`: higher, `neither`: both);
`solution_lost` and `solution_introduced` are false. An operation (`divided by`, `multiplied by`) is named only when
the factor is literally in the user's equations; otherwise the reason is `other`.

## Tests

`packages/engine/tests/test_equation_step.py` (hand-derived cases with wrong twins, a property test dropping a factor of
a product of linear factors, a forced clock cut), `services/api/tests/test_check_equation_step_tool.py` (values
withheld unless asked, evidence kinds, the direct route), the web card test, three evaluation cases with engine-checked
reference calls (`equation-step-*`) and corruption reference calls.
