# Integral transforms (`integral_transform`)

One tool for Abel equations, Riemann-Liouville and Caputo fractional calculus, Laplace transforms, convolution and
Fourier transforms. SymPy only **proposes** a closed form; it is shown only if an independent numerical check of the
DEFINING integral (mpmath quadrature) agrees. With a `candidate` (the user's own result) the tool only answers
agrees / disagrees / undecided and never shows the correct formula. Agreement is "checked numerically", never a
proof (`symbolic_zero` stays `None`).

## Fourier transforms

Actions `fourier`, `inverse_fourier`, `fourier_sine` and `fourier_cosine`. The **convention is the user's** and has no
default; a missing one is the typed refusal `convention_missing`. The closed list:

| `convention` | forward | inverse | Plancherel |
|---|---|---|---|
| `unitary_angular` | `F(k) = (2 pi)^(-1/2) int f e^(-ikx) dx` | `(2 pi)^(-1/2) int F e^(ikx) dk` | `int abs(F)^2 = int abs(f)^2` |
| `non_unitary_angular` | `F(k) = int f e^(-ikx) dx` | `(1/2 pi) int F e^(ikx) dk` | `int abs(F)^2 = 2 pi int abs(f)^2` |
| `ordinary_frequency` | `F(xi) = int f e^(-2 pi i xi x) dx` | `int F e^(2 pi i xi x) dxi` | `int abs(F)^2 = int abs(f)^2` |

The sine and cosine transforms are the one-sided integrals of a function on `x > 0`: `sqrt(2/pi) int_0^inf f cos(kx) dx`
(unitary), `2 int_0^inf` (non-unitary angular and ordinary frequency, with `cos(2 pi xi x)` for the latter); the
result variable is `k` (or `xi`, written `k` in the tool).

How a result is checked:

* The input must be absolutely integrable. The decay of `abs(f)` is measured over windows near `10^3` and `10^5` and
  must beat `1/x^1.1`; a constant, `sin(x)`, `exp(x)` or a function that decays too slowly is refused
  (`not_absolutely_integrable`, "a distribution, not an ordinary Fourier transform"); `DiracDelta` and `Heaviside` are
  refused by the parser. A parameter without a declared sign (`exp(-a x^2)` with `a` complex) is refused the same way.
* The defining integral is evaluated by `mpmath.quadosc` (the oscillatory half-line integrals, split at 0) at four
  real sample points of mixed sign (positive only for the one-sided transforms) and two parameter sets sampled from the
  declared assumptions, and compared with the closed form at relative tolerance `1e-12` (a value far below the largest
  of its parameter set is judged against that size: the quadrature has an absolute accuracy, not a relative one).
* **Plancherel**: `int abs(F)^2` and `int abs(f)^2`, both by quadrature, must agree with the convention's factor to
  `1e-10`. It catches a wrong prefactor and a wrong scale that a pointwise check could miss; when a square integral
  does not settle the check is skipped, said so, and the pointwise check alone decides.
* SymPy's own transform is the ordinary-frequency one and is converted to the chosen convention; when it gives the
  form valid for `k > 0` only (for example `pi exp(-2 pi k)` for `1/(1+x^2)`), an even input gets the same form in
  `abs(k)` as a second proposal and the check decides between them.

Wrong twins (in `packages/engine/tests/test_integral_transform.py`): a dropped `sqrt(pi)`, a wrong width, the unitary
result under the non-unitary convention (caught by Plancherel as well), a `1e-6` factor, the conjugate transform of an
odd function (the wrong sign of the exponent) and a shift error (`e^(+ik)` for `e^(-ik)`).

Not covered: distributions (a delta, a step, a constant, `sin x`), transforms in several variables, the inverse
sine and cosine transforms, and functions whose transform needs a principal value.
