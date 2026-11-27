# Plots

Operation `plot` (engine `plot/`, endpoint `POST /v1/compute/plot`; issue #235). This first part is the engine and
the API only: the chat tool, the card and the workbench mode come in the next pull request, and contours of the
bivariate Normal after it.

A request is a list of curves and, for expressions, a window:

* an **expression** of one variable (`format` text or LaTeX). Every other symbol must be a number: a plot needs
  numbers (`not_numeric` names the symbols that are missing). The window is required (`window_missing`); nothing
  chooses it for you;
* a **probability family** of the registry (`normal`, `gamma`, `poisson`, ...) with numeric parameters, read by the
  same reader as `statistical_model`, so an invalid parameter is `parameter_invalid` and a missing one
  `parameter_missing`. Without a window the engine proposes one (below).

## What the picture may show

A plot shows samples; it is not a proof and makes no claim beyond them. What it must not do is draw something
false:

* every sample is evaluated twice: in floating point and with mpmath at 30 digits. Where the two disagree (the
  float route lost precision to cancellation), a 60-digit evaluation decides: the high-precision value is drawn
  only if 30 and 60 digits agree; otherwise the point is a gap (`evaluators_disagree`);
* a non-finite or non-real value is a gap, never interpolated across. Gaps are listed in `excluded` with a reason:
  `pole` (unbounded next to it: `1/x` at 0, `tan` at its odd multiples of pi/2), `undefined` (bounded next to it:
  the removable hole of `sin(x)/x` at 0), `non_real` (`sqrt(x)` for negative `x`);
* refinement bisects where neighbouring samples jump (at most 4,000 points and 14 bisections of one interval). A
  jump that refinement cannot resolve is a pole only if the function leaves the range of its two neighbours in
  between; a steep monotone stretch (`1000 x`, `x^(-1/2)` near 0) stays one curve. Whether refinement finished
  within its bounds is reported (`refinement_complete`);
* only a registry family is a density (`kind: density`), or mass points for a discrete family (`kind: mass`); an
  expression is a function (`kind: function`) and is never normalised, whatever it looks like. Outside its support
  a density is 0, whatever its formula gives there (the Gamma formula `x e^(-x)` is negative at `x = -1`).

## Windows for a family

When the caller gives no window, the engine grows an interval until quadrature of the density holds all but
1e-6 of the probability, then moves each end in to its 5e-7 quantile (piecewise quadrature, then bisection inside
the piece where the cumulative mass crosses). The probability left outside is measured on the final window and
reported as `tail_mass`, and `window_chosen_by_engine` says the window was not yours. A discrete family is
summed from the bottom of its support until 1 - 1e-6 is reached. A window you give is used as is, and no tail is
claimed.

## Checks

`packages/engine/tests/test_plot.py` compares samples with closed forms written by hand (a polynomial, `sin(x)/x`,
a narrow Gaussian, a shifted and scaled Normal, Poisson and Binomial masses, the Gamma density outside its
support), checks the positions of poles and holes, the quantile window, and every refusal.
`minerva_engine/reference/plot.py` holds reference problems with hand-known answers (the poles of `tan`, Poisson
masses, the normal quantile 4.8916385), and the wrong-result meta-test shifts each of them.

## Not covered

Plots of several variables (contours come with the bivariate Normal), parametric and implicit curves, log axes,
and anything chosen for the user: no window for an expression, no parameter value.
