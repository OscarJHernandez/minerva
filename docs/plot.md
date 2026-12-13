# Plots

Operation `plot` (engine `plot/`, endpoint `POST /v1/compute/plot`, chat tool `plot` in its own tool group `plot`, card
`plot`, a workbench mode "Plots"; issue #235).
Contours of the bivariate Normal are part of the same operation (below).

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

## In the chat and the workbench

* The chat tool `plot` takes the same request. The window and every number are the user's: a missing window is a
  question, never a default (an evaluation case pins that the assistant asks). To plot a density from an earlier
  statistics or bivariate Normal result, the assistant re-sends the family and the same numbers. A window end or a
  parameter no user message wrote is labelled "assumed by the assistant" on the card and in the tool text.
* Nothing a plot shows is evidence: the tool registers no formula (`known_latex` and `quoted_latex` stay empty), its
  card has no equation number and no `@rN`, and its evidence reason is `sampled`, never `verified`, and never an
  accepted result.
* The card draws each segment as its own path (the shared `LinePlot` learned segments; its other callers are
  unchanged), mass points as bars, a dashed line at a pole and an open circle at another gap, lists every excluded
  point with its reason, says when the window was chosen by Minerva and how much probability it leaves out, and has
  a data table, CSV and SVG downloads and a form to redraw on another window (posted through
  `POST /v1/chat/conversations/{id}/tools/plot`, the same engine). A statistics card for a `moments` result with
  numeric parameters has a Plot button.
* The workbench has a "Plots" mode with an expression, its variable and a window (no default window).

## Zoom, hover, export, follow-ups

* Every line plot and contour card is interactive in the browser, with no chart library and only theme tokens. A drag
  with the mouse draws a box and zooms to it; the + and - buttons (or the keys) zoom about the middle; Reset (or `0`,
  `Esc`) returns to the engine's view; tapping or hovering the plot, or the left and right arrow keys, moves a cursor.
  A touch screen uses the buttons and taps (a drag is left to scrolling). The reading under the plot (an `aria-live`
  line) names, per curve, the sample nearest the cursor and says "no sample near x" when there is none within 2% of
  the width; it never interpolates. On a contour card the reading is the engine's own grid cell (x, y, density), and
  zooming scales both axes by one factor, so an ellipse is not distorted. Zooming changes only what is drawn: the
  samples, the data table and the CSV are the engine's, unchanged, and a zoomed view never claims more than they show.
* Downloads: CSV (the samples or the contour polylines), SVG and PNG (the SVG with the theme's colours resolved, drawn
  on a canvas at twice the size in the browser; if the browser cannot, the card says so and the other two remain).
* "Overlay the density with standard deviation 1" is a follow-up turn like any other: the model sends one `plot` call
  listing both curves (the earlier one with the numbers the user wrote then, the new one with the new number), and
  every number must be in some user message or is labelled "assumed by the assistant"
  (`test_an_overlay_is_a_follow_up_turn_that_keeps_the_first_curve_and_the_users_numbers`). Nothing is stored between
  turns as a "model": the plot is always rebuilt from numbers.
* A one-dimensional marginal or conditional of the bivariate Normal (the `multivariate_normal` actions, each already
  checked) has a "Plot this density" button on its card. It sends a Normal with that verified result's own mean and
  variance (a conditional's already holds at the value the user fixed), only when both are plain numbers, and adds
  no window: the engine chooses and discloses one. So the marginal and conditional views reuse the verified actions
  and are drawn by the same plot path as any Normal.

## Contours of the bivariate Normal

A request has curves or one `contour` (`PlotInput.contour`): a numeric `mean`, a numeric 2 x 2 `covariance`, the
`probabilities` to enclose (no default, at most 6, each strictly between 0 and 1: `probability_missing` /
`probability_invalid`) and optionally a `window` with an x and a y range. The mean and covariance are read by the
bivariate Normal's own reader (`stats/mvn.py`), so an asymmetric, singular or indefinite covariance is refused with the
same reasons (`not_symmetric`, `singular_covariance`, `not_positive_definite`, `dimension_unsupported`); a symbol is
`not_numeric`. Without a window the engine takes the box that holds the largest contour with a 15% margin and says so
(`window_chosen_by_engine`).

For a mean m and covariance S the density is constant on the ellipses Q(x) = (x - m)^T S^-1 (x - m) = c, with value
exp(-c/2) / (2 pi sqrt(det S)). Q is chi-squared with two degrees of freedom, so the ellipse Q <= c encloses probability
exactly 1 - exp(-c/2). The contour for probability p is therefore Q = c_p with **c_p = -2 ln(1 - p)**, at density
level **(1 - p) / (2 pi sqrt(det S))**, with axes along the eigenvectors of S and half-lengths **sqrt(c_p lambda_i)**
(S = I, p = 1/2: a circle of radius sqrt(2 ln 2)). The result lists, per probability, p, c_p, the level, a closed polyline
of 256 vertices and the axes (major first), and an 81 x 81 grid of the density over the window for a heatmap.

The ellipse comes from the eigen-decomposition. It is shown only if three checks that do not use it agree; otherwise
the status is `not_verified` and nothing is drawn:

* every vertex, read back, has Q = c_p to 1e-9 (relative) with Q from NumPy's inverse of S, and SciPy's density at the
  vertex equals the level;
* the probability enclosed by the curve through the vertices, by quadrature of the density (a sector integral about the
  mean, Gauss-Legendre from SciPy, repeated with more nodes until it has converged), agrees with p to 1e-7. The curve is
  a periodic cubic spline through the vertices, not the chords: 256 chords miss p by about 1e-5, the spline by
  4e-10 at any eccentricity (a spline in the polar angle was tried first and failed for a ratio of axes of 10);
* the grid equals SciPy's `multivariate_normal` density at every cell (1e-9 of the peak) and its maximum is at the cell
  with the smallest Q, which is the cell closest to the mean in the metric of the density (when the mean is in the
  window).

A covariance whose eigenvalues differ by more than 1e8 is refused (`singular_covariance`): the checks cannot be made at
that conditioning. Wrong twins (a dropped off-diagonal term, swapped half-lengths, `c = -ln(1 - p)`, a 1e-6 scale, a
scaled grid, a peak elsewhere) are in `tests/test_plot_contours.py`. In the chat the probabilities are the user's: a
missing one is a question, and one no user message wrote is labelled "assumed by the assistant". The card draws the
heatmap with a theme colour ramp, the ellipses as closed paths labelled with their probability at an equal x and y
scale, the axes as thin lines, an accessible list (p, level, half-lengths, directions) and a CSV of the polylines. The
bivariate Normal card has a "Contours" button that asks for the probabilities (none is prefilled).

## Checks

`packages/engine/tests/test_plot.py` compares samples with closed forms written by hand (a polynomial, `sin(x)/x`,
a narrow Gaussian, a shifted and scaled Normal, Poisson and Binomial masses, the Gamma density outside its
support), checks the positions of poles and holes, the quantile window, and every refusal.
`minerva_engine/reference/plot.py` holds reference problems with hand-known answers (the poles of `tan`, Poisson
masses, the normal quantile 4.8916385), and the wrong-result meta-test shifts each of them.

## Not covered

Surfaces other than the bivariate Normal's contours, parametric and implicit curves, log axes,
and anything chosen for the user: no window for an expression, no parameter value.
