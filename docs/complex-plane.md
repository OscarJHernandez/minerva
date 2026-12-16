# Complex plane: pictures, contours, contour integrals and residues (issue #306)

Status: the engine, the compute route and the chat tool are built (this page is also the contract between the engine/API side and the web side).

Minerva helps a researcher *see* a function of a complex variable, lay a contour on it (a standard one or one
they draw), and check a contour integral. It never picks the region, the contour, the branch or a parameter for
the user. A picture is samples, never evidence. A value is shown only when two independent routes agree.

## Engine operation `complex_plane` (`packages/engine/src/minerva_engine/complex_plane/`)

One operation in `ops.OPERATIONS`, called through `Engine`, run in the sandbox. Input `ComplexPlaneInput`:

```text
action: "picture" | "contour" | "integrate" | "residue" | "value"
expression: str            # f(z), LaTeX or text (`format`), parsed by the existing parsers (never sympify)
variable: str = "z"
format: "latex" | "text"
assumptions / parameters: numeric values for every other symbol (a picture needs numbers; none invented)
window: {re: [lo, hi], im: [lo, hi]}       # picture only; required, never defaulted (reason window_missing)
resolution: int (32..320, default 160)      # picture grid cells per side (longest side)
branch_cuts: {"log": angle, "sqrt": angle, "pow": angle}   # optional: direction (radians) of the principal
                                            # cut ray from the branch point; default is the principal branch
                                            # (angle = pi, the negative real axis) and the result says so
contour: ContourSpec                        # contour and integrate
point: [re, im]                             # residue and value
laurent_order: int (0..6)                   # residue: how many negative-power Laurent coefficients
```

`ContourSpec` is a tagged union (`kind`). Every number is a decimal string or number the user gave
(or a handle the user dragged in the web app: those are the user's numbers too). `orientation` is
`"ccw" | "cw"` where it applies (default ccw, stated in the result).

| kind | fields | notes |
|---|---|---|
| `circle` | center, radius | |
| `arc` | center, radius, theta_start, theta_end | open path |
| `rectangle` | re_lo, re_hi, im_lo, im_hi | |
| `polygon` | points[], closed | segment chain; also what a hand-drawn path is sent as |
| `semicircle` | center_re, radius, half: upper/lower | diameter on the real axis plus the arc |
| `indented_semicircle` | radius, half, indents: [{at, eps}] | small semicircular bumps around points on the real axis, skipping over them on the side away from the interior... the bump side is the user's (`side`: "over"/"under"), never chosen |
| `keyhole` | radius, eps, cut_angle, gap | big circle, small circle around 0, two lines along the cut at +-gap |
| `wedge` | radius, angle | sector 0..angle: [0,R], arc, ray back to 0 |
| `dogbone` | a, b, eps, gap | around a cut on the real segment [a, b] |
| `bromwich` | c, height, close: none/left/right, radius? | Re z = c from c-i*height to c+i*height; closing arc optional |
| `hankel` | eps, length, cut_angle | in along one side of the cut, round 0, out along the other |
| `parametric` | z_of_t (expression in t), t_lo, t_hi, closed? | |

Result `ComplexPlaneResult` (pydantic, `status` from the shared `Status`, `reason` a closed Literal):

- `picture`: `grid` = `{width, height, re: [lo, hi], im: [lo, hi], phase_b64, magnitude_b64, undefined_b64}`:
  uint8 per cell, row 0 at the TOP (largest Im). phase 0..255 maps -pi..pi; magnitude 0..255 is
  `log(1+|f|)` mapped by a fixed rule documented in the model (so 0 = zero, 255 = huge or pole); undefined
  is 0/1 (pole, overflow, non-finite). `points`: confirmed singular points and zeros
  `{kind: "pole"|"zero"|"essential"|"branch_point", re, im, order?, latex, confirmed_by}`: a candidate from
  SymPy is listed only if the numeric check confirms it (|f| grows like r^-m / shrinks like r^m at two radii);
  an essential singularity is labelled, never called a pole. `cuts`: segments/rays `{from: [re, im], to:
  [re, im], function_latex}` clipped to the window. `notes`: plain sentences (e.g. "principal branch").
- `contour`: `path` = sampled polyline `[[re, im], ...]` (dense enough to draw, <= 2000 points), `pieces`
  (named parts: "arc", "segment", "indent"...) with their own point ranges, `arrows` = `[{at: [re,im],
  dir: [dx,dy]}]`, `closed`, `winding` = `[{point_index, n}]` about every listed point (computed from the
  path by the argument-principle sum, exact integer), `flags` = `passes_through_pole`, `crosses_cut`,
  `too_close` (distance below a relative threshold), each naming the point/cut, and `truncation` for
  Bromwich/Hankel (`radius`, `measured_tail` at growing radii: a measurement, never a bound).
- `integrate`: everything `contour` gives, plus `quadrature` `{value_re, value_im, error_estimate, digits}`
  (mpmath, piece by piece, high precision, of f(z(t)) z'(t) with z' exact for presets), `residue_sum`
  `{value_re, value_im, latex?, terms: [{point_index, n, residue_latex, residue_re, residue_im}]}`, `agree`
  bool, `evidence` "checked_numerically" (or "symbolic_residues" when every residue is exact SymPy and the
  numeric small-circle check passed: still never "proved"). Refusals: `contour_through_pole`,
  `crosses_branch_cut`, `not_closed` (residue route needs a closed contour; quadrature alone is then a
  measurement labelled as such), `essential_singularity_inside` (residue route via Laurent only if verified),
  `routes_disagree`, `quadrature_unreliable`. `result_latex` is set only when `agree` and the value is
  exact (2*pi*i*sum of exact residues), so it may be numbered as a single result; otherwise None.
- `residue`: `order` (pole order, or "essential"/"regular"), `residue_latex`, numeric value, `laurent`
  `[{power, coefficient_latex}]`, `check` = small-circle integral divided by 2*pi*i agreeing to 1e-12 relative.

### Exact JSON shape (authoritative; written by the engine side, matches `apps/web/src/lib/complex-plane-types.ts`)

`ComplexPlaneResult` (`packages/engine/src/minerva_engine/complex_plane/models.py`) is flat. Every key is always
present (null / [] when it does not apply):

```text
status, reason, message, action, expression_latex, duration_ms
grid:    {width, height, re: [lo, hi], im: [lo, hi], phase_b64, magnitude_b64, undefined_b64, magnitude_rule}
points:  [{kind: pole|zero|essential|branch_point, re, im, order?, latex, confirmed_by}]   # picture; for contour and
                                   # integrate: the points the winding numbers refer to (confirmed singular points of
                                   # f, plus any `winding_points` the user gave, kind "given")
cuts:    [{from: [re, im], to: [re, im], function_latex}]
notes:   [str]
path:    [[re, im], ...]  pieces: [{name, start, end}] (indices into path)  arrows: [{at, dir}]  closed: bool
winding: [{point_index, n}]   flags: [{kind: passes_through_pole|too_close|crosses_cut, point_index?, cut_index?, message}]
truncation: {radius, measured_tail: [{radius, value}]} | null   # a measurement, never a bound
quadrature:  {value_re, value_im, error_estimate, digits}
residue_sum: {value_re, value_im, latex?, terms: [{point_index, n, residue_latex, residue_re, residue_im}]}
agree: bool|null, evidence: "checked_numerically"|"symbolic_residues"|"numerical_estimate"|null
result_latex: str|null     # only a verified exact 2*pi*i*sum of exact residues
order: int|"essential"|"regular"|null, residue_latex, residue_re, residue_im, laurent: [{power, coefficient_latex}],
check: {agree, error, message}|null
```

`grid` cells: row 0 is the TOP row (largest Im), column 0 the left; cell (i, j) holds f at the centre of its cell;
each `*_b64` is the base64 of `width * height` bytes in row-major order. `phase` byte = round((arg f + pi) / (2 pi)
* 255); `magnitude` byte = round(255 * (2/pi) * atan(log1p(|f|) / 2)) (0: f is 0; 255: infinite or huge);
`undefined` byte is 1 where f is not finite (then phase = 0, magnitude = 255).

Contour spec: numbers are JSON numbers or strings (`"pi/2"`), angles in radians, a point is `[re, im]` or a complex
string. Deviations from the table above: `indented_semicircle` has ONE `side` (`over`/`under`, required: the bump side
is the user's) for all its `indents: [{at, eps}]`; `hankel` takes an optional `gap` (legs at +-gap from the cut,
default `eps/10`, stated in `notes`); `bromwich` with a `radius` closes on the circle |z| = radius about the origin
(its height is then derived), otherwise on the circle of radius `height` about c; the input also takes optional
`winding_points` (extra points to report winding numbers for), `assumptions`.

Branch cuts. `branch_cuts` maps `log`, `sqrt`, `pow` to an angle A (a number or `"2*pi"`): the argument of the cut
function's argument is taken in (A - 2 pi, A], so the cut is the ray of direction A (mod 2 pi) from the branch point
and the default A = pi is the principal branch. `A = 2*pi` puts the cut on the positive real axis with arg in
(0, 2 pi], the textbook keyhole branch. Cuts are drawn (and listed in `cuts`) for functions of an affine argument
`a z + b` only; for other arguments the cut is visible as a colour discontinuity and a note says so. Other multivalued
functions (arcsin, arctan, ...) are drawn on their principal branch for pictures and refused for integrals.

Wrong twins in tests: residue off by sign, a missing 2*pi*i, cw vs ccw, a pole exactly on the path, 1e-6 error
in a residue, a branch-cut crossing for `sqrt(z)` and `log(z)`. Acceptance values: `oint_{|z|=2} 1/(z^2+1) = 0`,
`oint_{|z-i|=1} 1/(z^2+1) = pi`, `oint_{|z|=1} e^z/z^3 = pi i`, clockwise negates.

## API

- `POST /v1/compute/complex-plane` (Access/session like the other compute routes, `_log` with counters only).
- Chat tool `complex_plane` (its own group `complex`, keywords: complex plane, contour integral, residue,
  keyhole, Bromwich, Hankel, branch cut, winding number, domain colouring). The window, contour and every
  number are the user's: the model asks. Card type `complex_plane`. Plot-like results carry no number and
  no `@rN`; a verified exact integral value is a SINGLE_RESULT (a name). Direct route
  `POST /v1/chat/conversations/{id}/tools/complex_plane` so the card can recompute with a contour the user
  edited or drew (values typed or dragged on the card are the user's).

### Deviations from the first draft of this contract (as built)

- The chat tool's arguments are the engine input's fields (`ComplexPlaneArgs`): `action` is the only required one;
  `expression` is optional (not needed for `contour`); numbers may be sent as JSON numbers or text. The same body is
  accepted by the direct route, so the card posts what the engine takes.
- The direct route and the tool take `point` as text (`"I"`, `"pi/2"`); a two-element list `[re, im]` is read as
  `re + im*I`.
- `orientation` applies to the shapes the engine builds (circle, rectangle, semicircle, indented semicircle, keyhole,
  wedge, dogbone, Bromwich, Hankel); for `arc`, `polygon` and `parametric` the direction is the order the user gave
  (the angles, the points, the parameter range), so `orientation` is ignored there.
- A card has `data = {result, request, provenance, result_latex}`. `result_latex` is set (and the card numbered as a
  single result, `SINGLE_RESULT`) only for an integral whose evidence is `symbolic_residues`; a picture, a contour
  alone, a residue and every estimate have none. `provenance` labels window, contour and parameter values that no
  user message wrote as assumed by the assistant (a label, never a refusal).
- The card's `request` keeps the window, the contour's numbers and the branch angles as JSON numbers
  (`complex_tools.numeric_request`); the user's `parameters` and any value that is not a plain number (`"pi/2"`,
  `z_of_t`) stay text. The web card also reads numeric strings (`readRequest`), because conversations were stored
  with the engine's text numbers. A `contour` or `integrate` call with no window is drawn in a frame around the
  contour and its marked points (`framingWindow`; display only, no picture of f, labelled as not the user's window),
  and its winding numbers are always listed as text in the result panel.
- `provenance` compares VALUES, not spellings (`agent/complex_values.py`): `2+2i`, `2 + 2*I` and `(2)+(2)*j` are one
  number, and `|z - a| = r` gives the centre `a` (and `|z| = r` the centre 0). A number no message of the user wrote is
  still labelled "assumed by the assistant", and the card shows that label with the values.
- A verified residue (`\frac{1}{2}`, never a bare integer) and each Laurent coefficient as `c_{-k} = value` are in
  `known_latex` only for a `residue` whose small-circle check agreed. The poles, zeros, residue point and circular
  contours of a verified call travel as `places` (`PointEvidence`): an equation that only restates one (`z = 0`,
  `|z| = 1`) is a parameter of that call, neither learned as a definition nor tested (`point_evidence.py`); `z = 5`
  with no result naming 5 is a definition as before.
- The tool's text says plainly that the value of a contour integral already contains `2 pi i` (`VALUE:` line).
- Evidence in the chat: a `picture` or `contour` call is *sampled* (never accepted, check `none`); `integrate` and
  `residue` are `numeric` checks.
- `complex_plane` is a picture tool for the equation numbering (nothing but an exact integral is numbered) and has no
  `@rN` handle (not in `REFERENCEABLE_TOOLS`: a number would drop the contour).
- Residues of an essential singularity are the small-circle value (exact only if SymPy's residue passes the check);
  the circle radii used there are larger than for poles because e^(1/r) overflows tiny circles.
- Branch points are confirmed by the monodromy of each branched part (log, sqrt, powers) round a small circle, not by
  a jump of the whole function, so `sqrt(z) + log(z - 1)` has branch points at 0 and 1.

## Web

- `apps/web/src/components/complex/` : `domain-colouring.tsx` (draws the uint8 grid to a `<canvas>`, hue =
  phase, lightness from magnitude, undefined cells transparent; colours by HSL formula, no hard-coded theme
  colours for chrome), `complex-plane-figure.tsx` (canvas + SVG overlay: axes, ticks, points with markers by
  kind, cuts dashed, contour path with arrows, winding numbers next to points; the handles and the drawing
  surface are the figure's own pointer interaction), `complex-explorer.tsx` (the figure and the engine's
  answers as sentences; no controls). Live winding numbers in the browser from the polyline (shown as
  "preview"); the engine's answer replaces them when it comes back.
- Workbench mode `complex` (`components/workbench/complex-workbench.tsx`) is one text box and the picture: no
  buttons, selects or checkboxes. The text is the single source of truth (`lib/complex-plane-text.ts` reads it,
  plans the requests and writes contour lines back). One statement per line, or separated by `;`, `#` starts a
  comment:

  ```
  f = 1/(z^2+1)             the function (text syntax; a backslash makes it LaTeX)
  a = 2                     the value of another symbol
  window -3..3, -3..3       real range, imaginary range (the user's; never defaulted)
  resolution 160            optional, 32 to 320 (160 when not written)
  cut pow 2*pi              branch cut direction in radians, for log, sqrt or pow
  contour |z - i| = 1       circle; also arc, rectangle, polygon, semicircle, indented, keyhole, wedge,
                            dogbone, bromwich, hankel and z(t) = ... for t in lo..hi (see the page's list)
  integrate | winding       ask the engine about the contour
  residue at i terms 3      residue at a point, optional Laurent terms 0 to 6
  value at 1+2i             f at a point, evaluated numerically (several allowed; a click on the picture writes one)
                            (a point typed as a plain literal is sent with every digit written)
                            a click within 7 px of a marker writes that point as the engine found it: `residue at`
                            for a pole or essential singularity, `value at` for any other marker
  levels                    level lines of |f|
  ```

  Numbers are numbers, `pi`, `i` and `+ - * /` (`2*pi`, `1+2i`). A statement with a number missing is reported in
  a sentence that names it ("contour circle needs a radius: write |z - c| = r"), an unreadable line in a sentence
  naming the line. The text is read after a pause and the engine is asked after another (about half a second
  each); Ctrl or Cmd + Enter does both at once and asks again for a request that failed. A request is sent only
  once for the same text. Dragging a handle on the picture rewrites the contour line (numbers rounded to four
  decimals); `polygon` alone starts a polygon, each click on the picture appends a corner to that line, a click
  on the first corner (or a freehand stroke that returns to it) appends `closed`.
- The same text works in the main chat (`agent/complex_text.py` reads the grammar in Python, rule `complex_plane_text` in
  `agent/routing.py`). A message that is entirely statements of the grammar (multi-line or `;`-separated) runs the
  engine before the model replies: the card appears first and the model explains it. The rule needs every statement to
  read with every number it needs (prose, a typo'd keyword, a circle without a radius or a window without `f` leave the
  message to the model) and a verb or the `window` line to ask for the operation. One call is made, integrate >
  residue > value > winding > picture; the other statements stay in the message for the model. Every value is the user's own
  text, so the card carries no "assumed by the assistant" label.
- The chat card (`components/chat/complex-plane-card.tsx`) shows the picture, markers and sentences only: no
  controls, no form and no editing. The window, contour or numbers the assistant chose are labelled as such.
  Works at phone width, light and dark.

## Special functions and the value of f at a point

`zeta(s)`, Hurwitz `zeta(s, a)`, `dirichlet_eta`, `polylog(s, z)`, `digamma`, `airyai`, `airybi` and `lambertw` are read
only by this operation (`Builder(special_functions=True)`; every other tool still reads `zeta` as an ordinary symbol and
refuses the call). In LaTeX write `\operatorname{zeta}(z)`; `\zeta(z)` is the function only when `\zeta` is not also used
plainly in the formula (the rule for `\delta(` and `\theta(`), otherwise it stays the Greek letter and the error names the
two spellings. `\zeta_1(z)` is never the function.

Evaluation: a vectorised numpy/scipy path (`special.py`: Euler-Maclaurin for zeta and Hurwitz, the functional equation for
Re s < 0.5, scipy for gamma, erf, Airy and Lambert W) is used for the picture grid inside its accurate domain (|Im s| at
most 400, Re s from -150 to 200; digamma order 0 only). Outside it the grid falls back to mpmath cell by cell, capped at
6000 cells; a picture that needs more is `resource_limit`, never a partial grid. Measured on one machine, resolution 160:
zeta on -20..20 x -5..30 takes about 0.7 s, on -5..5 x -5..5 about 0.13 s.

Structure comes from `candidates()` and is confirmed by the same small-circle test as every other point: the pole of zeta
at 1, the trivial zeros -2k (exact) and the non-trivial zeros on the critical line, which are located by a root finder
(`mpmath.zetazero`) and carry "located numerically ... not an exact value" in `confirmed_by`; no list of zeros is stored.
The residue of zeta at 1 is 1 by the ordinary residue route. Lambert W, polylog with z in its argument and Hurwitz zeta with
z in its shift are multivalued: they are drawn on the principal branch with a note, and a contour or residue is refused
(`multivalued_function`).

`value` evaluates f at the user's point with mpmath at 30 and at 60 digits and is `ok` only when the two agree to 1e-20
relative. A pole, an undefined point, a branch point or a point on a cut is refused with a reason (`value_undefined`), never
shown as a number. The result carries the real and imaginary parts, a decimal, |f| and arg f, is worded "evaluated
numerically", and has no equation number and no `@rN` handle.

## Laurent series in an annulus

`action: "laurent"` lists the coefficients a_n of f in `r_inner < |z - center| < r_outer` for `n_min <= n <= n_max`
(at most 64 powers). The centre, both radii (`oo` for no outer circle; `r_inner` may be 0) and the powers are the
user's: a missing one is `annulus_missing` or `index_range_invalid`. A pole, essential singularity or branch point
strictly inside the annulus is refused as `singularity_in_annulus` naming it, and a branch cut across it is
`crosses_branch_cut`. SymPy only proposes exact coefficients (partial fractions and a geometric series per region
for a rational f, the series about the centre or about infinity for a punctured disc or exterior; never
`sympy.series` for another annulus). A coefficient is shown only if circle integrals of f, by a trapezoid rule in
mpmath at two radii and two precisions, agree with each other and with it; the partial sums rebuild f at sample
points with a falling error; and a_{-1} equals the sum of the residues inside `|z - center| < r_inner`. A function
with no proposed form (`exp(1/z)`, `exp(z)/(z-1)` on 1 < |z|) keeps the verified circle-integral numbers, labelled
"numerical", and never a guessed formula. The pin `1/((z-1)(z-2))` on `1 < |z| < 2` gives a_n = -1 for n <= -1 and
a_n = -1/2^(n+1) for n >= 0; the coefficients of another region fail the circle integrals. All of it is
"checked numerically", never proved. Tests: `packages/engine/tests/test_laurent.py`,
`services/api/tests/test_complex_laurent_tool.py`.

## Branched functions and the residue route

For a closed contour and a function with branch cuts, the residue route also applies when every cut lies outside
the contour: the branch point and points sampled along each cut ray all have winding number 0, so f is holomorphic
inside apart from poles (the keyhole case). Otherwise the result is a numerical estimate from two quadrature rules,
labelled as such, and the note names the cut that meets the inside.

## Screenshots (live model)

Taken on 2026-12-14 from this branch (the text-only interface) running locally against the deployed chat model
(`qwen4:35b-a3b`, thinking on, the production context and reply budget), with simulated graduate students asking
the questions in prose or typing the grammar. Dark theme at 1440 px unless noted.

- Chat, a message that is only the grammar (`f = 1/(z^2+1)`, `window`, `contour |z - i| = 1`, `integrate`): the
  engine runs before the model replies; ∮ = π from two agreeing routes, no "assumed" label; the typed window is drawn
  with the integral.
  ![Chat: grammar message and its card](images/complex-plane/chat-grammar-circle.png)
- Chat, the grammar for a circle traversed twice, `z(t) = 2*exp(2*I*t) for t in 0..2*pi closed`: winding number 2
  about both poles of `z/(z^2-1)`, ∮ = 4πi.
  ![Chat: winding numbers of a double circle](images/complex-plane/chat-grammar-winding.png)
- Chat, the grammar for a keyhole on `z^(-1/2)/(1+z)` with `cut pow 2*pi`: ∮ = 2π.
  ![Chat card: keyhole contour integral](images/complex-plane/chat-keyhole.png)
- Chat (asked in prose), the integral round `|z - i| = 1` with no window: the frame is drawn round the contour and
  the winding number is shown beside the pole.
  ![Chat card: contour integral with no window](images/complex-plane/chat-circle-integral.png)
- Chat (asked in prose), the picture of `1/(z^2+1)` on the student's window `[-3, 3] x [-3, 3]`.
  ![Chat card: picture with the student's window](images/complex-plane/chat-picture.png)
- Chat, `residue at 0 terms 3` for `e^z/z^3`: a pole of order 3, residue 1/2, c₋₃ = 1, c₋₂ = 1, c₋₁ = 1/2; and the
  same card in the light theme at phone width (390 px).
  ![Chat card: residue and Laurent coefficients](images/complex-plane/chat-residue.png)
  ![Chat card: residue, light theme, phone width](images/complex-plane/chat-residue-phone-light.png)
- Workbench, the text box and the picture: a circle round `i` with `integrate`.
  ![Workbench: text box and circle](images/complex-plane/workbench-text-circle.png)
- Workbench, `polygon` and five clicks on the picture (the corners are written into the line), then a click on the
  first corner closes it: π.
  ![Workbench: corners clicked on the picture](images/complex-plane/workbench-hand-drawn.png)
- Workbench, a keyhole with `cut pow 2*pi`: 2π.
  ![Workbench: keyhole](images/complex-plane/workbench-keyhole.png)
- Workbench, `contour circle` with no numbers: the sentence names what is missing and nothing is sent.
  ![Workbench: a missing number](images/complex-plane/workbench-missing-number.png)
- Workbench in the light theme at phone width (390 px).
  ![Workbench: light theme, phone width](images/complex-plane/workbench-phone-light.png)

- Chat, the grammar `f = zeta(z)` and `window -20..20, -5..30`: the pole at 1, the trivial zeros -2 to -20 and the
  first three zeros on the critical line, located numerically; and the same card in the light theme at 390 px.
  ![Chat card: the Riemann zeta function](images/complex-plane/chat-zeta-picture.png)
  ![Chat card: zeta, light theme, phone width](images/complex-plane/chat-zeta-phone-light.png)
- Chat, `f = zeta(z); residue at 1`: a simple pole with residue 1.
  ![Chat card: residue of zeta at 1](images/complex-plane/chat-zeta-residue.png)
- Chat, the grammar for an indented semicircle (`indent 0 eps 0.2`) on `exp(I*z)/z` with the typed window: 0.
  ![Chat card: indented semicircle](images/complex-plane/chat-grammar-indented.png)
- Workbench, a click on the picture writes `value at ...` into the text and the value appears below (30 and 60
  digits agree).
  ![Workbench: a click reads f at a point](images/complex-plane/workbench-click-value.png)
- Workbench, zeta with `value at` (a clicked point near -4) and `residue at 1`; and at phone width in the light theme
  with `value at 0.5+14.1347i`.
  ![Workbench: zeta](images/complex-plane/workbench-zeta.png)
  ![Workbench: zeta, light theme, phone width](images/complex-plane/workbench-zeta-phone-light.png)
- Chat, a plain-prose request to plot the Riemann zeta function on -20..20, -5..30: the complex-plane tool is loaded
  and draws the same picture as the grammar.
  ![Chat card: zeta from a prose request](images/complex-plane/chat-zeta-prose.png)
- Chat, `f = zeta(z); value at 0.5+14.134725141734693790i` (the first zero to 20 digits): every digit is kept, so
  |f| = 3.6e-19, the size the truncation of the point predicts.
  ![Chat card: zeta at the first zero to 20 digits](images/complex-plane/chat-zeta-value.png)
- Workbench, a click on the pole marker of zeta writes `residue at 1` (the point the engine found, not the click).
  ![Workbench: a click on the pole of zeta](images/complex-plane/workbench-zeta-pole-click.png)
- Workbench, `value at 0.5+14.134725141734693790i` typed: the point is sent as written, so |f| = 3.6e-19 as in the
  chat (the 4-decimal point gives 2.0e-5).
  ![Workbench: zeta at the first zero to 20 digits](images/complex-plane/workbench-zeta-20-digits.png)
- Chat, "Differentiate ζ(z)": the differentiate tool refuses ζ and names the complex-plane tool, instead of reading
  ζ(z) as a symbol times z.
  ![Chat card: the derivative of zeta is refused](images/complex-plane/chat-zeta-derivative-refused.png)
- Chat, the contour integral of ζ(z)/(z−2)² on |z − 2| = 0.5: a pole of order 2 at 2, and both routes give
  −5.890789416i = 2πi·ζ′(2); the residue at 2 is ζ′(2) = −0.937548254316 (small-circle check, as SymPy's form of it
  cannot be evaluated).
  ![Chat card: the contour integral of zeta/(z-2)^2](images/complex-plane/chat-zeta-cauchy.png)
  ![Chat card: the residue of zeta/(z-2)^2 at 2](images/complex-plane/chat-zeta-cauchy-residue.png)
