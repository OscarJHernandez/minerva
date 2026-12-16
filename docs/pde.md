# Linear PDEs: Green's functions, separation of variables, characteristics

Engine operation `pde` (`packages/engine/src/minerva_engine/pde/`), endpoint `POST /v1/compute/pde`, chat tool `pde`
in the tool group `green` (with `green_function`), card `field_tool`. Handbook: section `math.methods / pde`
(`methods_pde.yaml`, all `stated`).

## What the user chooses

Nothing that shapes an answer has a default. A missing field is a typed refusal naming it (`reason`, for example
`equation_missing`, `convention_missing`, `domain_missing`, `boundary_missing`, `terms_missing`), and the other refusals carry a closed reason too (`nonlinear`, `unsupported_domain`, `zero_mode`, `parameter_not_real`, `check_failed`, ...).

| Action | Fields |
| --- | --- |
| `green` | `equation` (heat, wave, laplace), `dimension` (1 to 3), `domain` (free, half, interval, rectangle, ball), `boundary` (dirichlet, neumann) where the domain has one, `sign` (L G = delta or L G = -delta), `wave_operator` for the wave equation, `diffusivity` / `wave_speed`, `length`, `height`, `radius`, `terms` for a series |
| `separate` | `equation`, `left` and `right` ends (heat, wave), `length` (and `height` for Laplace on the rectangle), the coefficient, `initial` (and `initial_velocity`), or `boundary_data` for Laplace, `terms` |
| `characteristics` | `speed` a(x, t), `initial` f(x), optional `rate` b(x, t) and `forcing` h(x, t) for u_t + a u_x = b u + h |

## What decides that a result is shown

SymPy or a textbook form only proposes. Every result is "checked numerically", never proved, and the convention is
returned with it. The check always uses the user's data, never the proposal's own constants.

- Laplace and Poisson: the equation away from the source by finite differences, the flux of grad G through a small
  sphere (or the jump in 1D) equal to the sign convention, the boundary condition at sampled boundary points,
  reciprocity G(x, xi) = G(xi, x).
- Heat: the equation for t > tau, total mass 1 (Gauss-Legendre quadrature) on free space, boundary conditions,
  G = 0 for t < tau.
- Wave: the spatial Fourier transform of the kernel against an ODE solve in time (`mpmath.odefun`), and the support
  of the kernel against the light cone.
- Series (interval, rectangle): compared with an image sum or a closed form, with the truncation error measured;
  on the rectangle a weak-form test against sine functions.
- Separation: coefficients against quadrature projections, the equation by finite differences, the boundary
  conditions; the error at t = 0 is measured (a measurement on sampled points, not a bound).
- Characteristics: the equation by numerical differentiation, the initial data, and an independent ODE integration
  (`scipy.integrate.solve_ivp`, DOP853) along the characteristic from its foot.

Wrong twins in `packages/engine/tests/test_green_pde.py` and `test_pde_separate_characteristics.py` (a sign, a
missing 1/(4 pi) or 1/(2 pi), the wrong image sign or strength, a wrong cone, a series term, 1e-6 factors) must stay
`not_verified`.

## Refused, with a reason

Nonlinear equations (a coefficient that contains u), variable coefficients in heat, wave and Laplace, systems,
domains other than those listed, the interior Neumann problem of the Laplacian (no ordinary Green's function), a
parameter not declared real where the characteristics need it.

## Eigenfunction expansion of a Green's function (`green_function`, `kind=eigen_expansion`)

For `L y = a2 y'' + a1 y' + a0 y` with weight `w` on `[a, b]`, one separated condition per end and the user's number
`terms` of terms, the tool returns the eigenpairs of `L phi = lambda w phi` (closed forms for Dirichlet and Neumann ends;
for a Robin end the transcendental equation and numerical roots, checked by counting the zeros of each eigenfunction),
the series `G = sum phi_n(x) phi_n(s) / lambda_n` with `L G = delta`, and, for an optional source `f`, the coefficients
`b_n = <f, phi_n>_w / lambda_n` of `u = sum b_n phi_n` solving `L u = w f` (plus the exact `u` when its residual and
conditions are exact zeros). Constant coefficients and the Euler form `a2 = P x, a1 = P, a0 = Q/x, w = W/x` (through
`t = ln x`) are read, with numbers only; a Robin condition must keep the problem positive. A zero eigenvalue is refused
with the solvability condition. Shown only if the eigenpairs satisfy the ODE and both conditions in `x` with the
user's coefficients, the eigenfunctions are orthonormal by quadrature, the truncated series agrees with the closed-form
Green's function of the `boundary_value` route with an error that falls as N grows (a measurement, never a bound), and
each `b_n` agrees with quadrature. Pins: `-u'' = f` on `[0, 1]`, Dirichlet: `phi_n = sqrt(2) sin(n pi x)`,
`lambda_n = n^2 pi^2`, `G = x(1 - s)` for `x < s`; `f = x` gives `u = (x - x^3)/6`, `b_n = sqrt(2) (-1)^(n+1)/(n pi)^3`
(that is `2 (-1)^(n+1)/(n pi)^3` as the coefficient of `sin(n pi x)`). Euler: `-(x u')' = lambda u / x` on `[1, e]`
has `sin(n pi ln x)`, `lambda_n = n^2 pi^2`. Tests: `packages/engine/tests/test_green_eigen.py`.
