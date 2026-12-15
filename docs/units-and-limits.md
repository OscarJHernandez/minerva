# Units, unit conversion and limiting-case checks

Two chat tools in the `units` group sit beside `check_units` and `dimensional_analysis`: `convert_units`
(`POST /v1/compute/convert-units`, `minerva_engine.unit_conversion`) and `check_formula`
(`POST /v1/compute/check-formula`, `minerva_engine.formula_check`). Both return the generic `field_tool` card. The model
only calls them; every number comes from the engine, and nothing is shown unless a second route agrees.

## `convert_units`

A closed table of units with exact factors in coherent SI: SI prefixes (Q to q), g, cm, minute, hour, day, Julian year (365.25 d),
eV (and keV, MeV, GeV: exact since 2019), erg, dyne, gauss, statcoulomb, angstrom, fermi, barn, atm, bar, torr, the
thermochemical calorie (4.184 J), light-year, parsec, astronomical unit and degree. A unit is read from a small grammar of
its own (`erg/cm^2/s`, `GeV^-2`, `g cm^-3`; a fractional exponent only in parentheses). An unknown unit is refused with
the close names and the table, never guessed.

| Choice that is the user's | What the tool does without it |
| --- | --- |
| Natural units: `natural_constants` from `hbar`, `c`, `k_B` | Unlike dimensions (`m` to `s`, `GeV` to `m`) are refused and the question is asked. There is no default convention. |
| Electromagnetism in natural units: `heaviside_lorentz` (eps0 = 1) or `gaussian` (4 pi eps0 = 1), never both | Refused when electromagnetic units are mixed in without a choice. |
| degC and degF: `temperature_kind` absolute or difference | Refused: `20 degC` is 293.15 K as a temperature but 20 K as a difference. |

Conventions that a unit carries are stated on the card: statcoulomb and gauss are Gaussian CGS (with `1 statC =
1/(10 c) C` in the stated convention), the calorie is thermochemical, the year is the Julian year.

Two routes must agree. Route A composes the stored factors of the table; route B rebuilds each unit from its definition in
other table units (`erg = g cm^2 s^-2`, `pc = 648000/pi au`, `eV = e x 1 V`) and also derives the dimension from it. They agree at
60 digits and in dimension, else the status is `not_verified` and no number is shown. A natural-unit conversion
solves the dimension difference as exact rational powers of the chosen constants (`1 GeV^-1 = hbar c / GeV`, `1 eV = k_B^-1 ... K`)
and rebuilds the dimension with those powers. Affine temperatures are checked by converting the result back to the start.

Constants hbar, c and k_B are exact in SI. A conversion that needs eps0 uses the CODATA 2022 value, which is measured: the card says so and gives the relative
uncertainty.

`check_units` (and through it `check_formula`) also reads this table in `quantities` (`E: GeV`, `l: cm`) by converting to SI dimensions.
`dimensional_analysis` and `read_unit` still accept coherent SI only.

## `check_formula`

Input: a formula (`lhs = rhs`, or an expression), the unit or kind of each symbol (a unit the user did not state is labelled
"assumed by the assistant" on the card, as for `check_units`), and one to six limiting cases
`{symbol, point, expected, direction}`: as `symbol` tends to `point`, the formula should reduce to `expected`.

1. The dimensional check is `check_units` on the whole formula (both sides, sums, function arguments).
2. Each limit goes through the verified numerical `limit` machinery on the original formula (scales, decay rate, two precisions).
   If `expected` does not depend on the symbol, the case is `lim rhs = expected`. If it does (`m c^2 + p^2/(2m)` as `p -> 0`), the
   verified limit of `(rhs - expected) / (expected - e0)` must be 0, where `e0` is the limit of `expected`: the formula equals `expected`
   up to a correction that is negligible against the leading behaviour. A ratio tending to 1 would also accept `m c^2 + p^2/m`; this does not.
3. `expected` must itself have the dimension of the left side.

The result is per case `consistent`, `FAILED` or `not decided`, with the failing case named. A case the limit machinery cannot
decide is never a pass. The message always says that this does not show the formula is correct: it is "consistent with the stated units
and limits". The prompt of the `units` group asks the model to call `check_formula` before stating a final physics formula derived in prose,
with the limiting cases the physics demands, and never to invent a case to make a formula pass.

Wrong twins in the tests: relativistic energy with `p^2/m` instead of `p^2/(2m)`, a factor 2 in the rest energy, and the thin-film
thickness `d = (m + 1/2) lambda / n` (a factor 2 too large, dimensionally fine, failing the `m -> 0` case).

## Not covered

- Currencies, logarithmic units (dB), angles beyond the degree and radian, imperial and US customary units, and unit systems other than SI, Gaussian CGS and the natural conventions above.
- Limits at a symbol that only appears in a sum with a pole, oscillating limits and slowly convergent limits are `not decided` (the limit tool's rules).
- A formula with matrices or vectors, a derivative or an integral is not read by `check_formula`.
