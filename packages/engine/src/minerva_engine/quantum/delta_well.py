"""One interior Dirac point interaction in a one-dimensional Dirichlet box."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from .claims import Reference
from .common import HBAR, Outcome, refuse


def _series_product(a: list[sp.Expr], b: list[sp.Expr]) -> list[sp.Expr]:
    return [
        sp.expand(sum((a[i] * b[k - i] for i in range(k + 1)), sp.S.Zero)) for k in range(len(a))
    ]


def _regular(n: int, f: sp.Rational, count: int = 3) -> tuple[sp.Expr, ...]:
    """Taylor coefficients of the diagonal resolvent with level n removed.

    In units hbar²/(2 m L²), put k = q + t, q = n*pi. Subtract
    2 sin²(q f)/(k²-q²) from -sin(k f) sin(k(1-f))/(k sin(k)).
    Expand in t first, then convert to the energy displacement 2 q t + t².
    """
    q = n * sp.pi
    s, c = sp.sin(q * f), sp.cos(q * f)
    h = 2 * f - 1
    size = count + 2  # the pole costs one power of t
    fact = [sp.factorial(i) for i in range(size + 1)]
    # sin(kf) sin(k(1-f)) / sin(k) = [cos(2qf) cos(ht) - sin(2qf) sin(ht) - cos(t)] / (2 sin(t))
    top = [
        ((1 - 2 * s**2) * h**i - 1) * (-1) ** (i // 2) / fact[i]
        if i % 2 == 0
        else -2 * s * c * h**i * (-1) ** (i // 2) / fact[i]
        for i in range(size)
    ]
    sine = [(-1) ** (i // 2) / fact[i + 1] if i % 2 == 0 else sp.S.Zero for i in range(size)]
    inverse = [sp.S.One]  # of sin(t)/t
    for k in range(1, size):
        inverse.append(-sum((sine[i] * inverse[k - i] for i in range(1, k + 1)), sp.S.Zero))
    shifted = [(-1 / q) ** i / q for i in range(size)]  # 1/(q + t)
    full = _series_product(_series_product(top, inverse), shifted)
    pole = [s**2 / q * (-1 / (2 * q)) ** i for i in range(size)]  # 2 sin²(qf)/(2q + t)
    # Both carry a factor 1/t, so the difference vanishes at t = 0 and starts one power later.
    regular = [-full[i] / 2 - pole[i] for i in range(1, count + 1)]
    # t in powers of the displacement w: t = (w - t²)/(2q)
    shift = [sp.S.Zero] * count
    if count > 1:
        shift[1] = 1 / (2 * q)
    for k in range(2, count):
        shift[k] = -sum((shift[i] * shift[k - i] for i in range(1, k)), sp.S.Zero) / (2 * q)
    out = [sp.S.Zero] * count
    power = [sp.S.One] + [sp.S.Zero] * (count - 1)
    for value in regular:
        out = [x + value * p for x, p in zip(out, power, strict=True)]
        power = _series_product(power, shift)
    return tuple(sp.expand(x) for x in out)


def _matched(n: int, f: Any, strength: Any, levels: list[int]) -> list[Any]:
    """Independent finite-coupling solution, matching two sines at the derivative jump."""
    q = n * mp.pi
    k = mp.findroot(lambda x: x * mp.sin(x) + strength * mp.sin(x * f) * mp.sin(x * (1 - f)), q)
    ratio = mp.sin(k * f) / mp.sin(k * (1 - f))

    def overlap(w: Any, length: Any) -> Any:
        return length * (mp.sinc((k - w) * length) - mp.sinc((k + w) * length)) / 2

    norm = mp.sqrt(overlap(k, f) + ratio**2 * overlap(k, 1 - f))
    return [k**2] + [
        mp.sqrt(2)
        * (overlap(j * mp.pi, f) + (-1) ** (j + 1) * ratio * overlap(j * mp.pi, 1 - f))
        / norm
        for j in levels
    ]


def _verify(
    n: int,
    f: sp.Rational,
    levels: list[int],
    coefficients: list[list[sp.Expr]],
    unit: bool = True,
) -> bool:
    # Fit the finite-coupling matched solutions, without using any Green function.
    with mp.workdps(100):
        fraction = mp.mpf(int(f.p)) / int(f.q)
        h = mp.mpf("1e-8")
        points = list(range(-4, 5))
        inverse = mp.matrix([[i**j for j in range(9)] for i in points]) ** -1
        try:
            solved = [_matched(n, fraction, h * i, [n, *levels]) for i in points]
            values = mp.matrix(
                [[row[0], *(x / (1 if unit else row[1]) for x in row[2:])] for row in solved]
            )
            fit = inverse * values
            return all(
                abs(fit[r, j] / h**r - mp.mpf(str(sp.N(a, 40))))
                <= mp.mpf("1e-15") * abs(fit[r, j] / h**r) + mp.mpf("1e-25")
                for r, row in enumerate(coefficients, 1)
                for j, a in enumerate(row)
            )
        except (ValueError, ZeroDivisionError):
            return False


def delta_well(
    n: int,
    mass: sp.Expr,
    length: sp.Expr,
    position: sp.Expr,
    strength: sp.Expr,
    order: int,
    selected: list[int],
    parameter: str,
    parameter_latex: str,
    unit_norm: bool = True,
    samples: list[dict[sp.Symbol, sp.Expr]] | None = None,
    user: dict[sp.Symbol, sp.Expr] | None = None,
) -> Outcome:
    f = sp.cancel(position / length)
    if (
        mass.is_positive is not True
        or length.is_positive is not True
        or strength.is_real is not True
    ):
        raise refuse(
            "delta_parameters",
            "Use positive mass and width and a real delta strength.",
            Status.PARSE_ERROR,
        )
    if not isinstance(f, sp.Rational) or not 0 < f < 1 or f.q > 1000:
        raise refuse(
            "delta_location",
            "Specify an interior rational fraction of the width, with denominator at most 1000.",
            Status.UNSUPPORTED,
        )
    unit = HBAR**2 / (2 * mass * length**2)
    beta = strength / (length * unit)
    s = sp.sqrt(2) * sp.sin(n * sp.pi * f)
    b = s**2
    node = bool((f * n).is_integer)
    r0, r1, r2, r3 = (*_regular(n, f, max(order, 3)), sp.S.Zero)[:4]
    # E - E_n = w solves w = beta b / (1 - beta R(w)), R(w) = r0 + r1 w + r2 w^2 + ...
    energies = [
        b,
        b * r0,
        b * (r0**2 + b * r1),
        b * (r0**3 + 3 * b * r0 * r1 + b**2 * r2),
    ]
    # The component along the reference state is (1 - w^2 R'(w)/b)^(-1/2) for unit norm.
    parallel = [
        sp.S.Zero,
        b * r1 / 2,
        b * (r0 * r1 + b * r2),
        b * (3 * r0**2 + 2 * b * r1) * r1 / 2
        + 3 * b**2 * r0 * r2
        + 3 * b**3 * r3 / 2
        + 3 * b**2 * r1**2 / 8,
    ]
    if not unit_norm:
        parallel = [sp.S.Zero] * 4

    def perpendicular(j: sp.Expr) -> list[sp.Expr]:
        gap = sp.pi**2 * (n**2 - j**2)
        first = s * sp.sqrt(2) * sp.sin(j * sp.pi * f) / gap
        return [
            first,
            first * (r0 - b / gap),
            first * (r0**2 + b * r1 - 2 * b * r0 / gap + b**2 / gap**2 + parallel[1]),
            first
            * (
                r0**3
                + 3 * b * r0 * r1
                + b**2 * r2
                - b * (3 * r0**2 + 2 * b * r1) / gap
                + 3 * b**2 * r0 / gap**2
                - b**3 / gap**3
                + parallel[1] * (r0 - b / gap)
                + parallel[2]
            ),
        ]

    j = sp.Symbol("j", positive=True, integer=True)
    off = perpendicular(j)
    rows = [
        FieldToolRow(
            label="Point interaction",
            latex=rf"V(x) = \left({to_latex(strength)}\right)\delta\left(x-\left({to_latex(position)}\right)\right)",
        ),
        FieldToolRow(
            label="Sine basis",
            latex=rf"\phi_j(x)=\sqrt{{\frac{{2}}{{{to_latex(length)}}}}}\sin\left(\frac{{j\pi x}}{{{to_latex(length)}}}\right)",
        ),
        FieldToolRow(label=f"E_{{{n}}}^{{(0)}}", latex=to_latex(unit * (n * sp.pi) ** 2)),
    ]
    rows.append(
        FieldToolRow(
            label="Derivative jump at the point a",
            latex=rf"\psi'(a^+) - \psi'(a^-) = \left({to_latex(2 * mass * strength / HBAR**2)}\right)\,{parameter_latex}\,\psi(a)",
            condition="Here a denotes the delta position. The wavefunction is continuous.",
        )
    )
    for r in range(1, order + 1):
        rows.extend(
            [
                FieldToolRow(
                    label=f"E_{{{n}}}^{{({r})}}", latex=to_latex(unit * beta**r * energies[r - 1])
                ),
                FieldToolRow(
                    label=rf"c_{{{n}}}^{{({r})}}",
                    latex=to_latex(beta**r * parallel[r - 1]),
                    condition="component along the reference state",
                ),
                FieldToolRow(
                    label=rf"c_{{j}}^{{({r})}}",
                    latex=to_latex(beta**r * off[r - 1]),
                    condition=f"every positive integer j except {n}",
                ),
            ]
        )
    for m in selected if order >= 2 else []:
        a = strength * s * sp.sqrt(2) * sp.sin(m * sp.pi * f) / length
        gap = unit * sp.pi**2 * (n**2 - m**2)
        rows.extend(
            [
                FieldToolRow(label=f"V_{{{m},{n}}}", latex=to_latex(a)),
                FieldToolRow(
                    label=f"E_{{{n},{m}}}^{{(2)}}",
                    latex=to_latex(a**2 / gap),
                    condition="individual contribution using the signed energy gap",
                ),
            ]
        )
    levels = list(dict.fromkeys([n, 1, 2, n + 1, *selected]))
    states = [parallel if k == n else [a.subs(j, k) for a in off] for k in levels]
    expected = [[energies[i], *(state[i] for state in states)] for i in range(order)]
    if node:
        ok = all(a == 0 for row in expected for a in row)
        name = "The unperturbed eigenfunction vanishes at the point, satisfying the jump condition without any correction"
    else:
        ok = _verify(n, f, levels, expected, unit_norm)
        name = f"Dimensionless energy and {'normalized' if unit_norm else 'intermediate-normalized'} sine coefficients at levels {levels} agree with a separate derivative-jump solution through order {order}"

    def state(r: int, level: int, wanted_unit: bool) -> sp.Expr:
        if wanted_unit is not unit_norm:
            other = delta_well(
                n,
                mass,
                length,
                position,
                strength,
                order,
                selected,
                parameter,
                parameter_latex,
                wanted_unit,
            )
            return sp.sympify(other.reference.state(r, level, wanted_unit))
        value = parallel[r - 1] if level == n else off[r - 1].subs(j, level)
        return beta**r * value

    return Outcome(
        reference=Reference(
            n,
            {r: [unit * beta**r * energies[r - 1]] for r in range(1, order + 1)},
            state,
            samples or [],
            user or {},
        ),
        rows=rows,
        checks=[FieldToolCheck(name=name, passed=ok)],
        conditions=[
            f"One interior Dirac delta in a one-dimensional infinite square well. H = H0 + {parameter} V. The strength has units of energy times length.",
            "At each order sum c_j times the sine functions over j >= 1, replacing the reference term by its separate coefficient. "
            + (
                "Unit norm and positive reference overlap."
                if unit_norm
                else "Intermediate normalization <n|psi> = 1."
            )
            + " The series is formal.",
            "The energy uses the full reduced Green function. The listed intermediate levels only illustrate individual terms.",
        ],
    )
