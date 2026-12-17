"""One interior Dirac point interaction in a one-dimensional Dirichlet box."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from .common import HBAR, Outcome, refuse


def _regular(n: int, f: sp.Rational) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Taylor coefficients of the diagonal resolvent with level n removed.

    In units hbar²/(2 m L²), put k = q + t, q = n*pi. Subtract
    2 sin²(q f)/(k²-q²) from -sin(k f) sin(k(1-f))/(k sin(k)).
    Expand in t first, then convert to the energy displacement 2 q t + t².
    """
    q = n * sp.pi
    s, c = sp.sin(q * f), sp.cos(q * f)
    h = 2 * f - 1
    a = s**2
    b = h * s * c
    d = -(1 - h**2 * sp.cos(2 * q * f)) / 4
    e = -(h**3) * s * c / 6
    r0 = b / q - a / (2 * q**2)
    r1 = ((d + a / 6) / q - b / q**2 + 3 * a / (4 * q**3)) / (2 * q)
    r2 = ((e + b / 6) / q - (d + a / 6) / q**2 + b / q**3 - 7 * a / (8 * q**4) - r1) / (4 * q**2)
    return r0, r1, r2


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


def _verify(n: int, f: sp.Rational, levels: list[int], coefficients: list[list[sp.Expr]]) -> bool:
    # Fit the finite-coupling matched solutions, without using any Green function.
    with mp.workdps(75):
        fraction = mp.mpf(int(f.p)) / int(f.q)
        h = mp.mpf("1e-8")
        points = list(range(-3, 4))
        inverse = mp.matrix([[i**j for j in range(7)] for i in points]) ** -1
        try:
            values = mp.matrix([_matched(n, fraction, h * i, levels) for i in points])
            fit = inverse * values
            return all(
                abs(fit[r, j] / h**r - mp.mpf(str(sp.N(a, 40)))) < mp.mpf("1e-19")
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
    r0, r1, r2 = _regular(n, f)
    energies = [b, b * r0, b * (r0**2 + b * r1)]
    parallel = [sp.S.Zero, b * r1 / 2, b * (r0 * r1 + b * r2)]

    def perpendicular(j: sp.Expr) -> list[sp.Expr]:
        gap = sp.pi**2 * (n**2 - j**2)
        first = s * sp.sqrt(2) * sp.sin(j * sp.pi * f) / gap
        return [
            first,
            first * (r0 - b / gap),
            first * (r0**2 + b * r1 - 2 * b * r0 / gap + b**2 / gap**2 + parallel[1]),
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
    for m in selected:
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
        ok = _verify(n, f, levels, expected)
        name = f"Dimensionless energy and normalized sine coefficients at levels {levels} agree with a separate derivative-jump solution through order {order}"
    return Outcome(
        rows=rows,
        checks=[FieldToolCheck(name=name, passed=ok)],
        conditions=[
            f"One interior Dirac delta in a one-dimensional infinite square well. H = H0 + {parameter} V. The strength has units of energy times length.",
            "At each order sum c_j times the sine functions over j >= 1, replacing the reference term by its separate coefficient. Unit norm and positive reference overlap. The series is formal.",
            "The energy uses the full reduced Green function. The listed intermediate levels only illustrate individual terms.",
        ],
    )
