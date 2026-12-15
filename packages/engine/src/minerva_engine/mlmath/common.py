"""Shared reading, printing and checking for the mlmath operations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex
from ..stats.finite_numeric import exact_number

DIGITS = 60
NUMERIC_TOL = mp.mpf("1e-40")


class InputError(ValueError):
    """The user's numbers cannot be read or have the wrong shape (a message safe to show)."""


def rational(text: str) -> sp.Rational:
    try:
        value: Fraction = exact_number(text)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    return sp.Rational(value.numerator, value.denominator)


def matrix(grid: Sequence[Sequence[str]], name: str = "the matrix") -> sp.Matrix:
    if not grid or not grid[0]:
        raise InputError(f"Give {name} as rows of numbers.")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise InputError(f"Every row of {name} must have {width} entries.")
    return sp.Matrix([[rational(entry) for entry in row] for row in grid])


def column(values: Sequence[str], name: str = "the vector") -> sp.Matrix:
    if not values:
        raise InputError(f"Give {name} as a list of numbers.")
    return sp.Matrix([rational(v) for v in values])


def latex(value: sp.Basic | sp.MatrixBase) -> str:
    return to_latex(value)


def row(
    label: str, value: sp.Basic | sp.MatrixBase | str, condition: str | None = None
) -> FieldToolRow:
    text = value if isinstance(value, str) else latex(value)
    return FieldToolRow(label=label, latex=text, condition=condition)


def is_zero_matrix(m: sp.MatrixBase) -> bool:
    """Every entry is a symbolic zero (after exact simplification)."""
    return all(sp.simplify(sp.nsimplify(entry) if entry.is_Float else entry) == 0 for entry in m)


def to_mp(m: sp.MatrixBase) -> mp.matrix:
    with mp.workdps(DIGITS):
        return mp.matrix(
            [[mp.mpmathify(sp.N(x, DIGITS + 10)) for x in m.row(i)] for i in range(m.rows)]
        )


def numeric_zero(m: sp.MatrixBase, scale: sp.MatrixBase | None = None) -> bool:
    """Every entry is below the tolerance at 60 digits, relative to the size of `scale` (default 1)."""
    with mp.workdps(DIGITS):
        size = mp.mpf(1)
        if scale is not None:
            size = max([mp.mpf(1)] + [abs(mp.mpmathify(sp.N(x, DIGITS))) for x in scale])
        return all(abs(mp.mpmathify(sp.N(x, DIGITS + 10))) <= NUMERIC_TOL * size for x in m)


def check(name: str, passed: bool) -> FieldToolCheck:
    return FieldToolCheck(name=name, passed=bool(passed))


def all_passed(checks: Iterable[FieldToolCheck]) -> bool:
    return all(c.passed for c in checks)


def matches_multiset(exact: Sequence[sp.Expr], numeric: Sequence[mp.mpc | mp.mpf]) -> bool:
    """Each exact value (with multiplicity) agrees with a distinct numeric value at 60 digits."""
    remaining = list(numeric)
    with mp.workdps(DIGITS):
        for value in exact:
            target = mp.mpc(
                str(sp.N(sp.re(value), DIGITS + 10)), str(sp.N(sp.im(value), DIGITS + 10))
            )
            best = min(
                range(len(remaining)), key=lambda i: abs(remaining[i] - target), default=None
            )
            if best is None or abs(remaining[best] - target) > mp.mpf("1e-30") * max(
                1, abs(target)
            ):
                return False
            remaining.pop(best)
    return not remaining
