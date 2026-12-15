"""Spin-j matrices in the |j m> basis, the Condon-Shortley convention and Pauli matrices (exact)."""

from __future__ import annotations

from typing import Any

import sympy as sp

from ..models import Status
from .common import HBAR, I, refuse

MAX_J = 4


def parse_j(text: str, field: str = "j") -> sp.Rational:
    try:
        value = sp.Rational(text.strip())
    except (TypeError, ValueError):
        raise refuse(
            "j_unreadable",
            f"`{field}` must be an integer or half-integer such as 3/2",
            Status.PARSE_ERROR,
        ) from None
    if value < 0 or (2 * value) != int(2 * value):
        raise refuse(
            "j_not_half_integer",
            f"`{field}` must be a non-negative integer or half-integer",
            Status.PARSE_ERROR,
        )
    if value > MAX_J:
        raise refuse(
            "j_too_large", f"`{field}` above {MAX_J} is not computed", Status.RESOURCE_LIMIT
        )
    return value


def parse_m(text: str, j: sp.Rational, field: str = "m") -> sp.Rational:
    try:
        value = sp.Rational(text.strip())
    except (TypeError, ValueError):
        raise refuse(
            "m_unreadable", f"`{field}` must be an integer or half-integer", Status.PARSE_ERROR
        ) from None
    if (value - j) != int(value - j) or abs(value) > j:
        raise refuse(
            "m_out_of_range",
            f"`{field}` must be one of -j, -j+1, ..., j for j = {j}",
            Status.PARSE_ERROR,
        )
    return value


def basis(j: sp.Rational) -> list[sp.Rational]:
    """m = j, j-1, ..., -j (descending: the first row is m = j)."""
    return [j - k for k in range(int(2 * j) + 1)]


def spin_matrices(j: sp.Rational, hbar: sp.Expr = HBAR) -> dict[str, sp.Matrix]:
    ms = basis(j)
    n = len(ms)
    jz = sp.zeros(n, n)
    jp = sp.zeros(n, n)
    for c, m in enumerate(ms):
        jz[c, c] = hbar * m
        if c > 0:  # <m+1| J_+ |m>, row of m+1 is c-1
            jp[c - 1, c] = hbar * sp.sqrt(j * (j + 1) - m * (m + 1))
    jm = jp.T
    jx = (jp + jm) / 2
    jy = (jp - jm) / (2 * I)
    j2 = jx * jx + jy * jy + jz * jz
    return {"Jx": jx, "Jy": jy, "Jz": jz, "J+": jp, "J-": jm, "J2": j2.applyfunc(sp.simplify)}


def pauli_matrices() -> dict[str, sp.Matrix]:
    return {
        "x": sp.Matrix([[0, 1], [1, 0]]),
        "y": sp.Matrix([[0, -I], [I, 0]]),
        "z": sp.Matrix([[1, 0], [0, -1]]),
    }


def is_zero(m: sp.Matrix) -> bool:
    return all(sp.simplify(sp.expand(e)) == 0 for e in m)


def matrix_latex(m: sp.Matrix, factor: sp.Expr | None = None) -> str:
    from ..latexprint import to_latex

    body = (
        r"\begin{pmatrix}"
        + r"\\ ".join(" & ".join(to_latex(sp.simplify(e)) for e in m.row(r)) for r in range(m.rows))
        + r"\end{pmatrix}"
    )
    return body if factor is None else f"{to_latex(factor)}\\, {body}"


def reference_matrices(j: sp.Rational) -> dict[str, Any]:
    """SymPy's own representation of J_x, J_y, J_z (``sympy.physics.quantum.spin``), used only to cross-check."""
    from sympy.physics.quantum.constants import hbar as hb
    from sympy.physics.quantum.represent import represent
    from sympy.physics.quantum.spin import Jx, Jy, Jz

    out = {}
    for name, op in (("Jx", Jx), ("Jy", Jy), ("Jz", Jz)):
        out[name] = represent(op, j=j).subs(hb, HBAR)
    return out
