"""The isotropic two-dimensional oscillator for ``quantum_perturbation``: a level of n_x + n_y quanta as a finite matrix.

V is a polynomial in x and y, so it links a state |n_x, n_y> to finitely many others. A correction of order N uses only
the states the level reaches in a bounded number of applications of V: the matrix on those states gives it exactly, and
the ordinary matrix actions (with their own checks against the exact eigenproblem) do the rest. Nothing is truncated;
an order that needs more states than the matrix cap is refused.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import sympy as sp

from ..field_report import FieldToolRow
from ..models import Status
from .common import HBAR, Poly, constant, degree, plain_letters, pmul, refuse
from .ladder import apply_ladder, x_p_in_ladder

State = tuple[int, int]
X, Y = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
MAX_QUANTA = (
    3  # a level of n quanta has n + 1 states, and the matrix actions take at most 4 of them
)
MAX_DEGREE = 8
_SECOND = re.compile(r"(?<![A-Za-z0-9_])(?:y|x_?\{?2\}?)(?![A-Za-z0-9_])")
_INDEXED = re.compile(r"(?<![A-Za-z0-9_])x_?(?:\{([12])\}|([12]))(?![A-Za-z0-9_])")
_KET = re.compile(r"\\left\|(\d+)\\right\\rangle")


def is_two_dimensional(potential: str | None, scalars: list[str]) -> bool:
    """V names a second coordinate (y, or x_2) that is not one of the user's scalars."""
    if potential is None or {"y", "x_2", "x2"} & set(scalars):
        return False
    return _SECOND.search(plain_letters(potential)) is not None


def coordinates(potential: str) -> str:
    """x_1 and x_2 as x and y, and a space between two factors as their product (as in one dimension)."""
    text = _INDEXED.sub(lambda m: "x" if (m[1] or m[2]) == "1" else "y", plain_letters(potential))
    return re.sub(r"(?<=[\w)])\s+(?=[\w(])", "*", text.strip())


def _elements(v: sp.Expr, mass: sp.Expr, omega: sp.Expr) -> Callable[[State], dict[State, sp.Expr]]:
    """V|n_x, n_y> as {state: coefficient}."""
    try:
        poly = sp.Poly(sp.expand(v), X, Y)
    except sp.PolynomialError:
        poly = None
    if poly is None or poly.is_zero or any(c.has(X, Y) for c in poly.coeffs()):
        raise refuse(
            "non_polynomial_potential",
            "in two dimensions V must be a nonzero polynomial in x and y",
            Status.UNSUPPORTED,
        )
    if poly.total_degree() > MAX_DEGREE:
        raise refuse("potential_degree", f"degree at most {MAX_DEGREE}", Status.RESOURCE_LIMIT)
    if any(sp.simplify(c - sp.conjugate(c)) != 0 for c in poly.coeffs()):
        raise refuse("potential_not_real", "V(x, y) must be real", Status.PARSE_ERROR)
    position, _ = x_p_in_ladder(mass, omega)
    powers: list[Poly] = [constant(sp.S.One)]
    while degree(powers[-1]) < max(max(m) for m in poly.monoms()):
        powers.append(pmul(powers[-1], position))
    cache: dict[tuple[int, int], dict[int, sp.Expr]] = {}

    def power(k: int, n: int) -> dict[int, sp.Expr]:
        if (k, n) not in cache:
            cache[k, n] = {n + s: c for s, c in apply_ladder(powers[k], sp.Integer(n)).items()}
        return cache[k, n]

    def apply(state: State) -> dict[State, sp.Expr]:
        out: dict[State, sp.Expr] = {}
        for (i, j), c in poly.terms():
            for nx, a in power(i, state[0]).items():
                for ny, b in power(j, state[1]).items():
                    out[nx, ny] = out.get((nx, ny), sp.S.Zero) + c * a * b
        return {s: value for s, e in out.items() if (value := sp.simplify(e)) != 0}

    return apply


def build(
    v: sp.Expr, mass: sp.Expr, omega: sp.Expr, quanta: int, steps: int, cap: int
) -> tuple[list[State], list[list[str]], list[list[str]]]:
    """The states (the level first), and H0 and V on them as text entries."""
    if not 0 <= quanta <= MAX_QUANTA:
        raise refuse(
            "level_range",
            f"in two dimensions `level` is n_x + n_y, from 0 to {MAX_QUANTA}",
            Status.RESOURCE_LIMIT,
        )
    apply = _elements(v, mass, omega)
    states = [(quanta - k, k) for k in range(quanta + 1)]
    frontier = list(states)
    for step in range(max(steps, 1)):
        reached = {t for s in frontier for t in apply(s)} - set(states)
        frontier = sorted(reached, key=lambda s: (sum(s), -s[0]))
        if step >= steps and len(states) + len(frontier) > cap:
            break  # first order needs the level alone; its neighbours only make the check stronger
        states += frontier
        if len(states) > cap:
            raise refuse(
                "too_many_states",
                f"this order needs {len(states)} or more states |n_x, n_y> and the matrix takes at most {cap}: "
                "ask for a lower order",
                Status.RESOURCE_LIMIT,
            )
    columns = [apply(s) for s in states]
    h0 = [[str(HBAR * omega * (sum(s) + 1)) if s == t else "0" for t in states] for s in states]
    return states, h0, [[str(col.get(s, sp.S.Zero)) for col in columns] for s in states]


def name_states(rows: list[FieldToolRow], states: list[State]) -> list[FieldToolRow]:
    """The kets of the matrix rows written as |n_x, n_y>."""

    def ket(match: re.Match[str]) -> str:
        nx, ny = states[int(match[1]) - 1]
        return rf"\left|{nx},{ny}\right\rangle"

    return [
        r.model_copy(
            update={
                "latex": _KET.sub(ket, r.latex),
                "condition": None if r.condition is None else _KET.sub(ket, r.condition),
            }
        )
        for r in rows
    ]


def numbering(states: list[State]) -> str:
    listed = ", ".join(f"{i} = |{nx},{ny}>" for i, (nx, ny) in enumerate(states, 1))
    return (
        f"Two-dimensional isotropic oscillator, H0 = hbar omega (n_x + n_y + 1). Basis states |n_x,n_y>: {listed}. "
        "They include every state this order needs, so nothing is truncated."
    )
