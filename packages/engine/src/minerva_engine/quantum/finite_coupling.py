"""Exact eigenpairs at tiny finite couplings, in high precision, to check a perturbation series order by order.

Nothing here expands in the coupling. The matrix H0 + lambda V is solved at a few couplings of relative size 1e-12
with about 135 digits, the solution is accepted only if it satisfies the eigenvalue equation to that precision,
and the coefficients are then read off by interpolation. A wrong sign, a dropped normalization term or a relative
error of 1e-6 in any coefficient is far above the interpolation error (about 1e-24).

`solve_levels`   one nondegenerate level: a self-consistent iteration in fixed-point integers (dense or large matrices).
`solve_branches` the branches of a degenerate level of a small matrix: mpmath's Hermitian eigensolver.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import mpmath as mp
import numpy as np

BITS = 460  # fixed-point fraction bits of `solve_levels` (about 138 digits)
DIGITS = 130  # working digits of `solve_branches`
STEP_BITS = (
    40  # couplings are multiples of 2^-40 (about 1e-12) in units of the gap over the size of V
)
MAX_ITERATIONS = 40


@dataclass
class Series:
    """Coefficients read off the exact solutions: energies[r - 1] and state[r - 1, k] belong to lambda^r."""

    energies: list[Any]
    state: list[list[Any]]  # unit norm, real positive overlap with the reference
    intermediate: list[list[Any]]  # overlap with the reference fixed to 1


def _inverse_vandermonde(count: int) -> list[list[Fraction]]:
    """Row r of the inverse of [i^r], i = 1..count: the combination of values that isolates the power r."""
    rows = [
        [Fraction(i) ** r for r in range(count)]
        + [Fraction(int(i == j)) for j in range(1, count + 1)]
        for i in range(1, count + 1)
    ]
    for c in range(count):
        pivot = next(r for r in range(c, count) if rows[r][c] != 0)
        rows[c], rows[pivot] = rows[pivot], rows[c]
        rows[c] = [x / rows[c][c] for x in rows[c]]
        for r in range(count):
            if r != c and rows[r][c] != 0:
                rows[r] = [x - rows[r][c] * y for x, y in zip(rows[r], rows[c], strict=True)]
    return [row[count:] for row in rows]


def _coefficients(values: list[Any], step: Any, order: int) -> list[Any]:
    """Coefficients of lambda^1..lambda^order of a function that vanishes at 0, from its values at i * step."""
    inverse = _inverse_vandermonde(len(values))
    out = []
    for r in range(order):
        total = mp.fsum(
            mp.mpf(c.numerator) / c.denominator * v / (i * step)
            for i, (c, v) in enumerate(zip(inverse[r], values, strict=True), 1)
        )
        out.append(total / step**r)
    return out


def _fixed(value: Any) -> int:
    if isinstance(value, float):
        exact = Fraction(value)
        return int((exact.numerator << BITS) // exact.denominator)
    return int(mp.floor(mp.ldexp(mp.mpf(value), BITS)))


def solve_levels(
    energies: list[Any], matrix: list[list[Any]], target: int, order: int, gap: Any, vnorm: Any
) -> Series | None:
    """The coefficients of the level `target` through `order`, or None if no coupling could be solved.

    `energies` are the diagonal of H0 and `matrix` is V (floats are read exactly). The eigenvector u with u_target = 1
    solves u_k = lambda (V u)_k / (E - E_k), E = E_target + lambda (V u)_target: iterated to a fixed point, then the
    residual of (H0 + lambda V) u = E u is required to vanish to the working precision.
    """
    with mp.workdps(int(BITS * 0.30103) + 12):
        gap, vnorm = mp.mpf(gap), mp.mpf(vnorm)
        one = 1 << BITS
        size = len(energies)
        is_complex = any(
            isinstance(x, (complex, mp.mpc)) and x.imag != 0 for r in matrix for x in r
        )
        e0 = mp.mpf(energies[target])
        shifts = np.array([_fixed((mp.mpf(e) - e0) / gap) for e in energies], dtype=object)

        def part(get: Any) -> np.ndarray:
            return np.array([[_fixed(get(x) / vnorm) for x in row] for row in matrix], dtype=object)

        vr = part(lambda x: mp.mpf(x.real))
        vi = part(lambda x: mp.mpf(x.imag)) if is_complex else None
        zero = np.array([0] * size, dtype=object)
        count = order + 2
        step = mp.ldexp(gap / vnorm, -STEP_BITS)
        shift_values: list[Any] = []
        kets: list[list[Any]] = []
        slack = 1 << 40  # rounding of the fixed-point products
        others = [k for k in range(size) if k != target]
        for i in range(1, count + 1):
            ur, ui = zero.copy(), zero.copy()
            ur[target] = one
            delta = 0
            converged = False
            for _ in range(MAX_ITERATIONS):
                wr = vr.dot(ur) if vi is None else vr.dot(ur) - vi.dot(ui)
                wi = zero if vi is None else vr.dot(ui) + vi.dot(ur)
                wr = (wr >> BITS) * i >> STEP_BITS
                wi = (wi >> BITS) * i >> STEP_BITS
                new_delta = int(wr[target])
                residual = (
                    max(
                        abs(int((((new_delta - int(shifts[k])) * int(w[k])) >> BITS) - int(lw[k])))
                        for w, lw in ((ur, wr), (ui, wi))
                        for k in others
                    )
                    if others
                    else 0
                )
                if residual <= slack and abs(new_delta - delta) <= slack:
                    converged = True
                    break
                delta = new_delta
                for k in others:
                    d = delta - int(shifts[k])
                    if d == 0:
                        return None
                    ur[k] = (int(wr[k]) << BITS) // d
                    ui[k] = (int(wi[k]) << BITS) // d
                if max(abs(int(x)) for x in ur) > one << 20:
                    return None
            if not converged:
                return None
            shift_values.append(mp.ldexp(mp.mpf(new_delta), -BITS) * gap)
            kets.append(
                [
                    mp.mpc(mp.ldexp(mp.mpf(int(a)), -BITS), mp.ldexp(mp.mpf(int(b)), -BITS))
                    if vi is not None
                    else mp.ldexp(mp.mpf(int(a)), -BITS)
                    for a, b in zip(ur, ui, strict=True)
                ]
            )
        found = _coefficients(shift_values, step, order)
        norms = [mp.sqrt(mp.fsum(abs(x) ** 2 for x in ket)) for ket in kets]
        unit = [[x / n for x in ket] for ket, n in zip(kets, norms, strict=True)]
        for ket in unit:
            ket[target] -= 1

        def by_order(vectors: list[list[Any]]) -> list[list[Any]]:
            columns = [
                _coefficients([v[k] for v in vectors], step, order)
                if any(v[k] != 0 for v in vectors)
                else [mp.mpf(0)] * order
                for k in range(size)
            ]
            return [[columns[k][r] for k in range(size)] for r in range(order)]

        for ket in kets:
            ket[target] = mp.mpf(0)
        return Series(found, by_order(unit), by_order(kets))


def rayleigh_agrees(
    energies: list[Any],
    matrix: list[list[Any]],
    target: int,
    series: list[Any],
    states: list[list[Any]],
    gap: Any,
    vnorm: Any,
) -> bool:
    """Wigner's 2n+1 theorem: the state through order n alone gives the energy through order 2n+1.

    `series` holds E^(0), E^(1), ... and `states` the state coefficients of orders 0..n. The Rayleigh quotient of the
    truncated state differs from the energy series only at order 2n+2.
    """
    n = len(states) - 1
    top = min(2 * n + 1, len(series) - 1)
    size = len(energies)
    with mp.workdps(DIGITS):
        step = mp.ldexp(mp.mpf(gap) / mp.mpf(vnorm), -STEP_BITS)
        u = [mp.fsum(states[r][k] * step**r for r in range(n + 1)) for k in range(size)]
        hu = [
            energies[k] * u[k]
            + step * mp.fsum(matrix[k][m] * u[m] for m in range(size) if u[m] != 0)
            for k in range(size)
        ]
        quotient = mp.fsum(mp.conj(a) * b for a, b in zip(u, hu, strict=True)) / mp.fsum(
            abs(a) ** 2 for a in u
        )
        rest = abs(quotient - mp.fsum(mp.mpf(series[r]) * step**r for r in range(top + 1)))
        # In units of the gap the next order is 2^(-40 (top + 1)); a coefficient of order top off by 1e-6 is 2^20 above it.
        return bool(rest <= mp.mpf(gap) * mp.ldexp(mp.mpf(1), -STEP_BITS * (top + 1) + 8 + 2 * top))


@dataclass
class Branch:
    energies: list[Any]
    state: list[list[Any]] | None  # orders 1..; None when the caller has no unique state to compare
    defect: Any = (
        None  # distance of the exact unit state at the smallest coupling from the zeroth-order one
    )


def solve_branches(
    energies: list[Any],
    matrix: list[list[Any]],
    group: list[int],
    predicted: list[list[Any]],
    references: list[list[Any] | None],
    state_orders: list[int],
    order: int,
    unit: Any,
    unit_norm: bool = True,
) -> list[Branch] | None:
    """The branches of a degenerate level, from the Hermitian eigenproblem at order + 2 couplings.

    `predicted` only labels the branches: at each coupling the exact eigenvalues of the group and the predicted ones
    are paired in increasing order. `references` are the zeroth-order states, used to fix the phase of the exact
    eigenvectors; wrong ones leave coefficients that disagree. `unit_norm` False fixes the overlap to 1 instead.
    """
    size = len(energies)
    with mp.workdps(DIGITS):
        e_d = mp.mpf(energies[group[0]])
        rank = sum(1 for e in energies if e < e_d and abs(e - e_d) > mp.mpf(10) ** (-DIGITS // 2))
        step = mp.ldexp(mp.mpf(unit), -STEP_BITS)
        count = order + 2
        shifts: list[list[Any]] = [[] for _ in group]
        vectors: list[list[list[Any]]] = [[] for _ in group]
        is_real = all(mp.im(x) == 0 for row in matrix for x in row)
        for i in range(1, count + 1):
            lam = i * step
            h = mp.matrix(size, size)
            for a in range(size):
                for b in range(size):
                    x = lam * matrix[a][b]
                    h[a, b] = mp.re(x) if is_real else x
                h[a, a] += energies[a]
            values, basis = mp.eigsy(h) if is_real else mp.eighe(h)
            ordered = sorted(range(size), key=lambda k: values[k])
            exact = ordered[rank : rank + len(group)]
            guess = [mp.fsum(c * lam**r for r, c in enumerate(p, 1)) for p in predicted]
            by_size = sorted(range(len(group)), key=lambda b: guess[b])
            for branch, column in zip(by_size, exact, strict=True):
                shifts[branch].append(values[column] - e_d)
                reference = references[branch]
                if reference is None:
                    continue
                overlap = mp.fsum(mp.conj(reference[k]) * basis[k, column] for k in range(size))
                norm = mp.sqrt(mp.fsum(abs(basis[k, column]) ** 2 for k in range(size)))
                if abs(overlap) < mp.mpf("0.5") * norm:
                    return None
                phase = overlap / abs(overlap) * norm if unit_norm else overlap
                vectors[branch].append(
                    [basis[k, column] / phase - reference[k] for k in range(size)]
                )
        out = []
        for b in range(len(group)):
            state, defect = None, None
            top = state_orders[b]
            if vectors[b]:
                defect = max(abs(x) for x in vectors[b][0])
            if vectors[b] and top >= 1:
                columns = [
                    _coefficients([v[k] for v in vectors[b]], step, top) for k in range(size)
                ]
                state = [[columns[k][r] for k in range(size)] for r in range(top)]
            out.append(Branch(_coefficients(shifts[b], step, order), state, defect))
        return out


def close(found: Any, wanted: Any, natural: Any, relative: float = 1e-12) -> bool:
    """Agreement of a coefficient with the exact one: relative, or absolute at 1e-15 of the natural size of its order."""
    size = max(abs(found), abs(wanted))
    return bool(
        mp.isfinite(size) and abs(found - wanted) <= relative * size + mp.mpf("1e-15") * natural
    )
