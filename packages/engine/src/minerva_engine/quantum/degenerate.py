"""Degenerate Rayleigh-Schroedinger theory for a finite matrix through fourth order.

The effective matrix of the degenerate level is built order by order from the wave operator Omega with P Omega = P
(Bloch): with K = sum lambda^s K_s, w the level and w_q the other levels,
    Omega_r (on Q) = [sum_s K_s Omega_{r-s} - sum_s Omega_{r-s} B_s] / (w - w_q),   B_r = P sum_s K_s Omega_{r-s}.
If B_1 separates some branches, the same step is applied to [B_1, B_2, ...] with the eigenvalues of B_1 as levels, and
so on, so a degeneracy that is lifted only at second or higher order is treated by the same few lines. Each step costs
one order of the state: a branch separated at order m has a determined zeroth-order state and its corrections
through order N - m. The result is only a candidate: `check` compares every coefficient with exact eigenpairs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck
from ..models import Status
from .common import refuse

Fast = Callable[[Any], Any]


@dataclass
class DegenerateBranch:
    energies: list[Any]  # E^(1) .. E^(N)
    states: (
        list[list[Any]] | None
    )  # orders 0 .. of the full space, <psi0|psi> = 1; None if not determined
    lifted_at: int | None  # the order that separates the branch from the rest of the level


@dataclass
class Effective:
    """The matrix that a later order diagonalises: W^(order) on the states left degenerate below it."""

    order: int
    matrix: Any
    basis: list[list[Any]]  # columns in the full space


def _wave_operator(
    levels: list[Any], inside: list[int], k: list[Any], fast: Fast
) -> tuple[list[Any], list[Any]]:
    """Omega_0..Omega_M (size x d) and B_1..B_M (d x d) for K = [K_1, ..., K_M]."""
    size, d = len(levels), len(inside)
    start = sp.zeros(size, d)
    for column, row in enumerate(inside):
        start[row, column] = sp.S.One
    omega: list[Any] = [start]
    blocks: list[Any] = []
    w = levels[inside[0]]
    outside = [q for q in range(size) if q not in inside]
    gaps = {q: fast(w - levels[q]) for q in outside}
    for r in range(1, len(k) + 1):
        applied = sp.zeros(size, d)
        for s in range(1, r + 1):
            applied += k[s - 1] * omega[r - s]
        block = sp.Matrix(d, d, lambda i, j: fast(applied[inside[i], j]))  # noqa: B023
        for s in range(1, r):
            applied -= omega[r - s] * blocks[s - 1]
        blocks.append(block)
        nxt = sp.zeros(size, d)
        for q in outside:
            for j in range(d):
                if applied[q, j] != 0:
                    nxt[q, j] = fast(applied[q, j] / gaps[q])
        omega.append(nxt)
    return omega, blocks


def _eigenbasis(matrix: Any, simp: Fast) -> list[tuple[Any, Any]]:
    try:
        eigen = matrix.eigenvects()
    except (NotImplementedError, sp.PolynomialError):
        eigen = []
    pairs = []
    for value, mult, vecs in eigen:
        ortho = sp.GramSchmidt(vecs, True) if len(vecs) > 1 else vecs
        for vec in ortho[:mult]:
            norm = sp.sqrt(simp((vec.H * vec)[0]))
            pairs.append((simp(value), (vec / norm).applyfunc(simp)))
    if len(pairs) != matrix.shape[0]:
        raise refuse(
            "eigenvalues_not_closed_form",
            "the eigenvalues or eigenvectors of the matrix in the degenerate subspace have no closed form here",
            Status.UNSUPPORTED,
        )
    return pairs


def reduce_level(
    levels: list[Any],
    inside: list[int],
    k: list[Any],
    fast: Fast,
    simp: Fast,
    is_zero: Callable[[Any], bool],
) -> tuple[list[DegenerateBranch], list[Effective]]:
    """Branches of the level `inside` of diag(levels) + sum lambda^s K_s, with the effective matrices met on the way."""
    omega, blocks = _wave_operator(levels, inside, k, fast)
    if len(inside) == 1:
        states = [[om[i, 0] for i in range(om.shape[0])] for om in omega]
        return [DegenerateBranch([b[0, 0] for b in blocks], states, 0)], []
    first = blocks[0].applyfunc(simp)
    pairs = _eigenbasis(first, simp)
    effective = [
        Effective(
            1,
            first,
            [
                [om[i, j] for i in range(om.shape[0])]
                for om in omega[:1]
                for j in range(len(inside))
            ],
        )
    ]
    basis = sp.Matrix.hstack(*[vec for _, vec in pairs])
    values = [value for value, _ in pairs]
    groups: list[list[int]] = []
    for i, value in enumerate(values):
        home = next((g for g in groups if is_zero(values[g[0]] - value)), None)
        if home is None:
            groups.append([i])
        else:
            home.append(i)
    inner = [(basis.H * b * basis).applyfunc(fast) for b in blocks[1:]]
    outer = [(om * basis).applyfunc(fast) for om in omega]
    branches: list[DegenerateBranch] = []
    for group in groups:
        if not inner:  # the last order: the branches that still coincide have no determined states
            for i in group:
                alone = len(group) == 1
                zeroth = [outer[0][j, i] for j in range(outer[0].shape[0])]
                branches.append(
                    DegenerateBranch([values[i]], [zeroth] if alone else None, 1 if alone else None)
                )
            continue
        below, more = reduce_level(values, group, inner, fast, simp, is_zero)
        for item in more:
            columns = [
                [
                    fast(sum(outer[0][j, i] * c[i] for i in range(len(values))))
                    for j in range(outer[0].shape[0])
                ]
                for c in item.basis
            ]
            effective.append(Effective(item.order + 1, item.matrix, columns))
        for branch in below:
            composed: list[list[Any]] | None = None
            if branch.states is not None:
                composed = []
                for r in range(len(branch.states)):
                    total = sp.zeros(outer[0].shape[0], 1)
                    for s in range(r + 1):
                        total += outer[s] * sp.Matrix(branch.states[r - s])
                    composed.append([fast(x) for x in total])
            lifted = None if branch.lifted_at is None else branch.lifted_at + 1
            branches.append(
                DegenerateBranch([values[group[0]], *branch.energies], composed, lifted)
            )
    return branches, effective


def unit_states(states: list[list[Any]], fast: Fast) -> list[list[Any]]:
    """Unit norm with a real positive overlap with the zeroth-order state, from <psi0|psi> = 1."""
    count = len(states)
    norm = [
        fast(
            sum(
                sp.conjugate(a) * b
                for j in range(r + 1)
                for a, b in zip(states[j], states[r - j], strict=True)
            )
        )
        for r in range(count)
    ]
    # (1 + n1 x + n2 x^2 + ...)^(-1/2), one coefficient at a time from y^2 (1 + ...) = 1
    root = [sp.S.One]
    for r in range(1, count):
        known = sum(
            root[i] * root[j] * norm[r - i - j] for i in range(r) for j in range(r - i + 1) if j < r
        )
        root.append(fast(-known / 2))
    return [
        [fast(sum(root[s] * states[r - s][i] for s in range(r + 1))) for i in range(len(states[0]))]
        for r in range(count)
    ]


def check(
    energies: list[Any],
    matrix: list[list[Any]],
    inside: list[int],
    predicted: list[list[Any]],
    states: list[list[list[Any]] | None],
    unit: Any,
    natural: Callable[[int], Any],
    tag: str,
    unit_norm: bool = True,
) -> list[FieldToolCheck]:
    """Every coefficient against the exact Hermitian eigenproblem; the arguments are high-precision numbers."""
    from .finite_coupling import close, solve_branches

    order = len(predicted[0])
    name = f"{tag}: exact eigenvalues of H0 + lambda V at {order + 2} couplings of relative size 1e-12 (130 digits)"
    exact = solve_branches(
        energies,
        matrix,
        inside,
        predicted,
        [None if s is None else s[0] for s in states],
        [0 if s is None else len(s) - 1 for s in states],
        order,
        unit,
        unit_norm,
    )
    if exact is None:
        return [FieldToolCheck(name=name, passed=False)]
    ok = all(
        close(found.energies[r - 1], want[r - 1], natural(r))
        for found, want in zip(exact, predicted, strict=True)
        for r in range(1, order + 1)
    )
    checks = [
        FieldToolCheck(name=f"{name}: every branch energy of orders 1 to {order}", passed=bool(ok))
    ]
    zeroth = [b.defect for b, s in zip(exact, states, strict=True) if s is not None]
    if zeroth:
        checks.append(
            FieldToolCheck(
                name=f"{tag}: every determined zeroth-order state is the limit of an exact eigenvector",
                passed=all(d is not None and d < mp.mpf("1e-8") for d in zeroth),
            )
        )
    pairs = [
        (b.state, s) for b, s in zip(exact, states, strict=True) if s is not None and len(s) > 1
    ]
    if pairs:
        # The scale of a state coefficient of order r: the largest one of that order over the branches.
        largest = max(len(s) for _, s in pairs)
        size = {
            r: max((abs(x) for _, s in pairs if len(s) > r for x in s[r]), default=mp.mpf(0))
            for r in range(1, largest)
        }
        good = all(
            found is not None and close(found[r - 1][i], s[r][i], max(size[r], unit**-r))
            for found, s in pairs
            for r in range(1, len(s))
            for i in range(len(s[r]))
        )
        checks.append(
            FieldToolCheck(
                name=f"{tag}: every determined state coefficient, zeros included, against the exact eigenvectors",
                passed=bool(good),
            )
        )
    return checks
