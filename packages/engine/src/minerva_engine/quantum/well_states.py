"""Numerical normalized perturbative states in a finite square-well projection.

The coefficients are computed from the integral recurrence. The independently quadrature-built Hamiltonian checks the
projected Schrödinger equations and normalization through the requested order, and is solved at couplings near 1e-12
in high precision to read the same coefficients off the exact eigenpair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..field_report import FieldToolCheck, FieldToolRow

ORDER_NAMES = {1: "First", 2: "Second", 3: "Third", 4: "Fourth"}


@dataclass
class Projection:
    """energies[r] and states[r] for r = 0..order; the states have unit norm and positive overlap with the target."""

    energies: list[float]
    states: list[np.ndarray]


def project(energies: np.ndarray, matrix: np.ndarray, target: int, order: int) -> Projection:
    """The Rayleigh-Schroedinger recursion in the given finite basis, in floating point."""
    size = len(energies)
    v = np.asarray(matrix, dtype=float)
    gaps = energies[target] - energies
    mask = np.arange(size) != target
    first = np.zeros(size)
    first[target] = 1.0
    states, shifts = [first], [float(energies[target])]
    for r in range(1, order + 1):
        applied = v @ states[-1]
        terms = [float(applied[target])] + [
            -shifts[j] * float(states[r - j][target]) for j in range(1, r)
        ]
        energy = sum(terms)
        # A sum that cancels to round-off (a coefficient that vanishes by symmetry) is zero, not 1e-19.
        natural = float(np.abs(v[target]) @ np.abs(states[-1])) + sum(abs(t) for t in terms)
        shifts.append(0.0 if abs(energy) <= 1e-13 * natural else energy)
        rest = applied - sum((shifts[j] * states[r - j] for j in range(1, r)), np.zeros(size))
        u = np.zeros(size)
        u[mask] = rest[mask] / gaps[mask]
        u[target] = -0.5 * sum(float(states[j] @ states[r - j]) for j in range(1, r))
        states.append(u)
    return Projection(shifts, states)


def check_projection(
    energies: np.ndarray, quadrature_v: np.ndarray, target: int, projection: Projection
) -> list[FieldToolCheck]:
    """Coefficientwise equations with the quadrature matrix, then the exact eigenpair of that matrix."""
    from .finite_coupling import solve_levels

    size = len(energies)
    q = np.asarray(quadrature_v, dtype=float)
    delta = energies - energies[target]
    u, shifts = projection.states, projection.energies
    order = len(u) - 1
    checks = []
    for r in range(1, order + 1):
        pieces = [q @ u[r - 1], *(-shifts[j] * u[r - j] for j in range(1, r + 1))]
        residual = float(np.linalg.norm(delta * u[r] + sum(pieces, np.zeros(size))))
        scale = max(*(float(np.linalg.norm(p)) for p in pieces), 1e-30)
        overlaps = [float(u[j] @ u[r - j]) for j in range(r + 1)]
        bound = max(
            sum(float(np.linalg.norm(u[j]) * np.linalg.norm(u[r - j])) for j in range(1, r)), 1e-30
        )
        finite = bool(np.all(np.isfinite(u[r])) and np.isfinite(shifts[r]))
        checks.append(
            FieldToolCheck(
                name=f"{ORDER_NAMES[r]}-order projected Schrodinger residual",
                passed=bool(finite and residual <= 1e-8 * scale),
            )
        )
        if r >= 2:
            checks.append(
                FieldToolCheck(
                    name=f"Normalization through {ORDER_NAMES[r].lower()} order in the projected basis",
                    passed=bool(finite and abs(sum(overlaps)) <= 1e-10 * bound),
                )
            )
    others = np.abs(delta[np.arange(size) != target])
    gap = float(np.min(others)) if size > 1 else 0.0
    near = np.argsort(np.abs(delta))[: min(12, size)]
    vnorm = float(np.linalg.norm(q[np.ix_(near, near)], 2))
    exact = (
        solve_levels([float(x) for x in energies], q.tolist(), target, order, gap, vnorm)
        if gap > 0 and vnorm > 0
        else None
    )

    def agrees(r: int) -> bool:
        if exact is None:
            return False
        found = np.array([float(x) for x in exact.state[r - 1]])
        shift = float(exact.energies[r - 1])
        natural = gap * (vnorm / gap) ** r
        return bool(
            abs(shift - shifts[r]) <= 1e-9 * abs(shifts[r]) + 1e-12 * natural
            and np.max(np.abs(found - u[r]))
            <= 1e-9 * max(float(np.max(np.abs(u[r]))), 1e-300) + 1e-13 * (vnorm / gap) ** r
        )

    checks.append(
        FieldToolCheck(
            name=f"Exact eigenpair of the quadrature-built matrix at {order + 2} couplings of relative size 1e-12: energies and every state coefficient of orders 1 to {order}",
            passed=all(agrees(r) for r in range(1, order + 1)),
        )
    )
    return checks


def projected_states(
    energies: np.ndarray,
    recurrence_v: np.ndarray,
    quadrature_v: np.ndarray,
    target: int,
    order: int = 2,
    unit: bool = True,
    projection: Projection | None = None,
) -> tuple[list[FieldToolRow], list[FieldToolCheck]]:
    """Return real coefficients in the sine basis, with a fixed positive overlap.

    target is a zero-based index. Energies and matrix entries are numeric.
    The second-order energy used here belongs to the same finite projection.
    """
    if order not in (1, 2, 3, 4):
        return [], [FieldToolCheck(name="Projected order must be 1 to 4", passed=False)]
    size = len(energies)
    gaps = energies[target] - energies
    mask = np.arange(size) != target
    if (
        recurrence_v.shape != (size, size)
        or quadrature_v.shape != (size, size)
        or not np.all(np.isfinite(gaps))
        or np.any(np.abs(gaps[mask]) < 1e-6)
    ):
        return [], [FieldToolCheck(name="Projected state has no usable energy gaps", passed=False)]
    v = np.asarray(recurrence_v, dtype=float)
    q = np.asarray(quadrature_v, dtype=float)
    result = projection or project(energies, v, target, order)
    checks = [
        FieldToolCheck(
            name="Sine-basis integral recurrence agrees with Gauss-Legendre quadrature",
            passed=bool(np.linalg.norm(v - q) <= 1e-8 * max(float(np.linalg.norm(q)), 1e-30)),
        ),
        *check_projection(energies, q, target, result),
    ]
    if not all(c.passed for c in checks):
        return [], checks
    shown = result.states if unit else to_intermediate(result.states, target)
    kind = "normalized" if unit else "intermediate-normalized"
    near = sorted(range(size), key=lambda k: (abs(k - target), k))[: min(4, size)]
    rows = []
    if order >= 3:
        half = project(energies[: size // 2], v[: size // 2, : size // 2], target, order)
        for r in range(3, order + 1):
            value = result.energies[r]
            change = abs(value - half.energies[r])
            rows.append(
                FieldToolRow(
                    label=f"Projected {ORDER_NAMES[r].lower()}-order energy coefficient",
                    latex=f"{value:.12g}",
                    condition=f"Numerical coefficient of the bookkeeping parameter to the power {r} in the {size}-state projection. "
                    f"Halving the projection changes it by {change:.1e}.",
                )
            )
    states = [(r, u + 0.0) for r, u in enumerate(shown)][1:]  # no signed zeros
    for state_order, values in states:
        entries = ", ".join(
            f"c_{{{i + 1}}}^{{({state_order})}}={values[i]:.8g}" for i in sorted(near)
        )
        rows.append(
            FieldToolRow(
                label=f"Selected state coefficients, order {state_order}",
                latex=entries,
                condition=f"Selected nearby sine states in the {kind} finite projection.",
            )
        )
    for state_order, values in states:
        for start in range(0, size, 10):
            stop = min(start + 10, size)
            entries = ",\\; ".join(f"{i + 1}: {values[i]:.10g}" for i in range(start, stop))
            rows.append(
                FieldToolRow(
                    label=f"c^{{({state_order})}}_{{{start + 1}:{stop}}}",
                    latex=r"\left\{" + entries + r"\right\}",
                    condition=f"Numerical {kind} state coefficient index: value, order {state_order}, "
                    f"sine states {start + 1} through {stop} in the {size}-state projection.",
                )
            )
    return rows, checks


def to_intermediate(states: list[np.ndarray], target: int) -> list[np.ndarray]:
    """The same state with its component along the target fixed to 1."""
    out = [states[0]]
    for r in range(1, len(states)):
        ket = states[r] - sum(
            (states[j][target] * out[r - j] for j in range(1, r)), np.zeros(len(states[0]))
        )
        ket[target] = 0.0
        out.append(ket)
    return out
