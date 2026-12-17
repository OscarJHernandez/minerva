"""Numerical normalized perturbative states in a finite square-well projection.

The intermediate-normalization coefficients are computed from the integral
recurrence. The independently quadrature-built Hamiltonian checks the
projected Schrödinger equations and normalization through the requested order.
"""

from __future__ import annotations

import numpy as np

from ..field_report import FieldToolCheck, FieldToolRow


def projected_states(
    energies: np.ndarray,
    recurrence_v: np.ndarray,
    quadrature_v: np.ndarray,
    target: int,
    order: int = 2,
) -> tuple[list[FieldToolRow], list[FieldToolCheck]]:
    """Return real coefficients in the sine basis, with a fixed positive overlap.

    target is a zero-based index. Energies and matrix entries are numeric.
    The second-order energy used here belongs to the same finite projection.
    """
    if order not in (2, 3):
        return [], [FieldToolCheck(name="Projected order must be 2 or 3", passed=False)]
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
    u0 = np.zeros(size)
    u0[target] = 1.0
    e1 = v[target, target]
    u1 = np.zeros(size)
    u1[mask] = v[mask, target] / gaps[mask]
    e2 = float(v[target, :] @ u1)
    u2 = np.zeros(size)
    u2[mask] = ((v - e1 * np.eye(size)) @ u1)[mask] / gaps[mask]
    u2[target] = -0.5 * float(u1 @ u1)

    # The quadrature matrix supplies the independent projected equations.
    delta = np.diag(energies - energies[target])
    residual1 = delta @ u1 + (q - e1 * np.eye(size)) @ u0
    residual2 = delta @ u2 + (q - e1 * np.eye(size)) @ u1 - e2 * u0
    norm1 = 2 * float(u0 @ u1)
    norm2 = 2 * float(u0 @ u2) + float(u1 @ u1)
    element_error = float(np.linalg.norm(v - q))
    scale = max(float(np.linalg.norm(q)), 1e-30)
    r1 = float(np.linalg.norm(residual1))
    r2 = float(np.linalg.norm(residual2))
    scale1 = max(float(np.linalg.norm(q @ u0)), abs(e1), 1e-30)
    scale2 = max(float(np.linalg.norm(q @ u1)), abs(e2), 1e-30)
    finite = bool(np.all(np.isfinite(u1)) and np.all(np.isfinite(u2)))
    checks = [
        FieldToolCheck(
            name="Sine-basis integral recurrence agrees with Gauss-Legendre quadrature",
            passed=bool(finite and element_error <= 1e-8 * scale),
        ),
        FieldToolCheck(
            name="First-order projected Schrodinger residual",
            passed=bool(finite and r1 <= 1e-8 * scale1),
        ),
        FieldToolCheck(
            name="Second-order projected Schrodinger residual",
            passed=bool(finite and r2 <= 1e-8 * scale2),
        ),
        FieldToolCheck(
            name="Normalization through second order in the projected basis",
            passed=bool(
                finite and abs(norm1) <= 1e-10 and abs(norm2) <= 1e-10 * max(float(u1 @ u1), 1e-30)
            ),
        ),
    ]
    states = [(1, u1), (2, u2)]
    if order == 3:
        # Project the third-order equation onto the target to obtain E3.
        # The target coefficient in u3 enforces unit norm through cubic order.
        e3 = float(v[target, :] @ u2 - e1 * u2[target] - e2 * u1[target])
        u3 = np.zeros(size)
        u3[mask] = ((v - e1 * np.eye(size)) @ u2 - e2 * u1)[mask] / gaps[mask]
        u3[target] = -float(u1 @ u2)
        residual3 = delta @ u3 + (q - e1 * np.eye(size)) @ u2 - e2 * u1 - e3 * u0
        norm3 = 2 * float(u0 @ u3) + 2 * float(u1 @ u2)
        scale3 = max(
            float(np.linalg.norm(q @ u2)), abs(e2) * float(np.linalg.norm(u1)), abs(e3), 1e-30
        )
        finite3 = bool(np.all(np.isfinite(u3)) and np.isfinite(e3))
        checks.extend(
            [
                FieldToolCheck(
                    name="Third-order projected Schrodinger residual",
                    passed=bool(finite3 and np.linalg.norm(residual3) <= 1e-8 * scale3),
                ),
                FieldToolCheck(
                    name="Normalization through third order in the projected basis",
                    passed=bool(
                        finite3
                        and abs(norm3)
                        <= 1e-10
                        * max(
                            abs(float(u1 @ u2)),
                            float(np.linalg.norm(u1) * np.linalg.norm(u2)),
                            1e-30,
                        )
                    ),
                ),
            ]
        )
        states.append((3, u3))
    if not all(c.passed for c in checks):
        return [], checks
    near = sorted(range(size), key=lambda k: (abs(k - target), k))[: min(4, size)]
    rows = []
    for state_order, values in states:
        entries = ", ".join(
            f"c_{{{i + 1}}}^{{({state_order})}}={values[i]:.8g}" for i in sorted(near)
        )
        rows.append(
            FieldToolRow(
                label=f"Selected state coefficients, order {state_order}",
                latex=entries,
                condition="Selected nearby sine states in the normalized finite projection.",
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
                    condition=f"Numerical normalized state coefficient index: value, order {state_order}, "
                    f"sine states {start + 1} through {stop} in the {size}-state projection.",
                )
            )
    if order == 3:
        rows.insert(
            0,
            FieldToolRow(
                label="Projected third-order energy coefficient",
                latex=f"{e3:.12g}",
                condition=f"Numerical coefficient of the bookkeeping parameter cubed in the {size}-state projection.",
            ),
        )
    return rows, checks
