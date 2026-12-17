"""Fixed-radius S-D model. No radial integration or short-distance prescription is implied."""

import sympy as sp

from ...field_report import FieldToolCheck, FieldToolRow
from ...latexprint import to_latex
from ...quantum.common import Outcome
from . import ope, pauli

WAVE = "3S1-3D1"


def fixed_radius() -> Outcome:
    angular = pauli.channel_table(WAVE)
    waves = pauli.read_wave(WAVE)
    factors = pauli.closed_values(waves[0])
    tensor = sp.Matrix([[pauli.closed_s12(a, b) for b in waves] for a in waves])
    u, w, gap = sp.symbols("U W Delta", positive=True)
    eps = sp.Symbol("epsilon", real=True)
    v = factors["tau"] * (factors["sigma"] * u * sp.eye(2) + w * tensor)
    h = sp.diag(0, gap) + eps * v
    # Compute the two perturbative terms separately, then differentiate both exact roots.
    mixing = sp.simplify(v[0, 1] * v[1, 0])
    radical = sp.sqrt(sp.trace(h) ** 2 - 4 * h.det())
    rows = list(angular.rows)
    checks = list(angular.checks)
    spin, ten = ope.radial_coefficients()
    rows.extend(
        [
            FieldToolRow(label="OPE spin-spin coefficient at r", latex="U = " + to_latex(spin)),
            FieldToolRow(label="OPE tensor coefficient at r", latex="W = " + to_latex(ten)),
            FieldToolRow(
                label="Unperturbed energies in S, D order",
                latex=r"H_0 = \operatorname{diag}(0,\Delta)",
                condition="positive gap Delta",
            ),
            FieldToolRow(
                label="Projected interaction in H = H0 + epsilon V", latex="V = " + to_latex(v)
            ),
        ]
    )
    for i, label in enumerate(("S", "D")):
        sign = 2 * i - 1
        exact = (sp.trace(h) + sign * radical) / 2
        e1 = v[i, i]
        e2 = sign * mixing / gap
        checks.append(
            FieldToolCheck(
                name=f"{label} coefficients equal the derivatives of the exact eigenvalue at zero coupling, divided by the factorial",
                passed=all(
                    sp.simplify(sp.diff(exact, eps, j).subs(eps, 0) - sp.factorial(j) * target) == 0
                    for j, target in enumerate((i * gap, e1, e2))
                ),
            )
        )
        other = "DS"[i]
        ref, excited = sp.eye(2)[:, i], sp.eye(2)[:, 1 - i]
        first = excited * (v[1 - i, i] / (sign * gap))
        second = excited * (v[1 - i, i] * (v[1 - i, 1 - i] - e1) / gap**2) - ref * mixing / (
            2 * gap**2
        )
        state = ref + eps * first + eps**2 * second
        residual = (h - (i * gap + eps * e1 + eps**2 * e2) * sp.eye(2)) * state
        checks.append(
            FieldToolCheck(
                name=f"{label} normalized vector solves the eigenvalue equation through second order",
                passed=all(
                    sp.expand(expr).coeff(eps, j) == 0
                    for expr in [*residual, state.dot(state) - 1]
                    for j in range(3)
                ),
            )
        )
        rows.extend(
            [
                FieldToolRow(
                    label=f"{label} first-order ket in S, D order",
                    latex=rf"\psi_{label}^{{(1)}} = {to_latex(first)}",
                ),
                FieldToolRow(
                    label=f"{label} second-order ket in S, D order",
                    latex=rf"\psi_{label}^{{(2)}} = {to_latex(second)}",
                ),
                FieldToolRow(
                    label=f"{label} diagonal matrix element",
                    latex=rf"E_{label}^{{(1)}} = {to_latex(e1)}",
                ),
                FieldToolRow(
                    label=f"{label} via {other} only",
                    latex=rf"E_{label}^{{(2)}} = {to_latex(e2)}",
                    condition=f"|V_{other}{label}|^2 divided by the signed energy gap",
                ),
            ]
        )
    return Outcome(
        rows=rows,
        checks=checks,
        conditions=[
            *angular.conditions,
            "Fixed separation r > 0 in natural units, T = 0, J = 1. U and W exclude the isospin factor, which is included in V.",
            "The shift is epsilon E^(1) + epsilon^2 E^(2) through second order about epsilon = 0. Require weak mixing compared with the positive gap.",
            "Only the two angular channels are retained. No radial dynamics, contact interaction or physical binding energy is inferred.",
        ],
        message="Fixed-radius coupled-channel model.",
    )
