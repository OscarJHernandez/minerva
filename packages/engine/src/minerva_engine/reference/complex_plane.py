"""Complex-plane problems (issue #306): contour integrals and residues against the residue theorem, worked by hand.

Cauchy's residue theorem: the integral of f round a closed contour is 2 pi i times the sum of winding number times
residue. res_{z=i} 1/(z^2+1) = 1/(2i) = -i/2; res_{z=0} e^z/z^3 = 1/2; res_{z=pi/2} tan z = -1 (a simple pole of
sin/cos with cos'(pi/2) = -1). The keyhole value is 2 pi i * (-1)^(-1/2) with arg in (0, 2 pi): z^(-1/2) = -i at -1.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from ..complex_plane.models import ComplexPlaneInput
from ..service import Engine
from .core import Problem, verdict


def _integral(
    request: dict[str, Any], expected: complex, tol: float = 1e-9
) -> Callable[[Engine], tuple[str, str]]:
    def judge(engine: Engine) -> tuple[str, str]:
        r = engine.complex_plane(ComplexPlaneInput.model_validate(request))
        if r.status.value != "ok" or r.quadrature is None:
            return verdict("correct", False, None, f"status {r.status.value}")
        got = complex(r.quadrature.value_re, r.quadrature.value_im)
        return verdict("correct", True, abs(got - expected) < tol, f"value {got:.9g}")

    return judge


def _residue(expression: str, point: str, expected: complex) -> Callable[[Engine], tuple[str, str]]:
    def judge(engine: Engine) -> tuple[str, str]:
        r = engine.complex_plane(
            ComplexPlaneInput(action="residue", expression=expression, point=point)
        )
        if r.status.value != "ok":
            return verdict("correct", False, None, f"status {r.status.value}")
        got = complex(r.residue_re or 0.0, r.residue_im or 0.0)
        return verdict("correct", True, abs(got - expected) < 1e-9, f"residue {got:.9g}")

    return judge


def _refused(request: dict[str, Any]) -> Callable[[Engine], tuple[str, str]]:
    def judge(engine: Engine) -> tuple[str, str]:
        r = engine.complex_plane(ComplexPlaneInput.model_validate(request))
        return verdict("refused", r.status.value == "ok", None, f"reason {r.reason}")

    return judge


PROBLEMS: list[Problem] = [
    Problem(
        "complex-contour-one-pole-inside",
        "complex_plane",
        "residue theorem: the circle |z - i| = 1 holds only the pole at i, res = -i/2, so the integral of "
        "1/(z^2+1) is 2 pi i (-i/2) = pi",
        "correct",
        _integral(
            {
                "action": "integrate",
                "expression": "1/(z**2+1)",
                "contour": {"kind": "circle", "center": "I", "radius": 1},
            },
            math.pi,
        ),
        oracle="closed_form",
    ),
    Problem(
        "complex-contour-third-order-pole",
        "complex_plane",
        "residue theorem: res_{z=0} e^z/z^3 = 1/2 (coefficient of z^2 in e^z), so the unit circle gives i pi",
        "correct",
        _integral(
            {
                "action": "integrate",
                "expression": "exp(z)/z**3",
                "contour": {"kind": "circle", "center": "0", "radius": 1},
            },
            1j * math.pi,
        ),
        oracle="closed_form",
    ),
    Problem(
        "complex-contour-keyhole",
        "complex_plane",
        "keyhole contour for z^(-1/2)/(1+z), arg z in (0, 2 pi): the only pole is -1 where z^(-1/2) = -i, "
        "so the value is 2 pi i (-i) = 2 pi",
        "correct",
        _integral(
            {
                "action": "integrate",
                "expression": "z**(-1/2)/(1+z)",
                "branch_cuts": {"pow": "2*pi"},
                "contour": {
                    "kind": "keyhole",
                    "radius": 3,
                    "eps": 0.1,
                    "gap": 0.01,
                    "cut_angle": 0,
                },
            },
            2 * math.pi,
            tol=1e-6,
        ),
        oracle="closed_form",
    ),
    Problem(
        "complex-residue-tan",
        "complex_plane",
        "res_{z=pi/2} tan z = sin(pi/2) / cos'(pi/2) = -1",
        "correct",
        _residue("tan(z)", "pi/2", -1.0),
        oracle="closed_form",
    ),
    Problem(
        "complex-contour-through-pole-refused",
        "complex_plane",
        "the integral of 1/(z^2+1) round |z| = 1 is not defined: the circle passes through the poles +-i",
        "refused",
        _refused(
            {
                "action": "integrate",
                "expression": "1/(z**2+1)",
                "contour": {"kind": "circle", "center": "0", "radius": 1},
            }
        ),
        evidence="refusal",
    ),
    Problem(
        "complex-sqrt-cut-crossing-refused",
        "complex_plane",
        "sqrt(z) on its principal branch jumps across the negative real axis, so the unit circle (which crosses "
        "it) has no integral along a continuous branch",
        "refused",
        _refused(
            {
                "action": "integrate",
                "expression": "sqrt(z)",
                "contour": {"kind": "circle", "center": "0", "radius": 1},
            }
        ),
        evidence="refusal",
    ),
]
