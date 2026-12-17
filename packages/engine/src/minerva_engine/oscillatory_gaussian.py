"""Oscillatory (Fresnel) Gaussian integrals  int d^n x exp(i x^T A x / 2 + i J^T x).

The closed form is defined by the convergence factor exp(-eps x^T x), eps -> 0+. SymPy proposes it
exactly (determinant, inverse, signature by exact congruence reduction). It is shown only if routes
that share no code with it agree: contour rotation per numerical eigen-direction with Gaussian
quadrature, the damped integral itself by composite quadrature at decreasing eps, and for n = 1
mpmath's Fresnel integrals.
"""

from __future__ import annotations

from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

PHASE_STEPS = 400_000


def signature(matrix: sp.Matrix) -> tuple[int, int]:
    """(positive, negative) counts of an exact symmetric nondegenerate matrix by LDL^T congruence."""
    a = sp.Matrix(matrix)
    n = a.shape[0]
    pos = neg = 0
    for k in range(n):
        if a[k, k] == 0:
            swap = next((j for j in range(k + 1, n) if a[j, j] != 0), None)
            if swap is not None:
                a.row_swap(k, swap)
                a.col_swap(k, swap)
            else:
                j = next(j for j in range(k + 1, n) if a[k, j] != 0)
                # add row/column j to k: diagonal entry becomes 2 a_kj
                a[k, :] = a[k, :] + a[j, :]
                a[:, k] = a[:, k] + a[:, j]
        pivot = a[k, k]
        if pivot > 0:
            pos += 1
        else:
            neg += 1
        for i in range(k + 1, n):
            factor = a[i, k] / pivot
            a[i, :] = a[i, :] - factor * a[k, :]
            a[:, i] = a[:, i] - factor * a[:, k]
    return pos, neg


def closed_form_latex(n: int, sgn: int, det: sp.Expr, quad: sp.Expr) -> str:
    parts = [rf"\left(2 \pi\right)^{{{sp.latex(sp.Rational(n, 2))}}}"]
    if abs(det) != 1:
        parts.append(rf"\left|{sp.latex(det)}\right|^{{-\frac{{1}}{{2}}}}")
    if sgn:
        parts.append(rf"e^{{\frac{{i \pi \left({sgn}\right)}}{{4}}}}")
    if quad != 0:
        parts.append(rf"e^{{- \frac{{i}}{{2}} \left({sp.latex(quad)}\right)}}")
    return " ".join(parts)


def closed_form(matrix: sp.Matrix, source: sp.Matrix) -> tuple[sp.Expr, int, sp.Expr]:
    n = matrix.shape[0]
    pos, neg = signature(matrix)
    det = matrix.det()
    quad = sp.nsimplify((source.T * matrix.inv() * source)[0, 0])
    value = sp.Mul(
        (2 * sp.pi) ** sp.Rational(n, 2),
        sp.Abs(det) ** sp.Rational(-1, 2),
        sp.exp(sp.I * sp.pi * (pos - neg) / 4, evaluate=False),
        sp.exp(-sp.I * quad / 2, evaluate=False),
        evaluate=False,
    )
    return value, pos - neg, det


def _eig(matrix: sp.Matrix) -> tuple[Any, Any]:
    values, vectors = mp.eigsy(mp.matrix(matrix.tolist()))
    return values, vectors


def rotated_contour(matrix: sp.Matrix, source: sp.Matrix) -> Any:
    """Per eigen-direction: x = e^{i pi sgn/4} y turns the phase into a decaying Gaussian."""
    values, vectors = _eig(matrix)
    total = mp.mpf(1)
    for k in range(matrix.shape[0]):
        a = values[k]
        j = sum(
            vectors[i, k] * mp.mpf(sp.Rational(source[i]).p) / sp.Rational(source[i]).q
            for i in range(matrix.shape[0])
        )
        rot = mp.expjpi(mp.mpf(1) / 4 * (1 if a > 0 else -1))

        def integrand(y: Any, a: Any = a, j: Any = j, rot: Any = rot) -> Any:
            xx = rot * y
            return rot * mp.exp(1j * a * xx**2 / 2 + 1j * j * xx)

        total *= mp.quad(integrand, [-mp.inf, 0, mp.inf])
    return total


def damped_direction(a: float, j: float, eps: float) -> complex:
    """int exp(-eps y^2 + i a y^2 / 2 + i j y) dy by composite Gauss-Legendre (numpy)."""
    half = np.sqrt(40.0 / eps)
    panels = int(max(200, min(PHASE_STEPS // 16, abs(a) * half**2 / 2 / 1.5 + abs(j) * half / 1.5)))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(-half, half, panels + 1)
    mid, width = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
    y = (mid[:, None] + width[:, None] * nodes[None, :]).ravel()
    w = (width[:, None] * weights[None, :]).ravel()
    return complex(np.sum(w * np.exp(-eps * y**2 + 0.5j * a * y**2 + 1j * j * y)))


def damped_values(
    matrix: sp.Matrix, source: sp.Matrix, epsilons: tuple[float, ...]
) -> list[complex]:
    values, vectors = _eig(matrix)
    out: list[complex] = []
    n = matrix.shape[0]
    src = [float(source[i]) for i in range(n)]
    for eps in epsilons:
        product = 1.0 + 0j
        for k in range(n):
            j = sum(float(vectors[i, k]) * src[i] for i in range(n))
            product *= damped_direction(float(values[k]), j, eps)
        out.append(complex(product))
    return out


def fresnel_one_dimension(a: sp.Rational, b: sp.Rational) -> Any:
    """n = 1 from mpmath's Fresnel integrals (their limits at infinity) after completing the square."""
    a_f, b_f = mp.mpf(a.p) / a.q, mp.mpf(b.p) / b.q
    c = mp.fresnelc(mp.inf)
    s = mp.fresnels(mp.inf)
    scale = mp.sqrt(mp.pi / abs(a_f)) * 2
    sign = 1 if a_f > 0 else -1
    return scale * (c + 1j * sign * s) * mp.exp(-1j * b_f**2 / (2 * a_f))


def agrees(candidate: Any, reference: Any, tol: Any = 1e-10) -> bool:
    return bool(
        abs(mp.mpmathify(candidate) - mp.mpmathify(reference)) <= tol * (1 + abs(reference))
    )


def check(matrix: sp.Matrix, source: sp.Matrix, candidate: sp.Expr) -> dict[str, bool]:
    """Every independent leg against the candidate closed form."""
    with mp.workdps(25):
        cand = mp.mpmathify(sp.N(candidate, 25))
        checks = {"contour_rotation_quadrature": agrees(rotated_contour(matrix, source), cand)}
        value = complex(cand)
        i1, i2, i3 = damped_values(matrix, source, (0.04, 0.02, 0.01))
        e1, e2, e3 = (abs(i - value) for i in (i1, i2, i3))
        richardson = abs(2 * i3 - i2 - value)
        checks["damped_integral_converges_to_value"] = bool(
            e1 > e2 > e3
            and e3 < 0.5 * e1
            and e3 <= 0.1 * abs(value) + 1e-9
            and richardson <= 0.05 * abs(value) + 1e-9
        )
        if matrix.shape[0] == 1:
            a = sp.Rational(matrix[0, 0])
            b = sp.Rational(source[0, 0])
            checks["mpmath_fresnel"] = agrees(fresnel_one_dimension(a, b), cand)
    return checks
