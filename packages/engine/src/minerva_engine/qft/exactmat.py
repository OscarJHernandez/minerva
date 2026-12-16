"""Explicit 4x4 matrices and rational kinematics at arbitrary precision (mpmath), for the exact-input checks.

The entries of the gamma matrices are 0, +-1 and +-i, and every momentum and scalar value is a rational number, so a
comparison at 40 and at 80 digits separates "equal" (a residual at the rounding level of that precision) from "not
equal" (a residual of the size of the terms) with an enormous gap. Nothing here calls ``algebra.py``.
"""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import mpmath as mp
import numpy as np

from .conventions import Convention, gammas4

Mat = Any  # an object-dtype ndarray of mpmath numbers

REPS = ("dirac", "weyl")
# rational unit vectors (Pythagorean quadruples) for boosts
_UNIT = [
    (1, 2, 2, 3),
    (2, 3, 6, 7),
    (1, 4, 8, 9),
    (4, 4, 7, 9),
    (2, 6, 9, 11),
    (6, 6, 7, 11),
]


def to_mp(z: complex | Fraction | int) -> mp.mpc:
    if isinstance(z, Fraction):
        return mp.mpc(mp.mpf(z.numerator) / z.denominator)
    if isinstance(z, complex):
        return mp.mpc(round(z.real), round(z.imag))
    return mp.mpc(z)


def frac_mp(x: Fraction) -> mp.mpf:
    return mp.mpf(x.numerator) / x.denominator


def eye(n: int = 4) -> Mat:
    out = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            out[i, j] = mp.mpc(1 if i == j else 0)
    return out


def zeros(n: int = 4) -> Mat:
    out = np.empty((n, n), dtype=object)
    out[:] = mp.mpc(0)
    return out


def gamma_mats(conv: Convention, rep: str) -> list[Mat]:
    out = []
    for g in gammas4(conv, rep):  # type: ignore[arg-type]
        m = np.empty((4, 4), dtype=object)
        for i in range(4):
            for j in range(4):
                m[i, j] = to_mp(complex(g[i, j]))
        out.append(m)
    return out


def gamma5_mat(gam: list[Mat]) -> Mat:
    return mp.mpc(0, 1) * (gam[0] @ gam[1] @ gam[2] @ gam[3])


def slash(gam: list[Mat], eta: list[int], vec: list[mp.mpf]) -> Mat:
    out = zeros()
    for mu in range(4):
        out = out + (eta[mu] * vec[mu]) * gam[mu]
    return out


def max_abs(m: Mat) -> mp.mpf:
    return max((abs(x) for x in m.flat), default=mp.mpf(0))


def rational_vector(rng: random.Random, lo: int = -9, hi: int = 9) -> list[Fraction]:
    return [Fraction(rng.randint(lo, hi), rng.randint(1, 5)) for _ in range(4)]


def rational_value(rng: random.Random) -> Fraction:
    return Fraction(rng.randint(3, 24), 8)


def onshell_momentum(rng: random.Random, mass: Fraction) -> list[Fraction]:
    """(E, p) with E^2 - |p|^2 = mass^2 exactly, a Lorentz boost of rest by a rational velocity."""
    t = Fraction(rng.choice([1, 2, 3, 4]), rng.choice([5, 6, 7]))
    gam = (1 + t * t) / (1 - t * t)
    gb = 2 * t / (1 - t * t)
    a, b, c, den = rng.choice(_UNIT)
    signs = [rng.choice([-1, 1]) for _ in range(3)]
    n = [Fraction(signs[0] * a, den), Fraction(signs[1] * b, den), Fraction(signs[2] * c, den)]
    rng.shuffle(n)
    return [mass * gam, *[mass * gb * x for x in n]]


def vec_latex(vec: list[Fraction]) -> str:
    from fractions import Fraction as F

    def one(x: F) -> str:
        return (
            str(x.numerator)
            if x.denominator == 1
            else rf"\tfrac{{{x.numerator}}}{{{x.denominator}}}"
        )

    return "(" + ",\\,".join(one(x) for x in vec) + ")"
