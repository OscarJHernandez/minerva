"""Commutators and anticommutators of operator polynomials, normal ordered and checked by a second route.

Candidate: pair-by-pair rewriting with the user's relation (``common.normal_order``). Independent checks:
    canonical      both sides applied to a generic smooth function f(x_1, ..., x_n) with x multiplying and
                   p = -i hbar d/dx (SymPy differentiation), and to two Gaussian-times-polynomial functions;
    boson          truncated Fock matrices (numerical), compared on the states the truncation cannot reach;
    angular_momentum   exact spin-j matrices for j = 1/2, 1, 3/2, 2, built from the |j m> elements;
    pauli          exact 2 x 2 Pauli matrices.
"""

from __future__ import annotations

import itertools

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck
from ..models import Status
from .angular import is_zero, pauli_matrices, spin_matrices
from .common import (
    HBAR,
    I,
    Poly,
    degree,
    normal_order,
    padd,
    pmul,
    pscale,
    refuse,
)

MAX_DEGREE = 8
SPINS = (sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2), sp.Integer(2))


def bracket_poly(a: Poly, b: Poly, bracket: str) -> Poly:
    ab, ba = pmul(a, b), pmul(b, a)
    return padd(ab, pscale(ba, sp.S.NegativeOne if bracket == "commutator" else sp.S.One))


def check_degree(a: Poly, b: Poly) -> None:
    if degree(a) + degree(b) > MAX_DEGREE:
        raise refuse(
            "degree_too_high",
            f"the two polynomials have total degree above {MAX_DEGREE}",
            Status.RESOURCE_LIMIT,
        )


# ---------------------------------------------------------------------------------------------- canonical


def _canonical_apply(poly: Poly, g: sp.Expr, xs: dict[str, sp.Symbol]) -> sp.Expr:
    total: sp.Expr = sp.S.Zero
    for word, coef in poly.items():
        h = g
        for gen in reversed(word):
            head, _, idx = gen.partition(":")
            h = xs[idx] * h if head == "x" else -I * HBAR * sp.diff(h, xs[idx])
        total += coef * h
    return total


def _indices(*polys: Poly) -> list[str]:
    found = {gen.partition(":")[2] for p in polys for w in p for gen in w}
    return sorted(found) or ["1"]


def verify_canonical(a: Poly, b: Poly, result: Poly, bracket: str) -> list[FieldToolCheck]:
    idx = _indices(a, b, result)
    xs = {k: sp.Symbol(f"x{k}", real=True) for k in idx}
    sign = -1 if bracket == "commutator" else 1
    gauss = sp.exp(-sum(x**2 for x in xs.values()) / 2)
    first = next(iter(xs.values()))
    tests = {
        "generic smooth function": sp.Function("f")(*xs.values()),
        "Gaussian": gauss,
        "polynomial times Gaussian": (1 + first + 2 * first**2) * gauss,
    }
    checks: list[FieldToolCheck] = []
    for label, f in tests.items():
        lhs = _canonical_apply(a, _canonical_apply(b, f, xs), xs) + sign * _canonical_apply(
            b, _canonical_apply(a, f, xs), xs
        )
        diff = sp.simplify(sp.expand(lhs - _canonical_apply(result, f, xs)))
        checks.append(
            FieldToolCheck(
                name=f"acting on a {label}, with x as multiplication and p = -i hbar d/dx, both sides agree exactly",
                passed=diff == 0,
            )
        )
    return checks


# ---------------------------------------------------------------------------------------------- bosons


def _fock(modes: list[str], size: int) -> dict[str, np.ndarray]:
    ladder = np.diag(np.sqrt(np.arange(1, size)), 1).astype(complex)  # a|n> = sqrt(n)|n-1>
    eye = np.eye(size, dtype=complex)
    out: dict[str, np.ndarray] = {}
    for pos, k in enumerate(modes):
        for name, op in ((f"a:{k}", ladder), (f"ad:{k}", ladder.conj().T)):
            mats = [eye] * len(modes)
            mats[pos] = op
            full = mats[0]
            for m in mats[1:]:
                full = np.kron(full, m)
            out[name] = full
    return out


def _numeric_values(*polys: Poly) -> dict[sp.Symbol, float]:
    symbols: set[sp.Symbol] = set()
    for p in polys:
        for c in p.values():
            symbols |= {s for s in c.free_symbols if isinstance(s, sp.Symbol)}
    pool = [1.3, 0.7, 2.1, 0.45, 1.7, 0.9]
    return {s: pool[i % len(pool)] for i, s in enumerate(sorted(symbols, key=str))}


def _matrix_of(
    poly: Poly, gens: dict[str, np.ndarray], dim: int, values: dict[sp.Symbol, float]
) -> np.ndarray:
    total = np.zeros((dim, dim), dtype=complex)
    for word, coef in poly.items():
        m = np.eye(dim, dtype=complex)
        for gen in word:
            m = m @ gens[gen]
        total += complex(sp.N(coef.subs(values))) * m
    return total


def verify_boson(a: Poly, b: Poly, result: Poly, bracket: str) -> list[FieldToolCheck]:
    modes = _indices(a, b, result)
    d = degree(a) + degree(b)
    size = d + 6
    gens = _fock(modes, size)
    dim = size ** len(modes)
    values = _numeric_values(a, b, result)
    ma, mb, mr = (_matrix_of(p, gens, dim, values) for p in (a, b, result))
    direct = ma @ mb + (-1 if bracket == "commutator" else 1) * (mb @ ma)
    # Fock states whose every occupation is at most size - 1 - d are mapped inside the truncation by every
    # word of length <= d, so the truncated product equals the true one on them.
    safe = [
        i
        for i, occ in enumerate(itertools.product(range(size), repeat=len(modes)))
        if all(n <= size - 1 - d for n in occ)
    ]
    err = float(np.max(np.abs((direct - mr)[:, safe]))) if safe else 1.0
    scale = max(1.0, float(np.max(np.abs(direct[:, safe])))) if safe else 1.0
    return [
        FieldToolCheck(
            name=(
                f"truncated Fock matrices ({size} levels per mode) agree on the {len(safe)} states with every "
                f"occupation at most {size - 1 - d}, where the truncation cannot matter (numerical, relative error "
                f"{err / scale:.1e})"
            ),
            passed=err / scale < 1e-9,
        )
    ]


# ---------------------------------------------------------------------------------------------- angular momentum


def _am_eval(poly: Poly, mats: dict[str, sp.Matrix], n: int) -> sp.Matrix:
    total = sp.zeros(n, n)
    for word, coef in poly.items():
        m = sp.eye(n)
        for gen in word:
            m = m * mats[gen.partition(":")[2]]
        total += coef * m
    return total


def verify_angular(a: Poly, b: Poly, result: Poly, bracket: str) -> list[FieldToolCheck]:
    sign = -1 if bracket == "commutator" else 1
    ok = True
    for j in SPINS:
        m = spin_matrices(j)
        mats = {"x": m["Jx"], "y": m["Jy"], "z": m["Jz"]}
        n = int(2 * j + 1)
        ma, mb, mr = (_am_eval(p, mats, n) for p in (a, b, result))
        ok = ok and is_zero(ma * mb + sign * (mb * ma) - mr)
    return [
        FieldToolCheck(
            name="exact spin-j matrices for j = 1/2, 1, 3/2 and 2 (|j m> basis, Condon-Shortley) give the same operator on both sides; a polynomial identity of degree below 2j + 1 is faithful at spin j",
            passed=ok,
        )
    ]


def verify_pauli(a: Poly, b: Poly, result: Poly, bracket: str) -> list[FieldToolCheck]:
    sign = -1 if bracket == "commutator" else 1
    sig = pauli_matrices()
    mats = {"x": sig["x"], "y": sig["y"], "z": sig["z"]}
    ma, mb, mr = (_am_eval(p, mats, 2) for p in (a, b, result))
    return [
        FieldToolCheck(
            name="explicit 2 x 2 Pauli matrices give the same operator on both sides (exact)",
            passed=is_zero(ma * mb + sign * (mb * ma) - mr),
        )
    ]


VERIFIERS = {
    "canonical": verify_canonical,
    "boson": verify_boson,
    "angular_momentum": verify_angular,
    "pauli": verify_pauli,
}
EXACT = {"canonical": True, "boson": False, "angular_momentum": True, "pauli": True}


def commutator(a: Poly, b: Poly, relation: str, bracket: str) -> tuple[Poly, list[FieldToolCheck]]:
    check_degree(a, b)
    result = normal_order(bracket_poly(a, b, bracket), relation)
    return result, VERIFIERS[relation](a, b, result, bracket)
