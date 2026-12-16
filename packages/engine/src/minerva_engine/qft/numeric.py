"""The independent numerical route: explicit gamma matrices, explicit sums over indices, random momenta.

Nothing here calls ``algebra.py``. A Dirac expression is evaluated as a product of matrices with every summed index
run over 0..D-1 (the metric entering once per summed pair), and a tensor result is evaluated component by
component from the momenta's components.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from .conventions import (
    NP,
    Convention,
    gamma5,
    gammas4,
    gammas_dim,
    levi_civita,
)
from .notation import GREEK, WPoly

REL_TOL = 1e-9


@dataclass
class Setup:
    """One explicit realisation: a representation (or an even dimension), the metric and gamma5."""

    name: str
    conv: Convention
    dim: int
    gam: list[NP]
    g5: NP | None
    eta: NP
    norm: float
    lc: NP | None = None
    _slash: dict[str, NP] = field(default_factory=dict)

    def slash(self, vec: NP) -> NP:
        low = self.eta.diagonal() * vec
        return sum((low[mu] * self.gam[mu] for mu in range(self.dim)), np.zeros_like(self.gam[0]))


def make_setups(
    conv: Convention, dims: tuple[int, ...] = (4,), need_g5: bool = False
) -> list[Setup]:
    """Dirac and Weyl in four dimensions, Jordan-Wigner matrices in the other even dimensions."""
    out: list[Setup] = []
    for dim in dims:
        eta = conv.metric(dim)
        if dim == 4:
            for rep in ("dirac", "weyl"):
                gam = gammas4(conv, rep)
                g5 = gamma5(gam)
                if need_g5 and not np.allclose(g5 @ g5, np.eye(4)):
                    continue
                lc = levi_civita(conv.eps0123) if conv.eps0123 is not None else None
                out.append(Setup(f"D=4 {rep}", conv, 4, gam, g5, eta, 1.0, lc))
        elif not need_g5:
            gam = gammas_dim(conv, dim)
            out.append(
                Setup(f"D={dim} Jordan-Wigner", conv, dim, gam, None, eta, 4.0 / gam[0].shape[0])
            )
    return out


def check_clifford(setup: Setup) -> bool:
    for mu, nu in itertools.product(range(setup.dim), repeat=2):
        anti = setup.gam[mu] @ setup.gam[nu] + setup.gam[nu] @ setup.gam[mu]
        want = 2 * setup.conv.c * (setup.eta[mu, nu]) * np.eye(setup.gam[0].shape[0])
        if not np.allclose(anti, want):
            return False
    return True


def random_vectors(
    names: list[str], dim: int, seed: int, complex_valued: bool = True
) -> dict[str, NP]:
    rng = np.random.default_rng(seed)
    out = {}
    for n in names:
        v = rng.normal(size=dim)
        if complex_valued:
            v = v + 1j * rng.normal(size=dim)
        out[n] = v
    return out


def scalar_values(symbols: list[sp.Symbol], seed: int) -> dict[sp.Symbol, float]:
    rng = np.random.default_rng(seed)
    return {s: float(rng.uniform(0.5, 2.0)) for s in sorted(symbols, key=str)}


def _cval(coef: sp.Expr, sub: dict[sp.Symbol, float]) -> complex:
    return complex(sp.N(coef.subs(sub), 20))


def eval_wpoly(
    setup: Setup,
    p: WPoly,
    moms: dict[str, NP],
    sub: dict[sp.Symbol, float],
    free: dict[str, int],
) -> tuple[NP, float]:
    """Matrix of a word polynomial at fixed values of the free indices, and the sum of the terms' sizes."""
    size = setup.gam[0].shape[0]
    total = np.zeros((size, size), dtype=complex)
    scale = 0.0
    slashes = {name: setup.slash(v) for name, v in moms.items()}
    for word, coef in p.items():
        cnt = Counter(it[1] for it in word if it[0] == "i")
        summed = sorted(k for k, n in cnt.items() if n == 2)
        cval = _cval(coef, sub)
        term = np.zeros((size, size), dtype=complex)
        for vals in itertools.product(range(setup.dim), repeat=len(summed)):
            assign = dict(free)
            weight = 1.0
            for lab, v in zip(summed, vals, strict=True):
                assign[lab] = v
                weight *= setup.eta[v, v]
            m = np.eye(size, dtype=complex)
            for it in word:
                if it[0] == "i":
                    m = m @ setup.gam[assign[it[1]]]
                elif it[0] == "p":
                    m = m @ slashes[it[1]]
                else:
                    if not (setup.g5 is not None):
                        raise TypeError("internal: an input that was validated earlier is missing")
                    m = m @ setup.g5
            term += weight * m
        total += cval * term
        scale += abs(cval) * float(np.abs(term).max()) if term.size else 0.0
    return total, scale


def free_labels_of(p: WPoly) -> list[str]:
    labels: set[str] = set()
    for word in p:
        cnt = Counter(it[1] for it in word if it[0] == "i")
        labels |= {k for k, n in cnt.items() if n == 1}
    return sorted(labels)


def assignments(labels: list[str], dim: int) -> list[dict[str, int]]:
    return [
        dict(zip(labels, vals, strict=True))
        for vals in itertools.product(range(dim), repeat=len(labels))
    ]


def eval_tpoly(
    setup: Setup,
    t: dict[tuple[tuple[str, ...], ...], sp.Expr],
    moms: dict[str, NP],
    sub: dict[sp.Symbol, float],
    free: dict[str, int],
) -> tuple[complex, float]:
    """A tensor result (dot and epsilon atoms) at fixed free indices, and the sum of the terms' sizes."""
    eta = setup.eta
    total = 0j
    scale = 0.0
    for atoms, coef in t.items():
        val = complex(_cval(coef, sub))
        for atom in atoms:
            val *= _atom(setup, atom, moms, free, eta)
        total += val
        scale += abs(val)
    return total, scale


def _is_index(label: str) -> bool:
    return label in GREEK or label.startswith("_")


def _atom(
    setup: Setup, atom: tuple[str, ...], moms: dict[str, NP], free: dict[str, int], eta: NP
) -> complex:
    if atom[0] == "dot":
        a, b = atom[1], atom[2]
        ia, ib = _is_index(a), _is_index(b)
        if not ia and not ib:
            return complex(np.sum(eta.diagonal() * moms[a] * moms[b]))
        if ia and ib:
            return complex(eta[free[a], free[b]])
        if ia:
            return complex(moms[b][free[a]])
        return complex(moms[a][free[b]])
    if not (setup.lc is not None):
        raise TypeError("internal: an input that was validated earlier is missing")
    vecs = []
    for lab in atom[1:]:
        if _is_index(lab):
            e = np.zeros(setup.dim)
            e[free[lab]] = 1.0
            vecs.append(e)
        else:
            vecs.append(eta.diagonal() * moms[lab])
    return complex(np.einsum("ijkl,i,j,k,l->", setup.lc, *vecs))


@dataclass
class CheckResult:
    passed: bool
    detail: str
    worst: float = 0.0


def compare_wpoly(
    conv: Convention,
    lhs: WPoly,
    rhs: WPoly,
    momenta: list[str],
    scalars: list[sp.Symbol],
    dims: tuple[int, ...],
    trace: bool,
    rhs_tensor: dict[tuple[tuple[str, ...], ...], sp.Expr] | None = None,
    need_g5: bool = False,
) -> CheckResult:
    """Compare ``lhs`` (a word polynomial, traced if ``trace``) with ``rhs`` (a word polynomial or tensor result)."""
    worst = 0.0
    names: list[str] = []
    for setup in make_setups(conv, dims, need_g5):
        if not check_clifford(setup):
            return CheckResult(False, f"the matrices of {setup.name} violate the Clifford relation")
        moms = random_vectors(momenta, setup.dim, seed=11 + setup.dim)
        d_sub: dict[sp.Symbol, float] = {sp.Symbol("d"): float(setup.dim)}
        vals = scalar_values(scalars, seed=5)
        sub = {**vals, **d_sub}
        labels = free_labels_of(lhs) if lhs else []
        if rhs_tensor is None and rhs:
            labels = sorted(set(labels) | set(free_labels_of(rhs)))
        for free in assignments(labels, setup.dim):
            lmat, lscale = eval_wpoly(setup, lhs, moms, sub, free)
            if trace:
                lv: complex = complex(np.trace(lmat)) * setup.norm
                lscale = lscale * lmat.shape[0] * setup.norm
                if rhs_tensor is not None:
                    rv, rscale = eval_tpoly(setup, rhs_tensor, moms, sub, free)
                else:
                    rmat, rscale = eval_wpoly(setup, rhs, moms, sub, free)
                    rv = complex(np.trace(rmat)) * setup.norm
                diff = abs(lv - rv)
            else:
                rmat, rscale = eval_wpoly(setup, rhs, moms, sub, free)
                diff = float(np.abs(lmat - rmat).max())
            scale = max(lscale, rscale, 1e-300)
            rel = diff / scale
            worst = max(worst, rel)
            if rel > REL_TOL:
                return CheckResult(False, f"{setup.name}: relative difference {rel:.2e}", worst)
        names.append(setup.name)
    return CheckResult(True, ", ".join(names), worst)
