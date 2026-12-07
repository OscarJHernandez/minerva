"""Sum-of-squares certificates for polynomial inequalities, found by floats and VERIFIED in exact arithmetic.

A polynomial `h` in `x_1..x_n` is certified `>= 0` where every multiplier `g_i` is `>= 0` when it is written

    h = z0^T Q0 z0 + sum_i (z_i^T Q_i z_i) g_i        (z = a vector of monomials, every Q a symmetric matrix)

with each `Q` positive semidefinite: each block is `sum_k d_k (l_k . z)^2` with `d_k >= 0`, so `h >= 0` wherever the
`g_i` are. With no multiplier it is the plain sum of squares (all of R^n).

The search is SDP-free and uses no new dependency (numpy only; scipy for the Newton-polytope test of the basis):
alternating projections between the affine space of Gram matrices that match the coefficients of `h` and the cone of
positive semidefinite matrices PROPOSE a Gram matrix. A proposal is never trusted. It is turned into rationals (the
exact affine solution nearest to the float one, with the null vectors of the float matrix imposed as exact
equations when the optimum lies on the boundary of the cone), then VERIFIED exactly:

* every Gram block is factored `L D L^T` over the rationals (`D >= 0`, a zero pivot needs a zero row), and
* the polynomial `sum_k d_k (l_k . z)^2 g` is rebuilt from the factors alone and compared with `h` by exact expansion.

A proposal that fails either test is discarded: the caller's status is unchanged, never "proved". A polynomial that
is nonnegative but not a sum of squares (the Motzkin polynomial) finds no proposal and no certificate.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.optimize import linprog

MAX_DEGREE = 8  # total degree of h in the variables of the certificate
MAX_VARIABLES = 4
MAX_BASIS = 36  # monomials in one Gram block
MAX_UNKNOWNS = 520  # distinct Gram entries over all blocks
MAX_ITERATIONS = 12000
DENOMINATORS = (10**2, 10**4, 10**7, 10**10)

_Mono = tuple[int, ...]


@dataclass(frozen=True)
class SosCertificate:
    strict: bool  # the first block is positive definite and contains the constant monomial: h > 0 (where g > 0)
    blocks: int  # Gram blocks (1 + number of multipliers)
    basis_sizes: tuple[int, ...]
    rank: int  # total rank of the exact factorisations (number of squares)


def _monomials(n: int, degree: int) -> list[_Mono]:
    out: list[_Mono] = []
    for exps in itertools.product(range(degree + 1), repeat=n):
        if sum(exps) <= degree:
            out.append(exps)
    return sorted(out, key=lambda m: (sum(m), m))


def _add(a: _Mono, b: _Mono) -> _Mono:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _newton_basis(terms: dict[_Mono, Fraction], n: int, degree: int) -> list[_Mono]:
    """Monomials `m` with `2m` in the Newton polytope of `h` (a necessary condition for `m` to occur in a sum of
    squares). Anything uncertain is kept: a larger basis is harmless, a smaller one could lose a certificate."""
    full = _monomials(n, degree)
    points = np.array(list(terms), dtype=float).T  # n x k
    k = points.shape[1]
    keep: list[_Mono] = []
    for m in full:
        target = 2.0 * np.array(m, dtype=float)
        if tuple(2 * v for v in m) in terms:
            keep.append(m)
            continue
        a_eq = np.vstack([points, np.ones((1, k))])
        b_eq = np.concatenate([target, [1.0]])
        res = linprog(np.zeros(k), A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if res.status == 2:  # proven infeasible: m cannot occur
            continue
        keep.append(m)
    return keep


def _ldl(q: list[list[Fraction]]) -> tuple[list[Fraction], list[list[Fraction]]] | None:
    """`q = sum_k d_k l_k l_k^T` with `d_k >= 0`, exactly, or None when `q` is not positive semidefinite."""
    size = len(q)
    s = [row[:] for row in q]
    diag: list[Fraction] = []
    columns: list[list[Fraction]] = []
    for k in range(size):
        pivot = s[k][k]
        if pivot < 0:
            return None
        if pivot == 0:
            if any(s[k][j] != 0 for j in range(k + 1, size)):
                return None
            continue
        col = [Fraction(0)] * size
        col[k] = Fraction(1)
        for i in range(k + 1, size):
            col[i] = s[i][k] / pivot
        for i in range(k + 1, size):
            if col[i] == 0:
                continue
            for j in range(k + 1, size):
                if col[j] != 0:
                    s[i][j] -= pivot * col[i] * col[j]
        diag.append(pivot)
        columns.append(col)
    return diag, [[col[i] for col in columns] for i in range(size)]


def _rebuild(
    blocks: list[tuple[list[_Mono], list[Fraction], list[list[Fraction]], dict[_Mono, Fraction]]],
) -> dict[_Mono, Fraction]:
    """`sum_blocks g * sum_k d_k (l_k . z)^2`, from the exact factors alone."""
    total: dict[_Mono, Fraction] = {}
    for basis, diag, lmat, g in blocks:
        for k, d in enumerate(diag):
            lin: dict[_Mono, Fraction] = {
                basis[i]: lmat[i][k] for i in range(len(basis)) if lmat[i][k] != 0
            }
            sq: dict[_Mono, Fraction] = {}
            for (ma, ca), (mb, cb) in itertools.product(lin.items(), repeat=2):
                key = _add(ma, mb)
                sq[key] = sq.get(key, Fraction(0)) + ca * cb
            for mg, cg in g.items():
                for ms, cs in sq.items():
                    key = _add(ms, mg)
                    total[key] = total.get(key, Fraction(0)) + d * cs * cg
    return {m: c for m, c in total.items() if c != 0}


def _psd_project(mat: np.ndarray, floor: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh((mat + mat.T) / 2)
    return (vecs * np.maximum(vals, floor)) @ vecs.T


def _rationalise_nullspace(vectors: np.ndarray) -> list[list[Fraction]] | None:
    """Rational basis of the span of the (orthonormal, as columns) numerical null vectors, via the reduced row echelon
    form of the basis (the float matrix of a rational face has a rational basis)."""
    if vectors.shape[1] == 0:
        return []
    basis = vectors.T.copy()
    rows, cols = basis.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        p = int(np.argmax(np.abs(basis[r:, c]))) + r
        if abs(basis[p, c]) < 1e-5:
            continue
        basis[[r, p]] = basis[[p, r]]
        basis[r] /= basis[r, c]
        for i in range(rows):
            if i != r:
                basis[i] -= basis[i, c] * basis[r]
        pivots.append(c)
        r += 1
    if r < rows:
        return None
    return [[Fraction(float(v)).limit_denominator(1000) for v in basis[i]] for i in range(rows)]


def certify_sos(
    expr: sp.Expr,
    gens: list[sp.Symbol],
    multipliers: list[sp.Expr],
    deadline: float,
    want_strict: bool,
) -> SosCertificate | None:
    """A verified certificate that `expr >= 0` (`> 0` when `want_strict`) wherever every multiplier is `>= 0`
    (`> 0`), or None. `expr` and the multipliers are polynomials with rational coefficients in `gens`."""
    n = len(gens)
    if n == 0 or n > MAX_VARIABLES:
        return None
    try:
        poly = sp.Poly(expr, *gens)
        gpolys = [sp.Poly(g, *gens) for g in multipliers]
    except sp.PolynomialError:
        return None
    if not all(p.domain.is_ZZ or p.domain.is_QQ for p in (poly, *gpolys)) or poly.is_zero:
        return None
    degree = poly.total_degree()
    if degree < 1 or degree > MAX_DEGREE:
        return None
    terms = {
        m: Fraction(int(c.p), int(c.q)) for m, c in ((m, sp.Rational(c)) for m, c in poly.terms())
    }
    gterms = [
        {m: Fraction(int(sp.Rational(c).p), int(sp.Rational(c).q)) for m, c in g.terms()}
        for g in gpolys
    ]
    top = degree + degree % 2
    bases: list[list[_Mono]] = []
    if not gpolys:
        bases.append(_newton_basis(terms, n, top // 2))
    else:
        bases.append(_monomials(n, top // 2))
    for g in gpolys:
        room = top - g.total_degree()
        if room < 0:
            return None
        bases.append(_monomials(n, room // 2))
    if any(len(b) > MAX_BASIS for b in bases) or not bases[0]:
        return None
    multiplier_terms = [{(0,) * n: Fraction(1)}, *gterms]
    # unknowns: the upper triangle of every block
    index: list[tuple[int, int, int]] = []  # (block, i, j) with i <= j
    for b, basis in enumerate(bases):
        for i in range(len(basis)):
            for j in range(i, len(basis)):
                index.append((b, i, j))
    if len(index) > MAX_UNKNOWNS:
        return None
    monos: dict[_Mono, int] = {}
    entries: list[tuple[int, int, Fraction]] = []  # (row, column, coefficient)
    for col, (b, i, j) in enumerate(index):
        weight = 1 if i == j else 2
        base = _add(bases[b][i], bases[b][j])
        for mg, cg in multiplier_terms[b].items():
            row = monos.setdefault(_add(base, mg), len(monos))
            entries.append((row, col, weight * cg))
    for m in terms:
        monos.setdefault(m, len(monos))
    rows, cols = len(monos), len(index)
    a_exact = [[Fraction(0)] * cols for _ in range(rows)]
    for row, col, value in entries:
        a_exact[row][col] += value
    b_exact = [Fraction(0)] * rows
    for m, c in terms.items():
        b_exact[monos[m]] = c
    a = np.array([[float(v) for v in r] for r in a_exact])
    b_vec = np.array([float(v) for v in b_exact])
    # Frobenius metric: an off-diagonal entry appears twice in the matrix
    scale_col = np.array([1.0 if i == j else np.sqrt(2.0) for (_, i, j) in index])
    a_scaled = a / scale_col  # unknown y = scale_col * q
    pinv = np.linalg.pinv(a_scaled)
    y0 = pinv @ b_vec
    if np.linalg.norm(a_scaled @ y0 - b_vec) > 1e-7 * max(1.0, np.linalg.norm(b_vec)):
        return None  # the coefficients cannot be matched by any Gram matrix of these bases
    scale = max(1.0, float(np.max(np.abs(b_vec))))
    block_slices: list[list[int]] = [[] for _ in bases]
    for col, (b, _, _) in enumerate(index):
        block_slices[b].append(col)

    def to_matrices(y: np.ndarray) -> list[np.ndarray]:
        mats = [np.zeros((len(bs), len(bs))) for bs in bases]
        for col, (b, i, j) in enumerate(index):
            v = y[col] / scale_col[col]
            mats[b][i, j] = mats[b][j, i] = v
        return mats

    def to_vector(mats: list[np.ndarray]) -> np.ndarray:
        y = np.zeros(cols)
        for col, (b, i, j) in enumerate(index):
            y[col] = mats[b][i, j] * scale_col[col]
        return y

    phases = [1e-3] if want_strict else [1e-3, 0.0]
    for floor_rel in phases:
        floor = floor_rel * scale
        y = y0.copy()
        projected = y
        converged = False
        for step in range(MAX_ITERATIONS):
            if step % 50 == 0 and time.monotonic() > deadline:
                return None
            projected = to_vector([_psd_project(m, floor) for m in to_matrices(y)])
            y = projected - pinv @ (a_scaled @ projected - b_vec)
            if np.linalg.norm(y - projected) < 1e-10 * scale:
                converged = True
                break
        if not converged and floor_rel > 0 and not want_strict:
            continue
        if not converged:
            tolerance_ok = np.linalg.norm(y - projected) < 1e-3 * scale
            if not tolerance_ok:
                continue
        for threshold in (1e-6, 1e-4, 1e-3) if floor_rel == 0 else (0.0,):
            cert = _round_and_verify(
                to_matrices(projected),
                bases,
                multiplier_terms,
                a_exact,
                b_exact,
                index,
                terms,
                deadline,
                want_strict,
                scale * threshold,
            )
            if cert is not None:
                return cert
    return None


def _nullspace_equations(
    mats: list[np.ndarray],
    bases: list[list[_Mono]],
    index: list[tuple[int, int, int]],
    scale: float,
) -> tuple[list[list[Fraction]], list[Fraction]] | None:
    """Exact equations `Q N = 0` for the rationalised near-null vectors `N` of each float block."""
    cols = len(index)
    position = {(b, i, j): c for c, (b, i, j) in enumerate(index)}
    rows: list[list[Fraction]] = []
    for b, mat in enumerate(mats):
        size = mat.shape[0]
        vals, vecs = np.linalg.eigh(mat)
        null = vecs[:, vals < scale]
        if null.shape[1] == 0:
            continue
        if null.shape[1] == size:  # the whole block vanishes
            for (bb, _i, _j), c in position.items():
                if bb == b:
                    row = [Fraction(0)] * cols
                    row[c] = Fraction(1)
                    rows.append(row)
            continue
        rational = _rationalise_nullspace(null)
        if rational is None:
            return None
        for vec in rational:
            for i in range(size):
                row = [Fraction(0)] * cols
                for j in range(size):
                    if vec[j] != 0:
                        row[position[(b, min(i, j), max(i, j))]] += vec[j]
                rows.append(row)
    return rows, [Fraction(0)] * len(rows)


def _round_and_verify(
    mats: list[np.ndarray],
    bases: list[list[_Mono]],
    multiplier_terms: list[dict[_Mono, Fraction]],
    a_exact: list[list[Fraction]],
    b_exact: list[Fraction],
    index: list[tuple[int, int, int]],
    terms: dict[_Mono, Fraction],
    deadline: float,
    want_strict: bool,
    scale: float,
) -> SosCertificate | None:
    from sympy import QQ
    from sympy.polys.matrices import DomainMatrix

    extra = _nullspace_equations(mats, bases, index, scale)
    if extra is None:
        return None
    rows = [*a_exact, *extra[0]]
    rhs = [*b_exact, *extra[1]]
    cols = len(index)
    aug = DomainMatrix(
        [[QQ(v.numerator, v.denominator) for v in (*r, c)] for r, c in zip(rows, rhs, strict=True)],
        (len(rows), cols + 1),
        QQ,
    )
    rref, pivots = aug.rref()
    if cols in pivots:
        return None  # inconsistent
    if time.monotonic() > deadline:
        return None
    dense = rref.to_Matrix()
    particular = [Fraction(0)] * cols
    for r, p in enumerate(pivots):
        particular[p] = Fraction(int(dense[r, cols].p), int(dense[r, cols].q))
    free = [c for c in range(cols) if c not in pivots]
    null_vectors: list[list[Fraction]] = []
    for f in free:
        vec = [Fraction(0)] * cols
        vec[f] = Fraction(1)
        for r, p in enumerate(pivots):
            v = dense[r, f]
            vec[p] = -Fraction(int(v.p), int(v.q))
        null_vectors.append(vec)
    target = np.array([to_val for to_val in (mats[b][i, j] for (b, i, j) in index)])
    pv = np.array([float(v) for v in particular])
    if null_vectors:
        nmat = np.array([[float(v) for v in vec] for vec in null_vectors]).T
        t, *_ = np.linalg.lstsq(nmat, target - pv, rcond=None)
    else:
        t = np.zeros(0)
    for denominator in DENOMINATORS:
        if time.monotonic() > deadline:
            return None
        q = particular[:]
        for k, vec in enumerate(null_vectors):
            tk = Fraction(float(t[k])).limit_denominator(denominator)
            if tk != 0:
                q = [qi + tk * vi for qi, vi in zip(q, vec, strict=True)]
        cert = _verify(q, bases, multiplier_terms, index, terms, want_strict)
        if cert is not None:
            return cert
    return None


def _verify(
    q: list[Fraction],
    bases: list[list[_Mono]],
    multiplier_terms: list[dict[_Mono, Fraction]],
    index: list[tuple[int, int, int]],
    terms: dict[_Mono, Fraction],
    want_strict: bool,
) -> SosCertificate | None:
    """The exact check: rational LDL^T of every block, then the identity rebuilt from the factors alone."""
    grams = [[[Fraction(0)] * len(basis) for _ in basis] for basis in bases]
    for value, (b, i, j) in zip(q, index, strict=True):
        grams[b][i][j] = grams[b][j][i] = value
    factored = []
    for b, gram in enumerate(grams):
        result = _ldl(gram)
        if result is None:
            return None
        factored.append((bases[b], result[0], result[1], multiplier_terms[b]))
    if _rebuild(factored) != {m: c for m, c in terms.items() if c != 0}:
        return None
    first = factored[0]
    strict = len(first[1]) == len(first[0]) and (0,) * len(first[0][0]) in first[0]
    if want_strict and not strict:
        return None
    return SosCertificate(
        strict=strict,
        blocks=len(factored),
        basis_sizes=tuple(len(b) for b in bases),
        rank=sum(len(f[1]) for f in factored),
    )
