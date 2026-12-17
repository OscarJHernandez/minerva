"""Finite-dimensional irreducible representations of simple Lie algebras (su(N), so(N), sp(2n); rank at most 5).

Operation `lie_algebra`: an irrep (Dynkin labels or a common name) gets its dimension, quadratic Casimir, Dynkin index,
conjugate, N-ality and weights, and a tensor product is decomposed into irreps with multiplicities.

Conventions, stated on every card: long roots have length^2 = 2, so C2(lambda) = (lambda, lambda + 2 rho) / 2; for su(N)
this is tr(T^a T^b) = delta/2 in the fundamental and C2(fund) = (N^2 - 1) / (2N). The Dynkin index is T(R) =
dim(R) C2(R) / dim(g), so T(fund of su(N)) = 1/2 and T(adjoint) = the dual Coxeter number.

PROPOSERS: the Weyl dimension formula and Casimir, the Klimyk (Racah-Speiser) rule for tensor products, Freudenthal's
formula for weights. CHECKS that do not use the proposal route: the Freudenthal weight multiset must have the Weyl
dimension and the weights of a product must be the exact convolution of the factors' multisets (so a wrong
multiplicity cannot pass), the Weyl character formula (a sum over the Weyl group) at random torus points must give
chi_product = sum m chi_constituent, the index of the weights (sum m (mu, mu) / (2 rank)) must equal dim C2 / dim g,
and T of a product must equal d1 T2 + d2 T1 and the sum over the constituents. Numerical legs are worded "checked
numerically", the exact ones "checked exactly"; nothing is called proved for other algebras.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, Field

from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .models import Status

Weight = tuple[int, ...]

MAX_RANK = 5
MAX_IRREP_DIM = 3000  # weights are enumerated by Freudenthal's formula up to this dimension
MAX_PRODUCT_DIM = 20000
MAX_CONVOLUTION = 2_000_000  # distinct weights of the factors multiplied together
MAX_FACTORS = 3
MAX_WEIGHT_ROWS = 40


class LieError(Exception):
    def __init__(self, status: Status, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class LieAlgebraInput(BaseModel):
    action: Literal["irrep", "tensor_product"] = Field(
        description="irrep: dimension, Casimir, Dynkin index, conjugate, N-ality and weights of one irrep. "
        "tensor_product: decompose the product of two or three irreps into irreps with multiplicities."
    )
    algebra: str = Field(
        max_length=40,
        description="The algebra exactly as the user named it: su(3), su(N) with 2 <= N <= 6, so(5)..so(11) "
        "(not so(4)), sp(4)..sp(10), or a Dynkin type A2, B3, C3, D4 of rank at most 5. Never guess.",
    )
    irreps: list[str] = Field(
        min_length=1,
        max_length=MAX_FACTORS,
        description="Irreps as the user gave them: a dimension ('3', '8'), with 'bar' for the conjugate ('3bar'), "
        "Dynkin labels ('[1,1]'), 'fundamental', 'antifundamental', 'adjoint', 'vector', 'trivial', 'sym3', "
        "'antisym2', or for su(2) a spin ('j=3/2', '1/2'). One for `irrep`; two or three for `tensor_product`. "
        "A dimension shared by several irreps is refused: ask for the Dynkin labels.",
    )


# ------------------------------------------------------------------------------------------- the algebra


def _cartan(kind: str, n: int) -> tuple[list[list[int]], list[Fraction]]:
    """C[i][j] = <alpha_i, alpha_j^vee> and q_i = (alpha_i, alpha_i) / 2 with long roots normalised to length^2 2."""
    c = [[0] * n for _ in range(n)]
    for i in range(n):
        c[i][i] = 2
    q = [Fraction(1)] * n
    if kind in ("A", "B", "C"):
        for i in range(n - 1):
            c[i][i + 1] = c[i + 1][i] = -1
    if kind == "B":
        c[n - 2][n - 1] = -2
        q[n - 1] = Fraction(1, 2)
    elif kind == "C":
        c[n - 1][n - 2] = -2
        q = [Fraction(1, 2)] * (n - 1) + [Fraction(1)]
    elif kind == "D":
        for i in range(n - 2):
            c[i][i + 1] = c[i + 1][i] = -1
        c[n - 3][n - 1] = c[n - 1][n - 3] = -1
    return c, q


@dataclass
class Algebra:
    kind: str
    rank: int
    name: str
    cartan: list[list[int]]
    q: list[Fraction]
    cinv: sp.Matrix = field(init=False)
    scale: int = field(init=False)
    gram: list[list[int]] = field(init=False)  # scale * (omega_i, omega_j)
    positive: list[Weight] = field(init=False)  # positive roots in Dynkin coordinates
    heights: list[int] = field(init=False)
    dim_g: int = field(init=False)
    weyl: list[tuple[np.ndarray, int]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        n = self.rank
        cm = sp.Matrix(self.cartan)
        self.cinv = cm.inv()
        g = [
            [
                self.cinv[j, i] * sp.Rational(self.q[i].numerator, self.q[i].denominator)
                for j in range(n)
            ]
            for i in range(n)
        ]
        # (omega_i, omega_j) = (C^-1)_{ji} q_i must be symmetric: this checks the Cartan data
        for i in range(n):
            for j in range(n):
                if g[i][j] != g[j][i]:
                    raise LieError(
                        Status.INTERNAL_ERROR, "internal: the Cartan data is not symmetrisable"
                    )
        den = 1
        for row in g:
            for x in row:
                den = den * int(x.q) // math.gcd(den, int(x.q))
        self.scale = den
        self.gram = [[int(g[i][j] * den) for j in range(n)] for i in range(n)]
        roots: dict[Weight, None] = {}
        frontier = [tuple(row) for row in self.cartan]
        for r in frontier:
            roots[r] = None
        while frontier:
            nxt = []
            for r in frontier:
                for i in range(n):
                    s = tuple(r[j] - r[i] * self.cartan[i][j] for j in range(n))
                    if s not in roots:
                        roots[s] = None
                        nxt.append(s)
            frontier = nxt
        pos = []
        for r in roots:
            coords = [sum(sp.Rational(r[k]) * self.cinv[k, j] for k in range(n)) for j in range(n)]
            if all(c >= 0 for c in coords):
                pos.append((r, sum(int(c) for c in coords)))
        pos.sort(key=lambda t: (t[1], t[0]))
        self.positive = [r for r, _ in pos]
        self.heights = [h for _, h in pos]
        self.dim_g = 2 * len(self.positive) + n

    # -- bilinear form (scaled to integers)
    def ip(self, a: Weight, b: Weight) -> int:
        n = self.rank
        return sum(a[i] * self.gram[i][j] * b[j] for i in range(n) for j in range(n))

    def rho(self) -> Weight:
        return (1,) * self.rank

    def level(self, lam: Weight, mu: Weight) -> int:
        """Height of lam - mu in the simple roots (an integer when mu is in lam + root lattice)."""
        n = self.rank
        d = [lam[i] - mu[i] for i in range(n)]
        tot = sum(sum(sp.Rational(d[k]) * self.cinv[k, j] for k in range(n)) for j in range(n))
        return int(tot)

    def reflect(self, mu: Weight, i: int) -> Weight:
        return tuple(mu[j] - mu[i] * self.cartan[i][j] for j in range(self.rank))

    def dimension(self, lam: Weight) -> int:
        lr = tuple(x + 1 for x in lam)
        rho = self.rho()
        num = den = 1
        for a in self.positive:
            num *= self.ip(lr, a)
            den *= self.ip(rho, a)
        f = Fraction(num, den)
        if f.denominator != 1:
            raise LieError(Status.INTERNAL_ERROR, "internal: the Weyl dimension is not an integer")
        return int(f)

    def casimir(self, lam: Weight) -> Fraction:
        """C2 = (lambda, lambda + 2 rho) / 2."""
        two_rho = (2,) * self.rank
        s = self.ip(lam, tuple(lam[i] + two_rho[i] for i in range(self.rank)))
        return Fraction(s, 2 * self.scale)

    def index(self, lam: Weight) -> Fraction:
        return Fraction(self.dimension(lam)) * self.casimir(lam) / self.dim_g

    def conjugate(self, lam: Weight) -> Weight:
        mu = lam
        while True:
            i = next((k for k in range(self.rank) if mu[k] > 0), None)
            if i is None:
                return tuple(-x for x in mu)
            mu = self.reflect(mu, i)

    def weyl_group(self) -> list[tuple[np.ndarray, int]]:
        if self.weyl:
            return self.weyl
        n = self.rank
        gens = []
        for i in range(n):
            m = np.eye(n, dtype=np.int64)
            for j in range(n):
                m[j, i] -= self.cartan[i][j]
            gens.append(m)
        seen = {tuple(np.eye(n, dtype=np.int64).ravel()): (np.eye(n, dtype=np.int64), 1)}
        frontier = [np.eye(n, dtype=np.int64)]
        while frontier:
            nxt = []
            for m in frontier:
                sign = seen[tuple(m.ravel())][1]
                for g in gens:
                    p = g @ m
                    key = tuple(p.ravel())
                    if key not in seen:
                        seen[key] = (p, -sign)
                        nxt.append(p)
            frontier = nxt
        self.weyl = list(seen.values())
        return self.weyl


_ALGEBRAS: dict[tuple[str, int], Algebra] = {}


def make_algebra(kind: str, n: int, name: str) -> Algebra:
    key = (kind, n)
    if key not in _ALGEBRAS:
        c, q = _cartan(kind, n)
        _ALGEBRAS[key] = Algebra(kind, n, name, c, q)
    alg = _ALGEBRAS[key]
    return Algebra(alg.kind, alg.rank, name, alg.cartan, alg.q) if alg.name != name else alg


def parse_algebra(text: str) -> Algebra:
    t = re.sub(r"[\s_{}\\]", "", text).lower().replace("mathfrak", "")
    m = re.fullmatch(r"(?:su|sl)\((\d+)\)", t)
    if m:
        n = int(m.group(1))
        if not 2 <= n <= MAX_RANK + 1:
            raise LieError(Status.UNSUPPORTED, f"su(N) is supported for 2 <= N <= {MAX_RANK + 1}")
        return make_algebra("A", n - 1, f"su({n})")
    m = re.fullmatch(r"so\((\d+)\)", t)
    if m:
        n = int(m.group(1))
        if n % 2 == 1 and 5 <= n <= 2 * MAX_RANK + 1:
            return make_algebra("B", (n - 1) // 2, f"so({n})")
        if n % 2 == 0 and 6 <= n <= 2 * MAX_RANK:
            return make_algebra("D", n // 2, f"so({n})")
        raise LieError(
            Status.UNSUPPORTED,
            f"so({n}) is not supported: so(5) to so(11) (so(4) is not simple, so(3) is su(2) and is asked as su(2))",
        )
    m = re.fullmatch(r"sp\((\d+)\)", t)
    if m:
        n = int(m.group(1))
        if n % 2 == 0 and 2 <= n // 2 <= MAX_RANK:
            return (
                make_algebra("A", 1, "sp(2) = su(2)")
                if n == 2
                else make_algebra("C", n // 2, f"sp({n})")
            )
        raise LieError(
            Status.UNSUPPORTED,
            "sp(2n) is supported for 1 <= n <= 5 (the argument is the even size 2n)",
        )
    m = re.fullmatch(r"([abcd])(\d+)", t)
    if m:
        kind, n = m.group(1).upper(), int(m.group(2))
        if (
            not 1 <= n <= MAX_RANK
            or (kind == "B" and n < 2)
            or (kind == "C" and n < 2)
            or (kind == "D" and n < 3)
        ):
            raise LieError(
                Status.UNSUPPORTED,
                f"{kind}{n} is outside the supported range (rank at most {MAX_RANK})",
            )
        return make_algebra(kind, n, f"{kind}{n}")
    raise LieError(
        Status.UNSUPPORTED,
        "supported algebras: su(N) (N <= 6), so(5) to so(11), sp(4) to sp(10), or A, B, C, D of rank at most 5; "
        "exceptional algebras are not implemented",
    )


# ----------------------------------------------------------------------------------------------- weights


def freudenthal(alg: Algebra, lam: Weight) -> dict[Weight, int]:
    """All weights of the irrep with highest weight lam, with multiplicities (Freudenthal's recursion)."""
    n = alg.rank
    rho = alg.rho()
    lr = tuple(lam[i] + 1 for i in range(n))
    c_lam = alg.ip(lr, lr)
    mult: dict[Weight, int] = {lam: 1}
    lev: dict[Weight, int] = {lam: 0}
    simple = [tuple(row) for row in alg.cartan]
    level_set = [lam]
    depth = 0
    total = 1
    cap = alg.dimension(lam)
    while level_set and total < cap:
        depth += 1
        cands: dict[Weight, None] = {}
        for mu in level_set:
            for a in simple:
                cands[tuple(mu[j] - a[j] for j in range(n))] = None
        new_level = []
        for mu in sorted(cands):
            mr = tuple(mu[i] + rho[i] for i in range(n))
            coeff = c_lam - alg.ip(mr, mr)
            if coeff == 0:
                continue
            acc = 0
            for a, h in zip(alg.positive, alg.heights, strict=True):
                k = 1
                while depth - k * h >= 0:
                    nu = tuple(mu[j] + k * a[j] for j in range(n))
                    m = mult.get(nu)
                    if m:
                        acc += m * alg.ip(nu, a)
                    k += 1
            val = 2 * acc
            if val % coeff != 0:
                raise LieError(
                    Status.NOT_VERIFIED, "Freudenthal's recursion gave a non-integral multiplicity"
                )
            m = val // coeff
            if m > 0:
                mult[mu] = m
                lev[mu] = depth
                new_level.append(mu)
                total += m
        level_set = new_level
    return mult


def _theta_points(alg: Algebra, count: int = 2) -> list[np.ndarray]:
    rng = np.random.default_rng(20261216)
    return [rng.uniform(0.3, 2.9, size=alg.rank) for _ in range(count)]


def weyl_character(alg: Algebra, lam: Weight, theta: np.ndarray) -> complex:
    """chi_lambda at the torus element whose weight pairings are theta, by the Weyl character formula."""
    group = alg.weyl_group()
    mats = np.array([m for m, _ in group])
    signs = np.array([s for _, s in group])
    rho = np.ones(alg.rank, dtype=np.int64)

    def numerator(v: np.ndarray) -> complex:
        imgs = mats @ v  # (|W|, rank)
        return complex(np.sum(signs * np.exp(1j * (imgs @ theta))))

    num = numerator(np.array(lam, dtype=np.int64) + rho)
    den = numerator(rho)
    return num / den


def character_from_weights(wts: dict[Weight, int], theta: np.ndarray) -> complex:
    return complex(sum(m * np.exp(1j * float(np.dot(w, theta))) for w, m in wts.items()))


def convolve(a: dict[Weight, int], b: dict[Weight, int]) -> dict[Weight, int]:
    out: dict[Weight, int] = {}
    for w1, m1 in a.items():
        for w2, m2 in b.items():
            w = tuple(x + y for x, y in zip(w1, w2, strict=True))
            out[w] = out.get(w, 0) + m1 * m2
    return out


def klimyk(alg: Algebra, lam: Weight, mu_weights: dict[Weight, int]) -> dict[Weight, int]:
    """V_lam tensor V_mu by the Racah-Speiser / Klimyk rule, given the weights of V_mu."""
    n = alg.rank
    out: dict[Weight, int] = {}
    for nu, m in mu_weights.items():
        v = tuple(lam[i] + nu[i] + 1 for i in range(n))
        sign = 1
        while True:
            i = next((k for k in range(n) if v[k] < 0), None)
            if i is None:
                break
            v = alg.reflect(v, i)
            sign = -sign
        if any(x == 0 for x in v):
            continue
        res = tuple(x - 1 for x in v)
        out[res] = out.get(res, 0) + sign * m
    return {k: v for k, v in out.items() if v != 0}


# ----------------------------------------------------------------------------------------------- names


_NAME_CACHE: dict[tuple[str, int, int], list[Weight]] = {}


def irreps_of_dimension(alg: Algebra, d: int) -> list[Weight]:
    """Every dominant weight whose irrep has dimension d (the dimension grows with each label, so the search is finite)."""
    key = (alg.kind, alg.rank, d)
    if key in _NAME_CACHE:
        return _NAME_CACHE[key]
    bounds = []
    for i in range(alg.rank):
        top = 0
        while True:
            lam = tuple(top + 1 if j == i else 0 for j in range(alg.rank))
            if alg.dimension(lam) > d:
                break
            top += 1
        bounds.append(top)
    found = [
        lam for lam in itertools.product(*[range(b + 1) for b in bounds]) if alg.dimension(lam) == d
    ]
    _NAME_CACHE[key] = found
    return found


def _label_text(lam: Weight) -> str:
    return "[" + ",".join(str(x) for x in lam) + "]"


def parse_irrep(alg: Algebra, text: str) -> Weight:
    r = alg.rank
    t = text.strip()
    low = t.lower().replace("_", "").replace("-", "").replace(" ", "")
    zero = (0,) * r

    def fund(k: int) -> Weight:
        return tuple(1 if i == k - 1 else 0 for i in range(r))

    if low in ("trivial", "singlet", "scalar"):
        return zero
    if low == "adjoint":
        top = max(range(len(alg.positive)), key=lambda i: alg.heights[i])
        return alg.positive[top]
    if low in ("fundamental", "defining"):
        if alg.kind in ("A", "C"):
            return fund(1)
        raise LieError(
            Status.PARSE_ERROR, "name the irrep by dimension or Dynkin labels ('vector' for so(N))"
        )
    if low in ("antifundamental", "antifund", "conjugatefundamental"):
        if alg.kind != "A":
            raise LieError(
                Status.PARSE_ERROR,
                "the fundamental of this algebra is self-conjugate: use 'fundamental'",
            )
        return fund(r)
    if low == "vector":
        if alg.kind in ("B", "D"):
            return fund(1)
        raise LieError(Status.PARSE_ERROR, "'vector' is the so(N) vector irrep")
    if low == "spinor":
        if alg.kind == "B":
            return fund(r)
        raise LieError(
            Status.PARSE_ERROR,
            "give the Dynkin labels of the spinor (a Weyl spinor of so(2n) is [0,..,0,1] or [0,..,1,0])",
        )
    m = re.fullmatch(r"(?:sym(?:metric)?|symmetric)\^?(\d+)", low)
    if m:
        if alg.kind != "A":
            raise LieError(
                Status.PARSE_ERROR,
                "symmetric tensor powers are named for su(N) only; give Dynkin labels",
            )
        k = int(m.group(1))
        return (k, *([0] * (r - 1)))
    m = re.fullmatch(r"(?:antisym(?:metric)?|asym|lambda|wedge|exterior)\^?(\d+)", low)
    if m:
        k = int(m.group(1))
        if alg.kind != "A" or not 1 <= k <= r:
            raise LieError(
                Status.PARSE_ERROR,
                "antisymmetric tensors Lambda^k are named for su(N), 1 <= k <= N-1",
            )
        return fund(k)
    m = re.fullmatch(r"(?:j|spin)=?(\d+(?:/\d+)?)", low)
    if m or (alg.kind == "A" and r == 1 and re.fullmatch(r"\d+/\d+", low)):
        raw = m.group(1) if m else low
        j2 = Fraction(raw) * 2
        if alg.kind != "A" or r != 1:
            raise LieError(Status.PARSE_ERROR, "a spin j names an irrep of su(2) only")
        if j2.denominator != 1:
            raise LieError(Status.PARSE_ERROR, "the spin must be an integer or half-integer")
        return (int(j2),)
    stripped = re.sub(r"^dynkin", "", low)
    if re.search(r"[,\[\]\(\)]", stripped) or (
        " " in t.strip() and re.fullmatch(r"[\d\s]+", t.strip())
    ):
        nums = re.findall(
            r"\d+", stripped if "," in stripped or "[" in stripped or "(" in stripped else t
        )
        if len(nums) != r:
            raise LieError(Status.PARSE_ERROR, f"{alg.name} has rank {r}: give {r} Dynkin labels")
        return tuple(int(x) for x in nums)
    m = re.fullmatch(r"(\d+)(bar|\*|conj)?", low)
    if m:
        d = int(m.group(1))
        if d < 1:
            raise LieError(Status.PARSE_ERROR, "a dimension is at least 1")
        if d > MAX_IRREP_DIM:
            raise LieError(
                Status.RESOURCE_LIMIT, f"irreps of dimension above {MAX_IRREP_DIM} are not computed"
            )
        cands = irreps_of_dimension(alg, d)
        if not cands:
            raise LieError(Status.PARSE_ERROR, f"{alg.name} has no irrep of dimension {d}")
        groups = {tuple(sorted({c, alg.conjugate(c)}, reverse=True)) for c in cands}
        if len(groups) > 1:
            opts = ", ".join(_label_text(c) for c in sorted(cands))
            raise LieError(
                Status.PARSE_ERROR,
                f"dimension {d} is ambiguous in {alg.name}: the irreps have Dynkin labels {opts}; give the labels",
            )
        pair = next(iter(groups))
        if m.group(2):
            return pair[-1] if len(pair) > 1 else pair[0]
        return pair[0]
    raise LieError(
        Status.PARSE_ERROR,
        f"cannot read the irrep `{text}`: give a dimension, Dynkin labels, or a name",
    )


def _refuse_mixed_su2_labels(alg: Algebra, texts: list[str]) -> None:
    """A bare fraction is a spin of su(2) and a bare integer is a dimension: in one call the two
    readings clash (``1, 1, 1/2`` is spins 1, 1, 1/2 to a physicist and singlets to the dimension
    reading), so the call is refused and the labels must say which they are."""
    if alg.kind != "A" or alg.rank != 1:
        return
    bare = [re.sub(r"\s+", "", t) for t in texts]
    spins = [t for t in bare if re.fullmatch(r"\d+/\d+", t)]
    numbers = [t for t in bare if re.fullmatch(r"\d+", t)]
    if spins and numbers:
        raise LieError(
            Status.PARSE_ERROR,
            f"su(2) labels mix a spin ({spins[0]}) with a bare number ({numbers[0]}), which reads as a "
            f"dimension: write every spin as j=... (for example j={numbers[0]}) or every irrep by its "
            "dimension (spin j has dimension 2j+1)",
        )


def irrep_name(alg: Algebra, lam: Weight) -> tuple[str, str]:
    """(plain name, LaTeX name) of an irrep: its dimension with a bar, or the dimension and labels when ambiguous."""
    d = alg.dimension(lam)
    if alg.kind == "A" and alg.rank == 1:
        j = Fraction(lam[0], 2)
        js = str(j.numerator) if j.denominator == 1 else f"{j.numerator}/{j.denominator}"
        jl = (
            str(j.numerator)
            if j.denominator == 1
            else rf"\tfrac{{{j.numerator}}}{{{j.denominator}}}"
        )
        return f"{d} (spin {js})", rf"\mathbf{{{d}}}\,(j={jl})"
    if d > MAX_IRREP_DIM:
        return f"{d}{_label_text(lam)}", rf"\mathbf{{{d}}}_{{{_label_text(lam)}}}"
    cands = irreps_of_dimension(alg, d)
    groups = {tuple(sorted({c, alg.conjugate(c)}, reverse=True)) for c in cands}
    if len(groups) > 1:
        return f"{d}{_label_text(lam)}", rf"\mathbf{{{d}}}_{{{_label_text(lam)}}}"
    pair = next(iter(groups))
    conj = alg.conjugate(lam)
    if conj == lam:
        return f"{d}", rf"\mathbf{{{d}}}"
    if lam == pair[0]:
        return f"{d}", rf"\mathbf{{{d}}}"
    return f"{d}bar", rf"\overline{{\mathbf{{{d}}}}}"


def _frac(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    sign = "-" if x < 0 else ""
    return rf"{sign}\frac{{{abs(x.numerator)}}}{{{x.denominator}}}"


# ----------------------------------------------------------------------------------------------- checks


@dataclass
class Check:
    name: str
    passed: bool


def check_irrep(alg: Algebra, lam: Weight, wts: dict[Weight, int]) -> list[Check]:
    """Checks of one irrep: Weyl dimension, Weyl character formula at torus points, Casimir against the weight index."""
    out: list[Check] = []
    dim = alg.dimension(lam)
    out.append(
        Check(
            "Freudenthal weight multiplicities add up to the Weyl dimension " + str(dim),
            sum(wts.values()) == dim,
        )
    )
    ok = True
    for th in _theta_points(alg):
        a = weyl_character(alg, lam, th)
        b = character_from_weights(wts, th)
        ok = ok and abs(a - b) < 1e-8 * max(1.0, dim)
    out.append(
        Check(
            "the weights reproduce the Weyl character formula at random torus points (checked numerically)",
            ok,
        )
    )
    out += check_casimir(alg, lam, alg.casimir(lam), wts)
    return out


def index_from_weights(alg: Algebra, wts: dict[Weight, int]) -> Fraction:
    """T = sum over weights of m (mu, mu) / (2 rank): the index read off the weights alone."""
    s = sum(m * alg.ip(w, w) for w, m in wts.items())
    return Fraction(s, alg.scale) / (2 * alg.rank)


def check_casimir(alg: Algebra, lam: Weight, c2: Fraction, wts: dict[Weight, int]) -> list[Check]:
    """A claimed C2 against dim C2 / dim g = sum m (mu, mu) / (2 rank), which uses the weights and not (lam, lam + 2 rho)."""
    dim = sum(wts.values())
    from_weights = index_from_weights(alg, wts) * alg.dim_g / dim
    return [
        Check(
            "Casimir C2 = (lambda, lambda + 2 rho)/2 agrees with the one read from the weights (dim C2 = dim g T)",
            c2 == from_weights,
        )
    ]


def check_product(alg: Algebra, factors: list[Weight], decomp: dict[Weight, int]) -> list[Check]:
    """A claimed decomposition of the product of the factors, against routes that share nothing with the proposer."""
    out: list[Check] = []
    dims = [alg.dimension(f) for f in factors]
    total_dim = math.prod(dims)
    claimed_dim = sum(m * alg.dimension(w) for w, m in decomp.items())
    out.append(
        Check(
            f"dimensions add up: {' x '.join(map(str, dims))} = {total_dim}",
            claimed_dim == total_dim and all(m > 0 for m in decomp.values()),
        )
    )
    facs = [freudenthal(alg, f) for f in factors]
    prod_w = facs[0]
    for f in facs[1:]:
        prod_w = convolve(prod_w, f)
    sum_w: dict[Weight, int] = {}
    for lam, m in decomp.items():
        for w, k in freudenthal(alg, lam).items():
            sum_w[w] = sum_w.get(w, 0) + m * k
    out.append(
        Check(
            "the weights (with multiplicity) of the constituents equal those of the product, exactly",
            sum_w == prod_w,
        )
    )
    ok = True
    for th in _theta_points(alg):
        lhs = 1 + 0j
        for fac in factors:
            lhs *= weyl_character(alg, fac, th)
        rhs = sum(m * weyl_character(alg, lam, th) for lam, m in decomp.items())
        ok = ok and abs(lhs - rhs) < 1e-7 * max(1.0, total_dim)
    out.append(
        Check(
            "the Weyl character formula for the product equals the sum over the constituents at random torus points (checked numerically)",
            ok,
        )
    )
    t_factors = [alg.index(f) for f in factors]
    t_prod = sum(
        (Fraction(math.prod(dims[:i] + dims[i + 1 :])) * t_factors[i] for i in range(len(factors))),
        Fraction(0),
    )
    t_sum = sum((m * alg.index(w) for w, m in decomp.items()), Fraction(0))
    out.append(
        Check(
            "Dynkin index sum rule: T(product) = sum d_j T_i (others' dimensions) = sum over constituents",
            t_prod == t_sum and index_from_weights(alg, prod_w) == t_sum,
        )
    )
    return out


# ------------------------------------------------------------------------------------------------ report


def _checks(cs: list[Check]) -> list[str | FieldToolCheck]:
    return [FieldToolCheck(name=c.name, passed=c.passed) for c in cs]


def _weights_latex(wts: dict[Weight, int]) -> str:
    items = sorted(wts.items(), reverse=True)
    parts = []
    for w, m in items:
        s = r"\left(" + ",".join(str(x) for x in w) + r"\right)"
        parts.append(s + (rf"^{{\times {m}}}" if m > 1 else ""))
    return r",\;".join(parts)


def _conventions(alg: Algebra) -> str:
    return (
        f"{alg.name}: long roots have length squared 2, so C2 = (lambda, lambda + 2 rho)/2 (for su(N): tr(T^a T^b) = delta/2 "
        "in the fundamental, C2(fund) = (N^2 - 1)/(2N)) and the Dynkin index is T = dim C2 / dim g (T(fund of su(N)) = 1/2)"
    )


def _irrep_rows(alg: Algebra, lam: Weight) -> tuple[list[FieldToolRow], list[Check]]:
    dim = alg.dimension(lam)
    if dim > MAX_IRREP_DIM:
        raise LieError(
            Status.RESOURCE_LIMIT,
            f"the irrep has dimension {dim}; at most {MAX_IRREP_DIM} are computed",
        )
    wts = freudenthal(alg, lam)
    checks = check_irrep(alg, lam, wts)
    conj = alg.conjugate(lam)
    cwts = freudenthal(alg, conj)
    checks.append(
        Check(
            "the weights of the conjugate are the negatives of these",
            {tuple(-x for x in w): m for w, m in wts.items()} == cwts,
        )
    )
    name = irrep_name(alg, lam)
    rows = [
        FieldToolRow(label="Irrep", latex=name[1], condition=f"Dynkin labels {_label_text(lam)}"),
        FieldToolRow(label="Dimension (Weyl formula)", latex=str(dim)),
        FieldToolRow(label="Quadratic Casimir C2", latex=_frac(alg.casimir(lam))),
        FieldToolRow(label="Dynkin index T", latex=_frac(alg.index(lam))),
        FieldToolRow(
            label="Conjugate irrep",
            latex=irrep_name(alg, conj)[1],
            condition=f"Dynkin labels {_label_text(conj)}"
            + ("; self-conjugate" if conj == lam else ""),
        ),
    ]
    if alg.kind == "A":
        k = sum((i + 1) * x for i, x in enumerate(lam)) % (alg.rank + 1)
        rows.append(
            FieldToolRow(
                label="N-ality", latex=str(k), condition=f"sum k lambda_k mod {alg.rank + 1}"
            )
        )
    shown = len(wts)
    if shown <= MAX_WEIGHT_ROWS:
        rows.append(
            FieldToolRow(
                label=f"Weights (Dynkin labels, {shown} distinct)",
                latex=_weights_latex(wts),
                condition="exponent = multiplicity",
            )
        )
    else:
        dom = {w: m for w, m in wts.items() if all(x >= 0 for x in w)}
        rows.append(
            FieldToolRow(
                label=f"Dominant weights ({len(dom)} of {shown} distinct weights)",
                latex=_weights_latex(dom),
                condition="exponent = multiplicity; the others are Weyl images",
            )
        )
    return rows, checks


def lie_algebra(args: LieAlgebraInput) -> FieldToolReport:
    started = time.monotonic()
    try:
        report = _run(args)
    except LieError as exc:
        return FieldToolReport(status=exc.status, message=exc.message)
    report.duration_ms = int((time.monotonic() - started) * 1000)
    return report


def _run(args: LieAlgebraInput) -> FieldToolReport:
    alg = parse_algebra(args.algebra)
    _refuse_mixed_su2_labels(alg, args.irreps)
    lams = [parse_irrep(alg, t) for t in args.irreps]
    conv = _conventions(alg)
    if args.action == "irrep":
        if len(lams) != 1:
            raise LieError(Status.PARSE_ERROR, "action `irrep` takes exactly one irrep")
        rows, checks = _irrep_rows(alg, lams[0])
        message = f"The irrep {irrep_name(alg, lams[0])[0]} of {alg.name}"
        status = Status.OK
    else:
        if len(lams) < 2:
            raise LieError(Status.PARSE_ERROR, "action `tensor_product` takes two or three irreps")
        dims = [alg.dimension(f) for f in lams]
        if max(dims) > MAX_IRREP_DIM or math.prod(dims) > MAX_PRODUCT_DIM:
            raise LieError(
                Status.RESOURCE_LIMIT,
                f"the product has dimension {math.prod(dims)}; at most {MAX_PRODUCT_DIM} (factors up to {MAX_IRREP_DIM}) are computed",
            )
        facs = [freudenthal(alg, f) for f in lams]
        if math.prod(len(f) for f in facs) > MAX_CONVOLUTION:
            raise LieError(
                Status.RESOURCE_LIMIT,
                "the weight diagrams of these factors are too large to multiply and check",
            )
        current = {lams[0]: 1}
        for k in range(1, len(lams)):
            nxt: dict[Weight, int] = {}
            small = facs[k]
            for lam, m in current.items():
                for res, c in klimyk(alg, lam, small).items():
                    nxt[res] = nxt.get(res, 0) + m * c
            current = {w: m for w, m in nxt.items() if m != 0}
        checks = check_product(alg, lams, current)
        names = [irrep_name(alg, f) for f in lams]
        order = sorted(current, key=lambda w: (-alg.dimension(w), tuple(-x for x in w)))
        lhs = r" \otimes ".join(n[1] for n in names)
        rhs = r" \oplus ".join(
            (f"{current[w]}\\," if current[w] > 1 else "") + irrep_name(alg, w)[1] for w in order
        )
        rows = [FieldToolRow(label="Decomposition", latex=f"{lhs} = {rhs}")]
        for w in order:
            rows.append(
                FieldToolRow(
                    label=f"Multiplicity of {irrep_name(alg, w)[0]}",
                    latex=str(current[w]),
                    condition=f"Dynkin labels {_label_text(w)}, dimension {alg.dimension(w)}, C2 = {alg.casimir(w)}",
                )
            )
        rows.append(
            FieldToolRow(
                label="Dimension check",
                latex=" \\cdot ".join(map(str, dims)) + " = " + str(math.prod(dims)),
            )
        )
        message = f"Decomposition of the product of {', '.join(n[0] for n in names)} for {alg.name}"
        status = Status.OK
    failed = [c.name for c in checks if not c.passed]
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="An independent check disagreed, so nothing is shown: " + "; ".join(failed),
            checks=_checks(checks),
        )
    return FieldToolReport(
        status=status, message=message, rows=rows, checks=_checks(checks), conditions=[conv]
    )
