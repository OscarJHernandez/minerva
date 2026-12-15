"""Three views of a Galois group that has already been found: the Galois correspondence, factoring modulo
primes (Frobenius elements) and solving by radicals.

Everything here starts from the group G that `galois.galois_group_of` verified, acting on the numbered roots, and is
numerical evidence in the same sense: integers are recovered by rounding at two precisions and every displayed
object is checked by a second computation that does not use the route that built it. Nothing is proved.

* correspondence: for each subgroup H of G a primitive element theta_H of the fixed field K^H (an H-invariant
  polynomial in the roots whose stabiliser in G is exactly H, or the square root of the discriminant for
  H = G intersect A_n), its minimal polynomial over Q (the product over the cosets of G/H of X - sigma(theta), whose
  coefficients are integers for the scaled roots y = a r) and the checks degree = index, agreement at two precisions,
  squarefree and irreducible. A row that fails a check shows no polynomial.
* frobenius: the degrees of the irreducible factors of the polynomial modulo each prime p that does not divide the
  discriminant or the leading coefficient are the cycle lengths of the Frobenius element of p (Dedekind); the pattern
  must be a cycle shape of an element of G, and the proportions are compared with the group's (Chebotarev: a
  statistical statement, a measurement, never a proof).
* radicals: for a solvable group, the tower from the composition series with the Lagrange resolvents of each step, and
  for degrees 2, 3 and 4 an explicit formula for each root, built from exact integers recovered from the numbered
  roots and verified at 60 and 120 digits. For a solvable quintic only the tower and the numerical resolvents are
  shown; for A_5 and S_5 an explanation (the composition factor A_5 is simple and not abelian).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache

import mpmath
import sympy as sp
from sympy.combinatorics import Permutation, PermutationGroup

from .galois import (
    MAX_PRECISION,
    ROUND_TOL,
    Correspondence,
    FixedFieldRow,
    Frobenius,
    FrobeniusPrime,
    FrobeniusShape,
    GaloisReport,
    Monomial,
    Perm,
    RadicalDefinition,
    Radicals,
    RadicalStep,
    RootFormula,
    TowerLagrange,
    TowerStep,
    _act,
    _closure,
    _compose,
    _even,
    _fmt,
    _generators,
    _inverse,
    _Numerics,
    _subgroup,
    _value,
    cycle_shape,
    cycle_text,
    shape_of_lengths,
)
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status

MAX_MINPOLY_INDEX = 24  # the largest [G:H] whose minimal polynomial is computed
MAX_FACTORED_DEGREE = (
    12  # irreducibility is factored with SymPy up to this degree, argued from the orbit above
)
MAX_ROWS = 20
MAX_CANDIDATES = 6
MAX_SCANNED = 4000
MAX_TERMS_SHOWN = 24
PRIME_COUNT = 300
MAX_PRIME = 20000
FIRST_PRIMES_SHOWN = 12


# ------------------------------------------------------------------------------------------ thetas


Terms = tuple[tuple[Monomial, int], ...]  # (monomial exponents, integer coefficient), sorted

# weights of the fallback candidates sum_i w_i x_i^p, tried when no monomial orbit sum separates the conjugates
WEIGHTS = (
    (1, 2, 3, 4, 5),
    (1, 2, 4, 8, 16),
    (1, 3, 9, 27, 81),
    (2, 3, 5, 7, 11),
    (1, 2, 3, 5, 8),
    (3, 1, 4, 1, 5),
    (1, 4, 2, 7, 3),
    (5, 2, 1, 3, 7),
)


def _terms_latex(terms: Terms) -> str | None:
    if len(terms) > MAX_TERMS_SHOWN:
        return None
    out = []
    for e, c in sorted(terms, reverse=True):
        factors = []
        for i, k in enumerate(e):
            if k == 1:
                factors.append(f"r_{{{i + 1}}}")
            elif k > 1:
                factors.append(f"r_{{{i + 1}}}^{{{k}}}")
        body = " ".join(factors) if factors else "1"
        if c == 1:
            out.append(("+", body))
        elif c == -1:
            out.append(("-", body))
        else:
            out.append(("+" if c > 0 else "-", f"{abs(c)} {body}"))
    text = ""
    for k, (sign, body) in enumerate(out):
        text += (("" if sign == "+" else "-") if k == 0 else f" {sign} ") + body
    return text


@dataclass(frozen=True)
class Theta:
    """A homogeneous polynomial in the roots: a sum of weighted monomials, the discriminant root, or 1."""

    kind: str  # poly | delta | rational
    n: int
    terms: Terms = ()
    sign: int = 1

    def act(self, s: Perm) -> Theta:
        if self.kind == "delta":
            return replace(self, sign=self.sign * (1 if _even(s) else -1))
        if self.kind == "rational":
            return self
        return Theta("poly", self.n, tuple(sorted((_act(s, m), c) for m, c in self.terms)))

    def degree(self) -> int:
        if self.kind == "delta":
            return self.n * (self.n - 1) // 2
        if self.kind == "rational":
            return 0
        return sum(self.terms[0][0])

    def value(self, roots: list[mpmath.mpc]) -> mpmath.mpc:
        if self.kind == "rational":
            return mpmath.mpc(1)
        if self.kind == "delta":
            out = mpmath.mpc(self.sign)
            for i, j in itertools.combinations(range(self.n), 2):
                out *= roots[i] - roots[j]
            return out
        return sum((c * _value([m], roots) for m, c in self.terms), mpmath.mpc(0))

    def latex(self) -> str | None:
        if self.kind == "delta":
            body = " ".join(
                f"(r_{{{i + 1}}} - r_{{{j + 1}}})"
                for i, j in itertools.combinations(range(self.n), 2)
            )
            return body if self.sign == 1 else "-" + body
        if self.kind == "rational":
            return None
        return _terms_latex(self.terms)

    def count(self) -> int:
        return len(self.terms) if self.kind == "poly" else 0


def _orbit_sum(base: dict[Monomial, int], sub: frozenset[Perm]) -> Terms:
    acc: dict[Monomial, int] = {}
    for h in sub:
        for m, c in base.items():
            image = _act(h, m)
            acc[image] = acc.get(image, 0) + c
    return tuple(sorted((m, c) for m, c in acc.items() if c))


def _stabilised_only_by(terms: Terms, ambient: frozenset[Perm], sub: frozenset[Perm]) -> bool:
    ref = dict(terms)
    for g in ambient:
        if g in sub:
            continue
        if all(ref.get(_act(g, m)) == c for m, c in terms):
            return False
    return True


def find_thetas(ambient: frozenset[Perm], sub: frozenset[Perm], n: int) -> Iterator[Theta]:
    """Candidates theta whose stabiliser in `ambient` is exactly `sub`: the discriminant root when `sub` is the
    even part of `ambient`, then orbit sums of monomials by increasing degree, then orbit sums of weighted
    power sums sum_i w_i x_i^p (a monomial takes only a few values at roots such as 2^(1/4) i^k)."""
    if sub == ambient:
        yield Theta("rational", n)
        return
    evens = frozenset(a for a in ambient if _even(a))
    if evens != ambient and sub == evens:
        yield Theta("delta", n)
    candidates = sorted(itertools.product(range(n), repeat=n), key=lambda e: (sum(e), e))
    for e in candidates:
        if len(set(e)) == 1:
            continue
        terms = _orbit_sum({e: 1}, sub)
        terms = tuple((m, 1) for m, _ in terms)
        if _stabilised_only_by(terms, ambient, sub):
            yield Theta("poly", n, terms)
    for p in (1, 2, 3):
        for w in WEIGHTS:
            if n > len(w):
                continue
            base = {tuple(p if j == i else 0 for j in range(n)): w[i] for i in range(n)}
            terms = _orbit_sum(base, sub)
            if terms and _stabilised_only_by(terms, ambient, sub):
                yield Theta("poly", n, terms)
    for degree in (2, 3, 4):
        monomials = [
            tuple(c.count(i) for i in range(n))
            for c in itertools.combinations_with_replacement(range(n), degree)
        ]
        for seed in (1, 2, 3):
            base = {m: (seed * 7919 + k * 104729) % 9 + 1 for k, m in enumerate(monomials)}
            terms = _orbit_sum(base, sub)
            if terms and _stabilised_only_by(terms, ambient, sub):
                yield Theta("poly", n, terms)


def coset_representatives(ambient: frozenset[Perm], sub: frozenset[Perm]) -> list[Perm]:
    seen: set[frozenset[Perm]] = set()
    reps: list[Perm] = []
    for s in sorted(ambient):
        coset = frozenset(_compose(s, h) for h in sub)
        if coset not in seen:
            seen.add(coset)
            reps.append(s)
    return reps


# --------------------------------------------------------------------------------- integer polynomials


def _integer_poly(
    compute: Callable[[int], list[mpmath.mpc]], d: int, size_digits: float
) -> list[int] | None:
    """prod (X - v_k) with integer coefficients recovered at two precisions; None unless both agree on integers
    within ROUND_TOL. `compute(dps)` gives the d values at that precision."""
    dps1 = int(d * (size_digits + 0.4)) + 40
    if dps1 > MAX_PRECISION:
        return None
    results: list[list[int]] = []
    for dps in (dps1, dps1 + 60):
        with mpmath.workdps(dps):
            vals = compute(dps)
            poly = [mpmath.mpc(1)]
            for v in vals:
                poly = [
                    p - v * q
                    for p, q in zip([*poly, mpmath.mpc(0)], [mpmath.mpc(0), *poly], strict=True)
                ]
            ints = []
            for c in poly:
                k = int(mpmath.nint(c.real))
                if abs(c - k) > ROUND_TOL:
                    return None
                ints.append(k)
            results.append(ints)
    return results[0] if results[0] == results[1] else None


def check_minimal_polynomial(
    ints: list[int], values: list[mpmath.mpc], index: int, dps: int
) -> tuple[bool, str, str]:
    """(ok, reason, how irreducibility was decided). `values` are the conjugates of theta at `dps` digits."""
    if len(ints) - 1 != index:
        return False, "the degree is not the index", "not_run"
    with mpmath.workdps(dps):
        for v in values:
            terms = [abs(c) * abs(v) ** (len(ints) - 1 - k) for k, c in enumerate(ints)]
            scale = sum(terms, mpmath.mpf(0))
            residual = abs(mpmath.polyval([mpmath.mpf(c) for c in ints], v))
            if residual > scale * mpmath.mpf(10) ** -(dps - 20):
                return False, "the polynomial does not vanish at a conjugate of theta", "not_run"
    X = sp.Symbol("X")
    poly = sp.Poly(ints, X)
    if sp.degree(sp.gcd(poly, poly.diff(X)), X) > 0:
        return (
            False,
            "the polynomial has a repeated root: the conjugates of theta are not distinct",
            "not_run",
        )
    if index <= MAX_FACTORED_DEGREE:
        _, factors = poly.factor_list()
        if not (len(factors) == 1 and factors[0][1] == 1):
            return False, "the polynomial is reducible over Q", "factored"
        return True, "", "factored"
    return True, "", "orbit"


def _unscaled_latex(ints: list[int], a: int, degree: int) -> str:
    """The polynomial of theta in the unscaled roots r = y / a (theta_r = theta_y / a^degree)."""
    X = sp.Symbol("X")
    coeffs = [sp.Rational(c, a ** (degree * k)) for k, c in enumerate(ints)]
    return to_latex(sp.Poly(coeffs, X).as_expr())


@dataclass
class MinimalPolynomial:
    ints: list[int]
    values: list[mpmath.mpc]  # conjugates of theta_y at `dps`
    dps: int
    theta_value: mpmath.mpc  # theta_y at the roots


def minimal_polynomial_of(
    theta: Theta, ambient: frozenset[Perm], sub: frozenset[Perm], num: _Numerics
) -> MinimalPolynomial | None:
    reps = coset_representatives(ambient, sub)
    thetas = [theta.act(s) for s in reps]
    roots30 = num.roots(30)
    m = max(abs(t.value(roots30)) for t in thetas)
    size = math.log10(float(m) + 1)
    d = len(reps)

    def compute(dps: int) -> list[mpmath.mpc]:
        ys = num.roots(dps)
        return [t.value(ys) for t in thetas]

    ints = _integer_poly(compute, d, size)
    if ints is None:
        return None
    dps = int(d * (size + 0.4)) + 100
    ys = num.roots(dps)
    with mpmath.workdps(dps):
        return MinimalPolynomial(ints, [t.value(ys) for t in thetas], dps, theta.value(ys))


# ------------------------------------------------------------------------------------ subgroup lattice


@cache
def all_subgroups(group: frozenset[Perm], n: int) -> tuple[frozenset[Perm], ...]:
    """Every subgroup of `group`: the cyclic ones, then joins with cyclic subgroups until nothing new appears."""
    cyclic = {_closure([g], n) for g in group}
    subs: set[frozenset[Perm]] = set(cyclic)
    gens = {s: _generators(s, n) for s in subs}
    frontier = list(subs)
    while frontier:
        new: list[frozenset[Perm]] = []
        for h in frontier:
            for c in cyclic:
                if c <= h:
                    continue
                k = _closure([*gens[h], *gens[c]], n)
                if k not in subs:
                    subs.add(k)
                    gens[k] = _generators(k, n)
                    new.append(k)
        frontier = new
    return tuple(sorted(subs, key=lambda s: (len(s), sorted(s))))


def _conjugacy_classes(
    group: frozenset[Perm], subs: tuple[frozenset[Perm], ...]
) -> list[list[frozenset[Perm]]]:
    remaining = set(subs)
    classes: list[list[frozenset[Perm]]] = []
    for h in subs:
        if h not in remaining:
            continue
        klass = {frozenset(_compose(g, _compose(x, _inverse(g))) for x in h) for g in group}
        remaining -= klass
        classes.append(sorted(klass, key=lambda s: sorted(s)))
    return classes


def _covers(subs: tuple[frozenset[Perm], ...]) -> list[tuple[frozenset[Perm], frozenset[Perm]]]:
    """(big, small) for every subgroup `small` that is maximal in `big`."""
    out = []
    for big in subs:
        below = [s for s in subs if len(s) < len(big) and s < big]
        for s in below:
            if not any(s < c for c in below if len(c) > len(s)):
                out.append((big, s))
    return out


def correspondence_view(group: frozenset[Perm], n: int, num: _Numerics, a: int) -> Correspondence:
    subs = all_subgroups(group, n)
    classes = _conjugacy_classes(group, subs)
    by_conj = len(subs) > MAX_ROWS
    size = {mem: len(k) for k in classes for mem in k}
    shown = [(k[0], len(k), k) for k in classes] if by_conj else [(s, size[s], [s]) for s in subs]
    shown.sort(key=lambda t: (-len(t[0]), sorted(t[0])))
    ids: dict[frozenset[Perm], int] = {}
    for i, (_rep, _, members) in enumerate(shown, start=1):
        for mem in members:
            ids[mem] = i
    rows = [_fixed_field_row(i, rep, k, group, n, num, a) for i, (rep, k, _) in enumerate(shown, 1)]
    edges = sorted(
        {(ids[big], ids[small]) for big, small in _covers(subs) if ids[big] != ids[small]}
    )
    notes = [
        "Each row is a subgroup H of G and its fixed field K^H, the field of numbers that every element of H leaves "
        "alone. Bigger H gives a smaller field: [K^H : Q] = [G : H], and H is normal in G exactly when K^H is "
        "Galois over Q."
    ]
    if by_conj:
        notes.append(
            "Subgroups conjugate in G are listed once (the column 'conjugates' counts them); their fixed fields "
            "are conjugate fields with the same minimal polynomial."
        )
    return Correspondence(
        total_subgroups=len(subs),
        up_to_conjugacy=by_conj,
        rows=rows,
        edges=[[x, y] for x, y in edges],
        notes=notes,
    )


def _separates(theta: Theta, reps: list[Perm], roots: list[mpmath.mpc]) -> bool:
    """The conjugates of theta take pairwise distinct values at the roots (30 digits)."""
    with mpmath.workdps(30):
        vals = [theta.act(s).value(roots) for s in reps]
        scale = max(1, max(abs(v) for v in vals))
        return all(
            abs(u - v) > mpmath.mpf(10) ** -12 * scale for u, v in itertools.combinations(vals, 2)
        )


def _fixed_field_row(
    rid: int,
    sub: frozenset[Perm],
    conjugates: int,
    group: frozenset[Perm],
    n: int,
    num: _Numerics,
    a: int,
) -> FixedFieldRow:
    index = len(group) // len(sub)
    normal = conjugates == 1
    row = FixedFieldRow(
        id=rid,
        subgroup=_subgroup(sub, n),
        index=index,
        conjugates=conjugates,
        normal=normal,
        fixed_field_galois=normal,
        quotient_order=index if normal else None,
    )
    if sub == group:
        row.primitive_kind = "rational"
        row.primitive_value = "1"
        row.reason = "the fixed field of G is Q itself"
        return row
    roots60 = num.roots(60)
    failure = "no candidate passed every check"
    heavy = 0
    shown = False
    reps = coset_representatives(group, sub)
    for scanned, theta in enumerate(find_thetas(group, sub, n)):
        if not shown:
            row.primitive_kind = "discriminant_root" if theta.kind == "delta" else "orbit_sum"
            row.primitive_latex = theta.latex()
            row.primitive_terms = theta.count()
            with mpmath.workdps(60):
                row.primitive_value = _fmt(theta.value([r / a for r in roots60]) / 1)
            shown = True
        if index > MAX_MINPOLY_INDEX:
            row.status = "not_computed"
            row.reason = (
                f"the minimal polynomial has degree {index}, above the limit of {MAX_MINPOLY_INDEX}; "
                "theta is shown with its value"
            )
            return row
        if scanned > MAX_SCANNED or heavy >= MAX_CANDIDATES:
            break
        if not _separates(theta, reps, roots60):
            failure = "no candidate took distinct values on the conjugates"
            continue
        heavy += 1
        mp = minimal_polynomial_of(theta, group, sub, num)
        if mp is None:
            failure = "the coefficients did not round to the same integers at two precisions"
            continue
        ok, why, how = check_minimal_polynomial(mp.ints, mp.values, index, mp.dps)
        if not ok:
            failure = why
            continue
        row.primitive_kind = "discriminant_root" if theta.kind == "delta" else "orbit_sum"
        row.primitive_latex = theta.latex()
        row.primitive_terms = theta.count()
        with mpmath.workdps(60):
            row.primitive_value = _fmt(mp.theta_value / mpmath.mpf(a) ** theta.degree())
        row.minimal_polynomial_latex = _unscaled_latex(mp.ints, a, theta.degree())
        row.minimal_polynomial_degree = index
        row.irreducible_check = how
        row.status = "verified"
        if how == "orbit":
            row.reason = (
                "irreducibility follows from G acting transitively on the conjugates of theta (not factored "
                "separately: the degree is above " + str(MAX_FACTORED_DEGREE) + ")"
            )
        return row
    row.status = "not_verified"
    row.reason = failure + "; no polynomial is shown"
    return row


# --------------------------------------------------------------------------------------- Frobenius


def frobenius_view(prim: sp.Poly, group: frozenset[Perm], n: int) -> Frobenius:
    """Factor `prim` (integer coefficients, squarefree) modulo primes and compare with the cycle shapes of G."""
    x = prim.gen
    lc = int(prim.LC())
    disc = int(prim.discriminant())
    group_shapes = Counter(cycle_shape(g) for g in group)
    seen: Counter[str] = Counter()
    first: list[FrobeniusPrime] = []
    ramified: list[int] = []
    used = 0
    last = 0
    p = 1
    while used < PRIME_COUNT and p < MAX_PRIME:
        p = int(sp.nextprime(p))
        if disc % p == 0 or lc % p == 0:
            ramified.append(p)
            continue
        _, factors = sp.Poly(prim.as_expr(), x, modulus=p).factor_list()
        degrees = sorted((f.degree() for f, mult in factors for _ in range(mult)), reverse=True)
        shape = shape_of_lengths([d for d in degrees if d > 1])
        seen[shape] += 1
        used += 1
        last = p
        if len(first) < FIRST_PRIMES_SHOWN:
            text = " * ".join(
                f"({str(f.as_expr()).replace('**', '^')})" + (f"^{m}" if m > 1 else "")
                for f, m in factors
            )
            first.append(FrobeniusPrime(prime=p, degrees=degrees, shape=shape, factorization=text))
    order = len(group)
    shapes = []
    deviation = 0.0
    for shape in sorted(set(seen) | set(group_shapes), key=lambda s: (-group_shapes.get(s, 0), s)):
        obs = seen[shape] / used if used else 0.0
        grp = group_shapes.get(shape, 0) / order
        deviation = max(deviation, abs(obs - grp))
        shapes.append(
            FrobeniusShape(
                shape=shape,
                count=seen[shape],
                observed_fraction=round(obs, 4),
                group_fraction=round(grp, 4),
                in_group=shape in group_shapes,
            )
        )
    outside = [s for s in seen if s not in group_shapes]
    out = Frobenius(
        status="not_verified" if outside else "ok",
        primes_used=used,
        last_prime=last,
        shapes=shapes,
        first_primes=first,
        ramified=ramified,
        max_deviation=round(deviation, 4),
        shapes_outside_group=outside,
    )
    out.message = (
        "A factorisation pattern appeared that no element of the group has (Dedekind): the group cannot be right."
        if outside
        else f"Every pattern over {used} primes is the cycle shape of an element of the group. The proportions are "
        "compared with the group's; that agreement is statistical (Chebotarev), a measurement and not a proof."
    )
    return out


# ------------------------------------------------------------------------------------------ radicals


class _NotRecovered(Exception):
    """An integer that must exist was not recovered at both precisions: nothing is shown."""


@dataclass
class Stage:
    name: str  # LaTeX name of the quantity
    sym: sp.Symbol
    expr: sp.Expr  # in terms of earlier stage symbols


@dataclass
class Build:
    stages: list[Stage] = field(default_factory=list)
    steps: list[RadicalStep] = field(default_factory=list)
    _omega: sp.Symbol | None = None

    def add(self, name: str, expr: sp.Expr) -> sp.Symbol:
        sym = sp.Symbol(f"q{len(self.stages)}")
        self.stages.append(Stage(name, sym, expr))
        return sym

    def omega(self) -> sp.Symbol:
        if self._omega is None:
            self._omega = self.add("\\omega", (-1 + sp.sqrt(-3)) / 2)
            self.steps.append(
                RadicalStep(
                    kind="root_of_unity",
                    prime=3,
                    factor="cyclotomic: not a composition factor of G",
                    adjoin_latex="\\omega = \\frac{-1 + \\sqrt{-3}}{2}",
                    power_latex="\\omega^3 = 1",
                )
            )
        return self._omega


def _mp(v: sp.Expr) -> mpmath.mpc:
    re_, im_ = v.as_real_imag()
    return mpmath.mpc(mpmath.mpf(sp.Float(re_)._mpf_), mpmath.mpf(sp.Float(im_)._mpf_))


def expand_stages(expr: sp.Expr, stages: list[Stage]) -> sp.Expr:
    for st in reversed(stages):
        expr = expr.xreplace({st.sym: st.expr})
    return expr


def _snap(v: sp.Expr, dps: int) -> sp.Expr:
    """A value whose imaginary (real) part is rounding noise relative to the other is real (imaginary): a square
    root of a negative number that is only numerically complex would otherwise land on the wrong side of the cut."""
    re_, im_ = v.as_real_imag()
    size = max(abs(re_), abs(im_), sp.Integer(1))
    tol = sp.Float(10) ** (-dps)
    if abs(im_) < tol * size:
        return re_
    if abs(re_) < tol * size:
        return sp.I * im_
    return v


def _eval(expr: sp.Expr, stages: list[Stage], dps: int) -> mpmath.mpc:
    """`expr` evaluated at `dps` digits with every stage symbol given its numerical value, stage by stage: the
    expression tree is evaluated as written (principal branches), never rebuilt, so SymPy cannot combine
    radicals of numbers in a way that changes a branch."""
    with mpmath.workdps(dps + 10):
        env: dict[sp.Symbol, sp.Expr] = {}
        for st in stages:
            env[st.sym] = _snap(sp.N(st.expr.evalf(dps + 10, subs=env), dps + 10), dps)
        return _mp(sp.N(expr.evalf(dps + 10, subs=env), dps + 10))


def _int_of(z: mpmath.mpc, tol: mpmath.mpf | None = None) -> int | None:
    k = int(mpmath.nint(z.real))
    return k if abs(z - k) < (tol if tol is not None else mpmath.mpf(10) ** -30) else None


def _pick(target: mpmath.mpc, options: list[sp.Expr], stages: list[Stage], dps: int) -> int:
    return min(range(len(options)), key=lambda i: abs(_eval(options[i], stages, dps) - target))


def _omega_power(m: int) -> str:
    """`\\omega^{m}` as written in a resolvent step (nothing for m = 0, `\\omega` for m = 1)."""
    return "" if m == 0 else "\\omega " if m == 1 else f"\\omega^{{{m}}} "


def _sub(base: str, tag: str) -> str:
    return f"{base}_{{{tag}}}" if tag else base


def _quadratic(
    build: Build, values: dict[int, list[mpmath.mpc]], names: list[str], tag: str
) -> list[sp.Expr]:
    """Two numbers that are the roots of z^2 - m z + nn with integers: (m +- sqrt(d)) / 2."""
    lo, hi = sorted(values)
    found: list[tuple[int | None, int | None]] = []
    for dps in (lo, hi):
        v = values[dps]
        found.append((_int_of(v[0] + v[1]), _int_of(v[0] * v[1])))
    m, nn = found[0]
    if found[0] != found[1] or m is None or nn is None:
        raise _NotRecovered("the quadratic's coefficients are not integers")
    d = m * m - 4 * nn
    v = values[hi]
    root = build.add(_sub("\\delta", tag), sp.sqrt(sp.Integer(d)))
    build.steps.append(
        RadicalStep(
            kind="sqrt",
            prime=2,
            factor="C_2",
            adjoin_latex=f"{_sub('\\delta', tag)} = {to_latex(sp.sqrt(sp.Integer(d)))}",
            resolvent_latex=f"\\ell = {names[0]} - {names[1]}",
            power_latex=f"\\ell^2 = ({names[0]} - {names[1]})^2 = {d}",
            resolvent_value=_fmt_exactish(v[0] - v[1], 20),
            power_value=str(d),
        )
    )
    out = []
    for val in v:
        options = [(m + root) / 2, (m - root) / 2]
        out.append(options[_pick(val, options, build.stages, hi)])
    return out


def _cubic(
    build: Build, t: dict[int, list[mpmath.mpc]], names: list[str], tag: str
) -> list[sp.Expr]:
    """Cardano by Lagrange resolvents for the numbered roots of a monic irreducible integer cubic.

    With omega a primitive cube root of unity, l = t_1 + omega t_2 + omega^2 t_3 and l' = t_1 + omega^2 t_2 +
    omega t_3 have l^3 + l'^3 = S (an integer) and l^3 - l'^3 = k sqrt(-3 D) (k an integer, D the discriminant),
    both recovered by rounding at two precisions; l l' = e_1^2 - 3 e_2."""
    lo, hi = sorted(t)
    data: dict[int, tuple[int, int, int, int, int, mpmath.mpc, mpmath.mpc]] = {}
    for dps in (lo, hi):
        with mpmath.workdps(dps):
            r = t[dps]
            tol = mpmath.mpf(10) ** -(dps // 2)
            e1 = _int_of(r[0] + r[1] + r[2], tol)
            e2 = _int_of(r[0] * r[1] + r[0] * r[2] + r[1] * r[2], tol)
            disc = (r[0] - r[1]) * (r[0] - r[2]) * (r[1] - r[2])
            big_d = _int_of(disc * disc, tol)
            om = (-1 + mpmath.sqrt(mpmath.mpc(-3))) / 2
            l1 = r[0] + om * r[1] + om**2 * r[2]
            l2 = r[0] + om**2 * r[1] + om * r[2]
            big_s = _int_of(l1**3 + l2**3, tol)
            kk = None
            if big_d is not None and big_d != 0:
                kk = _int_of((l1**3 - l2**3) / mpmath.sqrt(mpmath.mpc(-3 * big_d)), tol)
            if e1 is None or e2 is None or big_d is None or big_s is None or kk is None:
                raise _NotRecovered("an integer of the Lagrange resolvent was not recovered")
            data[dps] = (e1, e2, big_d, big_s, kk, l1, l2)
    if data[lo][:5] != data[hi][:5]:
        raise _NotRecovered("the two precisions disagree")
    e1, e2, big_d, big_s, kk, l1, l2 = data[hi]
    r_hi = t[hi]
    om = build.omega()
    sq = sp.sqrt(sp.Integer(-3 * big_d))
    a1 = sp.Rational(big_s, 2) + sp.Rational(kk, 2) * sq
    a2 = sp.Rational(big_s, 2) - sp.Rational(kk, 2) * sq
    # A new square root is needed only if sqrt(D) is outside Q(omega) = Q(sqrt(-3)): that is, neither D nor -3D is
    # a rational square. (For x^3 - 2, D = -108 and -3D = 324 = 18^2: omega already gives sqrt(D) = 6 sqrt(-3).)
    if not sp.sqrt(sp.Integer(big_d)).is_rational and not sq.is_rational:
        # The same resolvent the tower lists for this C_2 step: l_1 = theta - sigma(theta) = 2 theta, l_1^2 = 4D.
        with mpmath.workdps(60):
            ell2 = 2 * (r_hi[0] - r_hi[1]) * (r_hi[0] - r_hi[2]) * (r_hi[1] - r_hi[2])
        build.steps.append(
            RadicalStep(
                kind="sqrt",
                prime=2,
                factor="C_2",
                adjoin_latex=f"\\sqrt{{{4 * big_d}}} = {to_latex(sp.sqrt(sp.Integer(4 * big_d)))}",
                resolvent_latex="\\ell = 2 ("
                + names[0]
                + " - "
                + names[1]
                + ")("
                + names[0]
                + " - "
                + names[2]
                + ")("
                + names[1]
                + " - "
                + names[2]
                + ")",
                power_latex=f"\\ell^2 = {4 * big_d}",
                resolvent_value=_fmt_exactish(ell2, 20),
                power_value=str(4 * big_d),
            )
        )
    first = abs(l1) ** 3 >= abs(l2) ** 3
    radicand, ell_value = (a1, l1) if first else (a2, l2)
    cube = sp.Pow(radicand, sp.Rational(1, 3))
    options = [cube, om * cube, om**2 * cube]
    branch = _pick(ell_value, options, build.stages, hi)  # m: the exponent of omega
    chosen = options[branch]
    ell_name = _sub("\\ell", tag)
    ell = build.add(ell_name, chosen)
    ellp = build.add(_sub("\\ell'", tag) if tag else "\\ell'", sp.Integer(e1 * e1 - 3 * e2) / ell)
    resolvent = (
        f"{names[0]} + \\omega {names[1]} + \\omega^2 {names[2]}"
        if first
        else f"{names[0]} + \\omega^2 {names[1]} + \\omega {names[2]}"
    )
    build.steps.append(
        RadicalStep(
            kind="cuberoot",
            prime=3,
            factor="C_3",
            adjoin_latex=f"{ell_name} = {_omega_power(branch)}\\sqrt[3]{{{to_latex(radicand)}}}",
            branch_power=branch,
            resolvent_latex=f"{ell_name} = {resolvent}",
            power_latex=f"{ell_name}^3 = {to_latex(radicand)}",
            resolvent_value=_fmt_exactish(ell_value, 20),
            power_value=_fmt_exactish(ell_value**3, 20),
        )
    )
    lower, upper = (ell, ellp) if first else (ellp, ell)  # l and l'
    es = sp.Integer(e1)
    return [
        (es + lower + upper) / 3,
        (es + om**2 * lower + om * upper) / 3,
        (es + om * lower + om**2 * upper) / 3,
    ]


def _quartic(
    build: Build, y: dict[int, list[mpmath.mpc]], coeffs: tuple[int, ...], label: str = "y"
) -> list[sp.Expr]:
    """The four roots from the cubic resolvent (theta_1 = y_1 y_2 + y_3 y_4, ...) and the three numbers
    q_1 = (y_1 + y_2) - (y_3 + y_4), q_2 = (y_1 + y_3) - (y_2 + y_4), q_3 = (y_1 + y_4) - (y_2 + y_3), with
    q_i^2 = e_1^2 - 4 e_2 + 4 theta_i and y_k = (e_1 +- q_1 +- q_2 +- q_3) / 4."""
    lo, hi = sorted(y)
    e1, e2, e3, e4 = -coeffs[1], coeffs[2], -coeffs[3], coeffs[4]
    theta_vals: dict[int, list[mpmath.mpc]] = {}
    q_vals: dict[int, list[mpmath.mpc]] = {}
    for dps in (lo, hi):
        r = y[dps]
        theta_vals[dps] = [
            r[0] * r[1] + r[2] * r[3],
            r[0] * r[2] + r[1] * r[3],
            r[0] * r[3] + r[1] * r[2],
        ]
        q_vals[dps] = [
            (r[0] + r[1]) - (r[2] + r[3]),
            (r[0] + r[2]) - (r[1] + r[3]),
            (r[0] + r[3]) - (r[1] + r[2]),
        ]
    z = sp.Symbol("z")
    resolvent = sp.Poly(
        z**3 - e2 * z**2 + (e1 * e3 - 4 * e4) * z - (e1**2 * e4 - 4 * e2 * e4 + e3**2), z
    )
    rational: dict[int, int] = {}
    for i, th in enumerate(theta_vals[hi]):
        k = _int_of(th)
        if k is not None and resolvent.eval(k) == 0:
            rational[i] = k
    names = [f"\\theta_{{{i + 1}}}" for i in range(3)]
    theta_expr: list[sp.Expr] = [sp.Integer(0)] * 3
    for i, k in rational.items():
        theta_expr[i] = sp.Integer(k)
    rest = [i for i in range(3) if i not in rational]
    if len(rational) == 1:
        got = _quadratic(
            build,
            {d: [theta_vals[d][i] for i in rest] for d in (lo, hi)},
            [names[i] for i in rest],
            "\\theta",
        )
        for i, e in zip(rest, got, strict=True):
            theta_expr[i] = e
    elif not rational:
        got = _cubic(build, theta_vals, names, "\\theta")
        theta_expr = list(got)
    elif len(rational) != 3:
        raise _NotRecovered("the cubic resolvent has two rational roots but is not split")
    theta_sym = [
        build.add(names[i], theta_expr[i])
        if not isinstance(theta_expr[i], sp.Integer)
        else theta_expr[i]
        for i in range(3)
    ]
    q_exprs: list[sp.Expr] = []
    q_zero = [False] * 3
    for i in range(3):
        big_e = sp.Integer(e1 * e1 - 4 * e2) + 4 * theta_sym[i]
        if isinstance(big_e, sp.Integer) and big_e == 0:
            q_zero[i] = True
            q_exprs.append(sp.Integer(0))
            continue
        # the third q is P / (q_1 q_2) when none vanishes: P = q_1 q_2 q_3 is an integer
        q_exprs.append(big_e)
    p_int = None
    if not any(q_zero):
        p_int = _int_of(q_vals[hi][0] * q_vals[hi][1] * q_vals[hi][2])
        if p_int is None or _int_of(q_vals[lo][0] * q_vals[lo][1] * q_vals[lo][2]) != p_int:
            raise _NotRecovered("q_1 q_2 q_3 is not an integer")
    q_sym: list[sp.Expr] = []
    for i in range(3):
        if q_zero[i]:
            q_sym.append(sp.Integer(0))
            continue
        if p_int is not None and i == 2:
            q_sym.append(build.add("q_{3}", sp.Integer(p_int) / (q_sym[0] * q_sym[1])))
            continue
        big_e = q_exprs[i]
        options = [sp.sqrt(big_e), -sp.sqrt(big_e)]
        target = q_vals[hi][i]
        choice = options[_pick(target, options, build.stages, hi)]
        sym = build.add(f"q_{{{i + 1}}}", choice)
        build.steps.append(
            RadicalStep(
                kind="sqrt",
                prime=2,
                factor="C_2",
                adjoin_latex=f"q_{{{i + 1}}} = \\pm\\sqrt{{{to_latex(big_e)}}}",
                resolvent_latex=f"q_{{{i + 1}}} = "
                + [
                    f"({label}_1 + {label}_2) - ({label}_3 + {label}_4)",
                    f"({label}_1 + {label}_3) - ({label}_2 + {label}_4)",
                    f"({label}_1 + {label}_4) - ({label}_2 + {label}_3)",
                ][i],
                power_latex=f"q_{{{i + 1}}}^2 = {to_latex(sp.Integer(e1 * e1 - 4 * e2))} + 4\\theta_{{{i + 1}}}",
                resolvent_value=_fmt(target, 20),
                power_value=_fmt(target**2, 20),
            )
        )
        q_sym.append(sym)
    e1s = sp.Integer(e1)
    q1, q2, q3 = q_sym
    return [
        (e1s + q1 + q2 + q3) / 4,
        (e1s + q1 - q2 - q3) / 4,
        (e1s - q1 + q2 - q3) / 4,
        (e1s - q1 - q2 + q3) / 4,
    ]


def verify_formulas(
    build: Build, exprs: list[sp.Expr], num: _Numerics, a: int, digits: tuple[int, ...] = (60, 120)
) -> bool:
    """Every formula, with all its stages written out, equals the numbered root at each precision."""
    for dps in digits:
        roots = num.roots(dps)
        for e, y in zip(exprs, roots, strict=True):
            value = _eval(e / a, build.stages, dps)
            with mpmath.workdps(dps):
                if abs(value - y / a) > mpmath.mpf(10) ** -(dps - 15) * max(1, abs(y / a)):
                    return False
    return True


def build_radicals(
    n: int, scaled: tuple[int, ...], num: _Numerics, label: str = "y"
) -> tuple[Build, list[sp.Expr]]:
    y = {60: num.roots(60), 120: num.roots(120)}
    build = Build()
    with mpmath.workdps(130):
        if n == 2:
            exprs = _quadratic(build, y, [f"{label}_1", f"{label}_2"], "")
        elif n == 3:
            exprs = _cubic(build, y, [f"{label}_1", f"{label}_2", f"{label}_3"], "")
        elif n == 4:
            exprs = _quartic(build, y, scaled, label)
        else:
            raise _NotRecovered("explicit formulas are built for degrees 2 to 4")
    return build, exprs


def _part(x: mpmath.mpf, digits: int) -> str:
    """A real number as an integer when it is one to working precision (never "0.0" or "54.0"), else rounded."""
    k = int(mpmath.nint(x))
    if abs(x - k) < mpmath.mpf(10) ** -(digits + 5) * max(1, abs(x)):
        return str(k)
    return str(mpmath.nstr(x, digits))


def _fmt_exactish(z: mpmath.mpc, digits: int = 30) -> str:
    """Like `_fmt`, but a part that is an integer is written as one: a resolvent that is exactly 0 or 54 is not "0.0"."""
    re_, im = z.real, z.imag
    tiny = mpmath.mpf(10) ** -(digits + 5) * max(1, abs(re_), abs(im))
    if abs(im) < tiny:
        return _part(re_, digits)
    if abs(re_) < tiny:
        return f"{'-' if im < 0 else ''}{_part(abs(im), digits)} i"
    return f"{_part(re_, digits)} {'-' if im < 0 else '+'} {_part(abs(im), digits)} i"


def radical_name(p: int) -> str:
    """ "square root", "cube root", "5th root", "11th root" for the radical of order p."""
    if p == 2:
        return "square root"
    if p == 3:
        return "cube root"
    suffix = "th" if 10 <= p % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")
    return f"{p}{suffix} root"


def _tower(group: frozenset[Perm], n: int, num: _Numerics, a: int) -> list[TowerStep]:
    pg = PermutationGroup([Permutation(list(g), size=n) for g in sorted(group)])
    from .galois import _elements_of

    chain = [_elements_of(s, n) for s in pg.composition_series()]
    with mpmath.workdps(60):
        roots = [r / a for r in num.roots(60)]
    out: list[TowerStep] = []
    for big, small in itertools.pairwise(chain):
        p = len(big) // len(small)
        theta = next(find_thetas(big, small, n))
        sigma = next(g for g in sorted(big) if g not in small)
        step = TowerStep(
            factor=f"C_{p}",
            prime=p,
            group_before=_subgroup(big, n),
            group_after=_subgroup(small, n),
            field_degree_before=len(group) // len(big),
            field_degree_after=len(group) // len(small),
            primitive_latex=theta.latex(),
            generator=cycle_text(sigma),
            needs_root_of_unity=p >= 3,
            radical_name=radical_name(p),
        )
        index = len(group) // len(small)
        if index <= 12 and small != group:
            row = _fixed_field_row(0, small, 1, group, n, num, a)
            if row.status == "verified":
                step.field_polynomial_latex = row.minimal_polynomial_latex
        with mpmath.workdps(60):
            powers = [sigma]
            for _ in range(p - 1):
                powers.append(_compose(sigma, powers[-1]))
            conj = [theta.act(s).value(roots) for s in [tuple(range(n)), *powers[:-1]]]
            zeta = mpmath.expjpi(mpmath.mpf(2) / p)
            for k in range(1, p):
                ell = sum((zeta ** (j * k) * conj[j] for j in range(p)), mpmath.mpc(0))
                step.lagrange.append(
                    TowerLagrange(k=k, value=_fmt_exactish(ell), power=_fmt_exactish(ell**p))
                )
        out.append(step)
    return out


def radicals_view(
    group: frozenset[Perm], n: int, scaled: tuple[int, ...], num: _Numerics, a: int, solvable: bool
) -> Radicals:
    out = Radicals(
        solvable=solvable,
        branch_note="Square roots and cube roots are principal values (a cube root of a complex number has argument "
        "in (-pi/3, pi/3]); omega = (-1 + sqrt(-3)) / 2.",
    )
    if a != 1:
        out.scale_note = f"The formulas are for the scaled roots y_k = {a} r_k of a monic integer polynomial, and r_k = y_k / {a}."
    if not solvable:
        out.status = "ok"
        out.explicit = False
        out.explicit_reason = "the group is not solvable"
        out.explanation = (
            "This group is not solvable: its composition factors are not all cyclic of prime order. Solving by "
            "radicals would need a chain of fields, each obtained from the one before by adjoining one n-th root, and "
            "that chain would give a composition series with only cyclic factors. The factor A_5 is simple and not "
            "abelian, so it cannot be broken into such steps: the roots have no expression by radicals "
            "(Abel-Ruffini, Galois). When the group is S_5, the first step S_5 > A_5 is a square root of the "
            "discriminant, but the remaining A_5 is not."
        )
        out.message = (
            "No radical formula exists for this polynomial: the Galois group is not solvable."
        )
        return out
    out.tower = _tower(group, n, num, a)
    if n > 4:
        out.explicit = False
        out.explicit_reason = (
            "the explicit formula is not shown: recovering each Lagrange resolvent's fifth power exactly in the "
            "field built so far needs the fifth roots of unity and an exact search that is not run here; only the "
            "tower and the numerical resolvents are given"
        )
        out.message = (
            "The group is solvable: the tower is shown with the numerical Lagrange resolvents."
        )
        return out
    try:
        build, exprs = build_radicals(n, scaled, num, "r" if a == 1 else "y")
    except _NotRecovered as exc:
        out.status = "not_verified"
        out.explicit_reason = f"not shown: {exc}"
        out.message = "An exact value needed by the formula was not recovered; no formula is shown."
        return out
    if not verify_formulas(build, exprs, num, a):
        out.status = "not_verified"
        out.explicit_reason = (
            "not shown: a formula did not agree with its numbered root at 60 and 120 digits"
        )
        out.message = "A radical formula did not agree with the numbered root; no formula is shown."
        return out
    out.steps = build.steps
    out.definitions = [
        RadicalDefinition(name_latex=st.name, latex=to_latex(_named(st.expr, build.stages)))
        for st in build.stages
    ]
    for k, e in enumerate(exprs):
        formula = RootFormula(
            label=f"r_{{{k + 1}}}",
            latex=(f"r_{{{k + 1}}} = " if a == 1 else f"r_{{{k + 1}}} = \\frac{{1}}{{{a}}}\\left(")
            + to_latex(_named(e, build.stages))
            + ("" if a == 1 else "\\right)"),
            verified_digits=[60, 120],
        )
        full = expand_stages(e / a, build.stages)
        text = to_latex(full)
        with mpmath.workdps(80):
            target = num.roots(60)[k] / a
            shown = n <= 3 and len(text) <= 900 and _reads_back(text, target)
        if shown:
            formula.full_latex = f"r_{{{k + 1}}} = {text}"
        out.formulas.append(formula)
    out.explicit = True
    out.message = (
        "Each root is given by radicals built from integers recovered by rounding at two precisions; every formula "
        "equals its numbered root at 60 and 120 digits (checked numerically, not proved)."
    )
    return out


def _reads_back(latex: str, root: mpmath.mpc) -> bool:
    """The written-out formula, read back by the LaTeX parser, equals the root at 50 digits (SymPy may combine
    radicals of numbers when it rebuilds an expression, so a formula that does not read back is not shown)."""
    try:
        parsed = parse_latex(latex, None, Limits())
        with mpmath.workdps(60):
            value = _mp(sp.N(parsed, 60))
            return bool(abs(value - root) < mpmath.mpf(10) ** -45 * max(1, abs(root)))
    except Exception:
        return False


def _named(expr: sp.Expr, stages: list[Stage]) -> sp.Expr:
    """`expr` with the stage symbols shown by their names."""
    names = {st.sym: sp.Symbol(st.name) for st in stages}
    return expr.xreplace(names)


# ------------------------------------------------------------------------------------------- entry


def apply_view(
    report: GaloisReport,
    view: str,
    poly: sp.Poly,
    group: frozenset[Perm],
    num: _Numerics,
    a: int,
    n: int,
) -> GaloisReport:
    report.view = view
    if n < 2:
        report.notes.append(
            "A polynomial of degree 1 has a trivial group: there is nothing to show."
        )
        return report
    if view == "correspondence":
        report.correspondence = correspondence_view(group, n, num, a)
        verified = sum(1 for r in report.correspondence.rows if r.status == "verified")
        report.message += (
            f" Galois correspondence: {report.correspondence.total_subgroups} subgroups, {verified} fixed-field "
            "polynomials checked numerically (degree, two precisions, squarefree, irreducible)."
        )
    elif view == "frobenius":
        _, prim = poly.clear_denoms()
        prim = prim.primitive()[1]
        if prim.LC() < 0:
            prim = -prim
        report.frobenius = frobenius_view(prim, group, n)
        if report.frobenius.status != "ok":
            return GaloisReport(
                status=Status.NOT_VERIFIED,
                variable=report.variable,
                polynomial_latex=report.polynomial_latex,
                degree=report.degree,
                irreducible=report.irreducible,
                view=view,
                frobenius=report.frobenius,
                features=[*report.features, "galois:frobenius-mismatch"],
                message="Factoring modulo primes shows a pattern that no element of the computed group has, so the "
                "group is not shown as verified.",
            )
        report.message += " " + report.frobenius.message
    elif view == "radicals":
        coeffs = (1, *[int(c) for c in _scaled_coeffs(poly)[1:]])
        report.radicals = radicals_view(group, n, coeffs, num, a, bool(report.solvable))
        report.message += " " + report.radicals.message
    return report


def _scaled_coeffs(poly: sp.Poly) -> list[int]:
    n = poly.degree()
    _, prim = poly.clear_denoms()
    prim = prim.primitive()[1]
    if prim.LC() < 0:
        prim = -prim
    a = int(prim.LC())
    c = [int(v) for v in prim.all_coeffs()]
    return [1, *[c[k] * a ** (k - 1) for k in range(1, n + 1)]]
