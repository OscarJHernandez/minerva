"""Galois groups of polynomials over the rationals, shown as permutations of the actual numbered roots.

The input is one polynomial (or `p = q`) in one variable with rational coefficients, of degree 1 to 5. The roots
are numbered once, in a fixed order (real roots from left to right, then complex roots by real part, the one with
positive imaginary part first), and every group element is a permutation of those numbered roots: `(1 2)` means
r_1 -> r_2 and r_2 -> r_1. A permutation sigma belongs to the Galois group exactly when every polynomial relation
with rational coefficients among the roots, `P(r_1, ..., r_n) = 0`, stays true after replacing each r_i by
r_sigma(i).

How the group is found (no table of groups is consulted for the answer):

1. The polynomial is made primitive, squarefree and monic with integer coefficients (`y = a x`), so every root
   is an algebraic integer; the Galois action is unchanged.
2. For every transitive subgroup H of S_n, written out on the numbered roots (every conjugate, so the labelling
   matters), an invariant theta_H is built: the H-orbit sum of a monomial whose stabiliser in S_n is exactly H
   (checked by enumeration). Its conjugates under S_n are the roots of the resolvent R_H(y), whose coefficients
   are symmetric in the roots and therefore integers: they are computed from the roots at two precisions and
   accepted only if both round to the same integers with a rounding error below `ROUND_TOL`.
3. If R_H is squarefree (an exact test on the integer polynomial), G is contained in H exactly when
   theta_H(r_1, ..., r_n) is an integer root of R_H (exact substitution of the rounded integer). A repeated root
   is removed by a Tschirnhaus transformation of the roots (y -> y^2 + t y), never ignored.
4. G is the intersection of the subgroups that contain it, and it must itself be one of them (it is transitive
   because the polynomial is irreducible). Two legs that do not use this route must agree: SymPy's
   `galois_group` (its own resolvents, by name), and the discriminant criterion (G lies in A_n exactly when the
   discriminant is a square).

The integer rounding is numerical (two precisions agreeing to far below 1/2), so the result is reported as
"computed numerically and checked by two independent methods", never as a proof. Degree 6 and above, and the
group of a reducible polynomial as a whole (a subgroup of the product of the factors' groups), are not computed:
the report says so instead of guessing.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterable
from functools import cache

import mpmath
import sympy as sp
from pydantic import BaseModel, Field
from sympy.combinatorics import Permutation, PermutationGroup

from .claims import split_equation
from .errors import MinervaMathError
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status

MAX_DEGREE = 5
MAX_COEFFICIENT_DIGITS = 12
MAX_PRECISION = 6000
SHOWN_DIGITS = 30
ROUND_TOL = mpmath.mpf(10) ** -25
MAX_INVARIANT_TERMS = 24
# Tschirnhaus transformations T(y) (coefficients, leading first) tried when a resolvent has a repeated root; a shift
# breaks the symmetry of roots of equal size (x^5 - 2), a square term the remaining coincidences.
TSCHIRNHAUS: tuple[tuple[int, ...] | None, ...] = (
    None,
    (1, 1),
    (1, 1, 0),
    (1, 2, 3),
    (1, -1, 2),
    (1, 0, 1, 1),
    (1, 3, -2, 1),
    (2, -3, 5),
)

MAX_LISTED = 24  # list every element of a subgroup up to this order

Perm = tuple[int, ...]  # 0-based images: sigma[i] is the index r_i is sent to


# --------------------------------------------------------------------------------------- report models


class RootValue(BaseModel):
    label: str  # "r_1"
    value: str  # 30 significant digits, "a + b i" for a complex root
    real: bool


class Element(BaseModel):
    cycles: str  # "(1 2 3)", "e" for the identity; 1-based root numbers
    cycles_latex: str  # "(r_1\\,r_2\\,r_3)"
    mapping: list[int]  # 1-based: mapping[i-1] = j means r_i -> r_j
    order: int
    even: bool


class Subgroup(BaseModel):
    name: str
    name_latex: str
    order: int
    generators: list[str] = Field(default_factory=list)  # cycle notation on the root numbers
    elements: list[str] = Field(default_factory=list)  # every element, when the order is at most 24
    inside_alternating: bool = False  # every element is an even permutation


class CycleType(BaseModel):
    """How many elements of the group have one cycle shape (counted by the tool, never by the model)."""

    shape: str  # "identity", "2-cycle", "two 2-cycles", "3-cycle and 2-cycle", ...
    count: int
    order: int
    even: bool
    examples: list[str] = Field(default_factory=list)  # up to 4 elements of this shape


class Stabilizer(BaseModel):
    """The elements of the group that send one root to itself."""

    root: str  # "r_1"
    subgroup: Subgroup


class Containment(BaseModel):
    """One test `is G inside H?` with the evidence: the invariant, its resolvent and its value at the roots."""

    subgroup: Subgroup
    invariant_latex: str | None = (
        None  # theta_H in r_1..r_n; None when it has more than MAX_INVARIANT_TERMS terms
    )
    invariant_terms: int = 0
    resolvent_degree: int = 0
    resolvent_latex: str | None = None  # in the scaled roots y = a r; None when too long
    value: str = ""  # theta_H at the numbered roots (30 digits)
    exact_value_latex: str | None = None  # the rational value when G is inside H
    tschirnhaus: str | None = None  # the transformation used to make the resolvent squarefree
    tested_value: str | None = (
        None  # with a transformation: the invariant at the transformed roots, the value actually tested
    )
    contains_group: bool = False


class PermutationCheck(BaseModel):
    """What one permutation the user named does to the roots, and whether it is in the group."""

    permutation: str
    mapping: list[int] = Field(default_factory=list)
    in_group: bool = False
    even: bool = True
    # the relation of the group's own invariant: theta(r) = value; theta(sigma r) = value_after
    relation_latex: str | None = None
    value_before: str = ""
    value_after: str = ""
    # sqrt of the discriminant, prod_{i<j} (r_i - r_j): an odd permutation changes its sign
    discriminant_root_before: str = ""
    discriminant_root_after: str = ""
    message: str = ""


class GaloisCheck(BaseModel):
    precisions: list[int] = Field(default_factory=list)  # decimal digits of the two evaluations
    max_rounding_error: str = ""
    roots_agree: bool = False
    resolvents_agree: bool = False
    group_is_tested_subgroup: bool = False
    discriminant_criterion: bool | None = (
        None  # G in A_n <=> discriminant a square; None for degree < 3
    )
    second_algorithm: str = "not_run"  # agrees | differs | not_run
    second_algorithm_name: str | None = None
    symbolic_zero: bool | None = None  # no symbolic proof is run: numerical evidence, said so
    passed: bool = False


class FactorGroup(BaseModel):
    factor_latex: str
    degree: int
    multiplicity: int
    group_name: str | None = None
    group_name_latex: str | None = None
    group_order: int | None = None
    solvable: bool | None = None


# ------------------------------------------------------------------------------------------ views


class FixedFieldRow(BaseModel):
    """One subgroup H of G and the fixed field K^H of the Galois correspondence."""

    id: int
    subgroup: Subgroup
    index: int  # [G : H] = [K^H : Q]
    conjugates: int = (
        1  # subgroups conjugate to this one in G (all have the same fixed-field polynomial)
    )
    normal: bool = False
    fixed_field_galois: bool = False  # K^H / Q is Galois exactly when H is normal
    quotient_order: int | None = None  # |G/H| for a normal H
    primitive_kind: str = "orbit_sum"  # rational | discriminant_root | orbit_sum
    primitive_latex: str | None = None  # theta_H in the numbered roots (None: too long or Q itself)
    primitive_terms: int = 0
    primitive_value: str = ""  # theta_H at the roots, in the unscaled roots r_i
    minimal_polynomial_latex: str | None = None  # of theta_H over Q, degree = index
    minimal_polynomial_degree: int | None = None
    irreducible_check: str = "not_run"  # factored | orbit | not_run
    status: str = "verified"  # verified | not_verified | not_computed
    reason: str = ""


class Correspondence(BaseModel):
    total_subgroups: int
    up_to_conjugacy: bool
    rows: list[FixedFieldRow] = Field(default_factory=list)
    edges: list[list[int]] = Field(default_factory=list)  # [id of H, id of K]: K is maximal in H
    notes: list[str] = Field(default_factory=list)


class FrobeniusShape(BaseModel):
    shape: str  # the cycle shape in words
    count: int  # primes with this factorisation pattern
    observed_fraction: float
    group_fraction: float
    in_group: bool  # a cycle shape of some element of G


class FrobeniusPrime(BaseModel):
    prime: int
    degrees: list[int] = Field(default_factory=list)
    shape: str = ""
    factorization: str = ""


class Frobenius(BaseModel):
    status: str = "ok"  # ok | not_verified
    primes_used: int = 0
    last_prime: int = 0
    shapes: list[FrobeniusShape] = Field(default_factory=list)
    first_primes: list[FrobeniusPrime] = Field(default_factory=list)
    ramified: list[int] = Field(
        default_factory=list
    )  # primes skipped: they divide the discriminant or the leading coefficient
    max_deviation: float = 0.0  # a measurement, never a bound
    shapes_outside_group: list[str] = Field(default_factory=list)
    message: str = ""


class RadicalStep(BaseModel):
    kind: str  # sqrt | cuberoot | root_of_unity
    prime: int  # order of the radical
    factor: str  # the composition factor it corresponds to ("C_2"), or a note for a root of unity
    adjoin_latex: str
    resolvent_latex: str | None = None
    power_latex: str | None = (
        None  # the resolvent to the power p, exactly, in the field built so far
    )
    resolvent_value: str = ""
    power_value: str = ""
    # cube-root steps: the m (0, 1 or 2) in l = omega^m * (principal cube root of the radicand) that matches the
    # numbered root numerically; None for other kinds
    branch_power: int | None = None


class TowerLagrange(BaseModel):
    k: int
    value: str  # l_k, 30 digits
    power: str  # l_k^p, 30 digits


class TowerStep(BaseModel):
    factor: str  # "C_5"
    prime: int
    group_before: Subgroup
    group_after: Subgroup
    field_degree_before: int  # [K_i : Q]
    field_degree_after: int
    field_polynomial_latex: str | None = (
        None  # minimal polynomial of a primitive element of K_{i+1}
    )
    primitive_latex: str | None = None
    generator: str = ""  # the permutation sigma generating G_i / G_{i+1}
    lagrange: list[TowerLagrange] = Field(default_factory=list)
    radical_name: str = (
        ""  # "square root", "cube root", "5th root": what is adjoined for this factor
    )
    needs_root_of_unity: bool = False


class RootFormula(BaseModel):
    label: str
    latex: str  # in terms of the named quantities of `definitions`
    full_latex: str | None = None  # with every quantity written out (degrees 2 and 3, when short)
    verified_digits: list[int] = Field(default_factory=list)


class RadicalDefinition(BaseModel):
    name_latex: str
    latex: str


class Radicals(BaseModel):
    status: str = "ok"  # ok | unsupported | not_verified
    solvable: bool = False
    tower: list[TowerStep] = Field(default_factory=list)
    steps: list[RadicalStep] = Field(default_factory=list)
    definitions: list[RadicalDefinition] = Field(default_factory=list)
    formulas: list[RootFormula] = Field(default_factory=list)
    scale_note: str | None = None
    explicit: bool = False
    explicit_reason: str = ""
    explanation: str | None = None
    branch_note: str = ""
    message: str = ""


class GaloisReport(BaseModel):
    status: Status
    variable: str = "x"
    polynomial_latex: str | None = None
    degree: int | None = None
    irreducible: bool | None = None
    factors: list[FactorGroup] = Field(default_factory=list)
    scaled_latex: str | None = (
        None  # the monic integer polynomial in y = a x the invariants are evaluated on
    )
    scale: int = 1
    discriminant: str | None = None
    discriminant_square: bool | None = None
    discriminant_root_latex: str | None = None  # prod_{i<j} (r_i - r_j)
    cubic_resolvent_latex: str | None = (
        None  # degree 4: the classical resolvent with roots r1r2+r3r4, ...
    )
    cubic_resolvent_factors_latex: str | None = None
    roots: list[RootValue] = Field(default_factory=list)
    group_name: str | None = None
    group_name_latex: str | None = None
    order: int | None = None
    abelian: bool | None = None
    cyclic: bool | None = None
    solvable: bool | None = None
    transitive: bool | None = None
    splitting_field_degree: int | None = None
    generators: list[Element] = Field(default_factory=list)
    elements: list[Element] = Field(default_factory=list)
    stabilizer_of_r1: Subgroup | None = None
    stabilizers: list[Stabilizer] = Field(default_factory=list)  # one per root
    cycle_types: list[CycleType] = Field(default_factory=list)
    even_elements: int | None = None
    odd_elements: int | None = None
    complex_conjugation: Element | None = (
        None  # None when every root is real (it is then the identity)
    )
    composition_series: list[Subgroup] = Field(default_factory=list)
    composition_factors: list[str] = Field(default_factory=list)
    derived_series: list[Subgroup] = Field(default_factory=list)
    containments: list[Containment] = Field(default_factory=list)
    witness: Containment | None = None  # the group's own invariant: what every element keeps
    permutation_check: PermutationCheck | None = None
    view: str = "group"
    correspondence: Correspondence | None = None
    frobenius: Frobenius | None = None
    radicals: Radicals | None = None
    check: GaloisCheck | None = None
    notes: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    message: str = ""
    duration_ms: int = 0


def _fail(status: Status, message: str, **extra: object) -> GaloisReport:
    return GaloisReport(status=status, message=message, **extra)


# ------------------------------------------------------------------------------------ permutations


def _compose(a: Perm, b: Perm) -> Perm:
    """a after b."""
    return tuple(a[b[i]] for i in range(len(a)))


def _inverse(a: Perm) -> Perm:
    out = [0] * len(a)
    for i, j in enumerate(a):
        out[j] = i
    return tuple(out)


def _cycles(a: Perm) -> list[list[int]]:
    seen: set[int] = set()
    cycles: list[list[int]] = []
    for start in range(len(a)):
        if start in seen or a[start] == start:
            seen.add(start)
            continue
        cycle = [start]
        seen.add(start)
        j = a[start]
        while j != start:
            cycle.append(j)
            seen.add(j)
            j = a[j]
        cycles.append(cycle)
    return cycles


def cycle_text(a: Perm) -> str:
    cycles = _cycles(a)
    if not cycles:
        return "e"
    return "".join("(" + " ".join(str(i + 1) for i in c) + ")" for c in cycles)


def _cycle_latex(a: Perm) -> str:
    cycles = _cycles(a)
    if not cycles:
        return "e"
    return "".join("(" + "\\,".join(f"r_{{{i + 1}}}" for i in c) + ")" for c in cycles)


def _order(a: Perm) -> int:
    lengths = [len(c) for c in _cycles(a)]
    return math.lcm(*lengths) if lengths else 1


def _even(a: Perm) -> bool:
    return sum(len(c) - 1 for c in _cycles(a)) % 2 == 0


def _element(a: Perm) -> Element:
    return Element(
        cycles=cycle_text(a),
        cycles_latex=_cycle_latex(a),
        mapping=[j + 1 for j in a],
        order=_order(a),
        even=_even(a),
    )


def parse_permutation(text: str, n: int) -> Perm:
    """Cycle notation on the root numbers: `(1 2)(3 4)`, `(r_1 r_2)`, `(1,2,3)`, `e` or `()`."""
    cleaned = text.strip()
    cleaned = re.sub(r"\\[,;: ]|\\quad|\\,", " ", cleaned)
    cleaned = re.sub(r"r_?\{?(\d+)\}?", r"\1", cleaned)
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    if cleaned in ("", "e", "id", "()", "1"):
        return tuple(range(n))
    if not re.fullmatch(r"(\(\s*\d+(?:[\s,]+\d+)*\s*\)\s*)+", cleaned):
        raise MinervaMathError(
            "Write the permutation in cycle notation on the root numbers, e.g. (1 2) or (1 2 3)(4 5)."
        )
    result: Perm = tuple(range(n))
    for group in reversed(re.findall(r"\(([^)]*)\)", cleaned)):
        points = [int(p) - 1 for p in re.split(r"[\s,]+", group.strip()) if p]
        if any(p < 0 or p >= n for p in points):
            raise MinervaMathError(f"The roots are numbered 1 to {n}.")
        if len(set(points)) != len(points):
            raise MinervaMathError("A cycle names a root twice.")
        cyc = list(range(n))
        for k, p in enumerate(points):
            cyc[p] = points[(k + 1) % len(points)]
        result = _compose(tuple(cyc), result)
    return result


# ---------------------------------------------------------------------------- transitive subgroups


_SYMPY_NAME = {
    "S1": "1",
    "S2": "S_2",
    "A3": "A_3",
    "S3": "S_3",
    "C4": "C_4",
    "V": "V_4",
    "D4": "D_4",
    "A4": "A_4",
    "S4": "S_4",
    "C5": "C_5",
    "D5": "D_5",
    "M20": "F_{20}",
    "A5": "A_5",
    "S5": "S_5",
}


def _plain(latex_name: str) -> str:
    return latex_name.replace("_", "").replace("{", "").replace("}", "")


def _class_reps(n: int) -> list[tuple[str, list[Perm]]]:
    """(LaTeX name, generators) of one representative of each transitive subgroup class of S_n."""
    from sympy.combinatorics import galois as g

    enum = {
        1: g.S1TransitiveSubgroups,
        2: g.S2TransitiveSubgroups,
        3: g.S3TransitiveSubgroups,
        4: g.S4TransitiveSubgroups,
        5: g.S5TransitiveSubgroups,
    }[n]
    reps = []
    for member in enum:
        group = member.get_perm_group()
        gens = [tuple(p.array_form) + tuple(range(len(p.array_form), n)) for p in group.generators]
        reps.append((_SYMPY_NAME[member.name], gens or [tuple(range(n))]))
    return reps


def _closure(gens: Iterable[Perm], n: int) -> frozenset[Perm]:
    identity = tuple(range(n))
    elements = {identity}
    frontier = [identity]
    gens = list(gens)
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                b = _compose(g, a)
                if b not in elements:
                    elements.add(b)
                    nxt.append(b)
        frontier = nxt
    return frozenset(elements)


@cache
def _labelled(n: int) -> tuple[tuple[frozenset[Perm], frozenset[Perm], Perm], ...]:
    """(labelled subgroup, class representative, s with subgroup = s rep s^-1) for every transitive subgroup."""
    sym = [tuple(p) for p in itertools.permutations(range(n))]
    out: dict[frozenset[Perm], tuple[frozenset[Perm], Perm]] = {}
    for _, gens in _class_reps(n):
        base = _closure(gens, n)
        for s in sym:
            s_inv = _inverse(s)
            conj = frozenset(_compose(s, _compose(h, s_inv)) for h in base)
            out.setdefault(conj, (base, s))
    return tuple((g, b, s) for g, (b, s) in out.items())


@cache
def labelled_transitive_subgroups(n: int) -> tuple[tuple[str, frozenset[Perm]], ...]:
    """Every transitive subgroup of S_n (each conjugate separately), with its class name."""
    names = {_closure(gens, n): name for name, gens in _class_reps(n)}
    rows = [(names[base], grp) for grp, base, _ in _labelled(n)]
    return tuple(sorted(rows, key=lambda t: (-len(t[1]), sorted(t[1]))))


# --------------------------------------------------------------------------------------- invariants

Monomial = tuple[int, ...]


def _act(sigma: Perm, e: Monomial) -> Monomial:
    """The exponent vector of the monomial after x_i -> x_sigma(i)."""
    out = [0] * len(e)
    for i, k in enumerate(e):
        out[sigma[i]] = k
    return tuple(out)


def invariant_for(n: int, group: frozenset[Perm]) -> tuple[Monomial, ...]:
    """The invariant of `group`: found once per conjugacy class, then moved by the conjugating permutation (the
    invariant of s H s^-1 is the invariant of H with x_i -> x_s(i))."""
    base, s = _class_base(n, group)
    return tuple(sorted(_act(s, m) for m in _invariant_search(n, base)))


def _class_base(n: int, group: frozenset[Perm]) -> tuple[frozenset[Perm], Perm]:
    for _, base, s in _labelled(n):
        s_inv = _inverse(s)
        if frozenset(_compose(s, _compose(h, s_inv)) for h in base) == group:
            return base, s
    return group, tuple(range(n))


@cache
def _invariant_search(n: int, group: frozenset[Perm]) -> tuple[Monomial, ...]:
    """The orbit (under `group`) of the lowest-degree monomial whose orbit sum has stabiliser exactly `group`."""
    sym = [tuple(p) for p in itertools.permutations(range(n))]
    candidates = sorted(itertools.product(range(n), repeat=n), key=lambda e: (sum(e), e))
    for e in candidates:
        if len(set(e)) == 1:
            continue
        orbit = frozenset(_act(h, e) for h in group)
        # the orbit sum is fixed by `group` by construction; it must be fixed by nothing else
        if not any(s not in group and all(_act(s, m) in orbit for m in orbit) for s in sym):
            return tuple(sorted(orbit))
    raise AssertionError("a monomial with distinct exponents always has a trivial stabiliser")


def _invariant_latex(orbit: tuple[Monomial, ...]) -> str | None:
    if len(orbit) > MAX_INVARIANT_TERMS:
        return None
    terms = []
    for e in sorted(orbit, reverse=True):
        factors = []
        for i, k in enumerate(e):
            if k == 1:
                factors.append(f"r_{{{i + 1}}}")
            elif k > 1:
                factors.append(f"r_{{{i + 1}}}^{{{k}}}")
        terms.append(" ".join(factors) if factors else "1")
    return " + ".join(terms)


def _value(orbit: Iterable[Monomial], roots: list[mpmath.mpc]) -> mpmath.mpc:
    total = mpmath.mpc(0)
    for e in orbit:
        term = mpmath.mpc(1)
        for r, k in zip(roots, e, strict=True):
            if k:
                term *= r**k
        total += term
    return total


# ------------------------------------------------------------------------------------------- numerics


def _sort_roots(roots: list[mpmath.mpc], dps: int) -> list[mpmath.mpc]:
    tiny = mpmath.mpf(10) ** (-(dps // 2))
    real = sorted(
        (mpmath.mpc(r.real, 0) for r in roots if abs(r.imag) < tiny), key=lambda r: r.real
    )
    complex_ = sorted(
        (r for r in roots if abs(r.imag) >= tiny),
        key=lambda r: (mpmath.nint(r.real * 10**12), -r.imag),
    )
    return real + complex_


def _roots(coeffs: tuple[int, ...], dps: int) -> list[mpmath.mpc]:
    with mpmath.workdps(dps + 20):
        found = mpmath.polyroots([mpmath.mpf(c) for c in coeffs], maxsteps=400, extraprec=4 * dps)
        found = [mpmath.mpc(r) for r in found]
        # one Newton polish per root at full precision (polyroots already converged; this only tightens)
        poly = [mpmath.mpf(c) for c in coeffs]
        polished = []
        for r in found:
            for _ in range(3):
                f = mpmath.polyval(poly, r)
                d = mpmath.polyval([c * (len(poly) - 1 - i) for i, c in enumerate(poly[:-1])], r)
                if d == 0:
                    break
                r = r - f / d
            polished.append(r)
        return _sort_roots(polished, dps)


def _fmt(z: mpmath.mpc, digits: int = SHOWN_DIGITS) -> str:
    re_, im = z.real, z.imag
    if abs(im) < mpmath.mpf(10) ** -(digits + 5) * max(1, abs(re_)):
        return str(mpmath.nstr(re_, digits))
    if abs(re_) < mpmath.mpf(10) ** -(digits + 5) * abs(im):
        return f"{'-' if im < 0 else ''}{mpmath.nstr(abs(im), digits)} i"
    sign = "-" if im < 0 else "+"
    return f"{mpmath.nstr(re_, digits)} {sign} {mpmath.nstr(abs(im), digits)} i"


class _Numerics:
    """Roots of the scaled polynomial at two precisions, and resolvents built from them."""

    def __init__(self, coeffs: tuple[int, ...], base_dps: int) -> None:
        self.coeffs = coeffs
        self.base = base_dps
        self.cache: dict[int, list[mpmath.mpc]] = {}
        self.max_error = mpmath.mpf(0)

    def roots(self, dps: int) -> list[mpmath.mpc]:
        if dps not in self.cache:
            self.cache[dps] = _roots(self.coeffs, dps)
        return self.cache[dps]

    def resolvent(
        self,
        orbit: tuple[Monomial, ...],
        conjugates: list[tuple[Monomial, ...]],
        transform: tuple[int, ...] | None,
    ) -> tuple[list[int], mpmath.mpc, int] | None:
        """Integer resolvent coefficients (leading first), theta at the roots, the precision used; None if the
        two precisions disagree or a coefficient is not within ROUND_TOL of an integer."""
        bound = max(1.0, max(float(abs(r)) for r in self.roots(30)))
        if transform is not None:
            bound = sum(abs(c) * bound ** (len(transform) - 1 - i) for i, c in enumerate(transform))
        degree = sum(orbit[0])
        size = math.log10(len(orbit)) + degree * math.log10(bound + 1)
        need = int(len(conjugates) * (size + 1)) + 40
        dps1 = max(self.base, need)
        if dps1 > MAX_PRECISION:
            raise _TooLarge
        results = []
        for dps in (dps1, dps1 + 60):
            with mpmath.workdps(dps):
                ys = self.roots(dps)
                if transform is not None:
                    ys = [mpmath.polyval([mpmath.mpf(c) for c in transform], y) for y in ys]
                values = [_value(c, ys) for c in conjugates]
                poly = [mpmath.mpc(1)]
                for v in values:
                    poly = [
                        a - v * b
                        for a, b in zip([*poly, mpmath.mpc(0)], [mpmath.mpc(0), *poly], strict=True)
                    ]
                ints = []
                for c in poly:
                    k = int(mpmath.nint(c.real))
                    err = abs(c - k)
                    self.max_error = max(self.max_error, err)
                    if err > ROUND_TOL:
                        return None
                    ints.append(k)
                results.append((ints, _value(orbit, ys)))
        if results[0][0] != results[1][0]:
            return None
        return results[1][0], results[1][1], dps1


class _TooLarge(Exception):
    pass


# ------------------------------------------------------------------------------------------- the group


def _group_name(elements: frozenset[Perm], n: int, transitive_name: str | None = None) -> str:
    if transitive_name is not None:
        return transitive_name
    order = len(elements)
    if order == 1:
        return "1"
    orders = {_order(a) for a in elements}
    abelian = all(_compose(a, b) == _compose(b, a) for a in elements for b in elements)
    if order in orders:
        return f"C_{{{order}}}" if order >= 10 else f"C_{order}"
    if order == 4:
        return "V_4"
    if order == 6:
        return "S_3"
    if order == 8:
        return "D_4" if not abelian else "C_2^3"
    if order == 10:
        return "D_5"
    if order == 12:
        return "A_4" if 6 not in orders else "D_6"
    if order == 20:
        return "F_{20}"
    if order == 24:
        return "S_4"
    if order == 60:
        return "A_5"
    if order == 120:
        return "S_5"
    return f"\\text{{order }} {order}"


def _generators(elems: frozenset[Perm], n: int) -> list[Perm]:
    """A small generating set: elements of the highest order first, each kept only if it enlarges the span."""
    gens: list[Perm] = []
    span = frozenset({tuple(range(n))})
    for a in sorted(elems, key=lambda p: (-_order(p), cycle_text(p))):
        if len(span) == len(elems):
            break
        if a not in span:
            gens.append(a)
            span = _closure(gens, n)
    return gens


def _subgroup(elements: Iterable[Perm], n: int, name: str | None = None) -> Subgroup:
    elems = frozenset(elements)
    latex = _group_name(elems, n, name)
    gens = _generators(elems, n)
    ordered = sorted(elems, key=lambda a: (_order(a), cycle_text(a)))
    return Subgroup(
        name=_plain(latex),
        name_latex=latex,
        order=len(elems),
        generators=[cycle_text(g) for g in gens],
        elements=[cycle_text(a) for a in ordered] if len(elems) <= MAX_LISTED else [],
        inside_alternating=all(_even(a) for a in elems),
    )


_COUNT_WORDS = {2: "two", 3: "three", 4: "four"}


def cycle_shape(a: Perm) -> str:
    """The cycle type in words: "identity", "3-cycle", "two 2-cycles", "3-cycle and 2-cycle"."""
    seen: set[int] = set()
    lengths: list[int] = []
    for i in range(len(a)):
        if i in seen:
            continue
        j, k = i, 0
        while j not in seen:
            seen.add(j)
            j = a[j]
            k += 1
        if k > 1:
            lengths.append(k)
    return shape_of_lengths(lengths)


def shape_of_lengths(lengths: list[int]) -> str:
    """The cycle shape in words from the lengths (> 1) of the cycles."""
    if not lengths:
        return "identity"
    parts = []
    for k in sorted(set(lengths), reverse=True):
        c = lengths.count(k)
        parts.append(f"{k}-cycle" if c == 1 else f"{_COUNT_WORDS.get(c, str(c))} {k}-cycles")
    return " and ".join(parts)


def _cycle_types(group: frozenset[Perm]) -> list[CycleType]:
    shapes: dict[str, list[Perm]] = {}
    for a in sorted(group, key=lambda a: (_order(a), cycle_text(a))):
        shapes.setdefault(cycle_shape(a), []).append(a)
    return [
        CycleType(
            shape=shape,
            count=len(members),
            order=_order(members[0]),
            even=_even(members[0]),
            examples=[cycle_text(a) for a in members[:4]],
        )
        for shape, members in shapes.items()
    ]


def _elements_of(pg: PermutationGroup, n: int) -> frozenset[Perm]:
    return frozenset(
        tuple(p.array_form) + tuple(range(len(p.array_form), n)) for p in pg.generate()
    )


def _structure(report: GaloisReport, group: frozenset[Perm], name: str, n: int) -> None:
    pg = PermutationGroup([Permutation(list(a), size=n) for a in sorted(group)])
    report.group_name_latex = name
    report.group_name = _plain(name)
    report.order = len(group)
    report.splitting_field_degree = len(group)
    report.abelian = bool(pg.is_abelian)
    report.cyclic = bool(pg.is_cyclic)
    report.solvable = bool(pg.is_solvable)
    report.transitive = bool(pg.is_transitive()) if n > 1 else True
    elements = sorted(group, key=lambda a: (_order(a), cycle_text(a)))
    report.elements = [_element(a) for a in elements]
    if len(group) > 1:
        gens = _generators(group, n)
        report.generators = [_element(g) for g in gens]
    report.stabilizer_of_r1 = _subgroup((a for a in group if a[0] == 0), n)
    report.stabilizers = [
        Stabilizer(root=f"r_{i + 1}", subgroup=_subgroup((a for a in group if a[i] == i), n))
        for i in range(n)
    ]
    report.cycle_types = _cycle_types(group)
    report.even_elements = sum(1 for a in group if _even(a))
    report.odd_elements = len(group) - report.even_elements
    identity = frozenset({tuple(range(n))})
    if pg.is_solvable:
        chain = [_elements_of(s, n) for s in pg.composition_series()]
    else:  # within S_5 only A_5 and S_5 are not solvable; A_5 is simple
        even = frozenset(a for a in group if _even(a))
        chain = [group, even, identity] if even != group else [group, identity]
    report.composition_series = [
        _subgroup(s, n, name if k == 0 else None) for k, s in enumerate(chain)
    ]
    for big, small in itertools.pairwise(report.composition_series):
        index = big.order // small.order
        report.composition_factors.append(
            f"C_{index}"
            if sp.isprime(index)
            else ("A_5" if index == 60 else f"\\text{{order }} {index}")
        )
    report.derived_series = [
        _subgroup(_elements_of(s, n), n, name if k == 0 else None)
        for k, s in enumerate(pg.derived_series())
    ]


# ------------------------------------------------------------------------------------------ the entry


def _read(source: str, variable: str | None, limits: Limits) -> tuple[sp.Poly, sp.Symbol, str]:
    sides = split_equation(source)
    try:
        if sides is not None and len(sides) == 2:
            expr = parse_latex(sides[0], None, limits) - parse_latex(sides[1], None, limits)
        elif sides is None:
            expr = parse_latex(source, None, limits)
        else:
            raise MinervaMathError("Send one polynomial, or one equation `p(x) = 0`.")
    except MinervaMathError:
        raise
    expr = sp.expand(expr)
    symbols = sorted(expr.free_symbols, key=lambda s: s.name)
    if variable:
        x = next((s for s in symbols if s.name == variable), None)
        if x is None:
            raise MinervaMathError(f"The variable {variable!r} does not occur in the polynomial.")
    elif len(symbols) == 1:
        x = symbols[0]
    elif not symbols:
        raise MinervaMathError("There is no variable: send a polynomial such as x^3 + 3x + 1.")
    else:
        raise MinervaMathError(
            "Several symbols occur ("
            + ", ".join(s.name for s in symbols)
            + "); the Galois group needs a polynomial with rational number coefficients."
        )
    if expr.free_symbols - {x}:
        raise MinervaMathError(
            "The coefficients must be numbers (integers or fractions), not symbols."
        )
    try:
        poly = sp.Poly(expr, x)
    except sp.PolynomialError as exc:
        raise MinervaMathError("This is not a polynomial in " + x.name + ".") from exc
    if not (poly.domain.is_ZZ or poly.domain.is_QQ):
        raise MinervaMathError(
            "The coefficients must be rational numbers (integers or fractions), not decimals or radicals."
        )
    return poly, x, to_latex(expr)


def galois_group_of(
    source: str,
    variable: str | None,
    permutation: str | None,
    limits: Limits,
    view: str = "group",
) -> GaloisReport:
    try:
        poly, x, latex = _read(source, variable, limits)
    except MinervaMathError as exc:
        return _fail(Status.PARSE_ERROR, str(exc))
    degree = poly.degree()
    base = GaloisReport(status=Status.OK, variable=x.name, polynomial_latex=latex, degree=degree)
    if degree < 1:
        return base.model_copy(
            update={"status": Status.UNSUPPORTED, "message": "The polynomial is constant."}
        )
    if any(len(str(abs(c))) > MAX_COEFFICIENT_DIGITS for c in poly.clear_denoms()[1].all_coeffs()):
        return base.model_copy(
            update={
                "status": Status.RESOURCE_LIMIT,
                "message": f"A coefficient has more than {MAX_COEFFICIENT_DIGITS} digits.",
            }
        )

    _, factors = poly.factor_list()
    irreducible = len(factors) == 1 and factors[0][1] == 1
    base.irreducible = irreducible
    if not irreducible:
        return _reducible(base, factors, limits)
    if degree > MAX_DEGREE:
        return base.model_copy(
            update={
                "status": Status.UNSUPPORTED,
                "message": f"Galois groups are computed here up to degree {MAX_DEGREE}; this polynomial has degree "
                f"{degree}. (For degree 6 and above the number of subgroups to test grows quickly; it is not implemented.)",
                "features": ["galois:degree-too-high"],
            }
        )
    return _irreducible(base, poly, x, permutation, view)


def _reducible(
    base: GaloisReport, factors: list[tuple[sp.Poly, int]], limits: Limits
) -> GaloisReport:
    rows: list[FactorGroup] = []
    for f, mult in factors:
        row = FactorGroup(factor_latex=to_latex(f.as_expr()), degree=f.degree(), multiplicity=mult)
        if f.degree() <= MAX_DEGREE:
            sub = _irreducible(
                GaloisReport(
                    status=Status.OK, variable=base.variable, degree=f.degree(), irreducible=True
                ),
                f,
                f.gen,
                None,
            )
            if sub.status is Status.OK:
                row.group_name, row.group_name_latex = sub.group_name, sub.group_name_latex
                row.group_order, row.solvable = sub.order, sub.solvable
        rows.append(row)
    base.factors = rows
    base.status = Status.UNSUPPORTED
    base.features = ["galois:reducible"]
    base.message = (
        "The polynomial is reducible over the rationals, so its roots split into separate orbits. The group of each "
        "irreducible factor is listed; the Galois group of the whole polynomial is a subgroup of their direct "
        "product (it can be smaller when the factors' splitting fields overlap) and is not computed here. Ask about "
        "one irreducible factor to see its group acting on its roots."
    )
    return base


def _irreducible(
    report: GaloisReport,
    poly: sp.Poly,
    x: sp.Symbol,
    permutation: str | None,
    view: str = "group",
) -> GaloisReport:
    n = poly.degree()
    _, prim = poly.clear_denoms()
    prim = prim.primitive()[1]
    if prim.LC() < 0:
        prim = -prim
    a = int(prim.LC())
    coeffs = [int(c) for c in prim.all_coeffs()]
    scaled = (1, *[coeffs[k] * a ** (k - 1) for k in range(1, n + 1)])  # y = a x: monic, integer
    report.scale = a
    y = sp.Symbol("y")
    scaled_poly = sp.Poly(list(scaled), y)
    if a != 1:
        report.scaled_latex = to_latex(scaled_poly.as_expr())
        report.notes.append(
            f"The invariants are evaluated on y_i = {a} r_i, roots of a monic integer polynomial; the group is the same."
        )
    disc = sp.discriminant(prim.as_expr(), x)
    report.discriminant = str(disc)
    report.discriminant_square = bool(disc > 0 and sp.sqrt(disc).is_Rational)
    report.features = ["galois", f"galois:degree:{n}"]
    if n >= 2:
        report.discriminant_root_latex = " ".join(
            f"(r_{{{i + 1}}} - r_{{{j + 1}}})" for i, j in itertools.combinations(range(n), 2)
        )
    if n == 4:
        _cubic_resolvent(report, prim, x)

    if n == 1:
        root = sp.Rational(-coeffs[1], coeffs[0])
        report.roots = [RootValue(label="r_1", value=str(root), real=True)]
        report.check = GaloisCheck(
            roots_agree=True, resolvents_agree=True, group_is_tested_subgroup=True, passed=True
        )
        _structure(report, frozenset({(0,)}), "1", 1)
        report.message = "A linear polynomial has one rational root; its Galois group is trivial."
        return report

    num = _Numerics(scaled, 60)
    try:
        roots60, roots120 = num.roots(60), num.roots(120)
    except (ZeroDivisionError, mpmath.libmp.NoConvergence):
        return report.model_copy(
            update={
                "status": Status.NOT_VERIFIED,
                "message": "The roots could not be computed to the needed precision.",
            }
        )
    roots_agree = len(roots60) == len(roots120) == n and all(
        abs(p - q) < mpmath.mpf(10) ** -40 * max(1, abs(q))
        for p, q in zip(roots60, roots120, strict=True)
    )
    with mpmath.workdps(60):
        report.roots = [
            RootValue(
                label=f"r_{i + 1}", value=_fmt(r / a), real=abs(r.imag) < mpmath.mpf(10) ** -30
            )
            for i, r in enumerate(roots120)
        ]
    check = GaloisCheck(roots_agree=roots_agree)
    report.check = check
    if not roots_agree:
        return report.model_copy(
            update={
                "status": Status.NOT_VERIFIED,
                "message": "The roots did not agree between 60 and 120 digits.",
            }
        )

    subgroups = labelled_transitive_subgroups(n)
    sym = [tuple(p) for p in itertools.permutations(range(n))]
    contains: list[tuple[str, frozenset[Perm]]] = []
    tested: dict[frozenset[Perm], Containment] = {}
    precisions: set[int] = set()
    resolvents_ok = True
    try:
        for name, group in subgroups:
            row = _test(num, n, name, group, sym, a)
            if row is None:
                resolvents_ok = False
                break
            precisions.add(row[1])
            tested[group] = row[0]
            if row[0].contains_group:
                contains.append((name, group))
    except _TooLarge:
        return report.model_copy(
            update={
                "status": Status.RESOURCE_LIMIT,
                "message": "The roots are too large for the resolvents to be computed exactly within the precision limit; try a polynomial with smaller coefficients.",
            }
        )
    check.resolvents_agree = resolvents_ok
    check.precisions = [min(precisions), max(precisions) + 60] if precisions else []
    check.max_rounding_error = mpmath.nstr(num.max_error, 3)
    if not resolvents_ok or not contains:
        return report.model_copy(
            update={
                "status": Status.NOT_VERIFIED,
                "message": "A resolvent did not round to the same integers at two precisions; no group is shown.",
            }
        )
    group = frozenset.intersection(*(g for _, g in contains))
    match = next((nm for nm, g in contains if g == group), None)
    check.group_is_tested_subgroup = match is not None
    if match is None:
        return report.model_copy(
            update={
                "status": Status.NOT_VERIFIED,
                "message": "The subgroups that passed do not intersect in one of them; no group is shown.",
            }
        )
    if n >= 3:
        in_an = any(nm == f"A_{n}" for nm, _ in contains)
        check.discriminant_criterion = in_an == bool(report.discriminant_square)
    second = _second_algorithm(poly)
    check.second_algorithm_name = second
    if second is None:
        check.second_algorithm = "not_run"
    else:
        check.second_algorithm = "agrees" if second == match else "differs"
    check.passed = (
        check.roots_agree
        and check.resolvents_agree
        and check.group_is_tested_subgroup
        and check.discriminant_criterion is not False
        and check.second_algorithm != "differs"
    )
    if not check.passed:
        return report.model_copy(
            update={
                "status": Status.NOT_VERIFIED,
                "message": "The independent checks did not agree on the group; no group is shown.",
            }
        )
    _structure(report, group, match, n)
    report.containments = [tested[g] for _, g in subgroups if g in tested]
    report.witness = tested[group]
    with mpmath.workdps(60):
        conj = _conjugation(num.roots(120))
    if conj != tuple(range(n)) and conj in group:
        report.complex_conjugation = _element(conj)
    report.features.append(f"galois:group:{_plain(match)}")
    if permutation:
        report.permutation_check = _check_permutation(permutation, n, group, num, a, tested[group])
    report.message = (
        f"The Galois group is {_plain(match)} (order {len(group)}), shown acting on the numbered roots. It was "
        "found by testing every transitive subgroup with an integer resolvent and checked by a second algorithm"
        + (" and the discriminant criterion" if n >= 3 else "")
        + ": computed numerically at two precisions, not a symbolic proof."
    )
    if view != "group":
        from .galois_views import apply_view

        return apply_view(report, view, poly, group, num, a, n)
    return report


def _test(
    num: _Numerics, n: int, name: str, group: frozenset[Perm], sym: list[Perm], a: int
) -> tuple[Containment, int] | None:
    orbit = invariant_for(n, group)
    orbit_set = frozenset(orbit)
    conj: dict[frozenset[Monomial], tuple[Monomial, ...]] = {}
    for s in sym:
        image = frozenset(_act(s, m) for m in orbit)
        conj.setdefault(image, tuple(sorted(image)))
    conjugates = [orbit, *[c for k, c in conj.items() if k != orbit_set]]
    sub = _subgroup(group, n, name)
    row = Containment(
        subgroup=sub,
        invariant_latex=_invariant_latex(orbit),
        invariant_terms=len(orbit),
        resolvent_degree=len(conjugates),
    )
    degree = sum(orbit[0])
    if len(conjugates) == 1:  # H = S_n: the invariant is symmetric, G is always inside
        out = num.resolvent(orbit, conjugates, None)
        if out is None:
            return None
        ints, value, dps = out
        with mpmath.workdps(dps):
            row.value = _fmt(value / mpmath.mpf(a) ** degree)
        row.exact_value_latex = to_latex(sp.Rational(ints[1] * -1, a**degree))
        row.contains_group = True
        return row, dps
    for t in TSCHIRNHAUS:
        out = num.resolvent(orbit, conjugates, t)
        if out is None:
            return None
        ints, value, dps = out
        r = sp.Poly(ints, sp.Symbol("y"))
        if sp.degree(sp.gcd(r, r.diff())) > 0:
            continue  # a repeated root: transform the roots and try again
        k = int(mpmath.nint(value.real))
        is_root = abs(value - k) < ROUND_TOL and r.eval(k) == 0
        row.tschirnhaus = (
            None
            if t is None
            else "y \\mapsto " + to_latex(sp.Poly(list(t), sp.Symbol("y")).as_expr())
        )
        row.resolvent_latex = (
            to_latex(r.as_expr())
            if len(ints) <= 13 and max(len(str(c)) for c in ints) < 40
            else None
        )
        row.contains_group = bool(is_root)
        if t is not None:
            with mpmath.workdps(dps):
                row.tested_value = _fmt(value)
        # the invariant at the untransformed roots: an algebraic integer, so an integer when G is inside H
        with mpmath.workdps(dps):
            plain = _value(orbit, num.roots(dps))
            row.value = _fmt(plain / mpmath.mpf(a) ** degree)
            m = int(mpmath.nint(plain.real))
            if row.contains_group:
                if abs(plain - m) > ROUND_TOL:
                    return None  # inside H but the invariant is not an integer: inconsistent, show nothing
                row.exact_value_latex = to_latex(sp.Rational(m, a**degree))
        return row, dps
    return None


def _second_algorithm(poly: sp.Poly) -> str | None:
    try:
        name, _ = poly.galois_group(by_name=True, max_tries=40, randomize=False)
    except (ValueError, NotImplementedError, sp.PolynomialError):
        return None
    return _SYMPY_NAME.get(name.name)


def _cubic_resolvent(report: GaloisReport, prim: sp.Poly, x: sp.Symbol) -> None:
    """x^4 + b x^3 + c x^2 + d x + e: the cubic with roots r1r2+r3r4, r1r3+r2r4, r1r4+r2r3."""
    monic = prim.monic()
    _, b, c, d, e = monic.all_coeffs()
    z = sp.Symbol("z")
    cubic = sp.Poly(z**3 - c * z**2 + (b * d - 4 * e) * z - (b**2 * e - 4 * c * e + d**2), z)
    report.cubic_resolvent_latex = to_latex(cubic.as_expr())
    report.cubic_resolvent_factors_latex = to_latex(sp.factor(cubic.as_expr()))


def _delta(roots: list[mpmath.mpc]) -> mpmath.mpc:
    out = mpmath.mpc(1)
    for i, j in itertools.combinations(range(len(roots)), 2):
        out *= roots[i] - roots[j]
    return out


def _conjugation(roots: list[mpmath.mpc]) -> Perm:
    """Complex conjugation as a permutation of the numbered roots (always in the Galois group)."""
    out = []
    for r in roots:
        target = mpmath.conj(r)
        out.append(min(range(len(roots)), key=lambda j: abs(roots[j] - target)))
    return tuple(out)


def _check_permutation(
    text: str, n: int, group: frozenset[Perm], num: _Numerics, a: int, witness: Containment
) -> PermutationCheck:
    try:
        sigma = parse_permutation(text, n)
    except MinervaMathError as exc:
        return PermutationCheck(permutation=text, message=str(exc))
    out = PermutationCheck(
        permutation=cycle_text(sigma),
        mapping=[j + 1 for j in sigma],
        in_group=sigma in group,
        even=_even(sigma),
        relation_latex=(
            f"{witness.invariant_latex} = {witness.exact_value_latex}"
            if witness.invariant_latex
            else None
        ),
        value_before=witness.value,
    )
    orbit = invariant_for(n, group)
    with mpmath.workdps(80):
        roots = [r / a for r in num.roots(120)]
        moved = [roots[sigma[i]] for i in range(n)]
        out.value_before = _fmt(_value(orbit, roots))
        out.value_after = _fmt(_value(orbit, moved))
        if n >= 2:
            out.discriminant_root_before = _fmt(_delta(roots))
            out.discriminant_root_after = _fmt(_delta(moved))
    if len(group) == math.factorial(n):
        out.message = (
            f"The Galois group is the full symmetric group S_{n}, so every permutation of the roots is in it, this "
            "one included. The only rational relations among the roots are the symmetric ones (the coefficients), "
            "and every permutation keeps those."
        )
    elif out.in_group:
        out.message = (
            "This permutation is in the Galois group: it keeps every rational relation among the roots, including "
            "the group's own invariant (same value before and after)."
        )
    else:
        out.message = (
            "This permutation is not in the Galois group: the group's invariant has a rational value at the roots, "
            "and after this permutation it has a different value, so a true rational relation among the roots "
            "would become false."
        )
    return out
