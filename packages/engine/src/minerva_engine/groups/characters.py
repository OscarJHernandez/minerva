"""Complex character tables of finite groups (Burnside-Dixon) and decomposition of a character into irreducibles.

The PROPOSER (`compute_table`) is the Burnside-Dixon route: the class multiplication constants `a_ijk` come from the
group's own table, the simultaneous eigenvectors of the class matrices (a numerical eigenproblem) give the central
characters, hence the degrees and the values, and each value is then identified as an exact cyclotomic integer from
its Galois conjugates (the values of the same character at the powers of one element).

The VERIFIER (`verify_table`) shares none of that: it works in exact integer arithmetic in Z[x]/(Phi_m) (m = the
exponent), checks row and column orthogonality, the degree equation, the regular character, the number of linear
characters against SymPy's derived subgroup, and the Frobenius-Schur indicators against a count of square roots of
the identity made by SymPy's permutation product. A table that fails any check is never shown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import sympy as sp
from sympy.combinatorics import Permutation, PermutationGroup

from .build import FinGroup
from .checks import check_classes
from .core import GroupError
from .models import (
    CharacterRow,
    CharacterSection,
    CharClassRow,
    CheckRow,
    DecompositionRow,
    DecompositionSection,
)

MAX_CLASSES = 40
_X = sp.Symbol("x")
_PHI_CACHE: dict[int, list[int]] = {}


def _phi_coeffs(m: int) -> list[int]:
    """Coefficients of the cyclotomic polynomial Phi_m, lowest degree first."""
    if m not in _PHI_CACHE:
        poly = sp.Poly(sp.cyclotomic_poly(m, _X), _X)
        _PHI_CACHE[m] = [int(c) for c in reversed(poly.all_coeffs())]
    return _PHI_CACHE[m]


class Cyclo:
    """The ring Z[zeta_m] = Z[x]/(Phi_m(x)); an element is a tuple of `phi(m)` integers (power basis)."""

    def __init__(self, m: int) -> None:
        self.m = m
        self.phi_poly = _phi_coeffs(m)
        self.deg = len(self.phi_poly) - 1

    def reduce(self, vec: list[int] | np.ndarray) -> tuple[int, ...]:
        folded = [0] * self.m
        for k, c in enumerate(vec):
            folded[k % self.m] += int(c)
        buf = folded
        phi = self.phi_poly
        for top in range(self.m - 1, self.deg - 1, -1):
            c = buf[top]
            if c:
                shift = top - self.deg
                for i in range(self.deg + 1):
                    buf[shift + i] -= c * phi[i]
        out = buf[: self.deg]
        out += [0] * (self.deg - len(out))
        return tuple(out)

    def from_int(self, n: int) -> tuple[int, ...]:
        return (int(n), *([0] * (self.deg - 1)))

    def add(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(x + y for x, y in zip(a, b, strict=True))

    def scale(self, a: tuple[int, ...], s: int) -> tuple[int, ...]:
        return tuple(s * x for x in a)

    def mul(self, a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        prod = np.convolve(np.array(a, dtype=np.int64), np.array(b, dtype=np.int64))
        return self.reduce(prod.tolist())

    def conj(self, a: tuple[int, ...]) -> tuple[int, ...]:
        vec = [0] * self.m
        for k, c in enumerate(a):
            vec[(-k) % self.m] += c
        return self.reduce(vec)

    def as_int(self, a: tuple[int, ...]) -> int | None:
        return int(a[0]) if all(c == 0 for c in a[1:]) else None

    def embed(self, n: int, coeffs: list[int]) -> tuple[int, ...]:
        """sum c_k zeta_n^k for n dividing m, as an element of Z[zeta_m]."""
        vec = [0] * self.m
        step = self.m // n
        for k, c in enumerate(coeffs):
            vec[(k * step) % self.m] += c
        return self.reduce(vec)

    def numeric(self, a: tuple[int, ...]) -> complex:
        return sum(
            c * complex(math.cos(2 * math.pi * k / self.m), math.sin(2 * math.pi * k / self.m))
            for k, c in enumerate(a)
        )


@dataclass
class CharTable:
    """A character table: classes in display order, irreducible characters as exact cyclotomic integers."""

    group: FinGroup
    cyc: Cyclo
    classes: list[list[int]]  # elements of each class (identity class first)
    chars: list[list[tuple[int, ...]]]  # chars[a][j]
    display: list[list[tuple[int, list[int]]]] = field(
        default_factory=list
    )  # (n, coeffs in zeta_n) per value

    @property
    def sizes(self) -> list[int]:
        return [len(c) for c in self.classes]

    def class_of_element(self) -> list[int]:
        out = [0] * self.group.order
        for j, c in enumerate(self.classes):
            for x in c:
                out[x] = j
        return out


# ---------------------------------------------------------------------------------------------- proposer


def _ordered_classes(g: FinGroup) -> list[list[int]]:
    t = g.tab
    return sorted(t.classes, key=lambda c: (t.orders[c[0]], len(c), c[0]))


def _class_constants(g: FinGroup, classes: list[list[int]]) -> np.ndarray:
    t = g.tab
    r = len(classes)
    where = [0] * g.order
    for j, c in enumerate(classes):
        for x in c:
            where[x] = j
    a = np.zeros((r, r, r), dtype=np.float64)
    for k, c in enumerate(classes):
        z = c[0]
        for x in range(g.order):
            y = t.mul[t.inv[x]][z]
            a[where[x], where[y], k] += 1
    return a


def _identify(
    g: FinGroup, cyc: Cyclo, classes: list[list[int]], values: np.ndarray
) -> tuple[list[tuple[int, ...]], list[tuple[int, list[int]]]]:
    """Exact cyclotomic integers from numerical values of ONE character, via its Galois conjugates."""
    t = g.tab
    where = [0] * g.order
    for j, c in enumerate(classes):
        for x in c:
            where[x] = j
    exact: list[tuple[int, ...]] = []
    shown: list[tuple[int, list[int]]] = []
    for c in classes:
        rep = c[0]
        n = t.orders[rep]
        units = [a for a in range(1, n + 1) if math.gcd(a, n) == 1]
        deg = len(units)
        ys = []
        for a in units:
            x = 0
            for _ in range(a):
                x = t.mul[x][rep]
            ys.append(values[where[x]])
        vmat = np.array([[np.exp(2j * np.pi * a * k / n) for k in range(deg)] for a in units])
        coeffs = np.linalg.solve(vmat, np.array(ys))
        rounded = np.rint(coeffs.real).astype(np.int64)
        if np.max(np.abs(coeffs - rounded)) > 0.05:
            raise GroupError(
                "not_verified",
                "a character value could not be identified as an exact cyclotomic integer",
            )
        cl = [int(v) for v in rounded]
        exact.append(cyc.embed(n, cl))
        shown.append((n, cl))
    return exact, shown


def compute_table(g: FinGroup) -> CharTable:
    r = len(g.tab.classes)
    if r > MAX_CLASSES:
        raise GroupError(
            "resource_limit",
            f"{g.name} has {r} conjugacy classes; character tables are computed for at most {MAX_CLASSES} classes",
        )
    classes = _ordered_classes(g)
    a = _class_constants(g, classes)
    sizes = np.array([len(c) for c in classes], dtype=np.float64)
    cyc = Cyclo(g.tab.exponent)
    chars_num: list[np.ndarray] | None = None
    for seed in range(12):
        rng = np.random.default_rng(1000 + seed)
        coef = rng.integers(1, 40, size=r).astype(np.float64)
        mat = np.tensordot(coef, a, axes=1)  # (j, k)
        vals, vecs = np.linalg.eig(mat)
        gaps = np.abs(vals[:, None] - vals[None, :]) + np.eye(r) * 1e9
        if r > 1 and gaps.min() < 1e-6 * max(1.0, float(np.abs(vals).max())):
            continue
        out: list[np.ndarray] = []
        ok = True
        for col in range(r):
            v = vecs[:, col]
            if abs(v[0]) < 1e-12:
                ok = False
                break
            omega = v / v[0]
            s = float(np.sum(np.abs(omega) ** 2 / sizes))
            d2 = g.order / s
            d = round(math.sqrt(d2))
            if d < 1 or abs(d2 - d * d) > 1e-4:
                ok = False
                break
            out.append(omega * d / sizes)
        if ok:
            chars_num = out
            break
    if chars_num is None:
        raise GroupError(
            "not_verified", "the class-matrix eigenproblem did not give integral degrees"
        )
    exact_rows: list[list[tuple[int, ...]]] = []
    shown_rows: list[list[tuple[int, list[int]]]] = []
    for row in chars_num:
        ex, sh = _identify(g, cyc, classes, row)
        exact_rows.append(ex)
        shown_rows.append(sh)
    trivial = cyc.from_int(1)
    order = sorted(
        range(r),
        key=lambda i: (
            0 if all(v == trivial for v in exact_rows[i]) else 1,
            exact_rows[i][0][0],
            tuple(
                (round(complex(cyc.numeric(v)).real, 5), round(complex(cyc.numeric(v)).imag, 5))
                for v in exact_rows[i]
            ),
        ),
    )
    return CharTable(
        g, cyc, classes, [exact_rows[i] for i in order], [shown_rows[i] for i in order]
    )


# ---------------------------------------------------------------------------------------------- verifier


def _sp(p: tuple[int, ...]) -> Permutation:
    return Permutation(list(p), size=len(p))


def _inner(tbl: CharTable, a: list[tuple[int, ...]], b: list[tuple[int, ...]]) -> tuple[int, ...]:
    cyc = tbl.cyc
    acc = cyc.from_int(0)
    for size, x, y in zip(tbl.sizes, a, b, strict=True):
        acc = cyc.add(acc, cyc.scale(cyc.mul(x, cyc.conj(y)), size))
    return acc


def frobenius_schur(tbl: CharTable) -> list[tuple[int, ...]]:
    """nu(chi) = (1/|G|) sum_g chi(g^2), as the exact sum over all elements before dividing by |G|."""
    g = tbl.group
    cls = tbl.class_of_element()
    counts = [0] * len(tbl.classes)
    for x in range(g.order):
        counts[cls[g.tab.mul[x][x]]] += 1
    cyc = tbl.cyc
    out = []
    for row in tbl.chars:
        acc = cyc.from_int(0)
        for c, v in zip(counts, row, strict=True):
            acc = cyc.add(acc, cyc.scale(v, c))
        out.append(acc)
    return out  # still multiplied by |G|


def verify_table(tbl: CharTable) -> list[CheckRow]:
    g = tbl.group
    n = g.order
    cyc = tbl.cyc
    checks: list[CheckRow] = [check_classes(g)]
    r = len(tbl.classes)
    degrees = [row[0][0] if len(row[0]) else 0 for row in tbl.chars]
    # identity column is the degree: an integer
    degree_ok = all(cyc.as_int(row[0]) is not None for row in tbl.chars)
    degs = [cyc.as_int(row[0]) or 0 for row in tbl.chars]
    del degrees
    checks.append(
        CheckRow(
            name="number of irreducible characters",
            passed=len(tbl.chars) == r and degree_ok,
            detail=f"{len(tbl.chars)} characters for {r} conjugacy classes",
        )
    )
    checks.append(
        CheckRow(
            name="sum of squared degrees",
            passed=sum(d * d for d in degs) == n,
            detail=f"{' + '.join(f'{d}^2' for d in degs)} = {sum(d * d for d in degs)}, |G| = {n}",
        )
    )
    checks.append(
        CheckRow(
            name="each degree divides |G|",
            passed=all(d > 0 and n % d == 0 for d in degs),
            detail=f"degrees {sorted(degs)} divide {n}",
        )
    )
    bad_row = None
    for a in range(r):
        for b in range(a, r):
            ip = _inner(tbl, tbl.chars[a], tbl.chars[b])
            if cyc.as_int(ip) != (n if a == b else 0):
                bad_row = (a, b)
                break
        if bad_row:
            break
    checks.append(
        CheckRow(
            name="row orthogonality",
            passed=bad_row is None,
            detail="sum over classes of |C| chi_a(C) conj(chi_b(C)) = |G| delta_ab, exact in Z[zeta]"
            if bad_row is None
            else f"fails for characters {bad_row[0] + 1} and {bad_row[1] + 1}",
        )
    )
    bad_col = None
    for i in range(r):
        for j in range(i, r):
            acc = cyc.from_int(0)
            for row in tbl.chars:
                acc = cyc.add(acc, cyc.mul(row[i], cyc.conj(row[j])))
            want = n // tbl.sizes[i] if i == j else 0
            if cyc.as_int(acc) != want or (i == j and n % tbl.sizes[i] != 0):
                bad_col = (i, j)
                break
        if bad_col:
            break
    checks.append(
        CheckRow(
            name="column orthogonality",
            passed=bad_col is None,
            detail="sum over characters of chi(C) conj(chi(D)) = |C_G(g)| delta_CD, exact in Z[zeta]"
            if bad_col is None
            else f"fails for classes {bad_col[0] + 1} and {bad_col[1] + 1}",
        )
    )
    regular_ok = True
    for j in range(1, r):
        acc = cyc.from_int(0)
        for row, d in zip(tbl.chars, degs, strict=True):
            acc = cyc.add(acc, cyc.scale(row[j], d))
        if any(acc):
            regular_ok = False
    checks.append(
        CheckRow(
            name="regular character",
            passed=regular_ok,
            detail="sum of degree times character vanishes off the identity, as the regular character does",
        )
    )
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    linear = sum(1 for d in degs if d == 1)
    abel_order = n // int(grp.derived_subgroup().order())
    checks.append(
        CheckRow(
            name="linear characters",
            passed=linear == abel_order,
            detail=f"{linear} characters of degree 1; |G/G'| = {abel_order} by SymPy's derived subgroup",
        )
    )
    # Frobenius-Schur: exact indicators against an independent count of square roots of the identity
    fs = frobenius_schur(tbl)
    nus: list[int | None] = [cyc.as_int(v) for v in fs]
    nu_vals = [None if v is None else Fraction(v, n) for v in nus]
    fs_ok = all(v in (Fraction(1), Fraction(0), Fraction(-1)) for v in nu_vals)
    real = [tbl.chars[a] == [cyc.conj(v) for v in tbl.chars[a]] for a in range(r)]
    fs_ok = fs_ok and all((v != 0) == rl for v, rl in zip(nu_vals, real, strict=True))
    identity = tuple(range(g.degree))
    roots = sum(1 for e in g.elems if tuple((_sp(e) * _sp(e)).array_form) == identity)
    weighted = sum(int(v) * d for v, d in zip(nu_vals, degs, strict=True) if v is not None)
    checks.append(
        CheckRow(
            name="Frobenius-Schur indicators",
            passed=bool(fs_ok and weighted == roots),
            detail=f"each indicator is 1, 0 or -1 (0 exactly for the non-real characters); sum nu(chi) chi(1) = {weighted} "
            f"equals the {roots} solutions of g^2 = e counted with SymPy's permutation product",
        )
    )
    return checks


def indicators(tbl: CharTable) -> list[int]:
    n = tbl.group.order
    out = []
    for v in frobenius_schur(tbl):
        iv = tbl.cyc.as_int(v)
        out.append(0 if iv is None else iv // n)
    return out


# ------------------------------------------------------------------------------------------ decomposition


def decompose(tbl: CharTable, psi: list[int]) -> list[Fraction | None]:
    """<psi, chi_a> for each irreducible, exactly; None when it is not a rational number."""
    cyc = tbl.cyc
    vec = [cyc.from_int(v) for v in psi]
    out: list[Fraction | None] = []
    for row in tbl.chars:
        ip = _inner(tbl, vec, row)
        iv = cyc.as_int(ip)
        out.append(None if iv is None else Fraction(iv, tbl.group.order))
    return out


def verify_decomposition(
    tbl: CharTable, psi: list[int], mult: list[Fraction | None]
) -> list[CheckRow]:
    cyc = tbl.cyc
    n = tbl.group.order
    del n
    exact = all(m is not None and m.denominator == 1 and m >= 0 for m in mult)
    degs = [cyc.as_int(row[0]) or 0 for row in tbl.chars]
    checks: list[CheckRow] = []
    rational = all(m is not None for m in mult)
    if rational:
        total = [cyc.from_int(0) for _ in psi]
        for m, row in zip(mult, tbl.chars, strict=True):
            scale = cyc.from_int(int((m or 0) * tbl.group.order))
            for j, v in enumerate(row):
                total[j] = cyc.add(total[j], cyc.mul(scale, v))
        want = [cyc.from_int(int(v) * tbl.group.order) for v in psi]
        checks.append(
            CheckRow(
                name="expansion reproduces the character",
                passed=total == want,
                detail="sum of multiplicity times irreducible equals the given values at every class, exactly",
            )
        )
    else:
        checks.append(
            CheckRow(
                name="expansion reproduces the character",
                passed=False,
                detail="inner products are not rational",
            )
        )
    if exact:
        dim = sum(int(m) * d for m, d in zip(mult, degs, strict=True) if m is not None)
        checks.append(
            CheckRow(
                name="dimension",
                passed=dim == psi[0],
                detail=f"sum of multiplicity times degree = {dim}, the character's value at the identity is {psi[0]}",
            )
        )
    return checks


def permutation_orbits(perms: list[tuple[int, ...]], npoints: int) -> int:
    """Orbits of the group generated by these permutations, by union-find (independent of the character route)."""
    parent = list(range(npoints))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in perms:
        for i, j in enumerate(p):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    return len({find(i) for i in range(npoints)})


# ------------------------------------------------------------------------------------------- the report


def _zeta_form(n: int, coeffs: list[int]) -> str:
    parts: list[str] = []
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        mono = "" if k == 0 else (rf"\zeta_{{{n}}}" if k == 1 else rf"\zeta_{{{n}}}^{{{k}}}")
        mag = abs(c)
        body = mono if (mono and mag == 1) else (f"{mag}{mono}" if mono else f"{mag}")
        parts.append(("-" if c < 0 else "+") + body)
    text = "".join(parts)
    return text[1:] if text.startswith("+") else text or "0"


_SHOW_CACHE: dict[tuple[int, tuple[int, ...]], str] = {}


def show_value(n: int, coeffs: list[int]) -> str:
    """LaTeX of sum c_k zeta_n^k: an integer, a radical form SymPy finds (checked numerically), else a zeta form."""
    key = (n, tuple(coeffs))
    if key in _SHOW_CACHE:
        return _SHOW_CACHE[key]
    from ..latexprint import to_latex

    if all(c == 0 for c in coeffs[1:]):
        out = str(coeffs[0])
    else:
        out = _zeta_form(n, coeffs)
        if n <= 30:
            expr = sum(
                (c * sp.exp(2 * sp.pi * sp.I * sp.Rational(k, n)) for k, c in enumerate(coeffs)),
                sp.Integer(0),
            )
            try:
                nice = sp.simplify(sp.expand_complex(expr))
                num = complex(sum(c * np.exp(2j * np.pi * k / n) for k, c in enumerate(coeffs)))
                if (
                    not nice.has(sp.sin, sp.cos, sp.exp)
                    and abs(complex(sp.N(nice, 30)) - num) < 1e-9
                    and len(str(nice)) < 40
                ):
                    out = to_latex(nice)
            except (ValueError, TypeError, ArithmeticError):
                out = _zeta_form(n, coeffs)  # display only; the zeta form is exact
    _SHOW_CACHE[key] = out
    return out


def _kind(nu: int) -> str:
    return {1: "real", 0: "complex", -1: "quaternionic"}[nu]


def table_rows(tbl: CharTable) -> tuple[list[CharClassRow], list[CharacterRow]]:
    g = tbl.group
    t = g.tab
    classes = [
        CharClassRow(
            representative=g.labels[c[0]],
            cycles=g.cycles(c[0]),
            size=len(c),
            order=t.orders[c[0]],
            centraliser_order=g.order // len(c),
        )
        for c in tbl.classes
    ]
    nus = indicators(tbl)
    chars = []
    for i, (row, disp) in enumerate(zip(tbl.chars, tbl.display, strict=True)):
        chars.append(
            CharacterRow(
                name=f"\\chi_{{{i + 1}}}",
                degree=tbl.cyc.as_int(row[0]) or 0,
                values=[show_value(n, cl) for n, cl in disp],
                indicator=nus[i],
                kind=_kind(nus[i]),
            )
        )
    return classes, chars


def character_section(
    g: FinGroup,
    action: str,
    representation: str | None,
    action_perms: tuple[list[tuple[int, ...]], str] | None,
    values: list[str] | None,
) -> tuple[CharacterSection, list[CheckRow]]:
    tbl = compute_table(g)
    checks = verify_table(tbl)
    classes, chars = table_rows(tbl)
    ident = tuple(range(g.degree))
    roots = sum(1 for e in g.elems if tuple((_sp(e) * _sp(e)).array_form) == ident)
    sec = CharacterSection(
        classes=classes,
        characters=chars,
        linear_characters=sum(1 for c in chars if c.degree == 1),
        square_roots_of_identity=roots,
        note="Classes are listed identity first, then by element order and size; characters by degree. "
        "Values are exact; zeta_n = exp(2 pi i / n).",
    )
    if action == "character_table":
        return sec, checks
    reps = [c[0] for c in tbl.classes]
    orbits: int | None = None
    if values is not None:
        if len(values) != len(reps):
            raise GroupError(
                "parse_error",
                f"give one integer value per conjugacy class: {len(reps)} classes, {len(values)} given "
                "(identity class first, then by element order and class size, as `character_table` lists them)",
            )
        try:
            psi = [int(str(v).strip()) for v in values]
        except ValueError as exc:
            raise GroupError("parse_error", "character values must be integers") from exc
        source = "the character values given by the user"
    else:
        if action_perms is None:
            raise GroupError("parse_error", "give a `representation` or `character_values`")
        perms, source = action_perms
        npts = len(perms[0]) if perms else 0
        psi = [sum(1 for i, j in enumerate(perms[x]) if i == j) for x in reps]
        orbits = permutation_orbits(perms, npts)
    if psi[0] < 1:
        raise GroupError(
            "parse_error", "the value at the identity is the dimension and must be positive"
        )
    mult = decompose(tbl, psi)
    checks += verify_decomposition(tbl, psi, mult)
    is_char = all(m is not None and m.denominator == 1 and m >= 0 for m in mult)
    if is_char and orbits is not None:
        triv = mult[0]
        checks.append(
            CheckRow(
                name="orbit count",
                passed=triv == orbits,
                detail=f"the trivial character occurs {triv} times; union-find on the permutations finds {orbits} orbits",
            )
        )
    rows = [
        DecompositionRow(
            character=f"\\chi_{{{i + 1}}}",
            degree=tbl.cyc.as_int(tbl.chars[i][0]) or 0,
            multiplicity=str(m) if m is not None else "not rational",
        )
        for i, m in enumerate(mult)
        if m is None or m != 0
    ]
    sec.decomposition = DecompositionSection(
        source=source, dimension=psi[0], values=psi, is_character=is_char, rows=rows, orbits=orbits
    )
    return sec, checks
