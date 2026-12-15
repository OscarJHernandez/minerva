"""Concrete finite groups: named families, direct products, permutation groups by generators.

Every group is a permutation group on points 1..degree (the permutations are the elements) with a readable
label for each element in its own notation. Nothing is evaluated: a closed parser reads the names.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

from .core import (
    GroupError,
    Perm,
    Tab,
    compose,
    cycles_str,
    identity,
    parse_cycles,
)

MAX_ORDER = 720
MAX_DEGREE = 120
MAX_FACTORS = 8

ACCEPTED = (
    "S_n or Sym(n) (n up to 6), A_n (up to 6), D_n (dihedral of order 2n), C_n / Z_n / Z/nZ (n up to 60), Q8, V4 "
    "(Klein four-group), the rotation group of the cube, direct products such as `Z2 x Z3` or `S3 x C2` (total order "
    "at most 720), or a permutation group by generators such as <(1 2 3), (1 2)> on at most 8 points"
)


@dataclass
class FinGroup:
    name: str
    name_latex: str
    degree: int
    elems: list[Perm]
    labels: list[str]
    tab: Tab
    gens: list[int]
    convention: str = ""
    kind: str = "perm"
    index: dict[Perm, int] = field(default_factory=dict)
    norm_labels: dict[str, int] = field(default_factory=dict)
    factors: list[FinGroup] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.index = {p: i for i, p in enumerate(self.elems)}
        self.norm_labels = {}
        for i, lab in enumerate(self.labels):
            self.norm_labels.setdefault(_norm(lab), i)

    @property
    def order(self) -> int:
        return len(self.elems)

    def cycles(self, i: int) -> str:
        return cycles_str(self.elems[i])


def _norm(label: str) -> str:
    return re.sub(r"[\s\u00d7]+", "", label).replace("*", "").lower()


# --------------------------------------------------------------------------- generating machinery


def from_generators(
    name: str,
    name_latex: str,
    degree: int,
    gen_perms: list[Perm],
    labeler: object = None,
    convention: str = "",
    kind: str = "perm",
    max_order: int = MAX_ORDER,
) -> FinGroup:
    """Close the generators under right multiplication, building the whole table from the generators only."""
    elems: list[Perm] = [identity(degree)]
    index = {elems[0]: 0}
    gens = [g for g in gen_perms if g != elems[0]]
    parent: list[tuple[int, int]] = [(-1, -1)]
    right: list[list[int]] = []
    i = 0
    while i < len(elems):
        row = []
        for k, g in enumerate(gens):
            y = compose(elems[i], g)
            j = index.get(y)
            if j is None:
                j = len(elems)
                if j >= max_order:
                    raise GroupError(
                        "resource_limit", f"the group has more than {max_order} elements"
                    )
                index[y] = j
                elems.append(y)
                parent.append((i, k))
            row.append(j)
        right.append(row)
        i += 1
    n = len(elems)
    mul: list[list[int]] = [[0] * n for _ in range(n)]
    for x in range(n):
        mul[x][0] = x
    for col in range(1, n):
        pcol, gk = parent[col]
        for x in range(n):
            mul[x][col] = right[mul[x][pcol]][gk]
    tab = Tab(mul)
    gen_idx = [index[g] for g in gens]
    labels = labeler(elems, index) if callable(labeler) else [cycles_str(p) for p in elems]
    return FinGroup(name, name_latex, degree, elems, labels, tab, gen_idx, convention, kind)


def from_table(
    name: str,
    name_latex: str,
    labels: list[str],
    mul: list[list[int]],
    convention: str = "",
    kind: str = "perm",
) -> FinGroup:
    """The right regular representation of a table: element a acts as x -> x a, so that `ab` is "a then b"."""
    n = len(mul)
    perms = [tuple(mul[x][a] for x in range(n)) for a in range(n)]
    tab = Tab([row[:] for row in mul])
    gens = tab.generating_set()
    return FinGroup(name, name_latex, n, perms, labels, tab, gens, convention, kind)


# ----------------------------------------------------------------------------------- the families


def symmetric(n: int) -> FinGroup:
    gens = [tuple([1, 0, *range(2, n)])] if n >= 2 else []
    if n >= 3:
        gens.append(tuple([*range(1, n), 0]))
    return from_generators(
        f"S_{n}",
        f"S_{{{n}}}",
        n,
        gens,
        convention="elements are permutations of 1..n in cycle notation; ab means first a, then b",
    )


def alternating(n: int) -> FinGroup:
    gens = []
    for k in range(3, n + 1):
        p = list(range(n))
        p[0], p[1], p[k - 1] = 1, k - 1, 0
        gens.append(tuple(p))
    return from_generators(
        f"A_{n}",
        f"A_{{{n}}}",
        n,
        gens,
        convention="even permutations of 1..n in cycle notation; ab means first a, then b",
    )


def cyclic(n: int) -> FinGroup:
    gens = [tuple((i + 1) % n for i in range(n))] if n > 1 else []

    def lab(elems: list[Perm], _index: dict[Perm, int]) -> list[str]:
        return [str(i) for i in range(len(elems))]

    return from_generators(
        f"C_{n}",
        f"C_{{{n}}}",
        max(n, 1),
        gens,
        lab,
        convention=f"the integers mod {n} under addition: the label k is the rotation by k steps (written as a "
        "permutation of 1..n); ab means a + b",
        kind="cyclic",
    )


def dihedral(n: int) -> FinGroup:
    r = tuple((i + 1) % n for i in range(n))
    s = tuple((-i) % n for i in range(n))

    def lab(elems: list[Perm], index: dict[Perm, int]) -> list[str]:
        names: dict[Perm, str] = {}
        p = identity(n)
        for k in range(n):
            names[p] = "e" if k == 0 else ("r" if k == 1 else f"r^{k}")
            p = compose(p, r)
        p = s
        for k in range(n):
            names[p] = "s" if k == 0 else ("s r" if k == 1 else f"s r^{k}")
            p = compose(p, r)
        return [names[e] for e in elems]

    return from_generators(
        f"D_{n}",
        f"D_{{{n}}}",
        n,
        [r, s],
        lab,
        convention=f"D_{n} has order {2 * n}: the symmetries of a regular {n}-gon. r turns it by one step, s is a "
        "reflection; a word is read left to right, so `s r^k` means first s, then r^k",
        kind="dihedral",
    )


_QUAT = ["1", "-1", "i", "-i", "j", "-j", "k", "-k"]


def quaternion() -> FinGroup:
    # (sign, unit) with unit in {1, i, j, k}; the basic products i j = k, j k = i, k i = j
    prod = {
        ("1", "1"): (1, "1"),
        ("1", "i"): (1, "i"),
        ("1", "j"): (1, "j"),
        ("1", "k"): (1, "k"),
        ("i", "1"): (1, "i"),
        ("j", "1"): (1, "j"),
        ("k", "1"): (1, "k"),
        ("i", "i"): (-1, "1"),
        ("j", "j"): (-1, "1"),
        ("k", "k"): (-1, "1"),
        ("i", "j"): (1, "k"),
        ("j", "k"): (1, "i"),
        ("k", "i"): (1, "j"),
        ("j", "i"): (-1, "k"),
        ("k", "j"): (-1, "i"),
        ("i", "k"): (-1, "j"),
    }

    def split(lab: str) -> tuple[int, str]:
        return (-1, lab[1:]) if lab.startswith("-") else (1, lab)

    def join(sign: int, unit: str) -> str:
        return unit if sign == 1 else "-" + unit

    pos = {lab: i for i, lab in enumerate(_QUAT)}
    n = len(_QUAT)
    mul = [[0] * n for _ in range(n)]
    for a, la in enumerate(_QUAT):
        for b, lb in enumerate(_QUAT):
            sa, ua = split(la)
            sb, ub = split(lb)
            sc, uc = prod[(ua, ub)]
            mul[a][b] = pos[join(sa * sb * sc, uc)]
    return from_table(
        "Q_8",
        "Q_{8}",
        list(_QUAT),
        mul,
        convention="the quaternion group {1, -1, i, -i, j, -j, k, -k} with i^2 = j^2 = k^2 = -1 and ij = k; "
        "the elements are written as permutations through right multiplication",
        kind="quaternion",
    )


def klein() -> FinGroup:
    g = product([cyclic(2), cyclic(2)])
    labs = {"0 x 0": "e", "1 x 0": "a", "0 x 1": "b", "1 x 1": "a b"}
    g.labels = [labs[lab] for lab in g.labels]
    g.name, g.name_latex = "V_4", "V_{4}"
    g.convention = "the Klein four-group {e, a, b, ab}, every element of order at most 2"
    g.kind = "klein"
    g.__post_init__()
    return g


def product(factors: list[FinGroup]) -> FinGroup:
    if len(factors) > MAX_FACTORS:
        raise GroupError("resource_limit", f"at most {MAX_FACTORS} factors")
    total = 1
    for f in factors:
        total *= f.order
    if total > MAX_ORDER:
        raise GroupError(
            "resource_limit", f"the product has order {total}; the limit is {MAX_ORDER}"
        )
    offsets, deg = [], 0
    for f in factors:
        offsets.append(deg)
        deg += f.degree
    if deg > MAX_DEGREE:
        raise GroupError("resource_limit", "the product acts on too many points")
    gens: list[Perm] = []
    for f, off in zip(factors, offsets, strict=True):
        for gi in f.gens:
            p = list(range(deg))
            for x, y in enumerate(f.elems[gi]):
                p[off + x] = off + y
            gens.append(tuple(p))

    def lab(elems: list[Perm], _index: dict[Perm, int]) -> list[str]:
        out = []
        for e in elems:
            parts = []
            for f, off in zip(factors, offsets, strict=True):
                block = tuple(e[off + x] - off for x in range(f.degree))
                parts.append(f.labels[f.index[block]])
            out.append(" x ".join(parts))
        return out

    name = " x ".join(f.name for f in factors)
    latex = " \\times ".join(f.name_latex for f in factors)
    grp = from_generators(
        name,
        latex,
        deg,
        gens,
        lab,
        convention="direct product: an element is written `a x b`, one entry per factor, multiplied entry by entry; "
        "each factor acts on its own block of points",
        kind="product",
    )
    grp.factors = list(factors)
    return grp


def by_generators(gens: list[Perm], degree: int, text: str) -> FinGroup:
    shown = ", ".join(cycles_str(g) for g in gens)
    return from_generators(
        f"<{shown}>",
        "\\langle " + ", ".join(cycles_str(g) for g in gens) + " \\rangle",
        degree,
        gens,
        convention="the permutation group generated by these permutations of 1..n; ab means first a, then b",
    )


def cube_rotations() -> tuple[FinGroup, dict[str, list[Perm]]]:
    """The 24 rotations of the cube from their signed permutation matrices; returns the group (acting on the
    8 vertices) and the induced permutations of its 6 faces and 12 edges, aligned with its elements."""
    verts = list(itertools.product((-1, 1), repeat=3))
    faces = [tuple(s if i == a else 0 for i in range(3)) for a in range(3) for s in (-1, 1)]
    edges = []
    for pair in itertools.combinations(range(8), 2):
        d = sum(x != y for x, y in zip(verts[pair[0]], verts[pair[1]], strict=True))
        if d == 1:
            mid = tuple((x + y) // 2 for x, y in zip(verts[pair[0]], verts[pair[1]], strict=True))
            edges.append(mid)
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            m = [[0] * 3 for _ in range(3)]
            for i in range(3):
                m[i][perm[i]] = signs[i]
            det = (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            )
            if det == 1:
                mats.append(m)

    def act(m: list[list[int]], v: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))

    def induced(m: list[list[int]], pts: list[tuple[int, ...]]) -> Perm:
        where = {p: i for i, p in enumerate(pts)}
        return tuple(where[act(m, p)] for p in pts)

    vperms = [induced(m, verts) for m in mats]
    gens = [vperms[1], vperms[5]] if len(vperms) > 5 else vperms
    # take two rotations that generate everything
    chosen: list[Perm] = []
    cur = 1
    for vp in vperms:
        if vp == identity(8):
            continue
        chosen.append(vp)
        g = from_generators("tmp", "tmp", 8, chosen)
        if g.order == 24:
            break
        cur = g.order
    del gens, cur
    grp = from_generators(
        "Rot(cube)",
        "\\mathrm{Rot}(\\text{cube})",
        8,
        chosen,
        convention="the 24 rotations of the cube, acting on its 8 vertices (1..8); ab means first a, then b",
        kind="cube",
    )
    by_vertex = {vp: m for vp, m in zip(vperms, mats, strict=True)}
    mats_in_order = [by_vertex[e] for e in grp.elems]
    extra = {
        "vertices": [induced(m, verts) for m in mats_in_order],
        "faces": [induced(m, faces) for m in mats_in_order],
        "edges": [induced(m, edges) for m in mats_in_order],
    }
    return grp, extra


# ------------------------------------------------------------------------------------- the parser

_PRODUCT_SPLIT = re.compile(
    r"\s*\\times\s*|\s*[\u00d7*]\s*|(?<=[\d\)\}A-Za-z])\s+[xX]\s+(?=[A-Za-z\\])|"
    r"(?<=\d)[xX](?=[A-Za-z\\])"
)


def _clean(text: str) -> str:
    s = text.strip().strip("$").strip()
    s = (
        s.replace("\\mathbb{Z}", "Z")
        .replace("\\mathbb Z", "Z")
        .replace("\\mathrm", "")
        .replace("\\text", "")
    )
    s = s.replace("\\langle", "<").replace("\\rangle", ">").replace("⟨", "<").replace("⟩", ">")
    return s


def _atom(raw: str) -> FinGroup:
    s = raw.strip()
    low = s.lower()
    order_phrase = re.search(r"order\s*(\d+)", low)
    t = re.sub(r"[_{}\s()\\]", "", low)
    t = re.sub(r"order\d+", "", t)
    m = re.fullmatch(r"(?:s|sym|symmetric|sigma)(\d+)", t) or re.fullmatch(
        r"symmetricgroup(?:on)?(\d+)(?:letters|points)?", t
    )
    if m:
        n = int(m.group(1))
        if not 1 <= n <= 6:
            raise GroupError(
                "unsupported",
                f"S_{n} is outside the supported range S_1 .. S_6 (order at most 720)",
            )
        return symmetric(n)
    m = re.fullmatch(r"(?:a|alt|alternating)(\d+)", t)
    if m:
        n = int(m.group(1))
        if not 3 <= n <= 6:
            raise GroupError("unsupported", f"A_{n} is outside the supported range A_3 .. A_6")
        return alternating(n)
    m = re.fullmatch(r"(?:d|dih|dihedral)(\d+)", t) or re.fullmatch(r"dihedralgroup(?:of)?(\d*)", t)
    if m and (m.group(1) or order_phrase):
        n = int(m.group(1)) if m.group(1) else 0
        if order_phrase:
            o = int(order_phrase.group(1))
            if m.group(1) and o != n and o != 2 * n:
                raise GroupError(
                    "parse_error",
                    f"`{raw}` is ambiguous: D_{n} has order {2 * n} here; say `D_{o // 2}` or `D_{n}` of order "
                    f"{2 * n}",
                )
            n = o // 2 if (not m.group(1) or o == n) else n
            if o % 2:
                raise GroupError("parse_error", f"a dihedral group has even order, not {o}")
        if n == 2:
            g = klein()
            return g
        if n < 3:
            raise GroupError(
                "unsupported", "D_n is supported for n >= 3 (D_2 is the Klein four-group V4)"
            )
        if n > 60:
            raise GroupError("unsupported", "D_n is supported for n up to 60")
        return dihedral(n)
    m = (
        re.fullmatch(r"(?:c|z|cyc|cyclic)(\d+)(?:z)?", t)
        or re.fullmatch(r"z/(\d+)z?", t)
        or re.fullmatch(r"cyclicgroup(?:of)?(\d+)", t)
    )
    if m:
        n = int(m.group(1))
        if not 1 <= n <= 60:
            raise GroupError(
                "unsupported", f"cyclic groups are supported for 1 <= n <= 60, not {n}"
            )
        return cyclic(n)
    if t in {"q8", "q_8", "quaternion", "quaterniongroup", "quaternions"}:
        return quaternion()
    if t in {"v4", "klein", "kleinfourgroup", "klein4", "kleingroup", "kleinfour", "v"}:
        return klein()
    if t in {
        "cube",
        "rotationsofthecube",
        "cuberotations",
        "rotcube",
        "rotationgroupofthecube",
    }:
        return cube_rotations()[0]
    raise GroupError("parse_error", f"unknown group `{raw}`. Accepted: {ACCEPTED}")


def parse_group(text: str) -> FinGroup:
    s = _clean(text)
    if not s:
        raise GroupError("parse_error", "no group was given")
    if "<" in s and "(" in s:
        inner = s[s.index("<") + 1 : s.rindex(">")] if ">" in s else s[s.index("<") + 1 :]
        parts = split_top_level(inner)
        perms_text = [p for p in parts if p]
        if not perms_text:
            raise GroupError("parse_error", "no generators between the brackets")
        pts = [int(v) for p in perms_text for v in re.findall(r"\d+", p)]
        if not pts:
            raise GroupError("parse_error", "no points in the generators")
        degree = max(pts)
        if degree > 8:
            raise GroupError("unsupported", "a group by generators acts on at most 8 points here")
        gens = [parse_cycles(p, degree) for p in perms_text]
        return by_generators(gens, degree, s)
    factors = [f for f in _PRODUCT_SPLIT.split(s) if f and f.strip()]
    groups = [_atom(f) for f in factors]
    if len(groups) == 1:
        return groups[0]
    return product(groups)


def split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in ",;" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def parse_element(g: FinGroup, text: str) -> int:
    t = text.strip()
    if not t:
        raise GroupError("parse_error", "an empty element")
    hit = g.norm_labels.get(_norm(t))
    if hit is not None:
        return hit
    try:
        perm = parse_cycles(t, g.degree)
    except GroupError:
        perm = None
    if perm is not None and perm in g.index:
        return g.index[perm]
    if perm is not None:
        raise GroupError("parse_error", f"`{text}` is not an element of {g.name}")
    sample = ", ".join(g.labels[: min(6, g.order)])
    raise GroupError(
        "parse_error",
        f"cannot read `{text}` as an element of {g.name}; write its label (such as {sample}) or cycle notation",
    )


def parse_elements(g: FinGroup, text: str) -> list[int]:
    s = _clean(text).strip()
    s = s.strip("<>").strip()
    parts = split_top_level(s)
    if not parts:
        raise GroupError("parse_error", "no elements were given")
    return [parse_element(g, p) for p in parts]
