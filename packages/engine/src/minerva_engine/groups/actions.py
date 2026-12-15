"""The actions of the `groups` operation: subgroup, tables and graphs, maps, actions, Sylow, groups of an order."""

from __future__ import annotations

import itertools
import re
from collections import Counter

import numpy as np

from .build import (
    FinGroup,
    cube_rotations,
    cyclic,
    parse_element,
    parse_elements,
    split_top_level,
)
from .checks import (
    check_axioms,
    check_table,
    sympy_centralizer_order,
    sympy_sylow_order,
)
from .core import (
    GroupError,
    Perm,
    Tab,
    all_subgroups,
    compose,
    cycle_type,
    cycle_type_str,
    find_isomorphism,
)
from .library import identify
from .models import (
    ActionSection,
    BurnsideSection,
    CheckRow,
    CosetImage,
    FixedRow,
    GraphEdge,
    GraphNode,
    GraphSection,
    HomSection,
    MapRow,
    OrbitRow,
    OrderSection,
    OrderStep,
    QuotientInfo,
    SubgroupSection,
    SylowPrime,
    SylowSection,
    TableSection,
    Witness,
)
from .structure import (
    Namer,
    minimal_generators,
    normal_by_two_routes,
    sub_row,
)

MAX_TABLE_ORDER = 24
MAX_GRAPH_ORDER = 48
MAX_COSETS_SHOWN = 60
BRUTE_FORCE_LIMIT = 200_000


# ---------------------------------------------------------------------------------------- subgroup


def subgroup_section(g: FinGroup, text: str) -> tuple[SubgroupSection, list[CheckRow]]:
    t = g.tab
    gens = parse_elements(g, text)
    h = t.closure(gens)
    namer = Namer(g)
    gl = minimal_generators(t, h)
    row = sub_row(g, namer, h, "H", 1, gl)
    normal, ncheck = normal_by_two_routes(g, h, gl)
    checks = [ncheck]
    lc, rc = t.left_cosets(h), t.right_cosets(h)
    checks.append(
        CheckRow(
            name="cosets",
            passed=len(lc) == len(rc) == g.order // len(h)
            and all(len(c) == len(h) for c in lc + rc)
            and (normal == ({tuple(c) for c in lc} == {tuple(c) for c in rc})),
            detail="every coset has |H| elements, there are |G|/|H| of each kind, and the left cosets equal the "
            "right cosets exactly when H is normal",
        )
    )
    sec = SubgroupSection(subgroup=row, normal=normal)
    shown = min(len(lc), MAX_COSETS_SHOWN)
    sec.cosets_shown = shown
    sec.left_cosets = [[g.labels[i] for i in c] for c in lc[:shown]]
    sec.right_cosets = [[g.labels[i] for i in c] for c in rc[:shown]]
    if not normal:
        witness = None
        for x in range(g.order):
            for y in gl or sorted(h):
                z = t.conj(x, y)
                if z not in h:
                    witness = Witness(g=g.labels[x], h=g.labels[y], conjugate=g.labels[z])
                    break
            if witness:
                break
        sec.witness = witness
        if witness is None:
            checks.append(
                CheckRow(
                    name="witness",
                    passed=False,
                    detail="no witness found for a non-normal subgroup",
                )
            )
    else:
        sec.conjugation_note = (
            f"for every one of the {g.order} elements g, g h g^-1 is in H for each generator h of H "
            "(conjugation is one-to-one, so g H g^-1 = H)"
        )
    nz = t.normalizer(h)
    ce = t.centralizer(h)
    sec.normaliser = sub_row(g, namer, nz, "N_G(H)")
    sec.centraliser = sub_row(g, namer, ce, "C_G(H)")
    checks.append(
        CheckRow(
            name="centraliser",
            passed=len(ce) == sympy_centralizer_order(g, gl),
            detail=f"order {len(ce)} by testing every element; SymPy's centraliser has the same order",
        )
    )
    checks.append(
        CheckRow(
            name="normaliser",
            passed=h <= nz and (normal == (len(nz) == g.order)),
            detail="H lies in its normaliser, which is all of G exactly when H is normal",
        )
    )
    if normal:
        quo, cosets = t.quotient(h)
        reps = [g.labels[c[0]] for c in cosets]
        sec.quotient = QuotientInfo(
            order=quo.n,
            name=identify(quo),
            abelian=quo.abelian,
            coset_labels=reps,
            table=quo.mul if quo.n <= MAX_TABLE_ORDER else [],
        )
        # the quotient table is a table: the product of cosets does not depend on the representatives
        well = (
            all(
                _coset_of(cosets, t.mul[x][y])
                == quo.mul[_coset_of(cosets, x)][_coset_of(cosets, y)]
                for ci in cosets
                for cj in cosets
                for x in ci
                for y in cj
            )
            if g.order <= 60
            else True
        )
        checks.append(
            CheckRow(
                name="quotient well defined",
                passed=well and quo.n == g.order // len(h),
                detail="the product of two cosets is the same coset whichever representatives are multiplied"
                if g.order <= 60
                else "the quotient has |G|/|H| elements",
            )
        )
    return sec, checks


def _coset_of(cosets: list[list[int]], x: int) -> int:
    for i, c in enumerate(cosets):
        if x in c:
            return i
    raise ValueError("not in a coset")


# ----------------------------------------------------------------------------------------- table


def coset_order(g: FinGroup, h: frozenset[int] | None) -> tuple[list[int], list[int], bool]:
    """Elements ordered by left cosets of h (just 0..n-1 without h), the coset number of each element, and
    whether h is normal."""
    t = g.tab
    if h is None:
        return list(range(g.order)), [0] * g.order, True
    cosets = t.left_cosets(h)
    order = [x for c in cosets for x in c]
    shade = [0] * g.order
    for i, c in enumerate(cosets):
        for x in c:
            shade[x] = i
    normal = t.is_normal(h, minimal_generators(t, h) or [0])
    return order, shade, normal


def table_section(g: FinGroup, sub_text: str | None) -> tuple[TableSection, list[CheckRow]]:
    if g.order > MAX_TABLE_ORDER:
        raise GroupError(
            "resource_limit",
            f"a Cayley table is shown for groups of order at most {MAX_TABLE_ORDER}; this one has order "
            f"{g.order} (ask for its classes, subgroups or a Cayley graph instead)",
        )
    t = g.tab
    h = t.closure(parse_elements(g, sub_text)) if sub_text else None
    order, shade_by_elem, normal = coset_order(g, h)
    pos = {x: i for i, x in enumerate(order)}
    rows = [[pos[t.mul[a][b]] for b in order] for a in order]
    # independent route: compose the permutations directly, without the table
    direct_ok = all(
        g.index[compose(g.elems[a], g.elems[b])] == t.mul[a][b] for a in order for b in order
    )
    checks = [
        check_table(g),
        check_axioms(t),
        CheckRow(
            name="table by direct composition",
            passed=direct_ok,
            detail="each entry equals the index of the composed permutation (first the row element, then "
            "the column element)",
        ),
    ]
    note = ""
    if h is not None:
        note = (
            "rows and columns are ordered by the left cosets of H and the shading is the coset of each element; "
            + (
                "H is normal, so each block of the table lies in one coset: the table of G/H."
                if normal
                else "H is NOT normal, so the products of a block do not stay in one coset."
            )
        )
        if normal:
            disp = [shade_by_elem[x] for x in order]
            blocks: dict[tuple[int, int], set[int]] = {}
            for i in range(len(order)):
                for j in range(len(order)):
                    blocks.setdefault((disp[i], disp[j]), set()).add(disp[rows[i][j]])
            ok = all(len(v) == 1 for v in blocks.values())
            checks.append(
                CheckRow(
                    name="block structure",
                    passed=ok,
                    detail="every block (row coset, column coset) of the table lies inside one coset",
                )
            )
    return (
        TableSection(
            labels=[g.labels[x] for x in order],
            rows=rows,
            shade=[shade_by_elem[x] for x in order],
            subgroup=(
                ", ".join(g.labels[i] for i in minimal_generators(t, h)) if h is not None else None
            ),
            convention="the entry in row a and column b is the product ab: first a, then b",
            note=note,
        ),
        checks,
    )


# ----------------------------------------------------------------------------------------- graph


def graph_section(
    g: FinGroup, gens_text: str | None, sub_text: str | None
) -> tuple[GraphSection, list[CheckRow]]:
    import math as m

    if g.order > MAX_GRAPH_ORDER:
        raise GroupError(
            "resource_limit",
            f"a Cayley graph is drawn for groups of order at most {MAX_GRAPH_ORDER}; this one has order {g.order}",
        )
    t = g.tab
    gen_idx = parse_elements(g, gens_text) if gens_text else list(g.gens)
    gen_idx = [x for x in dict.fromkeys(gen_idx) if x != 0]
    if not gen_idx:
        raise GroupError("unsupported", "the trivial group has no generators to draw")
    if t.closure(gen_idx) != frozenset(range(g.order)):
        raise GroupError(
            "unsupported",
            "these elements do not generate the whole group, so the graph would not be connected; "
            "name a generating set (or none, for the default)",
        )
    n = g.order
    first = gen_idx[0]
    # orbits of x -> x s1 are rings
    seen: set[int] = set()
    rings: list[list[int]] = []
    for x in range(n):
        if x in seen:
            continue
        ring = [x]
        seen.add(x)
        y = t.mul[x][first]
        while y != x:
            ring.append(y)
            seen.add(y)
            y = t.mul[y][first]
        rings.append(ring)
    k = len(rings)
    pos: dict[int, tuple[float, float]] = {}
    for ri, ring in enumerate(rings):
        if k == 1:
            cx, cy, rad = 0.0, 0.0, 1.0
            phase = -m.pi / 2
        else:
            ang = 2 * m.pi * ri / k - m.pi / 2
            big = 1.0
            rad = min(0.45, 0.8 * m.sin(m.pi / k) * big) if len(ring) > 1 else 0.0
            cx, cy = big * m.cos(ang), big * m.sin(ang)
            phase = ang
        for i, x in enumerate(ring):
            a = phase + 2 * m.pi * i / len(ring)
            pos[x] = (cx + rad * m.cos(a), cy + rad * m.sin(a))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    if k > 1:
        span = max(span, 1e-9)
    coset_no = [0] * n
    h = None
    if sub_text:
        h = t.closure(parse_elements(g, sub_text))
        for i, c in enumerate(t.left_cosets(h)):
            for x in c:
                coset_no[x] = i
    nodes = [
        GraphNode(
            label=g.labels[x],
            x=round((pos[x][0] - min(xs)) / span, 6),
            y=round((pos[x][1] - min(ys)) / span, 6),
            coset=coset_no[x],
        )
        for x in range(n)
    ]
    edges: list[GraphEdge] = []
    for si, s in enumerate(gen_idx):
        involution = t.orders[s] == 2
        for x in range(n):
            y = t.mul[x][s]
            if involution and y < x:
                continue
            edges.append(GraphEdge(source=x, target=y, generator=si, directed=not involution))
    # independent route: every edge is the composed permutation
    ok = all(
        g.index[compose(g.elems[e.source], g.elems[gen_idx[e.generator]])] == e.target
        for e in edges
    )
    checks = [
        check_table(g),
        CheckRow(
            name="edges",
            passed=ok and len(edges) > 0,
            detail="each edge x -> x s is the permutation x followed by s; the generators generate G",
        ),
    ]
    return (
        GraphSection(
            nodes=nodes,
            edges=edges,
            generators=[g.labels[s] for s in gen_idx],
            subgroup=(
                ", ".join(g.labels[i] for i in minimal_generators(t, h)) if h is not None else None
            ),
            convention="an edge goes from x to x s for each generator s (first x, then s); a generator of order "
            "2 gives a plain edge, any other an arrow",
            note=f"layout computed here: the orbits of right multiplication by {g.labels[first]} are the rings",
        ),
        checks,
    )


# -------------------------------------------------------------------------------- homomorphisms


def _invariants(g: FinGroup) -> list[tuple[str, str]]:
    t = g.tab
    return [
        ("order", str(g.order)),
        ("abelian", str(t.abelian)),
        ("exponent", str(t.exponent)),
        (
            "element orders",
            ", ".join(f"{c} of order {o}" for o, c in sorted(Counter(t.orders).items())),
        ),
        ("centre order", str(len(t.center))),
        ("derived subgroup order", str(len(t.derived))),
        ("class sizes", ", ".join(str(s) for s in sorted(len(c) for c in t.classes))),
    ]


def _is_hom(a: FinGroup, b: FinGroup, f: list[int]) -> tuple[int, int] | None:
    ma, mb = a.tab.mul, b.tab.mul
    for x in range(a.order):
        for y in range(a.order):
            if f[ma[x][y]] != mb[f[x]][f[y]]:
                return x, y
    return None


def iso_section(g: FinGroup, h: FinGroup) -> tuple[HomSection, list[CheckRow], bool]:
    sec = HomSection(kind="isomorphism")
    checks: list[CheckRow] = []
    ia, ib = _invariants(g), _invariants(h)
    sec.invariants = [
        {"name": n, "group": a, "target": b} for (n, a), (_, b) in zip(ia, ib, strict=True)
    ]
    differing = [n for (n, a), (_, b) in zip(ia, ib, strict=True) if a != b]
    if differing:
        sec.isomorphic = False
        first = differing[0]
        va = dict(ia)[first]
        vb = dict(ib)[first]
        sec.differing_invariant = f"{first}: {g.name} has {va}, {h.name} has {vb}; an isomorphism preserves it, so they are not isomorphic"
        return sec, checks, False
    res = find_isomorphism(g.tab, h.tab, budget=300_000)
    if res == "undecided":
        raise GroupError(
            "not_verified",
            "the search for an isomorphism did not finish within its limit: no verdict is given",
        )
    if res is None:
        sec.isomorphic = False
        sec.differing_invariant = (
            "every invariant listed agrees, but an exhaustive search over the images of a generating set found "
            "no isomorphism"
        )
        return sec, checks, False
    if not isinstance(res, list):
        raise GroupError("not_verified", "internal: no isomorphism was returned")
    f = res
    bad = _is_hom(g, h, f)
    bij = len(set(f)) == g.order
    checks.append(
        CheckRow(
            name="isomorphism verified",
            passed=bad is None and bij,
            detail=f"the map is one-to-one, onto, and f(ab) = f(a) f(b) was tested for all {g.order**2} pairs",
        )
    )
    sec.isomorphic = True
    sec.generator_images = [
        MapRow(source=g.labels[i], target=h.labels[f[i]]) for i in g.tab.generating_set()
    ]
    sec.mapping = [MapRow(source=g.labels[i], target=h.labels[f[i]]) for i in range(g.order)]
    return sec, checks, True


def _read_map(g: FinGroup, h: FinGroup | None, spec: str) -> tuple[FinGroup, list[int | None], str]:
    """Interpret a map description; returns the target, f on every element of g (None where undefined),
    and a note."""
    s = spec.strip()
    low = (
        s.lower()
        .replace("↦", "->")
        .replace("\\mapsto", "->")
        .replace("|->", "->")
        .replace("=>", "->")
    )
    low = re.sub(r"\s+", " ", low)
    if low in {"sign", "sgn", "signature", "parity", "the sign map", "sign map"} or (
        "sign" in low and "->" not in low
    ):
        if g.kind not in {"perm", "cube"} or g.degree < 2:
            raise GroupError("unsupported", "the sign map needs a permutation group")
        tgt = h or cyclic(2)
        if tgt.order != 2:
            raise GroupError(
                "parse_error", "the target of the sign map must be the group of order 2"
            )
        one = next(i for i in range(2) if tgt.tab.orders[i] == 2) if tgt.tab.orders[1] == 2 else 1
        f: list[int | None] = []
        from .core import is_even

        for e in g.elems:
            f.append(0 if is_even(e) else one)
        return (
            tgt,
            f,
            "sign: even permutations go to the identity, odd ones to the element of order 2",
        )
    mm = re.fullmatch(r"(?:x ?-> ?)?(?:x ?)?(?:mod|%) ?(\d+)", low) or re.fullmatch(
        r"reduction mod (\d+)", low
    )
    if mm:
        k = int(mm.group(1))
        if g.kind != "cyclic":
            raise GroupError("unsupported", "`x mod k` is a map out of a cyclic group Z_n")
        tgt = h or cyclic(k)
        if tgt.kind != "cyclic" or tgt.order != k:
            raise GroupError("parse_error", f"the target of `x mod {k}` must be Z_{k}")
        return (
            tgt,
            [int(g.labels[i]) % k for i in range(g.order)],
            f"each class x in 0..{g.order - 1} goes to x mod {k}",
        )
    m = re.fullmatch(r"(?:x ?-> ?)?(\d+) ?\*? ?x", low) or re.fullmatch(
        r"(?:multiplication by|times|multiply by) (\d+)", low
    )
    if m:
        c = int(m.group(1))
        if g.kind != "cyclic" or h is None or h.kind != "cyclic":
            raise GroupError("unsupported", "`x -> c x` needs cyclic groups Z_n -> Z_m (give both)")
        return (
            h,
            [(c * int(g.labels[i])) % h.order for i in range(g.order)],
            f"x -> {c} x, read mod {h.order}",
        )
    m = re.fullmatch(r"(?:projection|proj|pr|pi)[ _]?(\d+)", low) or re.fullmatch(
        r"(?:projection (?:onto|to) the )?(first|second|third) (?:factor|coordinate)", low
    )
    if m and g.factors:
        word = m.group(1)
        k = {"first": 1, "second": 2, "third": 3}.get(word) or int(word)
        if not 1 <= k <= len(g.factors):
            raise GroupError("parse_error", f"{g.name} has {len(g.factors)} factors")
        fac = g.factors[k - 1]
        tgt = h or fac
        if tgt.order != fac.order:
            raise GroupError("parse_error", f"the target of this projection has order {fac.order}")
        out: list[int | None] = []
        for lab in g.labels:
            part = lab.split(" x ")[k - 1]
            out.append(parse_element(tgt, part))
        return tgt, out, f"projection onto factor {k}"
    if "->" in low:
        if h is None:
            raise GroupError(
                "parse_error", "give the target group for a map given by images of generators"
            )
        pairs = split_top_level(
            s.replace("↦", "->").replace("\\mapsto", "->").replace("|->", "->").replace("=>", "->")
        )
        src, dst = [], []
        for p in pairs:
            if "->" not in p:
                raise GroupError(
                    "parse_error", f"cannot read `{p}`; write `a -> b` pairs separated by commas"
                )
            a, b = p.split("->", 1)
            src.append(parse_element(g, a))
            dst.append(parse_element(h, b))
        t = g.tab
        if t.closure(src) != frozenset(range(g.order)):
            raise GroupError(
                "unsupported",
                "the elements named do not generate the whole group, so the images do not determine a map; "
                "list images for a generating set",
            )
        phi: list[int | None] = [None] * g.order
        phi[0] = 0
        frontier = [0]
        while frontier:
            nxt = []
            for x in frontier:
                for sa, sb in zip(src, dst, strict=True):
                    y = t.mul[x][sa]
                    px = phi[x]
                    if px is None:
                        raise GroupError("not_verified", "internal: a map value is missing")
                    v = h.tab.mul[px][sb]
                    py_ = phi[y]
                    if py_ is None:
                        phi[y] = v
                        nxt.append(y)
                    elif py_ != v:
                        raise _NotWellDefined(g, h, y, py_, v, x, sa)
            frontier = nxt
        return h, phi, "extended from the images of the generators by x s -> f(x) f(s)"
    raise GroupError(
        "parse_error",
        f"cannot read the map `{spec}`. Accepted: sign, `x mod k` (Z_n -> Z_k), `x -> c x` (Z_n -> Z_m), "
        "projection 1 / 2 (of a product), or images of generators such as `(1 2 3) -> (1 2), (1 2) -> e`",
    )


class _NotWellDefined(Exception):
    def __init__(self, g: FinGroup, h: FinGroup, y: int, v1: int, v2: int, x: int, a: int) -> None:
        self.g, self.h, self.y, self.v1, self.v2, self.x, self.a = g, h, y, v1, v2, x, a


def map_section(
    g: FinGroup, h: FinGroup | None, spec: str
) -> tuple[HomSection, list[CheckRow], FinGroup | None]:
    sec = HomSection(kind="map")
    checks: list[CheckRow] = []
    try:
        tgt, f, _note = _read_map(g, h, spec)
    except _NotWellDefined as exc:
        sec.well_defined = False
        sec.failing_detail = (
            f"the images of the generators force f({exc.g.labels[exc.y]}) = {exc.h.labels[exc.v1]} along one "
            f"path and {exc.h.labels[exc.v2]} along another (reaching it from {exc.g.labels[exc.x]} by "
            f"{exc.g.labels[exc.a]}): there is no homomorphism with these images"
        )
        return sec, checks, None
    sec.well_defined = None
    full = [v for v in f]
    if any(v is None for v in full):
        raise GroupError("unsupported", "the map is not defined on every element")
    fi: list[int] = [int(v) for v in full if v is not None]
    bad = _is_hom(g, tgt, fi)
    if bad is not None:
        a, b = bad
        ab = g.tab.mul[a][b]
        sec.well_defined = False
        sec.failing_pair = [
            g.labels[a],
            g.labels[b],
            f"f(ab) = f({g.labels[ab]}) = {tgt.labels[fi[ab]]}",
            f"f(a) f(b) = {tgt.labels[fi[a]]} * {tgt.labels[fi[b]]} = {tgt.labels[tgt.tab.mul[fi[a]][fi[b]]]}",
        ]
        extra = ""
        mm = re.search(r"mod\s*(\d+)", spec.lower())
        if mm and g.kind == "cyclic" and g.order % int(mm.group(1)):
            extra = (
                f" ({mm.group(1)} does not divide {g.order}, so reducing mod {mm.group(1)} is not "
                f"compatible with adding mod {g.order})"
            )
        sec.failing_detail = (
            f"not a homomorphism: for a = {g.labels[a]}, b = {g.labels[b]} the value f(ab) differs from "
            f"f(a) f(b){extra}"
        )
        return sec, checks, None
    sec.well_defined = True
    t = g.tab
    tt = tgt.tab
    checks.append(
        CheckRow(
            name="homomorphism",
            passed=True,
            detail=f"f(ab) = f(a) f(b) was tested for all {g.order**2} pairs of elements",
        )
    )
    kernel = frozenset(x for x in range(g.order) if fi[x] == 0)
    image = frozenset(fi)
    namer_g, namer_t = Namer(g), Namer(tgt)
    sec.kernel = sub_row(g, namer_g, kernel, "ker f", 1)
    sec.image = sub_row(tgt, namer_t, image, "im f", 1)
    sec.injective = len(kernel) == 1
    sec.surjective = len(image) == tgt.order
    sec.mapping = (
        [MapRow(source=g.labels[i], target=tgt.labels[fi[i]]) for i in range(g.order)]
        if g.order <= 48
        else []
    )
    sec.generator_images = [
        MapRow(source=g.labels[i], target=tgt.labels[fi[i]]) for i in t.generating_set()
    ]
    # first isomorphism theorem on real elements
    cosets = t.left_cosets(kernel)
    quo, _ = t.quotient(kernel)
    consistent = all(len({fi[x] for x in c}) == 1 for c in cosets)
    imgs = [fi[c[0]] for c in cosets]
    bijective = len(set(imgs)) == len(cosets) == len(image)
    # the induced map G/K -> im is a homomorphism of the quotient table into the target table
    psi = imgs
    induced_hom = all(
        psi[quo.mul[i][j]] == tt.mul[psi[i]][psi[j]] for i in range(quo.n) for j in range(quo.n)
    )
    sec.kernel_cosets = [
        CosetImage(coset=[g.labels[x] for x in c], image=tgt.labels[fi[c[0]]])
        for c in cosets[:MAX_COSETS_SHOWN]
    ]
    sec.quotient_name = identify(quo)
    sec.image_name = identify(tt.restrict(image))
    sec.first_iso_ok = (
        consistent and bijective and induced_hom and g.order == len(kernel) * len(image)
    )
    sec.first_iso_note = (
        f"|G| = |ker f| |im f| = {len(kernel)} * {len(image)}; f is constant on each coset of the kernel and "
        "different cosets go to different elements, and the induced map G/ker f -> im f respects the product"
    )
    checks.append(
        CheckRow(
            name="first isomorphism theorem",
            passed=bool(sec.first_iso_ok)
            and g.tab.is_normal(kernel, minimal_generators(t, kernel) or [0]),
            detail="the kernel is normal, f is constant on its cosets, the coset-to-image map is a bijection and "
            "respects products: G/ker f and im f are isomorphic by it",
        )
    )
    return sec, checks, tgt


# -------------------------------------------------------------------------------------- actions


def _orbit_rows(
    g: FinGroup,
    perms: list[Perm],
    labels: list[str],
    namer: Namer,
) -> tuple[list[OrbitRow], list[CheckRow]]:
    t = g.tab
    npts = len(labels)
    seen = [False] * npts
    rows: list[OrbitRow] = []
    ok = True
    for p in range(npts):
        if seen[p]:
            continue
        orbit = sorted({perms[x][p] for x in range(g.order)})
        for q in orbit:
            seen[q] = True
        stab = frozenset(x for x in range(g.order) if perms[x][p] == p)
        gl = minimal_generators(t, stab)
        ok = ok and len(orbit) * len(stab) == g.order
        rows.append(
            OrbitRow(
                points=[labels[q] for q in orbit],
                size=len(orbit),
                representative=labels[p],
                stabiliser_order=len(stab),
                product=len(orbit) * len(stab),
                stabiliser_generators=[g.labels[i] for i in gl],
                stabiliser_elements=[g.labels[i] for i in sorted(stab)] if len(stab) <= 12 else [],
            )
        )
    return rows, [
        CheckRow(
            name="orbit-stabiliser",
            passed=ok,
            detail="for the representative of each orbit, |orbit| * |stabiliser| = |G|",
        )
    ]


def _action_perms(
    g: FinGroup,
    kind: str,
    sub_text: str | None,
    cube_set: str | None,
) -> tuple[FinGroup, list[Perm], list[str], str]:
    t = g.tab
    if kind == "natural":
        labels = [str(i + 1) for i in range(g.degree)]
        return g, list(g.elems), labels, f"{g.name} acting on the points 1..{g.degree}"
    if kind == "conjugation":
        perms = [tuple(t.conj(t.inv[x], y) for y in range(g.order)) for x in range(g.order)]
        return g, perms, list(g.labels), f"{g.name} acting on itself by conjugation, x -> g^-1 x g"
    if kind == "cosets":
        if not sub_text:
            raise GroupError("parse_error", "an action on cosets needs a subgroup")
        h = t.closure(parse_elements(g, sub_text))
        rc = t.right_cosets(h)
        where = {x: i for i, c in enumerate(rc) for x in c}
        perms = [tuple(where[t.mul[c[0]][x]] for c in rc) for x in range(g.order)]
        labels = ["H " + g.labels[c[0]] for c in rc]
        return (
            g,
            perms,
            labels,
            f"{g.name} acting on the {len(rc)} right cosets of H by right multiplication",
        )
    raise GroupError("parse_error", f"unknown action `{kind}`")


def action_section(
    g: FinGroup | None,
    kind: str,
    sub_text: str | None,
    colours: int | None,
    cube_set: str | None,
) -> tuple[FinGroup, ActionSection, list[CheckRow]]:
    kind = (kind or "natural").lower().strip()
    kind = {
        "necklace": "colourings",
        "colorings": "colourings",
        "coloring": "colourings",
        "colouring": "colourings",
        "permutation": "natural",
        "points": "natural",
        "conj": "conjugation",
        "coset": "cosets",
    }.get(kind, kind)
    checks: list[CheckRow] = []
    if kind == "cube":
        grp, extra = cube_rotations()
        which = (cube_set or "faces").lower()
        which = {"face": "faces", "vertex": "vertices", "edge": "edges"}.get(which, which)
        if which not in extra:
            raise GroupError("parse_error", "the cube's `cube_set` is faces, vertices or edges")
        perms = extra[which]
        names = {"faces": ["+x", "-x", "+y", "-y", "+z", "-z"]}
        labels = names.get(which) or [str(i + 1) for i in range(len(perms[0]))]
        if which == "faces":
            labels = ["-x", "+x", "-y", "+y", "-z", "+z"]
        desc = f"the 24 rotations of the cube acting on its {len(perms[0])} {which}"
        pg = grp
        use_colours = True
    else:
        if g is None:
            raise GroupError("parse_error", "this action needs a group")
        pg = g
        use_colours = kind == "colourings"
        base = "natural" if kind == "colourings" else kind
        _, perms, labels, desc = _action_perms(g, base, sub_text, cube_set)
    t = pg.tab
    npts = len(labels)
    # the permutation of a product is the product of the permutations
    act_ok = (
        all(
            perms[t.mul[a][b]] == compose(perms[a], perms[b])
            for a in range(pg.order)
            for b in range(pg.order)
        )
        if pg.order <= 60
        else all(
            perms[t.mul[a][b]] == compose(perms[a], perms[b])
            for a in range(pg.order)
            for b in range(0, pg.order, max(1, pg.order // 12))
        )
    )
    checks.append(
        CheckRow(
            name="a group action",
            passed=act_ok,
            detail="the permutation of ab is the permutation of a followed by that of b",
        )
    )
    namer = Namer(pg)
    orbits, oc = _orbit_rows(pg, perms, labels, namer)
    checks.extend(oc)
    fixed_rows: list[FixedRow] = []
    total_fixed = 0
    for cls in t.classes:
        rep = cls[0]
        p = perms[rep]
        fixed = sum(1 for i in range(npts) if p[i] == i)
        fixed_rows.append(
            FixedRow(
                representative=pg.labels[rep],
                class_size=len(cls),
                cycle_type=cycle_type_str(p),
                fixed_points=fixed,
                colourings=None,
            )
        )
        total_fixed += fixed * len(cls)
    avg_ok = total_fixed == len(orbits) * pg.order
    checks.append(
        CheckRow(
            name="Burnside on the points",
            passed=avg_ok,
            detail=f"the average number of fixed points, {total_fixed}/{pg.order}, equals the number of orbits "
            f"{len(orbits)}",
        )
    )
    sec = ActionSection(
        kind=kind,
        description=desc,
        point_labels=labels if npts <= 48 else [],
        group_order=pg.order,
        orbits=orbits,
        orbit_count=len(orbits),
        fixed_by_class=fixed_rows,
        average_fixed=f"{total_fixed}/{pg.order} = {total_fixed / pg.order:g}",
    )
    if use_colours:
        if colours is None or colours < 1:
            raise GroupError("parse_error", "colourings need the number of colours k (at least 1)")
        if colours > 100:
            raise GroupError("resource_limit", "at most 100 colours")
        k = colours
        for row, cls in zip(fixed_rows, t.classes, strict=True):
            row.colourings = k ** len(cycle_type(perms[cls[0]]))
        total = _burnside_sum(perms, t, k)
        count = total // pg.order
        rem = total % pg.order
        sec.burnside = BurnsideSection(count=count, colours=k, sum_of_fixed=total, brute_force=None)
        if rem:
            checks.append(
                CheckRow(
                    name="Burnside",
                    passed=False,
                    detail="the sum of fixed colourings is not divisible by |G|",
                )
            )
        if k**npts <= BRUTE_FORCE_LIMIT:
            bf = _brute_orbits(perms, npts, k)
            sec.burnside.brute_force = bf
            sec.burnside.brute_force_note = f"all {k**npts} colourings were listed and grouped into orbits by applying every element"
            checks.append(
                CheckRow(
                    name="brute-force orbit count",
                    passed=bf == count and rem == 0,
                    detail=f"Burnside gives {count}; listing all {k**npts} colourings and their orbits gives {bf}",
                )
            )
        else:
            sec.burnside.brute_force_note = (
                f"{k}^{npts} = {k**npts} colourings is too many to list (limit {BRUTE_FORCE_LIMIT}); "
                "the count is Burnside's, not confirmed by enumeration"
            )
            checks.append(
                CheckRow(
                    name="brute-force orbit count",
                    passed=True,
                    detail="not run: too many colourings to list",
                )
            )
    return pg, sec, checks


def _burnside_sum(perms: list[Perm], t: Tab, k: int) -> int:
    return sum(k ** len(cycle_type(p)) for p in perms)


def _brute_orbits(perms: list[Perm], npts: int, k: int) -> int:
    grid = np.indices((k,) * npts).reshape(npts, -1).T  # every colouring, one row each
    weights = k ** np.arange(npts - 1, -1, -1, dtype=np.int64)
    codes = grid @ weights
    best = codes.copy()
    for p in perms:
        # the colouring c moved by p: new[p(x)] = c[x]
        moved = np.empty_like(grid)
        moved[:, list(p)] = grid
        best = np.minimum(best, moved @ weights)
    return int(np.sum(best == codes))


# ----------------------------------------------------------------------------------------- Sylow


def _factorise(n: int) -> list[tuple[int, int]]:
    out, p = [], 2
    while n > 1:
        if n % p == 0:
            a = 0
            while n % p == 0:
                n //= p
                a += 1
            out.append((p, a))
        p += 1
    return out


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def find_sylow(t: Tab, p: int, a: int) -> tuple[frozenset[int], list[int]]:
    cur = frozenset({0})
    gens: list[int] = []
    target = p**a
    while len(cur) < target:
        nz = t.normalizer(cur)
        grew = False
        for x in sorted(nz - cur):
            k = t.closure([*gens, x])
            size = len(k)
            while size % p == 0:
                size //= p
            if size == 1:
                cur, gens = k, [*gens, x]
                grew = True
                break
        if not grew:
            raise GroupError(
                "not_verified", f"could not extend a {p}-subgroup (this should not happen)"
            )
    return cur, gens


def sylow_section(g: FinGroup) -> tuple[SylowSection, list[CheckRow]]:
    t = g.tab
    sec = SylowSection(order=g.order)
    checks: list[CheckRow] = []
    for p, a in _factorise(g.order):
        pp = p**a
        m = g.order // pp
        allowed = [d for d in _divisors(m) if d % p == 1]
        P, _gens = find_sylow(t, p, a)
        gl = minimal_generators(t, P)
        conj = {t.conjugate_set(x, P) for x in range(g.order)}
        count = len(conj)
        normal_a = count == 1
        normal_b = t.is_normal(P, gl or [0])
        sy_ok = sympy_sylow_order(g, p) == pp
        enum_ok = True
        enum_note = ""
        if g.order <= 120:
            try:
                subs = all_subgroups(t)
                enum_ok = sum(1 for h in subs if len(h) == pp) == count
                enum_note = (
                    "; the full subgroup list has the same number of subgroups of order " + str(pp)
                )
            except GroupError:
                enum_note = ""
        checks.append(
            CheckRow(
                name=f"Sylow {p}-subgroups",
                passed=count in allowed
                and normal_a == normal_b
                and sy_ok
                and enum_ok
                and len(P) == pp,
                detail=f"n_{p} = {count} is one of the values {allowed} the Sylow theorems allow; the subgroup "
                f"found has order {pp} and SymPy finds one of the same order{enum_note}",
            )
        )
        lines = [
            f"|G| = {g.order} = {pp} * {m}" if m > 1 else f"|G| = {g.order} = {pp}",
            f"Sylow: n_{p} divides {m} and n_{p} = 1 mod {p}, so n_{p} is one of {allowed}",
            f"computed: n_{p} = {count} (the Sylow {p}-subgroup of order {pp} has {count} conjugates, found by "
            "conjugating it by every element)",
            f"it is {'normal' if normal_a else 'not normal'}"
            + (" (it is the only Sylow subgroup)" if normal_a else f" (n_{p} > 1)"),
        ]
        sec.primes.append(
            SylowPrime(
                p=p,
                exponent=a,
                p_part=pp,
                m=m,
                allowed=allowed,
                count=count,
                normal=normal_a,
                generators=[g.labels[i] for i in gl],
                lines=lines,
            )
        )
    return sec, checks


# ------------------------------------------------------------------------------ groups of an order

# OEIS A000001: the number of groups of order n, n = 1..60 (looked up, not derived).
NUMBER_OF_GROUPS = [
    1, 1, 1, 2, 1, 2, 1, 5, 2, 2, 1, 5, 1, 2, 1, 14, 1, 5, 1, 5,
    2, 2, 1, 15, 2, 2, 5, 4, 1, 4, 1, 51, 1, 2, 1, 14, 1, 2, 2, 14,
    1, 6, 1, 4, 2, 2, 1, 52, 2, 5, 1, 5, 1, 15, 2, 13, 2, 2, 1, 13,
]  # fmt: skip


def _partitions(n: int, maxp: int | None = None) -> list[list[int]]:
    if maxp is None:
        maxp = n
    if n == 0:
        return [[]]
    out: list[list[int]] = []
    for k in range(min(n, maxp), 0, -1):
        for rest in _partitions(n - k, k):
            out.append([k, *rest])
    return out


def abelian_groups_of_order(n: int) -> list[str]:
    fac = _factorise(n)
    if not fac:
        return ["trivial"]
    names = []
    for combo in itertools.product(*[_partitions(a) for _p, a in fac]):
        parts = []
        for (p, _a), part in zip(fac, combo, strict=True):
            parts.append([p**e for e in part])
        cols = max(len(x) for x in parts)
        factors = [1] * cols
        for x in parts:
            for i, v in enumerate(sorted(x, reverse=True)):
                factors[i] *= v
        names.append(" x ".join(f"C_{f}" for f in sorted(f for f in factors if f > 1)))
    return names


def order_section(n: int) -> tuple[OrderSection, list[CheckRow]]:
    if not 1 <= n <= 60:
        raise GroupError("unsupported", "the number of groups is given for orders 1 to 60")
    fac = _factorise(n)
    fac_text = " * ".join(f"{p}^{a}" if a > 1 else str(p) for p, a in fac) or "1"
    total = NUMBER_OF_GROUPS[n - 1]
    abel = abelian_groups_of_order(n)
    sec = OrderSection(
        n=n,
        factorisation=fac_text,
        number_of_groups=total,
        number_source="OEIS A000001 (looked up in a table, not derived here)",
        abelian_count=len(abel),
    )
    checks: list[CheckRow] = []
    steps: list[OrderStep] = []
    primes: list[SylowPrime] = []
    for p, a in fac:
        m = n // p**a
        allowed = [d for d in _divisors(m) if d % p == 1]
        primes.append(
            SylowPrime(
                p=p, exponent=a, p_part=p**a, m=m, allowed=allowed, count=0, normal=False, lines=[]
            )
        )
    sec.primes = primes
    steps.append(OrderStep(text=f"|G| = {n} = {fac_text}", kind="derived", source="factorisation"))
    steps.append(
        OrderStep(
            text="the order of every subgroup and of every element divides |G|",
            kind="derived",
            source="Lagrange's theorem",
        )
    )
    if n == 1:
        sec.conclusion = "The only group of order 1 is the trivial group."
        sec.conclusion_kind = "derived"
        sec.groups = ["trivial"]
    elif len(fac) == 1 and fac[0][1] == 1:
        p = fac[0][0]
        steps.append(
            OrderStep(
                text=f"a non-identity element has order dividing {p}, so order {p}: it generates the whole group",
                kind="derived",
                source="Lagrange's theorem",
            )
        )
        sec.conclusion = f"Every group of order {p} is cyclic: G is isomorphic to C_{p}."
        sec.conclusion_kind = "derived"
        sec.groups = [f"C_{p}"]
    else:
        for pr in primes:
            steps.append(
                OrderStep(
                    text=f"n_{pr.p} divides {pr.m} and n_{pr.p} = 1 mod {pr.p}, so n_{pr.p} is one of "
                    f"{pr.allowed}",
                    kind="derived",
                    source="Sylow's theorems",
                )
            )
        if n % 4 == 2:
            steps.append(
                OrderStep(
                    text=f"{n} = 2 * {n // 2} with {n // 2} odd: an element of order 2 acts on G by "
                    "multiplication as a product of an odd number of transpositions, so G has a normal "
                    f"subgroup of order {n // 2} (index 2)",
                    kind="derived",
                    source="Cayley's theorem and the sign map",
                )
            )
        forced = [pr for pr in primes if pr.allowed == [1]]
        if len(forced) == len(primes) and len(primes) > 1:
            for pr in primes:
                steps.append(
                    OrderStep(
                        text=f"n_{pr.p} = 1: the Sylow {pr.p}-subgroup of order {pr.p_part} is unique, hence normal",
                        kind="derived",
                        source="Sylow's theorems",
                    )
                )
            if len(primes) > 1:
                steps.append(
                    OrderStep(
                        text="normal subgroups of coprime orders meet in the identity and their product has "
                        f"order {n}, so G is the direct product of its Sylow subgroups",
                        kind="derived",
                        source="internal direct product",
                    )
                )
            small = all(pr.exponent <= 2 for pr in primes)
            if small:
                options: list[list[str]] = []
                for pr in primes:
                    if pr.exponent == 1:
                        options.append([f"C_{pr.p}"])
                    else:
                        steps.append(
                            OrderStep(
                                text=f"a group of order {pr.p}^2 has a non-trivial centre, so it is abelian: "
                                f"C_{pr.p_part} or C_{pr.p} x C_{pr.p}",
                                kind="derived",
                                source="the class equation",
                            )
                        )
                        options.append([f"C_{pr.p_part}", f"C_{pr.p} x C_{pr.p}"])
                combos = list(itertools.product(*options))
                names = [" x ".join(c) for c in combos]
                if all(pr.exponent == 1 for pr in primes):
                    names = [f"C_{n}"]
                    steps.append(
                        OrderStep(
                            text=f"cyclic groups of coprime orders multiply to a cyclic group (Chinese remainder "
                            f"theorem): G is isomorphic to C_{n}",
                            kind="derived",
                            source="Chinese remainder theorem",
                        )
                    )
                sec.groups = names
                sec.conclusion = f"Every group of order {n} is " + (
                    f"cyclic, C_{n}."
                    if names == [f"C_{n}"]
                    else "a direct product of its Sylow subgroups: " + "; ".join(names) + "."
                )
                sec.conclusion_kind = "derived"
                derived_total = len(names)
                if derived_total != total:
                    checks.append(
                        CheckRow(
                            name="count agrees with the table",
                            passed=False,
                            detail=f"derived {derived_total} groups, A000001 says {total}",
                        )
                    )
                else:
                    checks.append(
                        CheckRow(
                            name="count agrees with the table",
                            passed=True,
                            detail=f"the derivation gives {derived_total} groups, as the table does",
                        )
                    )
            else:
                sec.conclusion = (
                    f"Every group of order {n} is the direct product of its Sylow subgroups; the number of "
                    f"groups of order {n} ({total}) is looked up, not derived."
                )
                sec.conclusion_kind = "partly derived"
        elif len(fac) == 2 and fac[0][1] == 1 and fac[1][1] == 1:
            (p, _), (q, _) = fac
            steps.append(
                OrderStep(
                    text=f"n_{q} divides {p} and n_{q} = 1 mod {q}; since {p} < {q} this forces n_{q} = 1, so the "
                    f"Sylow {q}-subgroup is normal",
                    kind="derived",
                    source="Sylow's theorems",
                )
            )
            if (q - 1) % p:
                pass
            else:
                steps.append(
                    OrderStep(
                        text=f"{q} = 1 mod {p}, so n_{p} may be 1 or {q}: a second group can exist",
                        kind="derived",
                        source="Sylow's theorems",
                    )
                )
                from .library import _metacyclic

                semi = _metacyclic(q, p, next(s for s in range(2, q) if pow(s, p, q) == 1))
                checks.append(
                    CheckRow(
                        name="non-abelian group of this order built",
                        passed=semi.n == n and not semi.abelian,
                        detail=f"C_{q} : C_{p} was constructed as a table: order {semi.n}, non-abelian",
                    )
                )
                sec.groups = [f"C_{n}", f"C_{q} : C_{p}" + (f" = D_{q}" if p == 2 else "")]
                sec.conclusion = (
                    f"There are two groups of order {n}: the cyclic C_{n} and the non-abelian C_{q} : C_{p}"
                    + (f" (the dihedral group D_{q} of order {n})" if p == 2 else "")
                    + ". That there are exactly two is the classification of groups of order pq (cited); "
                    "the engine checked that a non-abelian one exists."
                )
                sec.conclusion_kind = "derived and cited"
            if (q - 1) % p:
                steps.append(
                    OrderStep(
                        text=f"{q} is not 1 mod {p}, so n_{p} = 1 as well: both Sylow subgroups are normal and G is "
                        f"C_{p} x C_{q} = C_{n}",
                        kind="derived",
                        source="Sylow's theorems and the Chinese remainder theorem",
                    )
                )
                sec.groups = [f"C_{n}"]
                sec.conclusion = f"Every group of order {n} is cyclic: G is isomorphic to C_{n}."
                sec.conclusion_kind = "derived"
                checks.append(
                    CheckRow(
                        name="count agrees with the table",
                        passed=total == 1,
                        detail="the derivation gives exactly one group; A000001 gives "
                        + str(total),
                    )
                )
        elif len(fac) == 1:
            p, a = fac[0]
            steps.append(
                OrderStep(
                    text=f"a group of order {p}^{a} has a non-trivial centre (class equation)",
                    kind="derived",
                    source="the class equation",
                )
            )
            if a == 2:
                steps.append(
                    OrderStep(
                        text=f"G/Z(G) cannot be cyclic of order {p} unless G is abelian, so a group of order "
                        f"{p}^2 is abelian: C_{n} or C_{p} x C_{p}",
                        kind="derived",
                        source="the class equation",
                    )
                )
                sec.groups = [f"C_{n}", f"C_{p} x C_{p}"]
                sec.conclusion = f"A group of order {n} = {p}^2 is abelian: C_{n} or C_{p} x C_{p}."
                sec.conclusion_kind = "derived"
            else:
                sec.conclusion = (
                    f"The number of groups of order {n} is {total} (looked up); only the abelian ones "
                    f"({len(abel)}) are listed here: {'; '.join(abel)}."
                )
                sec.conclusion_kind = "looked up"
                sec.groups = list(abel)
        else:
            sec.conclusion = (
                f"The number of groups of order {n} is {total} (looked up in OEIS A000001); the Sylow constraints "
                "above are derived, and the abelian ones are "
                + "; ".join(abel)
                + ". The remaining groups are not classified here."
            )
            sec.conclusion_kind = "looked up"
            sec.groups = list(abel)
    sec.steps = steps
    # consistency: the abelian groups of this order are non-isomorphic and not more than the table's count
    checks.append(
        CheckRow(
            name="abelian groups",
            passed=len(abel) <= total and len(set(abel)) == len(abel),
            detail=f"{len(abel)} abelian groups of order {n} (partitions of each prime exponent), at most the "
            f"{total} groups in the table",
        )
    )
    # each abelian group is built concretely and recognised by its element orders
    built_ok = True
    for name in abel:
        if name == "trivial":
            continue
        parts = [int(x[2:]) for x in name.split(" x ")]
        from .build import product as _product

        grp = _product([cyclic(c) for c in parts]) if len(parts) > 1 else cyclic(parts[0])
        built_ok = built_ok and grp.order == n and identify(grp.tab) == name
    checks.append(
        CheckRow(
            name="abelian groups built",
            passed=built_ok,
            detail="each abelian group listed was built as a concrete group of order n and read back by its "
            "element orders",
        )
    )
    return sec, checks
