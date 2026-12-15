"""Shared structure computations: rows for subgroups, describe, quotients, composition series."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from functools import lru_cache

from .build import FinGroup
from .checks import (
    check_axioms,
    check_centre_and_derived,
    check_class_equation,
    check_classes,
    check_table,
    sympy_normal,
    sympy_solvable,
)
from .core import (
    GroupError,
    Tab,
    all_subgroups,
    derived_series,
    normal_subgroups,
    subgroup_conjugacy,
)
from .library import identify
from .models import (
    CheckRow,
    ClassRow,
    CompositionStep,
    Describe,
    ElementRow,
    GroupInfo,
    OrderCount,
    QuotientRow,
    SubRow,
)

MAX_LISTED_ELEMENTS = 120
SUBGROUP_ENUM_LIMIT = 120
MAX_ROWS = 40
LIST_SUBGROUP_ELEMENTS = 24


def group_info(g: FinGroup, identified: bool = False) -> GroupInfo:
    t = g.tab
    elems = []
    if g.order <= MAX_LISTED_ELEMENTS:
        elems = [
            ElementRow(index=i, label=g.labels[i], cycles=g.cycles(i), order=t.orders[i])
            for i in range(g.order)
        ]
    return GroupInfo(
        name=g.name,
        name_latex=g.name_latex,
        order=g.order,
        degree=g.degree,
        convention=g.convention,
        abelian=t.abelian,
        cyclic=t.cyclic,
        exponent=t.exponent,
        generators=[g.labels[i] for i in g.gens],
        identified_as=identify(t) if identified else None,
        elements=elems,
    )


@lru_cache(maxsize=4096)
def _name_cached(table_id: int, subset: frozenset[int]) -> str:
    return ""


class Namer:
    """Caches the identification of subgroups and quotients of one group."""

    def __init__(self, g: FinGroup) -> None:
        self.g = g
        self.cache: dict[frozenset[int], str] = {}

    def of(self, subset: frozenset[int]) -> str:
        if subset not in self.cache:
            self.cache[subset] = identify(self.g.tab.restrict(subset))
        return self.cache[subset]


def minimal_generators(t: Tab, subset: frozenset[int], hint: list[int] | None = None) -> list[int]:
    """A small generating list of a subgroup (greedy from its largest element orders)."""
    if len(subset) == 1:
        return []
    order = sorted(subset - {0}, key=lambda x: (-t.orders[x], x))
    gens: list[int] = []
    cur = frozenset({0})
    for x in order:
        if x in cur:
            continue
        gens.append(x)
        cur = t.closure(gens)
        if cur == subset:
            break
    return gens


def sub_row(
    g: FinGroup,
    namer: Namer,
    subset: frozenset[int],
    sid: str,
    conjugates: int = 1,
    gens: list[int] | None = None,
) -> SubRow:
    t = g.tab
    gl = gens if gens is not None else minimal_generators(t, subset)
    normal = t.is_normal(subset, gl or [0])
    sub = t.restrict(subset)
    return SubRow(
        id=sid,
        order=len(subset),
        index=g.order // len(subset),
        conjugates=conjugates,
        normal=normal,
        cyclic=sub.cyclic,
        abelian=sub.abelian,
        name=namer.of(subset),
        generators=[g.labels[i] for i in gl],
        elements=[g.labels[i] for i in sorted(subset)]
        if len(subset) <= LIST_SUBGROUP_ELEMENTS
        else [],
    )


def composition(
    g: FinGroup, namer: Namer
) -> tuple[list[CompositionStep], list[str], list[CheckRow]]:
    t = g.tab
    cur = frozenset(range(g.order))
    steps: list[CompositionStep] = []
    factors: list[str] = []
    checks: list[CheckRow] = []
    ok = True
    while True:
        gens = minimal_generators(t, cur)
        steps.append(
            CompositionStep(
                name=namer.of(cur),
                order=len(cur),
                generators=[g.labels[i] for i in gens],
            )
        )
        if len(cur) == 1:
            break
        order_list = sorted(cur)
        sub = t.restrict(cur)
        norms = normal_subgroups(sub)
        proper = [n for n in norms if len(n) < len(cur)]
        best = max(proper, key=len)
        m = frozenset(order_list[i] for i in best)
        quo, _ = sub.quotient(best)
        qn = normal_subgroups(quo)
        simple = len(qn) == 2
        ok = ok and simple
        name = identify(quo)
        steps[-1].factor = name
        factors.append(name)
        cur = m
    checks.append(
        CheckRow(
            name="composition series",
            passed=ok,
            detail="each step is a largest proper normal subgroup of the one above; each factor group has "
            "only the trivial and the whole group as normal subgroups",
        )
    )
    return steps, factors, checks


def describe(g: FinGroup) -> tuple[Describe, list[CheckRow]]:
    t = g.tab
    namer = Namer(g)
    checks: list[CheckRow] = [
        check_table(g),
        check_axioms(t),
        check_class_equation(t),
        check_classes(g),
        *check_centre_and_derived(g),
    ]
    d = Describe()
    d.order_counts = [OrderCount(order=o, count=c) for o, c in sorted(Counter(t.orders).items())]
    for cls in sorted(t.classes, key=lambda c: (len(c), t.orders[c[0]], c[0])):
        d.classes.append(
            ClassRow(
                size=len(cls),
                order=t.orders[cls[0]],
                representative=g.labels[cls[0]],
                members=[g.labels[i] for i in cls[:12]],
            )
        )
    d.center = sub_row(g, namer, t.center, "Z")
    d.derived = sub_row(g, namer, t.derived, "G'")
    # subgroups
    subs: dict[frozenset[int], list[int]] | None = None
    if g.order <= SUBGROUP_ENUM_LIMIT:
        try:
            subs = all_subgroups(t)
        except GroupError as exc:
            d.subgroups_note = (
                f"{exc.message}: the subgroups are not listed (a group this rich has too many to read); "
                "normal subgroups and classes are still computed"
            )
    else:
        d.subgroups_note = (
            f"subgroups are enumerated only for groups of order at most {SUBGROUP_ENUM_LIMIT}; "
            "the conjugacy classes, centre, derived subgroup and normal subgroups are computed"
        )
    if subs is not None:
        cls_of = subgroup_conjugacy(t, subs)
        by_class: dict[int, list[frozenset[int]]] = {}
        for h, c in cls_of.items():
            by_class.setdefault(c, []).append(h)
        reps = sorted(
            (min(hs, key=lambda s: sorted(s)) for hs in by_class.values()),
            key=lambda s: (len(s), sorted(s)),
        )
        d.subgroup_total = len(subs)
        d.subgroup_class_total = len(reps)
        d.subgroup_counts_by_order = [
            OrderCount(order=o, count=c) for o, c in sorted(Counter(len(h) for h in subs).items())
        ]
        rows = []
        for i, h in enumerate(reps[:MAX_ROWS]):
            rows.append(sub_row(g, namer, h, f"H{i + 1}", len(by_class[cls_of[h]]), subs.get(h)))
        d.subgroup_classes = rows
        if len(reps) > MAX_ROWS:
            d.subgroups_note = f"{len(reps)} classes of conjugate subgroups; the first {MAX_ROWS} (by order) are listed"
        checks.extend(_subgroup_checks(g, subs, cls_of))
    # normal subgroups
    try:
        norms = normal_subgroups(t)
    except GroupError as exc:
        norms = {}
        d.subgroups_note += (
            " " if d.subgroups_note else ""
        ) + f"normal subgroups not listed ({exc.message})"
    if norms:
        ordered = sorted(norms, key=lambda s: (len(s), sorted(s)))
        by_name_ids = {}
        for i, h in enumerate(ordered):
            by_name_ids[h] = f"N{i + 1}"
        for h in ordered[:MAX_ROWS]:
            row = sub_row(g, namer, h, by_name_ids[h], 1)
            d.normal_subgroups.append(row)
            quo, _ = t.quotient(h)
            d.quotients.append(
                QuotientRow(
                    normal_id=row.id,
                    normal_name=row.name,
                    normal_order=row.order,
                    quotient_order=quo.n,
                    quotient_name=identify(quo),
                    abelian=quo.abelian,
                )
            )
        # second route for normality: union of conjugacy classes
        bad = [h for h in ordered if not t.is_normal_by_classes(h)]
        checks.append(
            CheckRow(
                name="normal subgroups",
                passed=not bad
                and (
                    subs is None
                    or {h for h in subs if t.is_normal(h, subs[h] or [0])} == set(norms)
                ),
                detail=f"{len(norms)} found as joins of conjugacy classes; each is a union of classes, "
                "and (when all subgroups were enumerated) they are exactly the subgroups kept by "
                "every conjugation",
            )
        )
        d.simple = len(norms) == 2 and g.order > 1
    else:
        d.simple = False
    series = derived_series(t)
    d.derived_series = [f"{namer.of(s)} (order {len(s)})" for s in series]
    d.solvable = len(series[-1]) == 1
    sp_solv = sympy_solvable(g)
    checks.append(
        CheckRow(
            name="solvable",
            passed=sp_solv == d.solvable,
            detail="the derived series reaches the trivial group exactly when SymPy's solvability test says so",
        )
    )
    steps, factors, comp_checks = composition(g, namer)
    d.composition_series = steps
    d.composition_factors = factors
    checks.extend(comp_checks)
    sizes = [s.order for s in steps]
    prod_ok = all(a % b == 0 for a, b in itertools.pairwise(sizes))
    checks.append(
        CheckRow(
            name="Jordan-Holder orders",
            passed=prod_ok
            and math.prod(sizes[i] // sizes[i + 1] for i in range(len(sizes) - 1)) == g.order,
            detail="the orders of the composition factors multiply to |G|",
        )
    )
    return d, checks


def _subgroup_checks(
    g: FinGroup, subs: dict[frozenset[int], list[int]], cls_of: dict[frozenset[int], int]
) -> list[CheckRow]:
    t = g.tab
    rows: list[CheckRow] = []
    n = g.order
    # every listed subgroup is closed (every product of two members is a member) and its order divides |G|
    closed = all(all(t.mul[a][b] in h for a in h for b in h) and n % len(h) == 0 for h in subs)
    rows.append(
        CheckRow(
            name="subgroups closed",
            passed=closed,
            detail=f"all {len(subs)} subgroups contain every product of two of their elements, "
            "and their orders divide |G| (Lagrange)",
        )
    )
    # the number of cyclic subgroups of order d equals (elements of order d) / phi(d)
    counts = Counter(t.orders)
    cyc_found: Counter[int] = Counter()
    for h in subs:
        if any(t.orders[x] == len(h) for x in h):
            cyc_found[len(h)] += 1
    expect = {d: c // _phi(d) for d, c in counts.items()}
    rows.append(
        CheckRow(
            name="cyclic subgroup count",
            passed=dict(cyc_found) == {d: v for d, v in expect.items()},
            detail="for each d, the cyclic subgroups of order d number (elements of order d) / phi(d)",
        )
    )
    # completeness: the subgroup generated by any two elements is in the list
    rng = random.Random(3)  # noqa: S311 - deterministic sampling, not cryptographic
    if n <= 60:
        pairs = [(a, b) for a in range(n) for b in range(a, n)]
    else:
        pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(2500)]
    complete = all(t.closure([a, b]) in subs for a, b in pairs)
    rows.append(
        CheckRow(
            name="subgroup list complete",
            passed=complete,
            detail=(
                "the subgroup generated by every pair of elements"
                if n <= 60
                else "the subgroup generated by each of 2500 random pairs"
            )
            + " is in the list",
        )
    )
    return rows


def _phi(n: int) -> int:
    return sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)


def normal_by_two_routes(g: FinGroup, h: frozenset[int], gens: list[int]) -> tuple[bool, CheckRow]:
    t = g.tab
    a = t.is_normal(h, gens or [0])
    b = t.is_normal_by_classes(h)
    c = sympy_normal(g, gens)
    return a, CheckRow(
        name="normality",
        passed=a == b == c,
        detail="conjugating the generators by every element, being a union of conjugacy classes, and SymPy's "
        "is_normal give the same answer",
    )
