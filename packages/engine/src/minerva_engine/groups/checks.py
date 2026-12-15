"""Independent cross-checks of the table-and-set computations: SymPy's permutation multiplication and group
algorithms are used only here, as a second route that shares no code with `core.py`."""

from __future__ import annotations

import random

from sympy.combinatorics import Permutation, PermutationGroup

from .build import FinGroup
from .core import Tab
from .models import CheckRow

FULL_PAIRS = 120  # check every pair of elements up to this order, a seeded sample above it
SAMPLE_PAIRS = 20_000


def _sp(p: tuple[int, ...]) -> Permutation:
    return Permutation(list(p), size=len(p))


def check_table(g: FinGroup) -> CheckRow:
    """The multiplication table against SymPy's product of the same permutations (`p*q` is first p, then q)."""
    n = g.order
    sp = [_sp(e) for e in g.elems]
    where = {tuple(e.array_form): i for i, e in enumerate(sp)}
    if n <= FULL_PAIRS:
        pairs = [(a, b) for a in range(n) for b in range(n)]
    else:
        rng = random.Random(7)  # noqa: S311 - deterministic sampling, not cryptographic
        pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(SAMPLE_PAIRS)]
    bad = None
    for a, b in pairs:
        prod = sp[a] * sp[b]
        if where.get(tuple(prod.array_form)) != g.tab.mul[a][b]:
            bad = (a, b)
            break
    scope = "every pair" if n <= FULL_PAIRS else f"{len(pairs)} sampled pairs"
    if bad is not None:
        return CheckRow(
            name="multiplication table",
            passed=False,
            detail=f"disagrees with SymPy at {g.labels[bad[0]]} * {g.labels[bad[1]]}",
        )
    return CheckRow(
        name="multiplication table",
        passed=True,
        detail=f"composition of the permutations ({scope}) agrees with SymPy's product, first a then b",
    )


def check_axioms(t: Tab) -> CheckRow:
    n = t.n
    ok_identity = all(t.mul[0][a] == a and t.mul[a][0] == a for a in range(n))
    ok_latin = all(len(set(row)) == n for row in t.mul) and all(
        len({t.mul[a][b] for a in range(n)}) == n for b in range(n)
    )
    ok_inv = all(t.mul[a][t.inv[a]] == 0 and t.mul[t.inv[a]][a] == 0 for a in range(n))
    if n <= 40:
        triples = ((a, b, c) for a in range(n) for b in range(n) for c in range(n))
        scope = "every triple"
    else:
        rng = random.Random(11)  # noqa: S311 - deterministic sampling, not cryptographic
        triples = ((rng.randrange(n), rng.randrange(n), rng.randrange(n)) for _ in range(30_000))
        scope = "30000 sampled triples"
    ok_assoc = all(t.mul[t.mul[a][b]][c] == t.mul[a][t.mul[b][c]] for a, b, c in triples)
    passed = ok_identity and ok_latin and ok_inv and ok_assoc
    return CheckRow(
        name="group axioms",
        passed=passed,
        detail=f"identity, inverses, each row and column a permutation, associativity ({scope})",
    )


def _as_set(g: FinGroup, idx: frozenset[int] | set[int]) -> set[tuple[int, ...]]:
    return {g.elems[i] for i in idx}


def check_classes(g: FinGroup) -> CheckRow:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    theirs = {frozenset(tuple(p.array_form) for p in c) for c in grp.conjugacy_classes()}
    ours = {frozenset(g.elems[x] for x in c) for c in g.tab.classes}
    return CheckRow(
        name="conjugacy classes",
        passed=theirs == ours,
        detail=f"{len(ours)} classes by direct conjugation; SymPy finds {len(theirs)}",
    )


def check_centre_and_derived(g: FinGroup) -> list[CheckRow]:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    centre = {tuple(p.array_form) for p in grp.center().generate()}
    derived = {tuple(p.array_form) for p in grp.derived_subgroup().generate()}
    return [
        CheckRow(
            name="centre",
            passed=centre == _as_set(g, g.tab.center),
            detail=f"order {len(g.tab.center)} by testing every element; SymPy's centre has order {len(centre)}",
        ),
        CheckRow(
            name="derived subgroup",
            passed=derived == _as_set(g, g.tab.derived),
            detail=f"order {len(g.tab.derived)} from all commutators; SymPy's has order {len(derived)}",
        ),
    ]


def check_class_equation(t: Tab) -> CheckRow:
    sizes = [len(c) for c in t.classes]
    ok = sum(sizes) == t.n and sum(1 for s in sizes if s == 1) == len(t.center)
    ok = ok and all(t.n % s == 0 for s in sizes) and (t.abelian == (max(sizes) == 1))
    return CheckRow(
        name="class equation",
        passed=ok,
        detail=f"|G| = {' + '.join(map(str, sorted(sizes)))}; each class size divides |G|; "
        f"{sum(1 for s in sizes if s == 1)} singleton classes = |Z(G)|",
    )


def sympy_solvable(g: FinGroup) -> bool:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    return bool(grp.is_solvable)


def sympy_sylow_order(g: FinGroup, p: int) -> int:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    return int(grp.sylow_subgroup(p).order())


def sympy_normal(g: FinGroup, gens: list[int]) -> bool:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    sub = PermutationGroup([_sp(g.elems[i]) for i in gens] or [_sp(g.elems[0])])
    return bool(sub.is_normal(grp))


def sympy_centralizer_order(g: FinGroup, gens: list[int]) -> int:
    grp = PermutationGroup([_sp(g.elems[i]) for i in g.gens] or [_sp(g.elems[0])])
    sub = PermutationGroup([_sp(g.elems[i]) for i in gens] or [_sp(g.elems[0])])
    return int(grp.centralizer(sub).order())
