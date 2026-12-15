"""Finite groups (`groups/`): hand-checked structure of small groups, the maps and actions, and wrong twins.

Every expected number here comes from outside the code under test: the classical subgroup lattices of S3, D4, Q8
and A4, the sign map, Burnside's count of two-colourings of a cube (10 on faces) and of six-bead necklaces (13 under
the dihedral group), Sylow counts of S4, and OEIS A000001 (checked by listing every group table of order 4, 6, 8).
"""

from __future__ import annotations

import itertools

import pytest
from minerva_engine import Engine
from minerva_engine.groups import actions as groups_actions
from minerva_engine.groups import build as groups_build
from minerva_engine.groups import groups_of
from minerva_engine.groups.build import parse_group
from minerva_engine.groups.core import Tab, find_isomorphism
from minerva_engine.groups.library import identify
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

LIMITS = budget_limits()


def run(**kw: object):
    return groups_of(kw, LIMITS)


def subgroup_orders(group: str) -> list[int]:
    d = run(action="describe", group=group).describe
    assert d is not None and d.subgroup_total is not None
    return [o.order for o in d.subgroup_counts_by_order for _ in range(o.count)]


# ------------------------------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    ("text", "name", "order"),
    [
        ("S_4", "S_4", 24),
        ("S4", "S_4", 24),
        ("Sym(4)", "S_4", 24),
        ("A5", "A_5", 60),
        ("D4", "D_4", 8),
        ("D_4 (order 8)", "D_4", 8),
        ("D8 (order 8)", "D_4", 8),
        ("C6", "C_6", 6),
        ("Z/6Z", "C_6", 6),
        ("Q8", "Q_8", 8),
        ("Klein", "V_4", 4),
        ("Z2 x Z3", "C_2 x C_3", 6),
        ("C2\u00d7C2", "C_2 x C_2", 4),
        ("S3 x Z2", "S_3 x C_2", 12),
        ("<(1 2 3), (1 2)>", "<(1 2 3), (1 2)>", 6),
        ("<(1 2)(3 4), (1 3)(2 4)>", "<(1 2)(3 4), (1 3)(2 4)>", 4),
    ],
)
def test_names_are_read(text: str, name: str, order: int) -> None:
    g = parse_group(text)
    assert (g.name, g.order) == (name, order)


@pytest.mark.parametrize("text", ["S7", "Z61", "foo", "Z2 x Z361", "<(1 2 3 4 5 6 7 8 9)>"])
def test_what_is_not_read_is_refused_not_guessed(text: str) -> None:
    r = run(action="describe", group=text)
    assert r.status in {Status.PARSE_ERROR, Status.UNSUPPORTED, Status.RESOURCE_LIMIT}
    assert r.group is None and r.describe is None


def test_the_dihedral_convention_is_stated_and_ambiguity_refused() -> None:
    r = run(action="describe", group="D4")
    assert r.group is not None and r.group.order == 8 and "order 8" in r.group.convention
    assert run(action="describe", group="D4 (order 6)").status is Status.PARSE_ERROR


# ------------------------------------------------------------------------------------------- describe


def test_s3_has_six_subgroups_in_four_classes() -> None:
    d = run(action="describe", group="S3").describe
    assert d is not None
    assert (d.subgroup_total, d.subgroup_class_total) == (6, 4)
    by = {s.order: s for s in d.subgroup_classes}
    assert by[2].conjugates == 3 and not by[2].normal
    assert by[3].normal and by[3].name == "C_3" and by[6].name == "S_3"
    assert [q.quotient_name for q in d.quotients] == ["S_3", "C_2", "trivial"]
    assert d.composition_factors == ["C_2", "C_3"] and d.solvable and not d.simple
    assert sorted(c.size for c in d.classes) == [1, 2, 3]


def test_a4_has_no_subgroup_of_order_6() -> None:
    orders = subgroup_orders("A4")
    assert 6 not in orders and sorted(set(orders)) == [1, 2, 3, 4, 12]
    assert orders.count(2) == 3 and orders.count(3) == 4 and orders.count(4) == 1
    d = run(action="describe", group="A4").describe
    assert d is not None
    assert [s.order for s in d.normal_subgroups] == [1, 4, 12]  # 1, V4, A4


def test_the_centre_of_d4_has_order_2() -> None:
    d = run(action="describe", group="D4").describe
    assert d is not None and d.center is not None and d.center.order == 2
    assert d.center.elements == ["e", "r^2"]
    assert d.derived is not None and d.derived.order == 2
    assert len(subgroup_orders("D4")) == 10


def test_every_subgroup_of_q8_is_normal() -> None:
    d = run(action="describe", group="Q8").describe
    assert d is not None
    assert d.subgroup_total == 6 and len(d.normal_subgroups) == 6
    assert all(s.normal for s in d.subgroup_classes)


def test_s4_and_a5_and_the_simple_group() -> None:
    d = run(action="describe", group="S4").describe
    assert d is not None and d.subgroup_total == 30 and d.subgroup_class_total == 11
    assert [q.quotient_name for q in d.quotients if q.normal_order == 4] == ["S_3"]
    assert d.composition_factors == ["C_2", "C_3", "C_2", "C_2"]
    d5 = run(action="describe", group="A5").describe
    assert d5 is not None and d5.simple and not d5.solvable and d5.composition_factors == ["A_5"]
    assert d5.subgroup_total == 59
    s5 = run(action="describe", group="S5").describe
    assert s5 is not None and s5.subgroup_total == 156 and s5.composition_factors == ["C_2", "A_5"]


def test_big_groups_skip_the_subgroup_list() -> None:
    r = run(action="describe", group="S6")
    assert r.status is Status.OK and r.describe is not None
    assert r.describe.subgroup_total is None and "enumerated only" in r.describe.subgroups_note
    assert not r.describe.solvable and r.describe.composition_factors == ["C_2", "A_6"]


def test_abelian_groups_are_named_by_their_structure() -> None:
    d = run(action="describe", group="Z2 x Z2 x Z3").describe
    assert d is not None
    assert d.subgroup_total == 10  # 5 subgroups of C_2^2 x 2 for the 3-part
    assert identify(parse_group("Z4 x Z2").tab) == "C_2 x C_4"
    assert identify(parse_group("Z2 x Z3").tab) == "C_6"


# ------------------------------------------------------------------------------------------ subgroup


def test_a_subgroup_that_is_not_normal_has_a_witness() -> None:
    r = run(action="subgroup", group="S3", subgroup="(1 2)")
    s = r.subgroup
    assert r.status is Status.OK and s is not None
    assert not s.normal and s.witness is not None and s.quotient is None
    assert s.witness.conjugate not in s.subgroup.elements
    assert s.subgroup.index == 3 and len(s.left_cosets) == len(s.right_cosets) == 3
    assert s.left_cosets != s.right_cosets
    assert s.normaliser is not None and s.normaliser.order == 2


def test_a_normal_subgroup_gives_its_quotient() -> None:
    s = run(action="subgroup", group="D4", subgroup="r^2").subgroup
    assert s is not None and s.normal and s.witness is None and "g H g^-1 = H" in s.conjugation_note
    assert s.quotient is not None and s.quotient.order == 4
    assert s.quotient.name == "C_2 x C_2"  # D4 / Z(D4) is the Klein four-group
    q = run(action="subgroup", group="S3", subgroup="(1 2 3)").subgroup
    assert q is not None and q.quotient is not None and q.quotient.name == "C_2"
    assert q.quotient.table == [[0, 1], [1, 0]]
    a4 = run(action="subgroup", group="A4", subgroup="(1 2)(3 4), (1 3)(2 4)").subgroup
    assert a4 is not None and a4.normal and a4.quotient is not None and a4.quotient.name == "C_3"


def test_a_subgroup_can_be_named_by_labels() -> None:
    s = run(action="subgroup", group="D4", subgroup="s, r^2").subgroup
    assert s is not None and s.subgroup.order == 4 and s.normal  # index 2
    assert run(action="subgroup", group="S3", subgroup="(1 4)").status is Status.PARSE_ERROR


# ------------------------------------------------------------------------------------- table and graph


def test_the_cayley_table_of_s3_by_cosets() -> None:
    r = run(action="cayley_table", group="S3", subgroup="(1 2 3)")
    t = r.table
    assert r.status is Status.OK and t is not None
    assert t.shade == [0, 0, 0, 1, 1, 1] and "G/H" in t.note
    # row a, column b is the product a b: (1 2)(1 2 3) first (1 2) then (1 2 3) is (1 3)
    lab = t.labels
    assert lab[t.rows[lab.index("(1 2)")][lab.index("(1 2 3)")]] == "(1 3)"
    assert lab[t.rows[lab.index("(1 2 3)")][lab.index("(1 2)")]] == "(2 3)"
    assert run(action="cayley_table", group="S5").status is Status.RESOURCE_LIMIT


def test_a_table_of_a_non_normal_subgroup_says_so() -> None:
    t = run(action="cayley_table", group="S3", subgroup="(1 2)").table
    assert t is not None and "NOT normal" in t.note


def test_the_cayley_graph_has_the_right_edges() -> None:
    g = run(action="cayley_graph", group="D4").graph
    assert g is not None and len(g.nodes) == 8
    # r has order 4 (8 arrows), s order 2 (4 plain edges)
    assert (
        sum(1 for e in g.edges if e.directed) == 8
        and sum(1 for e in g.edges if not e.directed) == 4
    )
    assert all(0.0 <= n.x <= 1.0 and 0.0 <= n.y <= 1.0 for n in g.nodes)
    assert (
        run(action="cayley_graph", group="D4")
        == run(action="cayley_graph", group="D4").model_copy()
    )
    c = run(action="cayley_graph", group="C6", generators="2")
    assert c.status is Status.UNSUPPORTED  # 2 does not generate C_6
    assert run(action="cayley_graph", group="S5").status is Status.RESOURCE_LIMIT


# ------------------------------------------------------------------------------------- homomorphisms


def test_z2_x_z3_is_z6_with_an_explicit_checked_map() -> None:
    r = run(action="homomorphism", group="Z2 x Z3", target="Z6")
    h = r.hom
    assert r.status is Status.OK and h is not None and h.isomorphic is True
    assert len(h.mapping) == 6 and len({m.target for m in h.mapping}) == 6
    assert any(c.name == "isomorphism verified" and c.passed for c in r.checks)
    # the map really is a homomorphism: the image of (1,1) generates C_6
    assert {m.source: m.target for m in h.mapping}["1 x 1"] in {"1", "5"}


def test_d4_and_q8_are_not_isomorphic_and_the_reason_is_an_invariant() -> None:
    h = run(action="homomorphism", group="D4", target="Q8").hom
    assert h is not None and h.isomorphic is False
    assert h.differing_invariant is not None and "element orders" in h.differing_invariant
    assert not h.mapping


def test_z4_is_not_the_klein_group() -> None:
    h = run(action="homomorphism", group="Z4", target="V4").hom
    assert h is not None and h.isomorphic is False and "exponent" in (h.differing_invariant or "")


def test_an_isomorphism_between_different_descriptions() -> None:
    assert run(action="homomorphism", group="S3", target="D3").hom.isomorphic is True  # type: ignore[union-attr]
    assert run(action="homomorphism", group="<(1 2 3), (1 2)>", target="S3").hom.isomorphic is True  # type: ignore[union-attr]
    assert run(action="homomorphism", group="S4", target="Rot(cube)").hom.isomorphic is True  # type: ignore[union-attr]
    assert run(action="homomorphism", group="A4", target="D6").hom.isomorphic is False  # type: ignore[union-attr]


def test_the_sign_map_has_kernel_a4_and_the_first_isomorphism_theorem() -> None:
    h = run(action="homomorphism", group="S4", map="sign").hom
    assert h is not None and h.well_defined is True
    assert h.kernel is not None and h.kernel.order == 12 and h.kernel.name == "A_4"
    assert h.image is not None and h.image.order == 2 and h.quotient_name == "C_2" == h.image_name
    assert h.first_iso_ok and len(h.kernel_cosets) == 2
    assert {c.image for c in h.kernel_cosets} == {"0", "1"}
    assert all(len(c.coset) == 12 for c in h.kernel_cosets)


def test_reduction_mod_4_from_z12() -> None:
    h = run(action="homomorphism", group="Z12", map="x -> x mod 4").hom
    assert h is not None and h.well_defined is True
    assert h.kernel is not None and h.kernel.elements == ["0", "4", "8"] and h.image is not None
    assert (
        h.image.order == 4
        and h.quotient_name == "C_4"
        and h.injective is False
        and h.surjective is True
    )


def test_a_map_that_is_not_well_defined_is_refused_with_the_failing_pair() -> None:
    r = run(action="homomorphism", group="Z6", map="x mod 4")
    h = r.hom
    assert r.status is Status.OK and h is not None and h.well_defined is False
    a, b, fab, fafb = h.failing_pair
    assert (int(a) + int(b)) % 6 is not None and fab != fafb.split("=")[-1]
    assert "4 does not divide 6" in h.failing_detail and h.kernel is None
    # the witness is real: f(a+b) != f(a) + f(b) mod 4
    x, y = int(a), int(b)
    assert ((x + y) % 6) % 4 != (x % 4 + y % 4) % 4


def test_images_of_generators_that_conflict_are_refused() -> None:
    bad = run(action="homomorphism", group="S3", target="Z2", map="(1 2) -> 1, (1 2 3) -> 1").hom
    assert bad is not None and bad.well_defined is False and "no homomorphism" in bad.failing_detail
    ok = run(action="homomorphism", group="S3", target="Z2", map="(1 2) -> 1, (1 2 3) -> 0").hom
    assert (
        ok is not None
        and ok.well_defined is True
        and ok.kernel is not None
        and ok.kernel.order == 3
    )
    partial = run(action="homomorphism", group="S3", target="Z2", map="(1 2 3) -> 0")
    assert partial.status is Status.UNSUPPORTED  # does not generate S_3


def test_projection_of_a_product() -> None:
    h = run(action="homomorphism", group="S3 x Z2", map="projection 1").hom
    assert h is not None and h.kernel is not None and h.kernel.order == 2
    assert h.image is not None and h.image.order == 6


# ------------------------------------------------------------------------------------------- actions


def test_orbits_and_stabilisers_of_s3_on_three_points() -> None:
    a = run(action="action", group="S3", action_kind="natural").action_section
    assert a is not None and a.orbit_count == 1
    assert a.orbits[0].size == 3 and a.orbits[0].stabiliser_order == 2 and a.orbits[0].product == 6
    assert a.average_fixed == "6/6 = 1"
    assert sorted(f.fixed_points for f in a.fixed_by_class) == [0, 1, 3]


def test_conjugation_orbits_are_the_classes() -> None:
    a = run(action="action", group="S3", action_kind="conjugation").action_section
    assert a is not None and sorted(o.size for o in a.orbits) == [1, 2, 3]
    assert sorted(o.stabiliser_order for o in a.orbits) == [2, 3, 6]  # centralisers


def test_cosets_action_is_transitive() -> None:
    a = run(action="action", group="S4", action_kind="cosets", subgroup="(1 2)").action_section
    assert a is not None and a.orbit_count == 1 and a.orbits[0].size == 12
    assert a.orbits[0].stabiliser_order == 2


@pytest.mark.parametrize(
    ("kw", "count"),
    [
        (dict(action_kind="cube", cube_set="faces", colours=2), 10),
        (dict(action_kind="cube", cube_set="vertices", colours=2), 23),
        (dict(action_kind="cube", cube_set="edges", colours=2), 218),
        (dict(action_kind="cube", cube_set="faces", colours=3), 57),
        (dict(action_kind="necklace", group="D6", colours=2), 13),
        (dict(action_kind="necklace", group="C6", colours=2), 14),
        (dict(action_kind="necklace", group="C4", colours=3), 24),
        (dict(action_kind="necklace", group="D5", colours=3), 39),
    ],
)
def test_burnside_counts_and_the_brute_force_agrees(kw: dict[str, object], count: int) -> None:
    r = run(action="action", **kw)
    a = r.action_section
    assert r.status is Status.OK and a is not None and a.burnside is not None
    assert a.burnside.count == count
    assert a.burnside.brute_force == count  # every colouring was listed and grouped
    assert (
        sum(f.class_size * (f.colourings or 0) for f in a.fixed_by_class) == count * a.group_order
    )


def test_burnside_too_big_to_list_is_labelled_unconfirmed() -> None:
    a = run(action="action", action_kind="cube", cube_set="edges", colours=6).action_section
    assert a is not None and a.burnside is not None and a.burnside.brute_force is None
    assert "too many" in a.burnside.brute_force_note


# ---------------------------------------------------------------------------------------------- Sylow


def test_sylow_numbers_of_s4_and_a5() -> None:
    s = run(action="sylow", group="S4").sylow
    assert s is not None
    n = {p.p: p for p in s.primes}
    assert n[2].count == 3 and n[2].allowed == [1, 3] and not n[2].normal and n[2].p_part == 8
    assert n[3].count == 4 and n[3].allowed == [1, 4] and not n[3].normal
    a = run(action="sylow", group="A5").sylow
    assert a is not None and {p.p: p.count for p in a.primes} == {2: 5, 3: 10, 5: 6}


def test_a_normal_sylow_subgroup() -> None:
    s = run(action="sylow", group="A4").sylow
    assert s is not None and {p.p: (p.count, p.normal) for p in s.primes} == {
        2: (1, True),
        3: (4, False),
    }
    c = run(action="sylow", group="Z15").sylow
    assert c is not None and all(p.count == 1 and p.normal for p in c.primes)


def test_order_15_is_cyclic_and_each_step_is_shown() -> None:
    o = run(action="order", n=15).order_section
    assert o is not None and o.number_of_groups == 1 and o.conclusion_kind == "derived"
    text = " ".join(s.text for s in o.steps)
    assert "n_3 divides 5" in text and "[1]" in text and "n_5 divides 3" in text
    assert "Chinese remainder" in text and o.groups == ["C_15"]
    assert all(s.kind == "derived" for s in o.steps)


def test_groups_of_order_8_are_looked_up_not_derived() -> None:
    o = run(action="order", n=8).order_section
    assert o is not None and o.number_of_groups == 5 and o.conclusion_kind == "looked up"
    assert o.abelian_count == 3 and "OEIS A000001" in o.number_source


def test_order_pq() -> None:
    six = run(action="order", n=6).order_section
    assert (
        six is not None and six.number_of_groups == 2 and six.groups == ["C_6", "C_3 : C_2 = D_3"]
    )
    twenty_one = run(action="order", n=21).order_section
    assert twenty_one is not None and twenty_one.number_of_groups == 2
    thirty_five = run(action="order", n=35).order_section
    assert thirty_five is not None and thirty_five.groups == ["C_35"]
    assert run(action="order", n=61).status is Status.UNSUPPORTED


def test_the_derived_cases_agree_with_the_table_for_every_order() -> None:
    for n in range(1, 61):
        r = run(action="order", n=n)
        assert r.status is Status.OK, (n, r.message)
        o = r.order_section
        assert o is not None
        if o.conclusion_kind == "derived":
            assert len(o.groups) == o.number_of_groups, n


# ------------------------------------------------- the number of groups of small order, by brute force


def _all_tables(n: int) -> list[list[list[int]]]:
    """Every group table on 0..n-1 with 0 the identity, by backtracking with associativity."""
    table: list[list[int]] = [[-1] * n for _ in range(n)]
    for i in range(n):
        table[0][i] = i
        table[i][0] = i
    cells = [(i, j) for i in range(1, n) for j in range(1, n)]
    out: list[list[list[int]]] = []

    def triple_ok(a: int, b: int, c: int) -> bool:
        ab, bc = table[a][b], table[b][c]
        if ab < 0 or bc < 0:
            return True
        x, y = table[ab][c], table[a][bc]
        return x < 0 or y < 0 or x == y

    def assoc_ok(i: int, j: int) -> bool:
        """Only the triples that read the cell (i, j) just filled can have become inconsistent."""
        rng = range(n)
        if not all(triple_ok(i, j, c) for c in rng) or not all(triple_ok(a, i, j) for a in rng):
            return False
        for a, b in itertools.product(rng, repeat=2):
            if table[a][b] == i and not triple_ok(a, b, j):
                return False
            if table[a][b] == j and not triple_ok(i, a, b):
                return False
        return True

    def rec(k: int) -> None:
        if k == len(cells):
            if all(any(table[a][b] == 0 for b in range(n)) for a in range(n)):
                out.append([row[:] for row in table])
            return
        i, j = cells[k]
        for v in range(n):
            if v in table[i] or any(table[r][j] == v for r in range(n)):
                continue
            table[i][j] = v
            if assoc_ok(i, j):
                rec(k + 1)
            table[i][j] = -1

    rec(0)
    return out


def _classes(tables: list[list[list[int]]]) -> int:
    reps: list[Tab] = []
    for t in tables:
        tab = Tab(t)
        for r in reps:
            if r.signature() == tab.signature() and isinstance(find_isomorphism(tab, r), list):
                break
        else:
            reps.append(tab)
    return len(reps)


@pytest.mark.parametrize(
    ("n", "expected"),
    [(4, 2), (6, 2), pytest.param(8, 5, marks=pytest.mark.extended)],
)
def test_the_table_of_group_counts_matches_a_brute_force_enumeration(n: int, expected: int) -> None:
    from minerva_engine.groups.actions import NUMBER_OF_GROUPS

    assert _classes(_all_tables(n)) == expected == NUMBER_OF_GROUPS[n - 1]


def test_the_looked_up_table_is_oeis_a000001() -> None:
    from minerva_engine.groups.actions import NUMBER_OF_GROUPS

    assert NUMBER_OF_GROUPS[:12] == [1, 1, 1, 2, 1, 2, 1, 5, 2, 2, 1, 5]
    assert NUMBER_OF_GROUPS[15] == 14 and NUMBER_OF_GROUPS[23] == 15 and NUMBER_OF_GROUPS[31] == 51
    assert NUMBER_OF_GROUPS[47] == 52 and NUMBER_OF_GROUPS[59] == 13 and len(NUMBER_OF_GROUPS) == 60


# ------------------------------------------------------------------------------------- wrong twins


def test_a_wrong_product_convention_is_caught_by_the_cross_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def backwards(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[x] for x in b)

    monkeypatch.setattr(groups_build, "compose", backwards)
    r = run(action="describe", group="S3")
    assert r.status is Status.NOT_VERIFIED and r.describe is None
    assert "multiplication table" in r.message


def test_a_wrong_direct_composition_is_caught_in_the_table_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def backwards(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[x] for x in b)

    monkeypatch.setattr(groups_actions, "compose", backwards)
    r = run(action="cayley_table", group="S3")
    assert r.status is Status.NOT_VERIFIED and r.table is None


def test_a_burnside_count_off_by_one_is_caught_by_the_brute_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = groups_actions._burnside_sum
    monkeypatch.setattr(
        groups_actions, "_burnside_sum", lambda perms, t, k: real(perms, t, k) + len(perms)
    )
    r = run(action="action", action_kind="cube", cube_set="faces", colours=2)
    assert r.status is Status.NOT_VERIFIED and r.action_section is None
    assert "brute-force orbit count" in r.message


def test_a_damaged_conjugacy_class_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    from minerva_engine.groups import core

    real = core.Tab.classes.func  # type: ignore[attr-defined]

    def merged(self: Tab) -> list[list[int]]:
        cl = real(self)
        return [cl[0] + cl[1], *cl[2:]] if len(cl) > 2 else cl

    monkeypatch.setattr(core.Tab, "classes", property(merged))
    r = run(action="describe", group="S3")
    assert r.status is Status.NOT_VERIFIED


def test_sign_of_a_non_homomorphism_is_never_shown_as_a_result() -> None:
    r = run(action="homomorphism", group="Z6", map="x mod 4")
    assert (
        r.hom is not None
        and r.hom.kernel is None
        and r.hom.image is None
        and not r.hom.kernel_cosets
    )


# ------------------------------------------------------------------------------------------ service


def test_the_engine_runs_it_in_the_sandbox() -> None:
    eng = Engine(budget_limits(max_concurrency=2))
    r = eng.groups(action="describe", group="S3")
    assert r.status is Status.OK and r.describe is not None and r.describe.subgroup_total == 6
    assert eng.groups(action="describe", group="S9").status is Status.UNSUPPORTED
    assert eng.groups(action="nonsense", group="S3").status is Status.PARSE_ERROR
