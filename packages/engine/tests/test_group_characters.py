"""Character tables (`groups/characters.py`): textbook tables, Frobenius-Schur indicators, decomposition, wrong twins.

Expected values come from outside the code: the classical tables of S3, S4, A4, A5, D4 and Q8 (degrees, the golden-ratio
values of A5, the quaternionic 2-dimensional character of Q8) and the decomposition of the permutation representation
of S3 on three points into the trivial and the 2-dimensional character.
"""

from __future__ import annotations

import dataclasses

import pytest
from minerva_engine.groups import groups_of
from minerva_engine.groups.build import parse_group
from minerva_engine.groups.characters import (
    compute_table,
    decompose,
    verify_decomposition,
    verify_table,
)
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

LIMITS = budget_limits()


def run(**kw: object):
    return groups_of(kw, LIMITS)


@pytest.mark.parametrize(
    ("group", "degrees"),
    [
        ("S3", [1, 1, 2]),
        ("S4", [1, 1, 2, 3, 3]),
        ("A4", [1, 1, 1, 3]),
        ("A5", [1, 3, 3, 4, 5]),
        ("S5", [1, 1, 4, 4, 5, 5, 6]),
        ("D4", [1, 1, 1, 1, 2]),
        ("Q8", [1, 1, 1, 1, 2]),
        ("S6", [1, 1, 5, 5, 5, 5, 9, 9, 10, 10, 16]),
        ("C6", [1] * 6),
    ],
)
def test_degrees_of_textbook_tables(group: str, degrees: list[int]) -> None:
    r = run(action="character_table", group=group)
    assert r.status is Status.OK and r.characters is not None
    assert sorted(c.degree for c in r.characters.characters) == degrees
    assert all(c.passed for c in r.checks)
    assert r.characters.linear_characters == degrees.count(1)


def test_s3_table_exactly() -> None:
    r = run(action="character_table", group="S3")
    assert r.characters is not None
    # classes: identity, transpositions (size 3), 3-cycles (size 2): ordered by element order then size
    assert [c.size for c in r.characters.classes] == [1, 3, 2]
    assert [c.values for c in r.characters.characters] == [
        ["1", "1", "1"],
        ["1", "-1", "1"],
        ["2", "0", "-1"],
    ]


def test_a5_has_golden_ratio_values() -> None:
    r = run(action="character_table", group="A5")
    assert r.characters is not None
    three = [c for c in r.characters.characters if c.degree == 3]
    flat = " ".join(" ".join(c.values) for c in three)
    assert "\\sqrt{5}" in flat and len(three) == 2


def test_d4_and_q8_have_the_same_table_but_different_indicators() -> None:
    d4 = run(action="character_table", group="D4").characters
    q8 = run(action="character_table", group="Q8").characters
    assert d4 is not None and q8 is not None
    assert [c.values for c in d4.characters] == [c.values for c in q8.characters]
    assert [c.degree for c in d4.characters] == [c.degree for c in q8.characters]
    assert [c.kind for c in d4.characters] == ["real"] * 5
    assert [c.kind for c in q8.characters] == ["real"] * 4 + ["quaternionic"]
    # D4 has 6 solutions of g^2 = e, Q8 has 2: sum nu chi(1) = 1+1+1+1+2 = 6, resp. 4 - 2 = 2
    assert d4.square_roots_of_identity == 6 and q8.square_roots_of_identity == 2
    iso = run(action="homomorphism", group="D4", target="Q8")
    assert iso.hom is not None and iso.hom.isomorphic is False


def test_cyclic_group_indicators_are_complex_for_the_non_real_characters() -> None:
    r = run(action="character_table", group="C4")
    assert r.characters is not None
    assert sorted(c.kind for c in r.characters.characters) == ["complex", "complex", "real", "real"]


def test_s3_natural_representation_is_trivial_plus_the_standard_one() -> None:
    r = run(action="decompose", group="S3", representation="natural")
    assert r.status is Status.OK and r.characters is not None
    d = r.characters.decomposition
    assert d is not None and d.dimension == 3 and d.is_character and d.orbits == 1
    assert [(x.degree, x.multiplicity) for x in d.rows] == [(1, "1"), (2, "1")]  # not 1 + sign + 2


def test_regular_representation_contains_each_irrep_degree_times() -> None:
    r = run(action="decompose", group="S3", representation="regular")
    assert r.characters is not None and r.characters.decomposition is not None
    assert [(x.degree, x.multiplicity) for x in r.characters.decomposition.rows] == [
        (1, "1"),
        (1, "1"),
        (2, "2"),
    ]


def test_conjugation_representation_orbit_count_is_the_number_of_classes() -> None:
    r = run(action="decompose", group="A4", representation="conjugation")
    assert r.status is Status.OK and r.characters is not None
    assert r.characters.decomposition is not None and r.characters.decomposition.orbits == 4


def test_given_character_values_and_a_non_character() -> None:
    ok = run(action="decompose", group="S3", character_values=[2, 0, -1])
    assert ok.characters is not None and ok.characters.decomposition is not None
    assert [(x.degree, x.multiplicity) for x in ok.characters.decomposition.rows] == [(2, "1")]
    bad = run(action="decompose", group="S3", character_values=[1, 1, -1])  # not a character
    assert (
        bad.status is Status.OK
        and bad.characters is not None
        and bad.characters.decomposition is not None
    )
    assert bad.characters.decomposition.is_character is False
    wrong_len = run(action="decompose", group="S3", character_values=[1, 1])
    assert wrong_len.status is Status.PARSE_ERROR


def test_too_many_classes_is_a_resource_limit() -> None:
    r = run(action="character_table", group="C_60")
    assert r.status is Status.RESOURCE_LIMIT


# ------------------------------------------------------------------------------------------ wrong twins


def _damaged(group: str, a: int, j: int, bump: int):
    tbl = compute_table(parse_group(group))
    row = list(tbl.chars[a])
    row[j] = tbl.cyc.add(row[j], tbl.cyc.from_int(bump))
    chars = [list(r) for r in tbl.chars]
    chars[a] = row
    return dataclasses.replace(tbl, chars=chars)


def test_a_damaged_table_fails_orthogonality() -> None:
    assert all(c.passed for c in verify_table(compute_table(parse_group("S4"))))
    bad = verify_table(_damaged("S4", 2, 1, 1))  # one value off by one
    failed = {c.name for c in bad if not c.passed}
    assert "row orthogonality" in failed and "column orthogonality" in failed
    swapped = _damaged("S3", 1, 1, 2)  # -1 -> 1: the sign character becomes trivial
    assert not all(c.passed for c in verify_table(swapped))


def test_a_wrong_decomposition_is_rejected() -> None:
    tbl = compute_table(parse_group("S3"))
    psi = [3, 1, 0]
    mult = decompose(tbl, psi)
    assert all(c.passed for c in verify_decomposition(tbl, psi, mult))
    from fractions import Fraction

    wrong = list(mult)
    wrong[1] = Fraction(1)  # claim the sign character occurs
    assert not all(c.passed for c in verify_decomposition(tbl, psi, wrong))
