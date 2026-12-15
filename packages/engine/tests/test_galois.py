"""Galois groups over Q (`galois.py`): every transitive group of degree 3, 4 and 5, permutations on the numbered
roots, refusals, and wrong twins (a wrong second algorithm, a damaged resolvent) that must never show a group.

The expected groups come from outside the code under test: the classical examples of Dummit & Foote §14.6 and
Kappe-Warren style tables (cubic: discriminant; quartic: cubic resolvent; quintic: the standard representatives
x^5-2 (F20), x^5-5x+12 (D5), x^5+20x+16 (A5), the Gaussian period of conductor 11 (C5)).
"""

from __future__ import annotations

import itertools

import mpmath
import pytest
from minerva_engine import galois
from minerva_engine.galois import galois_group_of, parse_permutation
from minerva_engine.models import Status
from minerva_engine.testing import budget_limits

LIMITS = budget_limits()

CASES = [
    ("x^2-2", "S2", 2, True),
    ("x^3+3x+1", "S3", 6, True),
    ("x^3-3x+1", "A3", 3, True),
    ("2x^3+3x+\\frac{1}{2}", "S3", 6, True),
    ("x^4+1", "V4", 4, True),
    ("x^4-10x^2+1", "V4", 4, True),
    ("x^4+5x+5", "C4", 4, True),
    ("x^4-2", "D4", 8, True),
    ("x^4+8x+12", "A4", 12, True),
    ("x^4+x+1", "S4", 24, True),
    ("x^5-10x^3+5x^2+10x+1", "C5", 5, True),
    ("x^5+x^4-4x^3-3x^2+3x+1", "C5", 5, True),
    ("x^5-5x+12", "D5", 10, True),
    ("x^5-2", "F20", 20, True),
    ("x^5+20x+16", "A5", 60, False),
    ("x^5-x-1", "S5", 120, False),
]


@pytest.mark.parametrize(("latex", "name", "order", "solvable"), CASES)
def test_every_transitive_group(latex: str, name: str, order: int, solvable: bool) -> None:
    r = galois_group_of(latex, None, None, LIMITS)
    assert r.status is Status.OK, r.message
    assert (r.group_name, r.order, r.solvable) == (name, order, solvable)
    assert r.transitive and r.splitting_field_degree == order
    assert r.check is not None and r.check.passed and r.check.second_algorithm == "agrees"
    assert r.check.symbolic_zero is None and "not a symbolic proof" in r.message
    if order <= 24:
        assert len(r.elements) == order
    # the composition factors of a solvable group are cyclic of prime order; of A5 and S5 they include A5
    assert ("A_5" in r.composition_factors) is (not solvable)


def _real_roots(r: galois.GaloisReport) -> list[mpmath.mpf]:
    return [mpmath.mpf(v.value) for v in r.roots]


def test_a3_elements_follow_the_relation_r_to_r_squared_minus_two() -> None:
    # x^3 - 3x + 1 has roots 2cos(2 pi k / 9); r -> r^2 - 2 is a field automorphism (doubling the angle). Each
    # element of A3 is a power of it, so the permutation it induces on the numbered roots must be in the group.
    r = galois_group_of("x^3-3x+1", None, None, LIMITS)
    roots = _real_roots(r)
    image = tuple(min(range(3), key=lambda j: abs(roots[j] - (x * x - 2))) for x in roots)
    assert sorted(image) == [0, 1, 2] and image != (0, 1, 2)
    assert [i + 1 for i in image] in [e.mapping for e in r.elements]


def test_v4_of_sqrt2_plus_sqrt3_is_the_sign_flips() -> None:
    # roots ±sqrt2 ±sqrt3: the automorphisms flip the sign of sqrt2, of sqrt3, or both; never a 4-cycle or a swap
    r = galois_group_of("x^4-10x^2+1", None, None, LIMITS)
    roots = _real_roots(r)
    s2, s3 = mpmath.sqrt(2), mpmath.sqrt(3)

    def label(a: int, b: int) -> int:
        return min(range(4), key=lambda j: abs(roots[j] - (a * s2 + b * s3)))

    expected = set()
    for fa, fb in itertools.product((1, -1), repeat=2):
        perm = [0] * 4
        for a, b in itertools.product((1, -1), repeat=2):
            perm[label(a, b)] = label(fa * a, fb * b) + 1
        expected.add(tuple(perm))
    assert {tuple(e.mapping) for e in r.elements} == expected
    assert parse_permutation("(1 2)", 4) not in {
        tuple(m - 1 for m in e.mapping) for e in r.elements
    }


def test_complex_conjugation_is_in_the_group_and_named() -> None:
    r = galois_group_of("x^3+3x+1", None, None, LIMITS)
    assert r.complex_conjugation is not None and r.complex_conjugation.cycles == "(2 3)"
    assert [x.real for x in r.roots] == [True, False, False]


def test_a_named_permutation_on_the_roots() -> None:
    r = galois_group_of("x^3+3x+1", None, "(r_2 r_3)", LIMITS)
    pc = r.permutation_check
    assert pc is not None and pc.in_group and not pc.even
    # an odd permutation changes the sign of sqrt(disc) = prod (r_i - r_j)
    before, after = pc.discriminant_root_before, pc.discriminant_root_after
    assert before != after and before.lstrip("-") == after.lstrip("-")
    out = galois_group_of("x^3-3x+1", None, "(1 2)", LIMITS).permutation_check
    assert out is not None and not out.in_group and out.value_before != out.value_after


@pytest.mark.parametrize("text", ["(1 2)(3 4)", "(r_1 r_2)", "(1,2)", "e", "()"])
def test_permutation_notation(text: str) -> None:
    assert len(parse_permutation(text, 4)) == 4


@pytest.mark.parametrize("text", ["(1 5)", "(1 1)", "(1 2", "swap"])
def test_bad_permutations_are_refused(text: str) -> None:
    with pytest.raises(Exception):  # noqa: B017 - MinervaMathError subclass
        parse_permutation(text, 4)


def test_refusals() -> None:
    assert galois_group_of("x^6+x+1", None, None, LIMITS).status is Status.UNSUPPORTED
    reducible = galois_group_of("x^3-1", None, None, LIMITS)
    assert reducible.status is Status.UNSUPPORTED and len(reducible.factors) == 2
    assert galois_group_of("x^3+ax+1", None, None, LIMITS).status is not Status.OK
    assert galois_group_of("7", None, None, LIMITS).status is not Status.OK


def test_wrong_twin_second_algorithm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(galois, "_second_algorithm", lambda poly: "A3")
    r = galois_group_of("x^3+3x+1", None, None, LIMITS)
    assert r.status is Status.NOT_VERIFIED and r.group_name is None


def test_wrong_twin_damaged_resolvent(monkeypatch: pytest.MonkeyPatch) -> None:
    original = galois._Numerics.resolvent

    def damaged(self, orbit, conjugates, t):  # type: ignore[no-untyped-def]
        out = original(self, orbit, conjugates, t)
        if out is None:
            return None
        ints, value, dps = out
        return [*ints[:-1], ints[-1] + 1], value, dps

    monkeypatch.setattr(galois._Numerics, "resolvent", damaged)
    for latex in ("x^3-3x+1", "x^4-2", "x^5-2"):
        r = galois_group_of(latex, None, None, LIMITS)
        assert r.status is not Status.OK, latex


# The QA of 2026-12-15 found the model composing permutations itself and getting them wrong. These pin the facts the
# tool now states so it never has to: what fixes a root, how many elements of each shape, which parity.


def test_d4_stabilisers_and_cycle_shapes() -> None:
    r = galois_group_of("x^4-2", None, None, LIMITS)
    assert r.group_name == "D4"
    stab = {s.root: s.subgroup for s in r.stabilizers}
    # r_1, r_2 = -+2^(1/4); r_3, r_4 = +-i 2^(1/4): fixing r_1 leaves only swapping the non-real pair
    assert stab["r_1"].order == 2 and stab["r_1"].elements == ["e", "(3 4)"]
    assert stab["r_3"].elements == ["e", "(1 2)"]
    shapes = {c.shape: (c.count, c.even) for c in r.cycle_types}
    assert shapes == {
        "identity": (1, True),
        "2-cycle": (2, False),
        "two 2-cycles": (3, True),  # three, not four
        "4-cycle": (2, False),
    }
    assert (r.even_elements, r.odd_elements) == (4, 4)
    m = {e.cycles: e.mapping for e in r.elements}
    assert m["(1 3 2 4)"] == [3, 4, 2, 1]  # r_2 -> r_4, r_4 -> r_1


def test_f20_has_odd_elements_and_is_not_inside_a5() -> None:
    r = galois_group_of("x^5-2", None, None, LIMITS)
    assert r.group_name == "F20"
    shapes = {c.shape: (c.count, c.even) for c in r.cycle_types}
    assert shapes["4-cycle"] == (10, False)
    assert r.odd_elements == 10
    f20 = [c for c in r.containments if c.subgroup.name == "F20"]
    assert f20 and all(not c.subgroup.inside_alternating for c in f20)
    a5 = galois_group_of("x^5+20x+16", None, None, LIMITS)
    assert a5.group_name == "A5" and a5.odd_elements == 0
    assert [c.subgroup.inside_alternating for c in a5.containments if c.subgroup.name == "A5"] == [
        True
    ]


def test_a_transformed_test_reports_the_value_it_tested() -> None:
    r = galois_group_of("x^4-2", None, None, LIMITS)
    rows = [c for c in r.containments if c.tschirnhaus]
    assert rows and all(c.tested_value for c in rows)
    assert all(c.tested_value is None for c in r.containments if not c.tschirnhaus)


def test_symmetric_group_permutation_message_names_no_invariant() -> None:
    r = galois_group_of("x^5-x-1", None, "(1 2)", LIMITS)
    assert r.permutation_check is not None and r.permutation_check.in_group
    assert "full symmetric group" in r.permutation_check.message
    assert "invariant" not in r.permutation_check.message


@pytest.mark.parametrize(
    ("a", "shape"),
    [
        ((0, 1, 2), "identity"),
        ((1, 0, 2), "2-cycle"),
        ((1, 0, 3, 2), "two 2-cycles"),
        ((1, 2, 0, 4, 3), "3-cycle and 2-cycle"),
        ((1, 2, 3, 4, 0), "5-cycle"),
    ],
)
def test_cycle_shape_words(a: tuple[int, ...], shape: str) -> None:
    assert galois.cycle_shape(a) == shape
