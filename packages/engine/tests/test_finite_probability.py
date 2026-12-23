"""Exact finite probability: references, brute force and wrong twins."""

import itertools
from fractions import Fraction
from math import comb

import pytest
from minerva_engine import finite_probability as fp
from minerva_engine.models import Status


def run(**kwargs: object):
    return fp.finite_probability(fp.FiniteProbabilityInput(**kwargs))


def latex(report) -> str:
    return " ".join(row.latex for row in report.rows)


def fraction(value: Fraction) -> str:
    return f"\\frac{{{value.numerator}}}{{{value.denominator}}}"


def test_no_two_of_the_same_kind_are_paired() -> None:
    report = run(action="random_pairing", people=100, type_a=20, label_a="woman", label_b="man")
    expected = Fraction(comb(50, 20) * 2**20, comb(100, 20))
    assert report.status is Status.OK
    assert fraction(expected) in report.rows[0].latex


def pairings(people: list[int]):
    if not people:
        yield []
        return
    first, rest = people[0], people[1:]
    for i, other in enumerate(rest):
        for tail in pairings(rest[:i] + rest[i + 1 :]):
            yield [(first, other), *tail]


@pytest.mark.parametrize(("people", "type_a"), [(4, 2), (6, 3), (8, 3), (8, 6)])
def test_pairing_counts_against_brute_force(people: int, type_a: int) -> None:
    brute: dict[int, int] = {}
    for pairing in pairings(list(range(people))):
        mixed = sum((a < type_a) != (b < type_a) for a, b in pairing)
        brute[mixed] = brute.get(mixed, 0) + 1
    total = sum(brute.values())
    expected = {k: Fraction(v, total) for k, v in brute.items()}
    for route in (fp.pairing_counts, fp.pairing_recursion):
        counts = route(type_a, people - type_a)
        assert {k: v for k, v in counts.items() if v} == expected


def test_bayes_table_from_a_sequence() -> None:
    report = run(
        action="bayes_table",
        hypotheses=[
            {"label": "fair", "prior": "1/2", "success_probability": "1/2"},
            {"label": "biased", "prior": "1/2", "success_probability": "3/4"},
        ],
        sequence="SSFS",
    )
    assert report.status is Status.OK
    assert "\\frac{16}{43}" in latex(report) and "\\frac{113}{172}" in latex(report)


def test_priors_are_never_normalised_silently() -> None:
    hypotheses = [
        {"label": "a", "prior": "1", "likelihood": "1/2"},
        {"label": "b", "prior": "3", "likelihood": "1/4"},
    ]
    assert run(action="bayes_table", hypotheses=hypotheses).status is not Status.OK
    declared = run(action="bayes_table", hypotheses=hypotheses, normalise=True)
    assert declared.status is Status.OK and "\\frac{2}{5}" in latex(declared)


def test_fixed_points_against_brute_force() -> None:
    n = 6
    brute = [0] * (n + 1)
    for p in itertools.permutations(range(n)):
        brute[sum(i == x for i, x in enumerate(p))] += 1
    total = sum(brute)
    report = run(action="matching", size=n)
    assert report.status is Status.OK
    for k, row in enumerate(report.rows[: n + 1]):
        value = Fraction(brute[k], total)
        assert (fraction(value) if value.denominator > 1 else str(value)) in row.latex


def test_enumeration_with_a_condition() -> None:
    report = run(
        action="enumerate",
        draws=[{"names": ["a", "b"], "low": 1, "high": 6, "replacement": True}],
        event=["a+b=7"],
        given=["a>3"],
    )
    assert report.status is Status.OK and "\\frac{1}{6}" in report.rows[0].latex


@pytest.mark.parametrize(
    "event", ["__import__('os')", "a.__class__ = 1", "c = 1", "open(a) = 1", "a"]
)
def test_an_event_is_read_by_a_closed_grammar(event: str) -> None:
    report = run(
        action="enumerate",
        draws=[{"names": ["a"], "low": 1, "high": 6, "replacement": True}],
        event=[event],
    )
    assert report.status is not Status.OK and not report.rows


def test_the_replacement_rule_is_not_defaulted() -> None:
    with pytest.raises(ValueError, match="replacement"):
        run(action="enumerate", draws=[{"names": ["a"], "low": 1, "high": 6}], event=["a=1"])


def test_too_large_a_sample_space_is_refused() -> None:
    report = run(
        action="enumerate",
        draws=[{"names": list("abcdfgh"), "low": 1, "high": 10, "replacement": True}],
        event=["a=1"],
    )
    assert report.status is Status.RESOURCE_LIMIT


@pytest.mark.parametrize("shift", [Fraction(1, 10**6), Fraction(1, 7)])
def test_a_wrong_posterior_is_not_shown(monkeypatch: pytest.MonkeyPatch, shift: Fraction) -> None:
    true = fp.bayes_posterior

    def wrong(*args):
        out = true(*args)
        out[0][0] += shift
        return out

    monkeypatch.setattr(fp, "bayes_posterior", wrong)
    report = run(
        action="bayes_table",
        hypotheses=[
            {"label": "a", "prior": "1/2", "likelihood": "1/3"},
            {"label": "b", "prior": "1/2", "likelihood": "1/5"},
        ],
    )
    assert report.status is Status.NOT_VERIFIED and not report.rows


def test_a_wrong_pairing_count_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    true = fp.pairing_counts

    def wrong(a: int, b: int):
        out = dict(true(a, b))
        out[max(out)] += Fraction(1, 10**6)
        return out

    monkeypatch.setattr(fp, "pairing_counts", wrong)
    report = run(action="random_pairing", people=10, type_a=4)
    assert report.status is Status.NOT_VERIFIED and not report.rows


def test_the_second_enumeration_is_exact_for_large_close_values() -> None:
    """A 1e-9 tolerance called x^3 and x^3 + 1 equal at a million, and the two routes disagreed."""
    source = [{"names": ["x", "y"], "low": 999_990, "high": 999_999, "replacement": True}]
    report = run(action="enumerate", draws=source, event=["x*x*x = y*y*y + 1"])
    assert report.status is Status.OK and report.rows[0].latex.endswith("= 0")
    divided = run(action="enumerate", draws=source, event=["x/y > 1"])
    assert divided.status is Status.OK and fraction(Fraction(45, 100)) in divided.rows[0].latex


def test_a_percent_is_read_exactly() -> None:
    def table(prior: str, other: str):
        hypotheses = [
            {"label": "D", "prior": prior, "likelihood": "99%"},
            {"label": "no D", "prior": other, "likelihood": "5%"},
        ]
        return run(action="bayes_table", hypotheses=hypotheses)

    assert "\\frac{11}{566}" in latex(table("0.1%", r"99.9\%"))
    assert table("0.1%", "99%").status is Status.PARSE_ERROR  # still never normalised silently


def test_bars_are_an_absolute_value_and_a_remainder_names_the_floor_form() -> None:
    dice = [{"names": ["x", "y"], "low": 1, "high": 6, "replacement": True}]
    near = run(action="enumerate", draws=dice, event=["|x - y| <= 1"])
    assert fraction(Fraction(4, 9)) in latex(near)
    for event in ["Mod(x+y, 3) = 0", "(x+y) % 3 = 0"]:
        refused = run(action="enumerate", draws=dice, event=[event])
        assert refused.status is Status.PARSE_ERROR and "floor" in (refused.message or "")
    two = run(action="enumerate", draws=dice, event=["|x| + |y| = 2"])
    assert two.status is Status.PARSE_ERROR and "abs(" in (two.message or "")
