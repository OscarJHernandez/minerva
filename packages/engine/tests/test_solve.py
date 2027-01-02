"""Polynomial solving: closed forms, solvability by radicals, honest limits, verification."""

import pytest
from minerva_engine import Engine, Status
from minerva_engine.solve import solve_polynomial
from minerva_engine.testing import budget_limits

L = budget_limits()


def solve(eq: str, var: str | None = None, **assumptions: list[str]):  # type: ignore[no-untyped-def]
    return solve_polynomial(eq, var, assumptions, L)


def test_reducible_cubic_factors_and_gives_exact_roots() -> None:
    r = solve("x^3+x^2+x+1=0")
    assert r.status is Status.OK and r.degree == 3
    assert sorted(f.degree for f in r.factors) == [1, 2]
    exact = {root.exact_latex for root in r.roots}
    assert exact == {"-1", r"\mathrm{i}", r"- \mathrm{i}"}
    assert [root.real for root in r.roots].count(True) == 1
    v = r.verification
    assert v and v.roots_substituted_back and v.vieta_holds and v.count_matches_degree
    assert v.exact_roots_match_numeric is True


def test_quintic_without_formula_is_reported_as_such() -> None:
    r = solve("x^5-x-1=0")
    assert r.status is Status.OK
    (factor,) = r.factors
    assert factor.radicals == "no" and "not solvable" in factor.radicals_reason
    assert len(r.roots) == 5 and all(root.exact_latex is None for root in r.roots)
    assert "poly:not-solvable-by-radicals" in r.features
    assert any("no formula in radicals" in n for n in r.notes)
    assert r.verification and r.verification.roots_substituted_back


def test_solvable_quintic_formula_exists_but_is_not_produced() -> None:
    r = solve("x^5-5x+12=0")
    assert r.factors[0].radicals == "yes"
    assert any("cannot construct" in n for n in r.notes)
    assert len(r.roots) == 5


def test_cubic_with_three_real_roots_notes_casus_irreducibilis() -> None:
    r = solve("x^3-3x+1=0")
    assert sum(root.real for root in r.roots) == 3
    assert "poly:casus-irreducibilis" in r.features


def test_roots_have_multiplicities_through_factors() -> None:
    r = solve("x^2-2x+1=0")
    assert r.factors[0].multiplicity == 2 and len(r.roots) == 2
    assert all(root.numeric == "1" for root in r.roots)


@pytest.mark.parametrize(
    ("equation", "distinct"),
    [
        ("(x-1)^3=0", {"1": 3}),
        ("x^3-3x^2+3x-1=0", {"1": 3}),  # the same triple root, expanded
        ("(x-2)^2(x+1)=0", {"2": 2, "-1": 1}),
        ("x^4=0", {"0": 4}),
        ("(x-1)^2(x+3)^3=0", {"1": 2, "-3": 3}),
    ],
)
def test_repeated_roots_are_exact_with_their_multiplicity(
    equation: str, distinct: dict[str, int]
) -> None:
    """A multiple root used to crash (`internal_error`, the iteration cannot converge on it) or be split into
    two nearby numbers (`2` and `2.000000000000000000001897`). Roots of the squarefree factors are simple."""
    r = solve(equation)
    assert r.status is Status.OK, r.message
    assert len(r.roots) == r.degree  # a root of multiplicity m is listed m times
    found: dict[str, int] = {}
    for root in r.roots:
        found[root.numeric] = root.multiplicity
        assert root.real
    assert found == distinct
    v = r.verification
    assert v and v.roots_substituted_back and v.vieta_holds and v.count_matches_degree


def test_repeated_roots_agree_with_mpmath_polyroots_on_the_distinct_values() -> None:
    """(x-1)^2 (x+3)^3: the distinct roots and their multiplicities, against hand-written values.

    mpmath.polyroots is not run on the repeated-root polynomial itself: Durand-Kerner converges only linearly at a
    multiple root and raised NoConvergence on a CI runner. It is run on the polynomial with the repeats removed,
    (x-1)(x+3) = x^2 + 2x - 3, where it is well conditioned. The multiplicities follow from the factored input.
    """
    import mpmath

    r = solve("(x-1)^2(x+3)^3=0")
    reference = sorted(
        {round(float(mpmath.re(z)), 6) for z in mpmath.polyroots([1, 2, -3], maxsteps=2000)}
    )
    assert reference == [-3.0, 1.0]
    assert sorted({float(root.numeric) for root in r.roots}) == reference
    multiplicity = {round(float(root.numeric)): root.multiplicity for root in r.roots}
    assert multiplicity == {1: 2, -3: 3}


def test_symbolic_coefficients_quadratic_has_a_formula_higher_degrees_do_not() -> None:
    q = solve("ax^2+bx+c=0", "x")
    assert q.status is Status.OK and q.symbolic_coefficients
    assert len(q.factors[0].exact_roots_latex) == 2 and q.roots == []
    quintic = solve("ax^5+bx+c=0", "x")
    assert (
        quintic.factors[0].radicals == "no" and "Abel-Ruffini" in quintic.factors[0].radicals_reason
    )
    cubic = solve("ax^3+bx+c=0", "x")
    assert cubic.factors[0].radicals == "yes" and "poly:general-formula-exists" in cubic.features


def test_degree_above_six_is_not_decided() -> None:
    r = solve("x^7-x-1=0")
    assert r.factors[0].radicals == "undetermined" and len(r.roots) == 7


@pytest.mark.parametrize(
    ("eq", "status"),
    [
        (r"\sin x = x", Status.UNSUPPORTED),
        ("x^2=y", Status.UNSUPPORTED),  # which unknown?
        ("x^2+1", Status.PARSE_ERROR),  # no equals sign
        (r"\foo = 1", Status.PARSE_ERROR),
        ("3 = 3", Status.UNSUPPORTED),
        (r"\sqrt{2}x^2 = 1", Status.UNSUPPORTED),  # irrational coefficients
        ("x^{100} = 1", Status.RESOURCE_LIMIT),
    ],
)
def test_unsupported_inputs_are_explicit(eq: str, status: Status) -> None:
    assert solve(eq).status is status


def test_choosing_the_unknown_resolves_ambiguity() -> None:
    r = solve("x^2=y", "x")
    assert r.status is Status.OK and r.symbolic_coefficients
    assert len(r.factors[0].exact_roots_latex) == 2


def test_engine_runs_solve_in_the_sandbox() -> None:
    engine = Engine(budget_limits())
    r = engine.solve("x^4+x+1=0")
    assert r.status is Status.OK and len(r.roots) == 4 and r.duration_ms >= 0
    assert engine.solve("x^2-1=0", "z").status is Status.PARSE_ERROR


def test_a_cubic_with_complex_roots_times_a_linear_factor_is_verified() -> None:
    # exploration QA (Kepler brachistochrone): (u - 1)(1 + 2u^2 - 2u^3) = 0 was refused as not verified because the
    # product of the complex roots was compared with the tolerance at 15 digits. Real root of 2u^3 - 2u^2 - 1 from
    # Cardano by hand: u = 1/3 + c + 1/(9c), c = (31/108 + sqrt(105)/36)^(1/3) = 1.2971565081774...
    r = solve("(u - 1)(1 + 2u^2 - 2u^3) = 0", "u")
    assert r.status is Status.OK and r.verification and r.verification.vieta_holds
    c = (31 / 108 + 105**0.5 / 36) ** (1 / 3)
    real = sorted(float(x.numeric) for x in r.roots if x.real)
    assert real == pytest.approx([1.0, 1 / 3 + c + 1 / (9 * c)], abs=1e-12)


def test_wrong_twin_a_perturbed_root_still_fails_vieta(monkeypatch: pytest.MonkeyPatch) -> None:
    import sympy as sp

    real_nroots = sp.Poly.nroots

    def nudged(self, *a, **k):  # type: ignore[no-untyped-def]
        roots = real_nroots(self, *a, **k)
        return [roots[0] + sp.Float("1e-18"), *roots[1:]] if self.degree() == 3 else roots

    monkeypatch.setattr(sp.Poly, "nroots", nudged)
    r = solve("(u - 1)(1 + 2u^2 - 2u^3) = 0", "u")
    assert r.status is Status.NOT_VERIFIED and not r.roots


def test_an_equation_that_always_holds_is_said_to_hold_and_not_refused_as_unreadable() -> None:
    for equation, unknown in (("2(x+1) = 2x+2", "x"), ("a x - a x = 0", "x"), ("3 = 3", None)):
        r = solve(equation, unknown)
        assert r.status is Status.UNSUPPORTED and "nothing to solve" in r.message and not r.roots
    # A near miss is not "the same", and a missing unknown stays an input error.
    assert "nothing to solve" not in solve("2(x+1) = 2x+3", "x").message
    assert solve("y = 2", "x").status is Status.PARSE_ERROR
