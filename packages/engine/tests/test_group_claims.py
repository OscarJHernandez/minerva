"""Group-theory notation in the model's prose is never sampled, never called false, never learned."""

import pytest
from minerva_engine import check_claim, check_claims
from minerva_engine.claims import group_notation
from minerva_engine.testing import budget_limits

L = budget_limits()

GROUP_CLAIMS = [
    r"G/(C_2 \times C_2) = C_2",
    r"G / N \cong C_2",
    r"C_2 \times C_2 = V_4",
    r"\mathrm{Gal}(f) = D_4",
    r"\operatorname{Aut}(C_6) \cong C_2",
    r"\mathbb{Z}/6\mathbb{Z} = C_6",
    r"[G:H] = 2",
    r"Z(G) = C_2",
    r"\frac{G}{N} = C_2",
    r"N \trianglelefteq G",
    r"C_3 \rtimes C_4 = Q_8",
]


@pytest.mark.parametrize("latex", GROUP_CLAIMS)
def test_group_claim_is_unverified_with_reason(latex: str) -> None:
    assert group_notation(latex)
    got = check_claim(latex, {}, L)
    if r"\cong" in latex or "trianglelefteq" in latex:
        assert got.status == "not_an_equation"  # not an equality sign: never tested
        return
    assert got.status == "unverified"
    assert "group" in got.detail


@pytest.mark.parametrize(
    "latex",
    [
        r"x/2 = y",
        r"C_1 + C_2 = 3",
        r"D_2 = 4\pi",
        r"F = G m / r^2",
        r"S_3 = 2 S_1 + 1",
        r"G/c^4 = 2",
    ],
)
def test_ordinary_algebra_is_not_swallowed(latex: str) -> None:
    assert not group_notation(latex)


def test_never_learned_and_wrong_twin_still_caught() -> None:
    results = check_claims(
        [r"G/(C_2 \times C_2) = C_2", r"G = D_4", r"\sin^2 x + \cos^2 x = 2", r"G = 8"], {}, [], L
    )
    assert results[0].status == "unverified"
    assert results[1].status != "fails"
    assert results[2].status == "fails"  # an ordinary false identity is still caught
    assert results[3].status != "fails"
    assert not results[1].given


CYCLE_CLAIMS = [
    r"g (3\,4) g^{-1} = (1\,2)",
    r"(1\,2)(3\,4) = (3\,4)(1\,2)",
    r"\sigma = (1\;2\;3)",
    r"g\sigma g^{-1} = (1\ 2)",
    r"(1\,2)^2 = \mathrm{id}",
    r"(r_1\, r_2)(r_3\, r_4) = e",
    r"(1,2,3)(4,5) = (4,5)(1,2,3)",
    r"(1,2,3)^{-1} = (1,3,2)",
    r"\tau = (1,2)",
    r"(3 4) = (4 3)",
]


@pytest.mark.parametrize("latex", CYCLE_CLAIMS)
def test_cycle_notation_is_unverified(latex: str) -> None:
    assert group_notation(latex)
    got = check_claim(latex, {}, L)
    assert got.status == "unverified"
    assert "group" in got.detail


@pytest.mark.parametrize(
    "latex",
    [
        r"(3)(4) = 12",
        r"2(3+4) = 14",
        r"(x, y) = (1, 2)",
        r"f(1) = 2",
        r"f(1,2) = 3",
        r"(1) \quad x = 1",
        r"(-1)^n = 1",
        r"(2,3) + (1,1) = (3,4)",
        r"(x+1)(x-1) = x^2 - 1",
        r"(2)(3) = 6",
    ],
)
def test_ordinary_arithmetic_is_not_a_cycle(latex: str) -> None:
    assert not group_notation(latex)


def test_cycle_context_does_not_hide_false_arithmetic() -> None:
    results = check_claims([r"g (3\,4) g^{-1} = (1\,2)", r"(3)(4) = 13", r"2(3+4) = 15"], {}, [], L)
    assert results[0].status == "unverified"
    assert results[1].status == "fails"
    assert results[2].status == "fails"
