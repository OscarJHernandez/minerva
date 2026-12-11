"""The selected-product rewrite is source preserving and bounded to scalar finite products."""

from __future__ import annotations

import pytest
from minerva_engine.errors import ParseError
from minerva_engine.indexed.models import SumsInput
from minerva_engine.indexed.selected_rewrite import combine_exponentials
from minerva_engine.models import ExpressionInput, Limits, Status
from minerva_engine.ops import parse_expression


def run(source: str, *, assumptions=None, comparison: str | None = None):
    return combine_exponentials(
        SumsInput(
            expression=ExpressionInput(input=source, assumptions=assumptions or {}),
            action="combine_exponentials",
            comparison_latex=comparison,
        ),
        Limits(),
    )


def test_finite_exp_product_keeps_lhs_index_bounds_and_exponent_tokens() -> None:
    result = run(r"A=\prod_{j=1}^{3}\exp{(u_j)}")
    assert result.status is Status.OK
    assert result.result_latex == r"A=\exp\left(\sum_{j=1}^{3} (u_j)\right)"
    assert result.verification is not None and result.verification.passed


def test_equality_inside_the_label_survives() -> None:
    result = run(r"A_{k=1}=\prod_{j=1}^{3}\exp{(u_j)}")
    assert result.status is Status.OK
    assert result.result_latex and result.result_latex.startswith("A_{k=1}=")


def test_exact_opposite_comparison_requires_matching_product_and_checks_correction() -> None:
    selected = r"L=\prod_{i=1}^{N}\frac{\exp{(a x_i^2)}}{c}"
    trusted = r"\prod_{i=1}^{N}\frac{\exp{(-a x_i^2)}}{c}"
    result = run(selected, assumptions={"N": ["integer", "positive"]}, comparison=trusted)
    assert result.status is Status.OK
    assert result.sign_comparison == "opposite"
    assert (
        result.corrected_result_latex
        == r"L=\left(c\right)^{-N} \exp\left(\sum_{i=1}^{N} -\left((a x_i^2)\right)\right)"
    )
    assert result.corrected_verification is not None and result.corrected_verification.passed


def test_ungrouped_multi_term_exponent_is_kept_as_one_summand() -> None:
    source = r"A=\prod_{i=1}^{N}\exp{u_i+v_i}"
    result = run(source, assumptions={"N": ["integer", "positive"]})
    assert result.status is Status.OK
    assert result.result_latex == r"A=\exp\left(\sum_{i=1}^{N} \left(u_i+v_i\right)\right)"
    assert result.verification is not None and result.verification.passed

    assumptions = {"N": ["integer", "positive"], "i": ["integer"]}
    original = parse_expression(
        ExpressionInput(input=r"\prod_{i=1}^{N}\exp{u_i+v_i}", assumptions=assumptions),
        Limits(),
        allow_sums=True,
    )
    assert original is not None
    with pytest.raises(ParseError, match="is also used outside its sum"):
        parse_expression(
            ExpressionInput(
                input=r"\exp\left(\sum_{i=1}^{N}u_i+v_i\right)", assumptions=assumptions
            ),
            Limits(),
            allow_sums=True,
        )


@pytest.mark.parametrize(
    "trusted",
    [
        r"\prod_{i=1}^{N}\frac{\exp{(-a x_i^2)}}{d}",
        r"\prod_{i=1}^{M}\frac{\exp{(-a x_i^2)}}{c}",
        r"\prod_{i=1}^{N}\frac{\exp{(-a x_i^2+b)}}{c}",
        r"B+\prod_{i=1}^{N}\frac{\exp{(-a x_i^2)}}{c}",
        r"2\prod_{i=1}^{N}\frac{\exp{(-a x_i^2)}}{c}",
    ],
)
def test_unrelated_comparisons_never_flip_the_sign(trusted: str) -> None:
    result = run(
        r"L=\prod_{i=1}^{N}\frac{\exp{(a x_i^2)}}{c}",
        assumptions={"N": ["integer", "positive"], "M": ["integer", "positive"]},
        comparison=trusted,
    )
    assert result.status is Status.OK
    assert result.sign_comparison == "incomparable"
    assert result.corrected_result_latex is None


def test_unknown_symbolic_bounds_and_matrix_factors_are_refused() -> None:
    unknown = run(r"A=\prod_{i=1}^{N}\exp{(x_i)}")
    matrix = run(r"A=\prod_{i=1}^{3}X_i\exp{(x_i)}")
    assert unknown.status is Status.CONDITIONS_NOT_SATISFIED
    assert matrix.status is Status.UNSUPPORTED
