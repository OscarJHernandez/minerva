"""`\\mathrm{B}(a, b)` is the Beta function, as `\\operatorname{B}(a, b)` is; with any other argument list it is refused."""

import pytest
from minerva_engine.errors import ParseError
from minerva_engine.latexparse import parse_latex


def test_mathrm_b_of_two_arguments_is_the_beta_function() -> None:
    assert parse_latex(r"\mathrm{B}(p, q+1)") == parse_latex(r"\operatorname{B}(p, q+1)")


@pytest.mark.parametrize("wrong", [r"\mathrm{B}(p)", r"\mathrm{B}(p, q, r)", r"\mathrm{B} x"])
def test_mathrm_b_with_another_argument_list_is_refused(wrong: str) -> None:
    with pytest.raises(ParseError):
        parse_latex(wrong)
