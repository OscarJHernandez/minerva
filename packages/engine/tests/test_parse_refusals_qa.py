"""Refusals found by the December tutor QA that used to say too little for the model to recover.

`a_{m+n}` was "unsupported subscript", `B(\\alpha_1, \\alpha_2)` was "expected ')'" and an `\\int` sent to `integrate`
pointed back at `integrate`. Each is still refused (nothing is read differently) but with a closed code and the form
that works.
"""

import pytest
from minerva_engine.errors import ParseError
from minerva_engine.latexparse import parse_latex
from minerva_engine.notation.models import InputCode


@pytest.mark.parametrize(
    "source",
    [r"a_{m+n} + a_{m-n} = 1", r"a_{n-1}", r"x_{2*k}", r"a_{n/2}"],
)
def test_a_computed_subscript_is_refused_as_a_sequence_term(source: str) -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(source)
    assert caught.value.code is InputCode.INDEX_EXPRESSION_SUBSCRIPT
    assert "solve_recurrence" in str(caught.value)


@pytest.mark.parametrize("source", [r"a_{2m}", r"x_{12}", r"a_{mn}", r"\alpha_{1}"])
def test_a_subscript_of_letters_and_digits_is_still_one_name(source: str) -> None:
    expr = parse_latex(source)
    assert len(expr.free_symbols) == 1


@pytest.mark.parametrize("source", [r"\frac{B(\alpha_1,\alpha_2)}{2}", r"f(x, y)", r"(a, b) + 1"])
def test_a_comma_in_parentheses_is_refused_with_the_known_spellings(source: str) -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(source)
    assert caught.value.code is InputCode.ARGUMENT_LIST_NOT_READ
    assert caught.value.recoverable
    assert r"\operatorname{B}(a, b)" in caught.value.suggestions


def test_the_beta_function_and_plain_groups_still_read() -> None:
    assert str(parse_latex(r"\operatorname{B}(a, b)")) == "beta(a, b)"
    assert parse_latex(r"(x+1)(y)") == parse_latex(r"y (x+1)")


def test_an_integral_sign_names_the_arguments_of_integrate() -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(r"\frac{\rho}{3} \int_0^R z\,\pi(R^2-z^2)\,dz")
    assert caught.value.code is InputCode.INTEGRAL_SIGN_NOT_READ_HERE
    assert caught.value.recoverable
    text = str(caught.value)
    assert "integrand alone" in text and "`lower`" in text and "`upper`" in text
