"""Minerva reads back the hypergeometric functions it prints (QA after PR 311: `integrate` returned a 2F1 and
`simplify` refused the same LaTeX with `unexpected '}'`)."""

from __future__ import annotations

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status
from minerva_engine.errors import ParseError
from minerva_engine.latexparse import parse_latex
from minerva_engine.latexprint import to_latex
from minerva_engine.testing import budget_limits

a, b, c, x = sp.symbols("a b c x")


@pytest.mark.parametrize(
    "expr",
    [
        sp.hyper([a, b], [a + 1], x),
        sp.hyper([], [a], x),  # 0F1: an empty upper row
        sp.hyper([a], [], x),  # 1F0: an empty lower row
        x * sp.hyper([a, b], [c], -(x**2) / 4),
        sp.hyper(
            [sp.Rational(1, 2), a + 1], [a + 2, b], sp.sqrt(x + 1)
        ),  # a \left( \right) in the argument
    ],
)
def test_the_printed_form_reads_back_as_the_same_function(expr: sp.Expr) -> None:
    assert parse_latex(to_latex(expr)) == expr


def test_the_textbook_spelling_is_read() -> None:
    assert parse_latex(r"{}_2F_1(a, b; c; x)") == sp.hyper([a, b], [c], x)
    assert (
        parse_latex(r"2\,{}_{2}F_{1}\left(a, b; c; \frac{x}{2}\right) + 1")
        == 2 * sp.hyper([a, b], [c], x / 2) + 1
    )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (r"{}_2F_1(a; c; x)", "2 upper and 1 lower"),  # a parameter missing: never padded
        (r"{}_1F_1(a, b; c; x)", "1 upper and 1 lower"),  # one too many
        (
            r"{}_2F_1(a, b, c, x)",
            "separated by semicolons",
        ),  # commas only: which is which is not guessed
    ],
)
def test_a_parameter_count_that_does_not_match_is_refused(source: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_latex(source)


def test_a_printed_2f1_goes_back_into_simplify() -> None:
    engine = Engine(budget_limits())
    printed = to_latex(sp.hyper([1, 1], [2], x))
    result = engine.simplify(ExpressionInput(input=printed, format="latex", assumptions={}))
    assert result.status is Status.OK
    assert (
        result.result_latex is not None and r"\log" in result.result_latex
    )  # 2F1(1,1;2;x) = -log(1-x)/x


@pytest.mark.parametrize(
    "source",
    [
        r"{}_{2}F_{1}\!\left(\begin{matrix} -b, a+1 \\ a+2 \end{matrix}\middle| 1\right)",
        r"{}_{2}F_{1}\,\left(\begin{matrix} -b, a+1 \\ a+2 \end{matrix}\middle| 1\right)",
        r"{}_2F_1\!(-b, a+1; a+2; 1)",
    ],
)
def test_a_spacing_command_before_the_bracket_is_read(source: str) -> None:
    # QA after PR 312: the model wrote `\!` before `\left(` and the read-back failed with "unexpected '}'"
    a, b = sp.symbols("a b")
    assert parse_latex(source) == sp.hyper((-b, a + 1), (a + 2,), 1)
