"""Everyday notation that the tutoring benchmark's model wrote and the tools refused.

Each accepted notation is checked three ways: it reads to the right tree, what Minerva prints reads back, and
an identity that uses it is judged correctly (a true one is accepted, a wrong twin is rejected with a witness).
Each refusal that stays is typed and names the form or the tool that does read it. Every input here was
written from scratch for this file: none is taken from a book.
"""

from __future__ import annotations

import pytest
import sympy as sp
from minerva_engine import (
    Engine,
    ExpressionInput,
    MinervaMathError,
    NumericInput,
    ParseError,
    Status,
    parse_latex,
)
from minerva_engine.latexprint import to_latex
from minerva_engine.notation.models import InputCode
from minerva_engine.numeric.compute import numeric, read_number
from minerva_engine.testing import budget_limits

n = sp.Symbol("n")
k = sp.Symbol("k")
x = sp.Symbol("x")


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


# --- reading ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\binom{n}{k}", sp.binomial(n, k)),
        (r"\dbinom{n}{2}", sp.binomial(n, 2)),
        (r"\binom52", sp.Integer(10)),
        (r"\hbar^2", sp.Symbol("hbar") ** 2),
        (r"\hbar_0 \omega", sp.Symbol("hbar_0") * sp.Symbol("omega")),
        (r"\lfloor x \rfloor", sp.floor(x)),
        (r"\left\lceil \frac{n}{2} \right\rceil", sp.ceiling(n / 2)),
        (r"\operatorname{floor}(x)", sp.floor(x)),
        (r"n!", sp.factorial(n)),
        (r"(2n-1)!!", sp.factorial2(2 * n - 1)),
        (r"k!(n-k)!", sp.factorial(k) * sp.factorial(n - k)),
        (r"\frac{n!}{k!}", sp.factorial(n) / sp.factorial(k)),
        (r"n!^2", sp.factorial(n) ** 2),
        (r"5!", sp.Integer(120)),
        (r"\operatorname{B}(a, b)", sp.beta(*sp.symbols("a b"))),
        (r"\operatorname{polygamma}(1, x)", sp.polygamma(1, x)),
        (r"\operatorname{erfc}(x)", sp.erfc(x)),
    ],
)
def test_everyday_notation_reads_to_the_expected_tree(source: str, expected: sp.Expr) -> None:
    assert parse_latex(source) == expected


@pytest.mark.parametrize(
    "expr",
    [
        sp.binomial(n, k),
        sp.floor(x / 2) + sp.ceiling(x),
        sp.factorial(n) / sp.factorial2(n),
        sp.beta(n, k) * sp.erf(x),
        sp.Symbol("hbar") * sp.Symbol("ell"),
        sp.polygamma(2, x) - sp.erfc(x),
    ],
)
def test_what_minerva_prints_reads_back_as_the_same_expression(expr: sp.Expr) -> None:
    assert parse_latex(str(to_latex(expr))) == expr


@pytest.mark.parametrize(
    "source",
    [
        r"n!!!",  # a triple factorial is not a notation: (n!)! is written with brackets
        r"\lfloor x",  # unclosed
        r"\lfloor x \rceil",  # mismatched
        r"\binom{n}",  # missing the bottom
        r"\operatorname{B}(a)",  # one argument
        r"\operatorname{B} a b",  # no brackets
        r"\binom{n}{k}{m}!!!",
        r"x^2!",  # the factorial of an unbraced exponent is not guessed
    ],
)
def test_malformed_forms_are_refused_not_guessed(source: str) -> None:
    with pytest.raises(MinervaMathError):
        parse_latex(source)


def test_a_huge_factorial_is_bounded_before_sympy_evaluates_it() -> None:
    with pytest.raises(MinervaMathError):
        parse_latex(r"100000!")
    with pytest.raises(MinervaMathError):
        parse_latex(r"\binom{100000}{3}")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\big(x+1\big)^2", (x + 1) ** 2),
        (r"\Big( x \Big) + \bigg[ n \bigg]", x + n),
        (r"\cos\!\big(2x\big)", sp.cos(2 * x)),
    ],
)
def test_a_size_command_is_ignored_like_left_and_right(source: str, expected: sp.Expr) -> None:
    assert parse_latex(source) == expected


# --- judged as identities, with wrong twins --------------------------------------------------------
INT_N = {"n": ["integer", "positive"], "k": ["integer", "nonnegative"]}


@pytest.mark.parametrize(
    ("latex", "assumptions"),
    [
        (r"\binom{n}{2} = \frac{n(n-1)}{2}", INT_N),
        (r"\binom{n}{k} = \frac{n!}{k!(n-k)!}", INT_N),
        (r"\lceil \frac{n}{2} \rceil = \lfloor \frac{n+1}{2} \rfloor", INT_N),
        (r"\lfloor x \rfloor + 1 = \lfloor x + 1 \rfloor", {"x": ["real"]}),
        (r"\frac{(2n-1)!!}{(2n)!!} = \frac{(2n)!}{4^n (n!)^2}", INT_N),
        (r"\hbar^2 \omega = \hbar \cdot \hbar \cdot \omega", {"hbar": ["positive"]}),
        (
            r"\operatorname{B}(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}",
            {"a": ["positive"], "b": ["positive"]},
        ),
        (r"\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)", {"x": ["real"]}),
    ],
)
def test_a_true_identity_in_everyday_notation_is_accepted(
    engine: Engine, latex: str, assumptions: dict[str, list[str]]
) -> None:
    result = engine.check_identity(latex, assumptions)
    assert result.status is Status.OK, result.message
    assert result.verdict in ("proved_equal", "numerically_equal")
    assert result.counterexample is None


@pytest.mark.parametrize(
    ("latex", "assumptions"),
    [
        (r"\binom{n}{2} = \frac{n^2}{2}", INT_N),  # a dropped term
        (r"\binom{n}{k} = \frac{n!}{k!(n-k+1)!}", INT_N),  # an off-by-one in the denominator
        (
            r"\lceil \frac{n}{2} \rceil = \lfloor \frac{n}{2} \rfloor",
            INT_N,
        ),  # equal only for even n
        (r"\lfloor x \rfloor = x", {"x": ["real"]}),
        (r"\lfloor x \rfloor = \lceil x \rceil", {"x": ["real"]}),
        # true at every non-integer, false exactly at the integers: only a probe at one finds it
        (r"\lceil x \rceil = \lfloor x \rfloor + 1", {"x": ["real"]}),
        (r"\lceil \frac{n}{3} \rceil = \lfloor \frac{n}{3} \rfloor + 1", INT_N),
        (r"\frac{(2n-1)!!}{(2n)!!} = \frac{(2n)!}{4^n n!}", INT_N),  # a dropped square
        (r"\frac{(2n)!!}{n!} = 2^n n!", INT_N),  # (2n)!! = 2^n n!, so this is off by a factor n!
        (r"\hbar^2 = \hbar", {"hbar": ["positive"]}),
        (
            r"\operatorname{B}(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b+1)}",
            {"a": ["positive"], "b": ["positive"]},
        ),
        (r"\operatorname{erfc}(x) = 1 + \operatorname{erf}(x)", {"x": ["real"]}),
    ],
)
def test_a_wrong_twin_in_everyday_notation_is_rejected_with_a_witness(
    engine: Engine, latex: str, assumptions: dict[str, list[str]]
) -> None:
    result = engine.check_identity(latex, assumptions)
    assert result.status is Status.OK and result.verdict == "not_identity", result.message
    witness = result.counterexample
    assert witness is not None and witness.lhs_value != witness.rhs_value


def test_plain_floor_in_latex_is_refused_with_the_form_that_is_read() -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(r"floor(x) = x")
    error = caught.value
    assert error.code is InputCode.TEXT_SYNTAX_IN_LATEX
    assert any("lfloor" in s for s in error.suggestions)


def test_text_syntax_reads_the_rounding_functions_and_two_argument_functions(
    engine: Engine,
) -> None:
    from minerva_engine import parse_text

    assert parse_text("floor(x) + ceil(x)") == sp.floor(x) + sp.ceiling(x)
    assert parse_text("binomial(n, 2)") == sp.binomial(n, 2)
    with pytest.raises(MinervaMathError):
        parse_text("binomial(n)")


# --- refusals that stay, typed ---------------------------------------------------------------------------
def test_a_sum_in_an_identity_is_checked_on_explicit_instances_never_proved(engine: Engine) -> None:
    result = engine.check_identity(r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}", INT_N)
    assert result.status is Status.OK and result.verdict == "numerically_equal"
    assert "not proved for every size" in result.message
    wrong = engine.check_identity(r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2} + 1", INT_N)
    assert wrong.verdict == "not_identity"


def test_a_sum_outside_the_sums_tool_names_the_tool(engine: Engine) -> None:
    result = engine.simplify(ExpressionInput(input=r"\sum_{i=1}^{n} i + 1", assumptions=INT_N))
    assert result.status is Status.PARSE_ERROR
    assert result.diagnostic is not None
    assert result.diagnostic.code is InputCode.SUM_NOT_READ_HERE
    assert result.diagnostic.suggestions == ["sums"]
    assert "sums" in result.message and "evaluate_constant" in result.message


def test_a_sum_is_still_never_sampled_in_a_scalar_operation() -> None:
    with pytest.raises(ParseError):
        parse_latex(r"\sum_{i=1}^{3} x_i")
    with pytest.raises(ParseError):
        parse_latex(r"\prod_{i=1}^{3} i")


def test_a_prime_is_refused_with_a_name_that_is_read() -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(r"(\rho - \rho')\, g + x_1'")
    error = caught.value
    assert error.code is InputCode.PRIME_NOTATION and error.recoverable
    assert error.symbols == ("\\rho'", "x_1'")
    assert error.suggestions == ("\\rho_{p}", "x_{1p}")
    for suggestion in error.suggestions:  # the names offered are names the parser reads
        assert isinstance(parse_latex(suggestion + " + 1"), sp.Expr)


def test_a_leibniz_fraction_is_still_refused_and_names_the_tools_that_read_derivatives() -> None:
    with pytest.raises(ParseError) as caught:
        parse_latex(r"\frac{dn}{dy} + n")
    error = caught.value
    assert error.code is InputCode.DERIVATIVE_NOTATION_NOT_READ
    assert error.symbols == (r"\frac{dn}{dy}",)
    assert "differentiate" in error.suggestions and "variation" in error.suggestions


def test_the_index_of_a_sum_declared_with_other_than_an_integer_is_a_typed_refusal(
    engine: Engine,
) -> None:
    from minerva_engine import ExpressionInput, SumsInput

    result = engine.sums(
        SumsInput(
            action="evaluate_constant",
            expression=ExpressionInput(
                input=r"\sum_{k=0}^{3} k", assumptions={"k": ["real", "negative"]}
            ),
        )
    )
    assert result.status is Status.PARSE_ERROR
    assert result.diagnostic is not None
    assert result.diagnostic.code is InputCode.BOUND_INDEX_DECLARED
    assert result.diagnostic.symbols == ["k"]


def test_a_sum_with_binomials_and_factorials_is_evaluated_by_the_sums_tool(engine: Engine) -> None:
    from minerva_engine import ExpressionInput, SumsInput

    # sum (-1)^k C(4,k) (4-k)! is the number of derangements of 4 things, 9 (computed by hand: 24 - 24 + 12 - 4 + 1)
    result = engine.sums(
        SumsInput(
            action="evaluate_constant",
            expression=ExpressionInput(input=r"\sum_{k=0}^{4} (-1)^k \binom{4}{k}(4-k)!"),
        )
    )
    assert result.status is Status.OK, result.message
    assert result.result_latex == "9"


# --- numbers with arithmetic or units ---------------------------------------------------------------------
def test_a_product_of_plain_numbers_is_multiplied_exactly() -> None:
    from fractions import Fraction

    assert read_number("23*1.66e-27") == Fraction(23) * Fraction("1.66e-27")
    assert read_number("10 * 133.3") == Fraction(1333, 1)
    assert read_number("2*3*0.5") == Fraction(3)
    assert read_number("1e5") == Fraction(100000)  # an exponent is not a unit


@pytest.mark.parametrize(
    "text", ["10 Pa", "473 K", "2 kg", "3 m/s", r"5896\,\text{nm}", "1.5 %", "a*2", "2*x"]
)
def test_a_number_with_a_unit_or_a_symbol_is_refused_and_says_why(text: str) -> None:
    from minerva_engine.numeric.compute import NumericRefusal

    with pytest.raises(NumericRefusal) as caught:
        read_number(text, "the value of P")
    assert caught.value.reason == "invalid_number"
    if text[0].isdigit() and text != "2*x":
        assert "unit" in str(caught.value) or "bare number" in str(caught.value)


def test_the_value_read_from_a_product_is_the_value_computed_with() -> None:
    result = numeric(
        NumericInput(action="evaluate", expression="2 m", values={"m": "3*0.5"}), budget_limits()
    )
    assert result.status is Status.OK, result.message
    assert result.values[0].exact_latex == "3"
    wrong = numeric(
        NumericInput(action="evaluate", expression="2 m", values={"m": "3 kg"}), budget_limits()
    )
    assert wrong.status is Status.PARSE_ERROR and wrong.reason == "invalid_number"


# --- the claim checker, which reads the model's own prose, uses the same notation ------------------------
@pytest.mark.parametrize(
    ("latex", "status"),
    [
        (r"\frac{n!}{(n-1)!} = n", "holds"),
        (r"(2n)!! = 2^{n} n!", "holds"),
        (r"\frac{n!}{(n-1)!} = n + 1", "fails"),  # differs by the constant 1
        (r"(2n)!! = 2^{n} (n+1)!", "not_identity"),
        (r"\lceil x \rceil = \lfloor x \rfloor + 1", "not_identity"),  # true except at the integers
        (r"\binom{n}{2} = \frac{n^2}{2}", "not_identity"),
    ],
)
def test_the_claim_checker_reads_and_judges_everyday_notation(latex: str, status: str) -> None:
    from minerva_engine import Limits
    from minerva_engine.claims import ClaimChecker, clean_assumptions

    clean, noncommutative = clean_assumptions({"x": ["real"], "n": ["integer", "positive"]})
    limits = Limits(timeout_seconds=60, max_concurrency=2)
    assert ClaimChecker(clean, limits, frozenset(noncommutative)).check(latex).status == status
