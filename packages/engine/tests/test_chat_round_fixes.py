"""Inputs refused or answered badly in the wider chat test after PR 339, each with a wrong twin."""

from __future__ import annotations

import pytest
from minerva_engine import Engine
from minerva_engine.claims import ClaimChecker
from minerva_engine.errors import MinervaMathError
from minerva_engine.indexed.models import SumsInput
from minerva_engine.latexparse import parse_latex
from minerva_engine.models import ExpressionInput, Limits, Status
from minerva_engine.notation.names import read_command_name
from minerva_engine.numeric.compute import NumericRefusal, read_number
from minerva_engine.testing import budget_limits


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits())


def latex(source: str, **assumptions: list[str]) -> ExpressionInput:
    return ExpressionInput(input=source, format="latex", assumptions=assumptions)


# --- a decimal is the rounded value ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "status"),
    [
        (r"\frac{3}{4} = 0.8", "holds"),
        (r"\frac{3}{4} = 0.75", "holds"),
        (r"\frac{3}{4} = 0.7", "fails"),
        (r"-\frac{3}{4} = -0.7", "fails"),
        (r"-\frac{3}{4} = -0.8", "holds"),
        (r"\frac{1}{8} = 0.13", "holds"),  # away from zero
        (r"\frac{1}{8} = 0.12", "holds"),  # to the even digit
        (r"\frac{3}{8} = 0.37", "fails"),
        (r"\frac{1}{3} = 0.33", "holds"),
        (r"\frac{2}{3} = 0.66", "fails"),
    ],
)
def test_a_decimal_at_the_rounding_edge(claim: str, status: str) -> None:
    assert ClaimChecker({}, Limits()).check(claim).status == status


# --- constants have a value --------------------------------------------------------------------------


def test_a_number_has_its_decimal_instead_of_unchanged_and_nothing_else(engine: Engine) -> None:
    three_quarters = engine.transform(latex(r"\frac{3}{4}"), [])
    assert three_quarters.status is Status.UNCHANGED
    assert three_quarters.decimal == "0.75"
    assert "0.75" in three_quarters.message
    symbolic = engine.transform(latex(r"\frac{3a}{4}"), [])
    assert symbolic.status is Status.UNCHANGED
    assert symbolic.decimal is None


def test_sums_of_a_number_and_of_terms_without_the_index(engine: Engine) -> None:
    def run(source: str) -> tuple[Status, str | None, str]:
        result = engine.sums(SumsInput(expression=latex(source), action="evaluate_constant"))
        return result.status, result.decimal, result.message

    status, decimal, _ = run(r"\frac{12}{46}")
    assert (status, decimal) == (Status.UNCHANGED, "0.260869565217391")
    status, _, message = run(r"\sum_{i=1}^{6} \frac{(3-1)^2 + 5}{7}")
    assert status is Status.OK
    assert "do not contain the index i, so this sum is 6 times one value" in message
    for ordinary in (r"\sum_{i=1}^{6} i^2", r"\sum_{i=1}^{n} 1"):
        assert "do not contain the index" not in run(ordinary)[2]


# --- numbers -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("6.37e6 + 4.2e6", "10570000"),
        ("1 - 0.25", "3/4"),
        ("-1 + 2*3", "5"),
        ("1e-3+1", "1001/1000"),
        ("1/2 + 1/3", "5/6"),
        ("1e-3", "1/1000"),
    ],
)
def test_a_sum_of_plain_numbers_is_read_exactly(text: str, value: str) -> None:
    assert str(read_number(text)) == value


@pytest.mark.parametrize(
    "text", ["1 + a", "1 + 2 m", "(1+2)*3", "1 +", "1 ++ 2", "2**3", "1/0 + 1"]
)
def test_anything_else_is_still_refused(text: str) -> None:
    with pytest.raises(NumericRefusal):
        read_number(text)


# --- names and brackets ------------------------------------------------------------------------------


def test_a_number_before_a_bracket_multiplies_and_an_index_does_not() -> None:
    read = lambda s: parse_latex(s, {}, Limits())  # noqa: E731
    assert read("2[a+b]") == read("2(a+b)")
    assert read(r"3x + 2\,[a+b]") == read("3x + 2(a+b)")
    for refused in ("x[2]", "x2[3]", "x_1[2]", "x^2[a]", "2[a, b]"):
        with pytest.raises(MinervaMathError):
            read(refused)


def test_a_roman_subscript_is_the_word() -> None:
    read = lambda s: parse_latex(s, {}, Limits())  # noqa: E731
    assert read(r"x_{\mathrm{new}}") == read(r"x_{\text{new}}") == read("x_{new}")
    assert read(r"x_{\mathrm{new}}") != read("x_{old}")


def test_names_in_braces() -> None:
    assert read_command_name("v_{new}") == "v_new"
    assert read_command_name(r"v_{\mathrm{new}}") == "v_new"
    for other in ("v_{n+1}", "vw_{1}", "v_new", r"\mathrm{ecc}"):
        assert read_command_name(other) is None


def test_isolate_reads_a_braced_unknown_and_names_the_way_out_for_e(engine: Engine) -> None:
    assert engine.isolate(latex("v_{new} = v + a t"), "v_{new}").status is Status.OK
    refused = engine.isolate(latex("a(1-e^2) = p"), "e")
    assert refused.status is Status.PARSE_ERROR
    assert r"write it as \epsilon" in refused.message
    taken = engine.isolate(latex(r"\epsilon(1-e^2) = p"), "e")
    assert r"write it as \eta" in taken.message
    assert engine.isolate(latex(r"a(1-\epsilon^2) = p"), "epsilon").status is Status.OK
    # An equation that has no e at all keeps the plain message.
    assert "does not occur" in engine.isolate(latex("a b = p"), "e").message


# --- hats --------------------------------------------------------------------------------------------

ESTIMATE = r"\hat\sigma^2 = \frac{1}{2}[a+b]"


def test_a_hat_is_a_number_only_when_declared(engine: Engine) -> None:
    refused = engine.check_identity(r"(\hat\sigma + a)^2 = \hat{\sigma}^2 + 2a\hat\sigma + a^2", {})
    assert refused.status is Status.UNSUPPORTED
    assert '{"sigma_hat": ["positive"]}' in refused.message
    declared = {"sigma_hat": ["positive"]}
    right = engine.check_identity(
        r"(\hat\sigma + a)^2 = \hat{\sigma}^2 + 2a\hat\sigma + a^2", declared
    )
    assert right.verdict == "proved_equal"
    wrong = engine.check_identity(r"(\hat\sigma + a)^2 = \hat{\sigma}^2 + a^2", declared)
    assert wrong.verdict == "not_identity"


@pytest.mark.parametrize(
    "equation",
    [r"\hat n \hat\sigma = \hat\sigma \hat n", r"\hat\sigma \vec{v} = \vec{v} \hat\sigma"],
)
def test_other_vectors_beside_a_declared_hat_stay_undecided(engine: Engine, equation: str) -> None:
    result = engine.check_identity(equation, {"sigma_hat": ["positive"]})
    assert result.status is Status.UNSUPPORTED


def test_the_prose_checker_still_treats_every_hat_as_a_possible_vector() -> None:
    checker = ClaimChecker({"sigma_hat": ["positive"]}, Limits())
    assert checker.check(r"\hat\sigma \hat\sigma = \hat\sigma^2").status == "unverified"


def test_a_claimed_value_without_bounds_says_where_they_go(engine: Engine) -> None:
    result = engine.integrate(latex(r"\int_0^4 x\,dx"), "x", target="8")
    assert result.status is Status.PARSE_ERROR
    assert "give both bounds in `lower` and `upper`" in result.message
