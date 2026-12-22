"""Infinite series: a value only for a series that converges, agrees with its partial sums, and states where it holds."""

import pytest
import sympy as sp
from minerva_engine import Engine, ExpressionInput, Status, SumsInput, parse_latex, parse_text
from minerva_engine.errors import MinervaMathError
from minerva_engine.indexed import infinite
from minerva_engine.testing import budget_limits

SAFE = {"lambda": ["positive"], "t": ["positive"]}


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits())


def value(engine: Engine, source: str, assumptions=None, action="evaluate_constant", **kw):
    fmt = kw.pop("format", "latex")
    return engine.sums(
        SumsInput(
            expression=ExpressionInput(input=source, format=fmt, assumptions=assumptions or {}),
            action=action,
            **kw,
        )
    )


# (series, assumptions, expected closed form in text syntax)
@pytest.mark.parametrize(
    ("source", "assumptions", "expected"),
    [
        (r"\sum_{n=1}^{\infty} n x^{n-1}", {"x": ["real"]}, "1/(1 - x)^2"),
        (r"\sum_{n=1}^{\infty} \frac{1}{n^2}", {}, "pi^2/6"),
        (r"\sum_{n=1}^{\infty} \frac{(-1)^{n+1}}{n}", {}, "log(2)"),
        (r"\sum_{n=0}^{\infty} \frac{1}{2^n}", {}, "2"),
        (
            r"\sum_{k=0}^{\infty} \frac{\lambda^k}{k!} e^{-\lambda} s^k",
            {"lambda": ["positive"], "s": ["real"]},
            "exp(lambda_*(s - 1))",
        ),
    ],
)
def test_known_series(engine, source, assumptions, expected) -> None:
    result = value(engine, source, assumptions)
    assert result.status is Status.OK, result.message
    assert "not a proof" in result.message
    got = sp.sympify(parse_latex(result.result_latex, assumptions))
    wanted = parse_text(expected.replace("lambda_", "lambda"), assumptions)
    assert sp.simplify(got - wanted) == 0


def test_the_region_of_convergence_is_a_condition_unless_the_assumptions_give_it(engine) -> None:
    open_ = value(engine, r"\sum_{n=1}^{\infty} n x^{n-1}", {"x": ["real"]})
    assert [c.established for c in open_.conditions] == [False]
    given = value(
        engine, r"\sum_{n=1}^{\infty} n e^{-\lambda t}\left(1-e^{-\lambda t}\right)^{n-1}", SAFE
    )
    assert given.status is Status.OK and [c.established for c in given.conditions] == [True]
    # without the signs of lambda and t nothing is established
    bare = value(
        engine,
        r"\sum_{n=1}^{\infty} n e^{-\lambda t}\left(1-e^{-\lambda t}\right)^{n-1}",
        {"lambda": ["real"], "t": ["real"]},
    )
    assert all(not c.established for c in bare.conditions)


def test_a_boltzmann_sum_is_summed(engine) -> None:
    result = value(
        engine,
        r"\sum_{n=0}^{\infty} e^{-\beta\omega(n+\frac{1}{2})}",
        {"beta": ["positive"], "omega": ["positive"]},
    )
    assert result.status is Status.OK and "sinh" in result.result_latex


@pytest.mark.parametrize(
    ("source", "word"),
    [
        (r"\sum_{n=1}^{\infty} \frac{1}{n}", "does not converge"),
        (r"\sum_{n=0}^{\infty} 2^n", "does not converge"),
        (r"\sum_{n=1}^{\infty} (-1)^n", "does not converge"),
        (r"\sum_{n=1}^{\infty} \frac{\sin(n)}{n}", "not decided"),
        (r"\sum_{n=2}^{\infty} \frac{1}{n \log n}", "not decided"),
        (r"\sum_{n=1}^{\infty} x_n", "read alone"),
    ],
)
def test_divergent_undecided_and_indexed_series_have_no_value(engine, source, word) -> None:
    result = value(engine, source)
    assert result.status is Status.UNSUPPORTED and word in result.message
    assert result.result_latex is None


@pytest.mark.parametrize("error", ["1", "1000001/1000000", "x"])
def test_a_wrong_closed_form_is_never_shown(monkeypatch, error) -> None:
    right = infinite._propose
    factor = -1 if error == "1" else sp.sympify(error)
    monkeypatch.setattr(infinite, "_propose", lambda node: sp.simplify(right(node) * factor))
    # In this process, so the damaged proposal is the one that is checked.
    from minerva_engine.indexed.operation import sums

    result = sums(
        SumsInput(
            expression=ExpressionInput(
                input=r"\sum_{n=1}^{\infty} n x^{n-1}", assumptions={"x": ["real"]}
            ),
            action="evaluate_constant",
        ),
        budget_limits(),
    )
    assert result.status is Status.NOT_VERIFIED and result.result_latex is None


def test_infinity_is_read_only_as_the_upper_limit_of_a_sum(engine) -> None:
    for source in (r"\sum_{n=1}^{\infty} \infty", r"\sum_{n=\infty}^{4} n", r"\infty"):
        assert value(engine, source).status is Status.PARSE_ERROR
    assert value(engine, r"\prod_{n=1}^{\infty} \frac{1}{n}").status is not Status.OK
    for read in (parse_latex, lambda s: parse_latex(s, allow_sums=True)):
        with pytest.raises(MinervaMathError):
            read(r"\sum_{n=1}^{\infty} x^n")
    with pytest.raises(MinervaMathError):
        parse_text("Sum(x^n, (n, 1, oo))", allow_sums=True)
    factored = value(engine, r"\sum_{n=1}^{\infty} x^n", {"x": ["real"]}, action="factor")
    assert factored.status is not Status.OK


def test_text_syntax(engine) -> None:
    result = value(engine, "Sum(1/n^2, (n, 1, oo))", format="text")
    assert result.status is Status.OK and "pi" in result.result_latex


def test_check_compares_the_users_value_with_the_series(engine) -> None:
    series, real = r"\sum_{n=1}^{\infty} n x^{n-1}", {"x": ["real"]}
    right = value(engine, series, real, action="check", candidate={"result": r"\frac{1}{(1-x)^2}"})
    assert right.status is Status.OK, right.message
    wrong = value(engine, series, real, action="check", candidate={"result": r"\frac{x}{(1-x)^2}"})
    assert wrong.status is Status.NOT_VERIFIED and wrong.result_latex is None
