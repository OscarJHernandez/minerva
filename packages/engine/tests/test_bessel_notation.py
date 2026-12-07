"""Bessel functions J, Y, I, K as first-class notation (tutoring benchmark ch13_problem_010).

Read as `\\operatorname{K}_{\\nu}(z)`, `\\mathrm{K}_{\\nu}(z)`, `\\operatorname{besselk}(\\nu, z)` and text `besselk(nu, z)`;
a bare `K_{1/2}(z)` stays an undeclared applied function, with a hint naming the spelling that is read.
"""

import pytest
import sympy as sp
from minerva_engine import Engine
from minerva_engine.claims import bessel_hint
from minerva_engine.errors import ParseError
from minerva_engine.latexparse import parse_latex
from minerva_engine.latexprint import to_latex
from minerva_engine.models import Status
from minerva_engine.numeric.models import NumericInput
from minerva_engine.testing import budget_limits
from minerva_engine.textparse import parse_text

nu, z, x = sp.symbols("nu z x")
HALF = sp.Rational(1, 2)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\operatorname{K}_{1/2}(z)", sp.besselk(HALF, z)),
        (r"\mathrm{K}_{\nu}(2z)", sp.besselk(nu, 2 * z)),
        (r"\operatorname{I}_{0}(x)", sp.besseli(0, x)),
        (r"\operatorname{J}_{\nu}(x)", sp.besselj(nu, x)),
        (r"\mathrm{Y}_{1}(x)", sp.bessely(1, x)),
        (r"\operatorname{besselk}(1/2, z)", sp.besselk(HALF, z)),
        (r"\mathrm{besselk}(\nu, z)", sp.besselk(nu, z)),
        (r"\operatorname{K}_{1/2}(z)^2", sp.besselk(HALF, z) ** 2),
    ],
)
def test_bessel_notation_is_read(source: str, expected: sp.Expr) -> None:
    assert parse_latex(source) == expected


@pytest.mark.parametrize("func", [sp.besselj, sp.bessely, sp.besseli, sp.besselk])
def test_text_syntax_and_round_trip(func: sp.Function) -> None:
    e = func(nu, z) + func(HALF, x)
    assert parse_text(str(e)) == e
    assert parse_latex(str(to_latex(e))) == e
    assert parse_latex(str(to_latex(func(nu, z) ** 2))) == func(nu, z) ** 2


@pytest.mark.parametrize(
    "source",
    [
        r"\operatorname{K}(z)",  # no order
        r"\mathrm{K}_{1/2}",  # no argument
        r"\operatorname{K}_{1/2}(z, x)",
        r"\operatorname{K}_{1/2}^2(z)",  # a power in the old position is ambiguous
        r"K_{1/2}(z)",  # a bare letter is an undeclared function, not a Bessel function
    ],
)
def test_other_spellings_stay_refused(source: str) -> None:
    with pytest.raises(ParseError):
        parse_latex(source)


def test_the_bare_spelling_gets_a_hint() -> None:
    assert r"\operatorname{K}_{1/2}(...)" in bessel_hint(r"K_{1/2}(z) = 1")
    assert bessel_hint(r"K_{x}(z)") == ""  # an order that is not number-like gets no guess
    assert bessel_hint(r"\operatorname{K}_{1/2}(z)") == ""


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def test_the_half_order_closed_form_is_proved_for_positive_z(engine: Engine) -> None:
    for spelling in (r"\operatorname{K}_{1/2}", r"\mathrm{K}_{1/2}"):
        r = engine.check_identity(
            spelling + r"(z) = \sqrt{\frac{\pi}{2z}}\exp(-z)", {"z": ["positive"]}
        )
        assert r.status is Status.OK and r.verdict in ("proved_equal", "numerically_equal")
        assert r.counterexample is None


@pytest.mark.parametrize(
    "latex",
    [
        r"\operatorname{K}_{1/2}(z) = \sqrt{\frac{\pi}{z}}\exp(-z)",  # missing factor 2
        r"\operatorname{K}_{3/2}(z) = \sqrt{\frac{\pi}{2z}}\exp(-z)",  # the wrong order
        r"\operatorname{K}_{1/2}(z) = \sqrt{\frac{\pi}{2z}}\exp(z)",  # the wrong sign
    ],
)
def test_wrong_twins_have_a_counterexample(engine: Engine, latex: str) -> None:
    r = engine.check_identity(latex, {"z": ["positive"]})
    assert r.verdict == "not_identity" and r.counterexample is not None


def test_the_recurrence_and_its_wrong_twin(engine: Engine) -> None:
    good = (
        r"\operatorname{K}_{\nu+1}(z) = \operatorname{K}_{\nu-1}(z)"
        r"+\frac{2\nu}{z}\operatorname{K}_{\nu}(z)"
    )
    bad = good.replace(r"\frac{2\nu}{z}", r"\frac{\nu}{z}")
    a = {"z": ["positive"], "nu": ["real"]}
    assert engine.check_identity(good, a).verdict in ("proved_equal", "numerically_equal")
    assert engine.check_identity(bad, a).verdict == "not_identity"


def test_a_bare_k_is_not_decided(engine: Engine) -> None:
    r = engine.check_identity(r"K_{1/2}(z) = \sqrt{\frac{\pi}{2z}}\exp(-z)", {"z": ["positive"]})
    assert r.status is Status.UNSUPPORTED


def test_evaluate_numeric_computes_a_bessel_value(engine: Engine) -> None:
    r = engine.numeric(
        NumericInput(action="evaluate", expression=r"\operatorname{K}_{1/2}(2)", digits=15)
    )
    assert r.status is Status.OK
    assert r.values[0].decimal.startswith("0.119937771968")
    # the same number as the closed form
    r2 = engine.numeric(
        NumericInput(action="evaluate", expression=r"\sqrt{\frac{\pi}{4}}\exp(-2)", digits=15)
    )
    assert r2.values[0].decimal == r.values[0].decimal
