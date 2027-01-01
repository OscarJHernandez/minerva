"""Values put into sums, numbers and roots: cancelled denominators, size limits and a second route that has no value."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import pytest
from minerva_engine import Engine, Status
from minerva_engine.indexed.models import SumsInput
from minerva_engine.models import ExpressionInput
from minerva_engine.numeric import compute, regression
from minerva_engine.numeric.models import NumericInput
from minerva_engine.testing import budget_limits


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits())


def total(engine: Engine, source: str, values: dict[str, str] | None = None, **kw: Any) -> Any:
    assumptions = kw.pop("assumptions", {})
    expression = ExpressionInput(input=source, format="latex", assumptions=assumptions)
    return engine.sums(
        SumsInput(expression=expression, action="evaluate_constant", values=values, **kw)
    )


def number(engine: Engine, source: str, values: dict[str, str], **kw: Any) -> Any:
    action = kw.pop("action", "evaluate")
    return engine.numeric(
        NumericInput(action=action, expression=source, format="latex", values=values, **kw)
    )


# -- sums ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "values"),
    [
        (r"\sum_{j=1}^{3}\frac{x}{x}", {"x": "0"}),
        (r"\sum_{j=1}^{3}\frac{j-2}{j-2}", None),
        (r"\sum_{j=1}^{3}\sum_{k=1}^{j}\frac{k-j}{k-j}", None),
        (r"\sum_{j=1}^{\infty}\frac{j-3}{(j-3) 2^j}", None),
        (r"\sum_{j=1}^{90000}\frac{\sqrt{j}-7}{\sqrt{j}-7}", None),  # a decimal only, j = 49
    ],
)
def test_a_term_that_is_zero_over_zero_has_no_value(
    engine: Engine, source: str, values: dict[str, str] | None
) -> None:
    r = total(engine, source, values)
    assert r.status is not Status.OK and r.result_latex is None and r.decimal is None


@pytest.mark.parametrize(
    ("source", "values", "latex"),
    [
        (r"\sum_{j=1}^{3}\frac{x}{x}", {"x": "2"}, "3"),
        (r"\sum_{j=1}^{3}\frac{j-4}{j-4}", None, "3"),
        (r"\sum_{j=1}^{3} j x", {"x": r"\sqrt{3}"}, r"6 \sqrt{3}"),
        (r"\sum_{j=0}^{\infty} \frac{1}{2^j}", {}, "2"),
        (r"\sum_{j=0}^{\infty} r^j", {"r": "1/3"}, r"\frac{3}{2}"),
    ],
)
def test_sums_that_do_have_a_value(
    engine: Engine, source: str, values: dict[str, str] | None, latex: str
) -> None:
    r = total(engine, source, values)
    assert r.status is Status.OK and r.result_latex == latex, r.message


def test_a_number_beside_a_product_is_kept(engine: Engine) -> None:
    r = total(engine, r"3 + \prod_{i=1}^{3} i")
    assert r.decimal is not None and float(r.decimal) == 9


def test_a_missing_value_is_named_and_digits_are_respected(engine: Engine) -> None:
    missing = total(engine, r"\sum_{j=1}^{3} j x", {})
    assert missing.status is not Status.OK and "x" in missing.message
    r = total(engine, r"\sum_{j=1}^{100}\frac{1}{\sqrt{j}+7}", digits=30)
    with mp.workdps(50):
        true = mp.fsum(1 / (mp.sqrt(j) + 7) for j in range(1, 101))
        assert abs(mp.mpf(r.decimal.split()[0]) - true) < mp.mpf(10) ** -27


@pytest.mark.parametrize(
    ("source", "values"),
    [
        (r"\sum_{j=1}^{2}2^{n}", {"n": "10000000000"}),
        (r"\sum_{j=1}^{5000}2^{j^2}", None),
        (r"\sum_{j=1}^{3} n!", {"n": "100000"}),
    ],
)
def test_a_sum_too_large_to_write_is_a_limit_and_not_a_crash(
    engine: Engine, source: str, values: dict[str, str] | None
) -> None:
    assert total(engine, source, values).status is Status.RESOURCE_LIMIT


# -- one number ----------------------------------------------------------------------------------------


def test_a_power_too_large_to_write_keeps_its_decimal(engine: Engine) -> None:
    r = number(engine, r"(1+\frac{r}{365})^{3650}", {"r": "0.05"})
    assert r.status is Status.OK
    assert abs(float(r.values[0].decimal) - (1 + 0.05 / 365) ** 3650) < 1e-10
    assert number(engine, "2^{n}", {"n": "10000000000"}).status is Status.RESOURCE_LIMIT


def test_cancellation_in_the_second_route_is_not_called_a_disagreement(engine: Engine) -> None:
    r = number(engine, r"\frac{1}{\sqrt{x^2+1}-x}", {"x": "1e50"})
    assert r.status is Status.OK and abs(float(r.values[0].decimal) / 2e50 - 1) < 1e-12


@pytest.mark.parametrize(
    ("source", "x", "status"),
    [
        (r"\operatorname{zeta}(x)", "1", "undefined"),
        (r"\operatorname{zeta}(x)-\operatorname{zeta}(x)+1", "1", "undefined"),
        (r"\operatorname{digamma}(x)", "0", "undefined"),
        (r"\operatorname{digamma}(x)", "-1", "undefined"),
        (r"\operatorname{zeta}(x)", "1.00000000000000001", "not_verified"),  # SciPy rounds it to 1
        (r"\operatorname{digamma}(x)", "1/3", "ok"),
    ],
)
def test_special_functions_at_and_near_their_poles(
    engine: Engine, source: str, x: str, status: str
) -> None:
    r = number(engine, source, {"x": x})
    shown = [v.decimal for v in r.values if v.decimal]
    if status == "ok":
        assert r.status is Status.OK
        assert abs(float(shown[0]) - float(mp.digamma(mp.mpf(1) / 3))) < 1e-12
    elif status == "not_verified":
        assert r.status is Status.NOT_VERIFIED and not shown
    else:
        assert r.status is not Status.NOT_VERIFIED and not shown


# -- roots ---------------------------------------------------------------------------------------------


def test_special_functions_of_a_root_stay_inside_the_checked_range(engine: Engine) -> None:
    psi = r"\operatorname{digamma}(x)"
    found = number(engine, psi, {}, action="root", variable="x", lower="1", upper="2")
    assert found.status is Status.OK
    assert found.values[0].decimal.startswith("1.46163214496836")
    wide = number(engine, psi + "-6", {}, action="root", variable="x", lower="300", upper="500")
    assert wide.status is not Status.OK and not wide.values
    given = r"x-\operatorname{digamma}(a)"
    bracket = {"action": "root", "variable": "x", "lower": "0", "upper": "20"}
    assert number(engine, given, {"a": "3"}, **bracket).status is Status.OK
    assert number(engine, given, {"a": "1000"}, **bracket).status is not Status.OK


# -- rows ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lost", [None, compute._Undefined()])
def test_a_row_only_one_route_can_compute_is_not_verified(
    monkeypatch: pytest.MonkeyPatch, lost: Any
) -> None:
    request = NumericInput(
        action="evaluate_rows", expression="2 x", format="latex", columns={"x": ["1", "3"]}
    )
    assert regression.evaluate_rows(request, budget_limits()).status is Status.OK
    monkeypatch.setattr(compute, "_independent_value", lambda *_: lost)
    r = regression.evaluate_rows(request, budget_limits())
    assert r.status is Status.NOT_VERIFIED and not r.values
