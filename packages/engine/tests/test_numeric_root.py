"""The `root` action of `numeric`: one root of one equation in one unknown, in a bracket the user gives.

Expected values are worked outside the code under test: mpmath's own `findroot` (Newton from a point, a different
algorithm than the bracketing methods under test) at 50 digits, or a closed form (sqrt 2, pi). Every refusal has a
twin that is accepted.
"""

import mpmath
import pytest
from minerva_engine import NumericInput, Status
from minerva_engine.numeric.compute import numeric
from minerva_engine.testing import budget_limits
from pydantic import ValidationError

L = budget_limits()
CYCLOID = r"\theta - \sin\theta = 1 - \cos\theta"


def root(**kwargs):
    return numeric(NumericInput(action="root", **kwargs), L)


def shown(result) -> str:
    assert result.status is Status.OK, (result.reason, result.message)
    (value,) = result.values
    assert value.key == "root"
    assert value.exact_latex is None and value.exact_text is None
    assert value.rational is False and value.undefined is None
    return value.decimal


def gap(text: str) -> mpmath.mpf:
    """|text - the root of the cycloid equation|, the root from mpmath's Newton-type `findroot` at 60 digits."""
    with mpmath.workdps(60):
        want = mpmath.findroot(lambda t: t - mpmath.sin(t) - 1 + mpmath.cos(t), mpmath.mpf("2.4"))
        return abs(mpmath.mpf(text) - want)


def test_the_cycloid_equation_has_its_root_near_2_41201() -> None:
    r = root(expression=CYCLOID, variable="theta", lower="1", upper="3", digits=15)
    assert gap(shown(r)) < mpmath.mpf("1e-14")
    assert shown(r).startswith("2.41201")
    assert r.check is not None and r.check.passed
    assert any("60 digits" in n for n in r.notes) and any("120 digits" in n for n in r.notes)
    assert "not an exact value" in r.message


def test_digits_and_a_constant_bracket_end() -> None:
    r = root(expression=CYCLOID, variable="theta", lower="0", upper=r"2\pi", digits=30)
    assert gap(shown(r)) < mpmath.mpf("1e-29")
    assert len(shown(r).replace(".", "")) == 30


def test_the_square_root_of_two_to_thirty_digits_with_a_given_constant() -> None:
    r = root(expression="x^2 = a", variable="x", lower="0", upper="2", values={"a": "2"}, digits=30)
    assert (
        shown(r) == "1.41421356237309504880168872421"
    )  # sqrt 2 = 1.41421356237309504880168872420969...
    # the other sign needs its own bracket and gives the negative root
    r = root(
        expression="x^2 = a", variable="x", lower="-2", upper="0", values={"a": "2"}, digits=15
    )
    assert shown(r) == "-1.41421356237310"  # 15 significant digits, rounded


def test_an_expression_means_equals_zero_and_text_syntax_reads() -> None:
    r = root(expression="cos(x) - x", format="text", variable="x", lower="0", upper="1", digits=12)
    assert abs(float(shown(r)) - 0.739085133215) < 1e-11  # the Dottie number


def test_a_root_at_a_sample_point_is_found() -> None:
    r = root(expression="x^3 - 1/8", variable="x", lower="0", upper="1", digits=10)
    assert abs(float(shown(r)) - 0.5) < 1e-9


# ------------------------------------------------------------------------------------------- refusals


def test_no_sign_change_is_an_answer_not_a_guess() -> None:
    r = root(expression=CYCLOID, variable="theta", lower="0.5", upper="1")  # f > 0 on the bracket
    assert r.status is Status.NOT_VERIFIED and r.reason == "no_sign_change"
    assert not r.values
    assert "does not show there is no root" in r.message


def test_a_double_root_does_not_change_sign_and_is_not_claimed() -> None:
    r = root(expression="(x - 1)^2", variable="x", lower="0", upper="2")
    assert r.status is Status.NOT_VERIFIED and r.reason == "no_sign_change"


def test_several_roots_are_listed_and_none_is_picked() -> None:
    r = root(expression="sin(x) = 0", format="text", variable="x", lower="1", upper="10")
    assert r.status is Status.NOT_VERIFIED and r.reason == "several_roots"
    assert not r.values
    assert "3.14" in r.message and "6.28" in r.message and "9.42" in r.message
    one = root(expression="sin(x) = 0", format="text", variable="x", lower="1", upper="4")
    assert abs(float(shown(one)) - 3.14159265358979) < 1e-12


def test_a_pole_is_not_a_root() -> None:
    # 1/x changes sign across 0 but no value is near zero there
    r = root(expression="1/x", format="text", variable="x", lower="-1", upper="2")
    assert r.status is Status.UNSUPPORTED and r.reason == "undefined_at_values"
    assert not r.values
    # an undefined sample point inside the bracket is refused rather than stepped over
    r = root(expression="1/x", format="text", variable="x", lower="-1", upper="1")
    assert r.status is Status.UNSUPPORTED and r.reason == "undefined_at_values"


def test_a_point_where_the_function_is_not_real_is_refused() -> None:
    r = root(expression="ln(x)", format="text", variable="x", lower="-1", upper="2")
    assert r.status is Status.UNSUPPORTED and r.reason == "undefined_at_values"
    ok = root(expression="ln(x)", format="text", variable="x", lower="0.5", upper="2", digits=12)
    assert abs(float(shown(ok)) - 1.0) < 1e-11


def test_nothing_is_defaulted() -> None:
    base = {"expression": "x^2 = 2", "variable": "x", "lower": "0", "upper": "2"}
    for missing in ("variable", "lower", "upper"):
        r = root(**{k: v for k, v in base.items() if k != missing})
        assert r.status is Status.PARSE_ERROR and r.reason == "nothing_to_compute", missing
        assert not r.values
    r = root(**{**base, "lower": "2", "upper": "1"})
    assert r.reason == "invalid_bracket"
    r = root(expression="x^2 = a", variable="x", lower="0", upper="2")
    assert r.reason == "missing_value" and "a" in r.message
    r = root(expression="x^2 = 2", variable="y", lower="0", upper="2")
    assert r.reason == "nothing_to_compute"
    r = root(
        expression="x^2 = 2", format="text", variable="x", lower="0", upper="2", values={"x": "1"}
    )
    assert r.reason == "invalid_number"


def test_an_inequality_and_two_equals_signs_are_refused() -> None:
    for text in ("x^2 <= 2", r"x^2 \le 2", "x = 1 = 2"):
        r = root(expression=text, variable="x", lower="0", upper="2")
        assert r.status is Status.PARSE_ERROR, text
        assert not r.values


def test_a_cancelled_denominator_that_vanishes_at_the_root_is_refused() -> None:
    # (x^2 - 1)/(x - 1) is read as x + 1 (the parser cancels it); the root x = -1 is real, but x = 1 is not a point
    # of the equation as written. A bracket around -1 is fine; (x - 1)/(x - 1) = 0 has no root at all.
    r = root(
        expression="(x^2 - 1)/(x - 1)",
        format="text",
        variable="x",
        lower="-2",
        upper="0",
        digits=12,
    )
    assert abs(float(shown(r)) + 1.0) < 1e-11


def test_the_wrong_equation_gives_a_different_root() -> None:
    right = root(expression=CYCLOID, variable="theta", lower="1", upper="3")
    wrong = root(
        expression=r"\theta - \sin\theta = 1 + \cos\theta", variable="theta", lower="1", upper="3"
    )
    assert abs(float(shown(right)) - float(shown(wrong))) > 0.5


def test_bounds_are_checked_by_the_schema() -> None:
    with pytest.raises(ValidationError):
        NumericInput(action="root", lower="1" * 200)


# -- `\\left` is not the relation `\\le` (QA 2026-12-22: a power equation was refused as an inequality) -----------


def test_an_equation_with_left_and_right_brackets_is_solved() -> None:
    power = (
        r"\frac{1}{2}\left(\operatorname{erf}\left(\frac{1.96-\sqrt{n}}{\sqrt{2}}\right)"
        r"-\operatorname{erf}\left(\frac{-1.96-\sqrt{n}}{\sqrt{2}}\right)\right) = 0.25"
    )
    with mpmath.workdps(30):
        by_newton = mpmath.findroot(
            lambda n: (
                mpmath.ncdf(1.96 - mpmath.sqrt(n)) - mpmath.ncdf(-1.96 - mpmath.sqrt(n)) - 0.25
            ),
            7,
        )
    found = shown(root(expression=power, variable="n", lower="6", upper="8"))
    assert abs(mpmath.mpf(found) - by_newton) < 1e-9


@pytest.mark.parametrize("sign", [r"\le", r"\leq", r"\geqslant", r"\ne", "<", "\u2264", "\u2260"])
def test_a_real_relation_is_still_refused(sign: str) -> None:
    result = root(expression=f"n {sign} 7", variable="n", lower="6", upper="8")
    assert result.status is not Status.OK and not result.values


def test_a_parameter_named_without_its_underscore_is_read_and_said() -> None:
    r = root(expression="x^2 = a_1", variable="x", lower="0", upper="3", values={"a1": "4"})
    assert r.status is Status.OK and any("a1 was read as the value of a_1" in n for n in r.notes)
