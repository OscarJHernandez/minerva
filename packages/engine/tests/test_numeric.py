"""Exact numbers from the user's numbers (operation `numeric`). Every expected value is worked out by hand, never
read from the code under test. The tests inject mistakes to check for disagreements between the two routes."""

from fractions import Fraction

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Engine, NumericInput, Status
from minerva_engine.numeric import compute
from minerva_engine.numeric.compute import numeric, read_number
from minerva_engine.numeric.models import NumericResult
from minerva_engine.testing import budget_limits
from pydantic import ValidationError

L = budget_limits()


def run(**kwargs):
    return numeric(NumericInput(**kwargs), L)


def by_key(result):
    return {v.key: v for v in result.values}


# ----------------------------------------------------------------------------- evaluate


def test_exact_value_with_pi_and_fractions() -> None:
    r = run(action="evaluate", expression=r"\frac{\pi r^2}{h}", values={"r": "6/5", "h": "3/2"})
    assert r.status is Status.OK, r.message
    v = by_key(r)["value"]
    assert v.exact_latex == r"\frac{24 \pi}{25}"  # pi (36/25) / (3/2)
    assert v.decimal == "3.01592894744620"  # 24 pi / 25 to 15 significant digits
    assert v.rational is False
    assert r.check is not None and r.check.passed and r.check.compared == 1
    assert "not an identity" in r.message


def test_decimals_are_read_exactly_and_digits_are_the_callers() -> None:
    r = run(action="evaluate", expression="x + y", values={"x": "0.1", "y": "0.2"})
    v = by_key(r)["value"]
    assert (v.exact_latex, v.decimal, v.rational) == (r"\frac{3}{10}", "0.3", True)
    r = run(action="evaluate", expression=r"\frac{1}{x}", values={"x": "3"}, digits=5)
    assert by_key(r)["value"].decimal == "0.33333"
    r = run(action="evaluate", expression=r"\frac{1}{x}", values={"x": "4"}, digits=1)
    assert by_key(r)["value"].decimal == "0.3"  # 0.25 does not end within one digit: rounded


def test_text_syntax_scientific_notation_and_greek_names() -> None:
    r = run(action="evaluate", expression="a*b**2", format="text", values={"a": "1.5e3", "b": "-2"})
    assert by_key(r)["value"].exact_latex == "6000"
    r = run(action="evaluate", expression=r"2\sigma_{1}", values={r"\sigma_{1}": "-1/4"})
    assert by_key(r)["value"].exact_latex == r"- \frac{1}{2}"


def test_complex_value_is_reported_not_hidden() -> None:
    r = run(action="evaluate", expression=r"\sqrt{x}", values={"x": "-4"})
    assert r.status is Status.OK
    assert by_key(r)["value"].decimal == "2 i"
    assert r.sign is None


@pytest.mark.parametrize(
    ("expression", "sign"),
    [
        (r"2 - \sqrt{5}", "negative"),
        (r"\sqrt{5} - 2", "positive"),
        (r"\sqrt{4} - 2", "zero"),
    ],
)
def test_scalar_sign_uses_the_exact_value(expression: str, sign: str) -> None:
    result = run(action="evaluate", expression=expression, digits=1)
    assert result.status is Status.OK
    assert result.sign == sign


def test_value_agreement_below_the_floor_does_not_confirm_a_wrong_sign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def opposite_sign(expr, variables, values):
        return compute.mp.mpc("-1e-120")

    monkeypatch.setattr(compute, "_independent_value", opposite_sign)
    result = run(action="evaluate", expression="x^3", values={"x": "1e-40"})
    assert result.status is Status.OK
    assert result.sign is None


@pytest.mark.parametrize(
    ("expression", "values"),
    [
        (r"\frac{1}{x - 1}", {"x": "1"}),
        (
            r"\frac{x}{x}",
            {"x": "0"},
        ),  # the parser cancels x/x to 1 while reading; the denominator is kept
        (r"\ln(x)", {"x": "0"}),
        (r"\frac{1}{x^2 - y^2}", {"x": "3/2", "y": "1.5"}),
    ],
)
def test_undefined_points_are_a_typed_refusal_never_nan(
    expression: str, values: dict[str, str]
) -> None:
    r = run(action="evaluate", expression=expression, values=values)
    assert r.status is Status.UNSUPPORTED and r.reason == "undefined_at_values"
    assert r.values == []


def test_missing_value_assumption_and_relation_refusals() -> None:
    r = run(action="evaluate", expression="x + y", values={"x": "1"})
    assert (r.status, r.reason) == (Status.PARSE_ERROR, "missing_value") and "y" in r.message
    # sqrt(x^2) is read as x when x is declared positive: a negative value would give a wrong number
    r = run(
        action="evaluate",
        expression=r"\sqrt{x^2}",
        values={"x": "-2"},
        assumptions={"x": ["positive"]},
    )
    assert r.reason == "value_violates_assumption" and r.values == []
    assert run(action="evaluate", expression="x = 2", values={"x": "1"}).reason == "parse_error"
    r = run(action="evaluate", expression="x", values={"x": "2", "z": "3"})
    assert r.status is Status.OK and any("z" in n for n in r.notes)


def test_wrong_twin_of_the_exact_route_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = compute._exact_value

    def off_by_a_little(expr, values):  # a sign slip, a dropped factor: here 1e-30 relative
        return real(expr, values) * (1 + compute.sp.Rational(1, 10**30))

    monkeypatch.setattr(compute, "_exact_value", off_by_a_little)
    r = run(action="evaluate", expression=r"\frac{\pi r^2}{h}", values={"r": "6/5", "h": "3/2"})
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree")
    assert r.values == [] and r.check is not None and not r.check.passed


# ----------------------------------------------------------------------------- summary


def test_population_and_sample_variance_are_labelled_and_both_by_default() -> None:
    data = ["2", "4", "4", "4", "5", "5", "7", "9"]  # mean 5, squared deviations sum to 32
    r = run(action="summary", data=data)
    v = by_key(r)
    assert v["mean"].exact_latex == "5" and v["median"].exact_latex == r"\frac{9}{2}"
    assert v["population_variance"].exact_latex == "4" and v["population_sd"].exact_latex == "2"
    assert v["sample_variance"].exact_latex == r"\frac{32}{7}"
    assert v["sample_sd"].exact_latex == r"\frac{4 \sqrt{14}}{7}"  # sqrt(32/7)
    assert "divides by n - 1" in v["sample_variance"].label
    assert any("not specified" in n for n in r.notes)
    only = by_key(run(action="summary", data=data, variance="sample"))
    assert (
        "population_variance" not in only and only["sample_variance"].exact_latex == r"\frac{32}{7}"
    )
    only = by_key(run(action="summary", data=data, variance="population"))
    assert "sample_variance" not in only


def test_summary_of_fractions_and_decimals_and_one_number() -> None:
    v = by_key(run(action="summary", data=["1/3", "0.5", "-1"]))
    assert v["sum"].exact_latex == r"- \frac{1}{6}"
    assert v["mean"].exact_latex == r"- \frac{1}{18}"
    assert (v["min"].exact_latex, v["max"].exact_latex) == ("-1", r"\frac{1}{2}")
    one = by_key(run(action="summary", data=["3"], variance="sample"))
    assert one["sample_variance"].undefined and one["sample_variance"].exact_latex is None


def test_summary_keeps_exactness_where_floats_cancel() -> None:
    # A one-pass float variance of 1e15 + {1, 2, 3} loses every digit; exact and 80-digit routes do not.
    v = by_key(
        run(action="summary", data=["1000000000000001", "1000000000000002", "1000000000000003"])
    )
    assert v["population_variance"].exact_latex == r"\frac{2}{3}"


def test_wrong_twin_variance_divides_by_the_wrong_count(monkeypatch: pytest.MonkeyPatch) -> None:
    real = compute._exact_moments

    def one_more(xs):
        total, mean, m2 = real(xs)
        return (
            total,
            mean,
            m2 * Fraction(len(xs) - 1, len(xs)),
        )  # sample variance computed as population

    monkeypatch.setattr(compute, "_exact_moments", one_more)
    r = run(action="summary", data=["2", "4", "4", "4", "5", "5", "7", "9"])
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


def test_wrong_twin_median_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        compute, "_exact_median", lambda xs: sorted(xs)[len(xs) // 2]
    )  # upper middle only
    assert run(action="summary", data=["1", "2", "3", "10"]).status is Status.NOT_VERIFIED


# ----------------------------------------------------------------------------- distances


def test_pairwise_distances_exact() -> None:
    v = by_key(run(action="distances", points=[["0", "0"], ["3", "4"], ["1", "1"]]))
    assert v["d:1:2"].exact_latex == "5"
    assert v["d:1:3"].exact_latex == r"\sqrt{2}"
    assert v["d:2:3"].exact_latex == r"\sqrt{13}"  # (2, 3)


def test_nearest_center_with_a_tie_lists_both() -> None:
    r = run(
        action="distances",
        points=[["0", "0"], ["3", "4"], ["1", "1"]],
        centers=[["0", "0"], ["2", "2"]],
    )
    assert [(a.point, a.nearest) for a in r.assignments] == [(1, [1]), (2, [2]), (3, [1, 2])]


def test_wrong_twin_distance_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        compute,
        "_exact_squared_distance",
        lambda a, b: sum((abs(x - y) for x, y in zip(a, b, strict=True)), Fraction(0)) ** 2,
    )  # (sum |dx|)^2: the Manhattan distance squared
    r = run(action="distances", points=[["0", "0"], ["3", "4"]])
    assert r.status is Status.NOT_VERIFIED and r.values == []


def test_distances_refuse_mixed_dimensions_and_one_point() -> None:
    assert run(action="distances", points=[["0"], ["1", "2"]]).reason == "dimension_mismatch"
    assert run(action="distances", points=[["0", "1"]]).reason == "too_few_data"


# ----------------------------------------------------------------------------- classification


def test_confusion_matrix_precision_recall_f1() -> None:
    v = by_key(run(action="classification", counts={"tp": 40, "fp": 10, "fn": 20}))
    assert v["precision"].exact_latex == r"\frac{4}{5}"  # 40 / 50
    assert v["recall"].exact_latex == r"\frac{2}{3}"  # 40 / 60
    assert v["f1"].exact_latex == r"\frac{8}{11}"  # 80 / 110
    assert v["accuracy"].undefined and "true negatives" in v["accuracy"].undefined
    v = by_key(run(action="classification", counts={"tp": 40, "fp": 10, "fn": 20, "tn": 30}))
    assert v["accuracy"].exact_latex == r"\frac{7}{10}"  # 70 / 100


def test_zero_denominators_are_not_defined_not_nan() -> None:
    v = by_key(run(action="classification", counts={"tp": 0, "fp": 0, "fn": 5, "tn": 3}))
    assert v["precision"].undefined and v["precision"].decimal is None
    assert v["recall"].exact_latex == "0" and v["f1"].exact_latex == "0"


def test_wrong_twin_f1_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = compute._exact_metrics

    def arithmetic_mean(c):
        out = real(c)
        out["f1"] = (out["precision"] + out["recall"]) / 2  # the arithmetic, not the harmonic, mean
        return out

    monkeypatch.setattr(compute, "_exact_metrics", arithmetic_mean)
    r = run(action="classification", counts={"tp": 40, "fp": 10, "fn": 20})
    assert r.status is Status.NOT_VERIFIED and r.values == []


# ----------------------------------------------------------------------------- bounds


def test_numbers_are_read_strictly() -> None:
    assert read_number("0.1") == Fraction(1, 10)
    assert read_number("-3/4") == Fraction(-3, 4)
    assert read_number("2.5e-3") == Fraction(1, 400)
    for bad in ("nan", "inf", "1/0", "2^3", "1e51", "0x10", "1,5"):
        r = run(action="summary", data=[bad])
        assert (r.status, r.reason) == (Status.PARSE_ERROR, "invalid_number"), bad


def test_huge_inputs_are_bounded_by_the_schema() -> None:
    with pytest.raises(ValidationError):
        NumericInput(action="summary", data=["1"] * 501)
    with pytest.raises(ValidationError):
        NumericInput(action="summary", data=["1" * 41])
    with pytest.raises(ValidationError):
        NumericInput(action="distances", points=[["1"] * 17, ["1"] * 17])
    with pytest.raises(ValidationError):
        NumericInput(action="distances", points=[["1"]] * 51)
    with pytest.raises(ValidationError):
        NumericInput(action="classification", counts={"tp": 10**13, "fp": 0, "fn": 0})
    with pytest.raises(ValidationError):
        NumericInput(action="evaluate", expression="x", values={"x": "1"}, digits=51)
    # the largest list allowed is still exact and checked
    r = run(action="summary", data=[str(i) for i in range(500)], variance="population")
    assert r.status is Status.OK and by_key(r)["mean"].exact_latex == r"\frac{499}{2}"


def test_runs_in_the_sandbox() -> None:
    engine = Engine(budget_limits(max_concurrency=2))
    r = engine.numeric(NumericInput(action="classification", counts={"tp": 40, "fp": 10, "fn": 20}))
    assert r.status is Status.OK and by_key(r)["f1"].exact_latex == r"\frac{8}{11}"


# ----------------------------------------------------------------------------- constants as values


@pytest.mark.parametrize(
    ("text", "exact"),
    [
        (r"\sqrt{3}", sp.sqrt(3)),
        (r"1/\sqrt{2\pi}", 1 / sp.sqrt(2 * sp.pi)),
        (r"\frac{\pi}{4}", sp.pi / 4),
        ("sqrt(3)/2", sp.sqrt(3) / 2),
        ("2*pi", 2 * sp.pi),
    ],
)
def test_a_value_may_be_a_root_or_pi(text: str, exact: sp.Expr) -> None:
    r = run(action="evaluate", expression=r"c^2 + 1", values={"c": text})
    assert r.status == Status.OK and r.check is not None and r.check.passed
    assert abs(float(r.values[0].decimal) - float(exact**2 + 1)) < 1e-12


def test_the_modulus_at_a_root_is_exact() -> None:
    r = run(
        action="evaluate",
        expression=r"\left|\frac{z-c}{z+c}\right|",
        values={"c": r"\sqrt{3}", "z": "3"},
    )
    assert r.status == Status.OK
    assert abs(float(r.values[0].decimal) - (2 - 3**0.5)) < 1e-14


@pytest.mark.parametrize(
    "text",
    ["h+R", r"\sqrt{h}", "10 Pa", r"\sqrt{-3}", "3 e", "2^3", r"\pi m", r"\pi/0", r"2\pi i"],
)
def test_only_closed_real_constants_are_read(text: str) -> None:
    r = run(action="evaluate", expression=r"c^2 + 1", values={"c": text})
    assert (r.status, r.reason) == (Status.PARSE_ERROR, "invalid_number")


def test_a_constant_that_breaks_an_assumption_is_refused() -> None:
    r = run(
        action="evaluate",
        expression="c^2",
        values={"c": r"-\sqrt{3}"},
        assumptions={"c": ["positive"]},
    )
    assert r.reason == "value_violates_assumption"


def test_a_difference_read_as_a_product_names_the_key_that_makes_it_one() -> None:
    def ask(values: dict[str, str], expression: str = r"\sigma T^3 \Delta T") -> NumericResult:
        return numeric(
            NumericInput(action="evaluate", expression=expression, values=values), budget_limits()
        )

    given = {"\\sigma": "2", "T": "3"}
    refused = ask({**given, "Delta_T": "5"})
    assert refused.reason == "missing_value" and '"\\Delta T"' in refused.message
    named = ask({**given, "\\Delta T": "5"})
    assert named.status is Status.OK and named.values[0].exact_latex == "270"
    # a Delta that multiplies nothing, and a missing letter that is no difference: no such hint
    assert "difference" not in ask({"x": "1"}, r"x + \Delta").message
    assert "difference" not in ask({"x": "1"}, "x + y").message


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        (r"\pi c^2 \sinh(7/c)", lambda c: mp.pi * c**2 * mp.sinh(7 / c)),
        (r"c \cosh(3/c)", lambda c: c * mp.cosh(3 / c)),
        (r"2^c + \sqrt{c}", lambda c: 2**c + mp.sqrt(c)),
    ],
)
def test_a_long_decimal_in_a_hyperbolic_function_or_power_ends(latex: str, expected) -> None:
    result = run(action="evaluate", expression=latex, values={"c": "5.12345678901234"})
    assert result.status is Status.OK
    with mp.workdps(40):
        want = expected(mp.mpf("5.12345678901234"))
        assert abs(mp.mpf(result.values[0].decimal or "0") / want - 1) < mp.mpf("1e-9")


def test_logarithms_at_values_with_many_decimals_are_not_combined() -> None:
    """`simplify` combines `c log a` into `log(a^c)`; for a value with many decimals that never ended."""
    expression = r"\frac{3}{4}\log(x) - \frac{1}{4}\log(5x+3) - x\frac{x+7}{5x+3}"
    value = "2.71828182845904"
    result = numeric(
        NumericInput(action="evaluate", expression=expression, values={"x": value}), budget_limits()
    )
    assert result.status is Status.OK and result.check is not None and result.check.passed
    exact = result.values[0].exact_text
    assert exact is not None and exact.count("log(") == 2 and "**" not in exact
    with mp.workdps(40):
        x = mp.mpf(value)
        expected = 3 * mp.log(x) / 4 - mp.log(5 * x + 3) / 4 - x * (x + 7) / (5 * x + 3)
        assert abs(mp.mpf(result.values[0].decimal or "0") - expected) < mp.mpf("1e-12")


@pytest.mark.parametrize(
    ("expression", "fmt"),
    [
        (r"\operatorname{digamma}(x) + \operatorname{zeta}(x)", "latex"),
        ("digamma(x) + zeta(x)", "text"),
    ],
)
def test_digamma_and_zeta_of_real_numbers(expression: str, fmt: str) -> None:
    r = run(action="evaluate", expression=expression, format=fmt, values={"x": "2"})
    # psi(2) = 1 - gamma (DLMF 5.4.14) and zeta(2) = pi^2/6 (DLMF 25.6.1)
    with mp.workdps(30):
        expected = 1 - mp.euler + mp.pi**2 / 6
        assert r.status is Status.OK and r.check is not None and r.check.passed
        assert abs(mp.mpf(r.values[0].decimal or "0") - expected) < mp.mpf("1e-13")


def test_a_special_function_value_the_second_library_disputes_is_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(compute.scipy.special, "digamma", lambda x: 0.25)
    r = run(action="evaluate", expression=r"\operatorname{digamma}(x)", values={"x": "13/10"})
    assert r.status is Status.NOT_VERIFIED and not r.values


@pytest.mark.parametrize("value", ["1000000", "-1000000"])
def test_a_special_function_of_a_huge_argument_is_refused(value: str) -> None:
    r = run(action="evaluate", expression=r"\operatorname{digamma}(x)", values={"x": value})
    assert r.status is Status.UNSUPPORTED and "complex_plane (action value)" in r.message


def test_other_special_functions_name_the_tool_that_reads_them() -> None:
    r = run(action="evaluate", expression="airyai(x)", format="text", values={"x": "1"})
    assert r.status is Status.PARSE_ERROR and "complex_plane (action value)" in r.message


def test_a_root_of_digamma() -> None:
    # the positive zero of the digamma function, 1.4616321449683623... (DLMF 5.4.18)
    r = run(
        action="root",
        expression=r"\operatorname{digamma}(x)",
        variable="x",
        lower="1",
        upper="2",
        digits=12,
    )
    assert r.status is Status.OK and r.values[0].decimal == "1.46163214497"


def test_a_value_is_matched_to_a_name_that_differs_by_its_underscore_only_when_unambiguous() -> (
    None
):
    r = run(action="evaluate", expression=r"\frac{n_1}{n_1 + n_{2}}", values={"n1": "3", "n2": "5"})
    assert r.status is Status.OK and r.values[0].decimal.startswith("0.375")
    assert "the value given for n1 was read as the value of n_1" in r.notes
    r = run(action="evaluate", expression="n1 + 1", values={"n_1": "3"}, format="text")
    assert r.status is Status.OK and r.values[0].decimal.startswith("4")
    # both names stand in the expression, two keys are spelt alike, or the name is another one: refused as before
    both = run(action="evaluate", expression="n1 + n_1", values={"n1": "3"}, format="text")
    assert both.reason == "missing_value" and "n_1" in both.message
    two = run(action="evaluate", expression="a_12", values={"a1_2": "3", "a12": "4"}, format="text")
    assert two.reason == "missing_value"
    other = run(action="evaluate", expression="n_2", values={"n1": "3"})
    assert other.reason == "missing_value"
