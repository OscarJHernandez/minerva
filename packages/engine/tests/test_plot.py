"""Plots (issue #235): samples against closed forms, gaps where the function is not drawable, densities only for
registry families. Every expected value here is written by hand, never read from the code under test."""

import math

import pytest
from minerva_engine import Engine, PlotInput, Status
from minerva_engine.testing import budget_limits


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


def one(engine, window=None, **curve):
    r = engine.plot(PlotInput(curves=[curve], window=window))
    assert r.status is Status.OK, r.message
    return r.curves[0]


W = lambda a, b: {"lower": a, "upper": b}  # noqa: E731


def points(curve):
    return [p for segment in curve.segments for p in segment]


# ----------------------------------------------------------------------------- samples are the function


def test_every_sample_of_a_polynomial_is_its_value(engine) -> None:
    c = one(engine, W("-2", "3"), expression="x^3 - 2*x", variable="x")
    assert c.kind == "function" and len(c.segments) == 1 and not c.excluded
    for x, y in points(c):
        assert abs(y - (x**3 - 2 * x)) <= 1e-12 * max(1, abs(y))
    assert c.lower == -2 and c.upper == 3


def test_a_density_formula_written_as_an_expression_is_a_function_never_normalised(engine) -> None:
    c = one(engine, W("-1", "1"), expression="3*exp(-x^2)", variable="x")
    assert c.kind == "function" and c.tail_mass is None
    assert max(y for _, y in points(c)) == pytest.approx(3.0)


def test_no_segment_holds_a_non_finite_value(engine) -> None:
    for expr in ("1/x", "tan(x)", "log(x)", "sqrt(x)", "1/(x^2-1)"):
        c = one(engine, W("-3", "3"), expression=expr, variable="x")
        assert all(math.isfinite(y) for _, y in points(c)), expr


# ---------------------------------------------------------------------------------------- gaps


def test_a_pole_splits_the_curve(engine) -> None:
    c = one(engine, W("-1", "1"), expression="1/x", variable="x")
    assert len(c.segments) == 2
    assert [(e.x, e.reason) for e in c.excluded] == [(0.0, "pole")]
    assert max(x for x, _ in c.segments[0]) < 0 < min(x for x, _ in c.segments[1])


def test_tan_has_its_two_poles_in_the_window(engine) -> None:
    c = one(engine, W("-3", "3"), expression="tan(x)", variable="x")
    poles = [e.x for e in c.excluded if e.reason == "pole"]
    assert len(poles) == 2 and len(c.segments) == 3
    for found, true in zip(sorted(poles), (-math.pi / 2, math.pi / 2), strict=True):
        assert abs(found - true) < 1e-6


def test_a_removable_hole_is_undefined_not_a_pole(engine) -> None:
    c = one(engine, W("-2", "2"), expression="sin(x)/x", variable="x")
    assert [(e.x, e.reason) for e in c.excluded] == [(0.0, "undefined")]
    for x, y in points(c):
        assert abs(y - math.sin(x) / x) < 1e-12


def test_a_restricted_domain_is_a_gap_of_non_real_values(engine) -> None:
    c = one(engine, W("-1", "4"), expression="sqrt(x)", variable="x")
    assert len(c.segments) == 1 and min(x for x, _ in points(c)) >= 0
    assert c.excluded and c.excluded[0].reason == "non_real"


def test_a_steep_line_and_an_endpoint_singularity_stay_one_curve(engine) -> None:
    assert len(one(engine, W("-1", "1"), expression="1000*x", variable="x").segments) == 1
    c = one(engine, W("0", "4"), expression="x^(-1/2)", variable="x")
    assert len(c.segments) == 1 and not [e for e in c.excluded if e.reason == "pole"]


def test_lost_precision_is_rescued_only_by_a_stable_high_precision_value(engine) -> None:
    c = one(engine, W("-1/1000000", "1/1000000"), expression="(1-cos(x))/x^2", variable="x")
    for _x, y in points(c):
        assert (
            abs(y - 0.5) < 1e-12
        )  # (1 - cos x)/x^2 = 1/2 - x^2/24 + ..., never the float route's noise


# -------------------------------------------------------------------------------------- densities


def test_a_narrow_gaussian_is_sampled_and_its_window_holds_the_probability(engine) -> None:
    s = 1e-3
    c = one(engine, family="normal", parameters={"mu": "0", "sigma": "1/1000"})
    assert c.kind == "density" and c.window_chosen_by_engine
    # the 5e-7 quantile of the standard normal is 4.8916...: the window is about +-4.89 sigma
    assert c.lower == pytest.approx(-4.8916 * s, rel=1e-3) and c.upper == pytest.approx(
        4.8916 * s, rel=1e-3
    )
    assert c.tail_mass == pytest.approx(1e-6, rel=1e-2)
    for x, y in points(c):
        assert abs(y - math.exp(-(x**2) / (2 * s**2)) / (s * math.sqrt(2 * math.pi))) <= 1e-9 * max(
            1, y
        )


def test_a_shifted_and_scaled_density_matches_its_closed_form(engine) -> None:
    c = one(engine, family="normal", parameters={"mu": "2", "sigma": "3"})
    assert c.lower == pytest.approx(2 - 4.8916 * 3, rel=1e-3) and c.upper == pytest.approx(
        2 + 4.8916 * 3, rel=1e-3
    )
    for x, y in points(c):
        expected = math.exp(-((x - 2) ** 2) / 18) / (3 * math.sqrt(2 * math.pi))
        assert abs(y - expected) <= 1e-12


def test_a_given_window_is_used_and_no_tail_is_claimed(engine) -> None:
    c = one(engine, W("-1", "1"), family="normal", parameters={"mu": "0", "sigma": "1"})
    assert (c.lower, c.upper, c.tail_mass, c.window_chosen_by_engine) == (-1, 1, None, False)


def test_a_discrete_family_is_mass_points_with_their_closed_form(engine) -> None:
    c = one(engine, family="poisson", parameters={"lam": "4"})
    assert c.kind == "mass" and not c.segments
    for k, p in c.mass:
        assert k == int(k)
        assert abs(p - math.exp(-4) * 4**k / math.factorial(int(k))) < 1e-15
    assert math.fsum(p for _, p in c.mass) + c.tail_mass == pytest.approx(1.0, abs=1e-14)
    binomial = one(engine, family="binomial", parameters={"n": "10", "p": "3/10"})
    assert [k for k, _ in binomial.mass] == list(range(11))


def test_a_density_outside_its_support_is_zero_not_a_gap(engine) -> None:
    c = one(engine, W("-1", "3"), family="gamma", parameters={"alpha": "2", "beta": "1"})
    assert len(c.segments) == 2  # outside the support, then inside: never one line across the edge
    for x, y in points(c):
        assert abs(y - (x * math.exp(-x) if x > 0 else 0.0)) < 1e-12


# ---------------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("request_", "reason"),
    [
        ({"curves": [{"expression": "x^2", "variable": "x"}]}, "window_missing"),
        (
            {"curves": [{"expression": "a*x", "variable": "x"}], "window": W("0", "1")},
            "not_numeric",
        ),
        (
            {"curves": [{"family": "normal", "parameters": {"mu": "m", "sigma": "1"}}]},
            "not_numeric",
        ),
        (
            {"curves": [{"family": "normal", "parameters": {"mu": "0", "sigma": "-1"}}]},
            "parameter_invalid",
        ),
        ({"curves": [{"family": "levy"}]}, "unsupported_family"),
        (
            {"curves": [{"expression": "x", "variable": "x"}], "window": W("1", "0")},
            "window_invalid",
        ),
        (
            {"curves": [{"expression": "x", "variable": "x"}], "window": W("0", "oo")},
            "window_invalid",
        ),
        ({"curves": [{"label": "nothing"}], "window": W("0", "1")}, "nothing_to_plot"),
    ],
)
def test_what_cannot_be_drawn_is_refused_with_a_reason(engine, request_, reason) -> None:
    r = engine.plot(PlotInput(**request_))
    assert r.status is not Status.OK and r.reason == reason, r.message
    assert not r.curves


# ------------------------------------------------------------------------ review findings (Grok, #235)


def test_a_pole_between_two_equal_grid_values_is_found(engine) -> None:
    # on [0, 240] the grid holds the integers: 1/(x-1/2)^2 is 4 at both 0 and 1
    c = one(engine, W("0", "240"), expression="1/(x-1/2)^2", variable="x")
    assert any(abs(e.x - 0.5) < 1e-6 and e.reason == "pole" for e in c.excluded), c.excluded
    for segment in c.segments:
        xs = [x for x, _ in segment]
        assert not (min(xs) < 0.5 < max(xs))


def test_a_narrow_non_real_stretch_between_equal_grid_values_is_a_gap(engine) -> None:
    c = one(engine, W("0", "240"), expression="sqrt((x-1/2)^2 - 1/10000)", variable="x")
    for segment in c.segments:
        xs = [x for x, _ in segment]
        assert not (min(xs) < 0.5 < max(xs))
    assert any(e.reason == "non_real" for e in c.excluded)


@pytest.mark.parametrize(
    ("family", "parameters", "window", "edge"),
    [
        ("uniform_0_theta", {"theta": "1"}, W("-1", "2"), (0.0, 1.0)),
        ("gamma", {"alpha": "1", "beta": "1"}, W("-1", "1"), (0.0, None)),
    ],
)
def test_no_segment_joins_the_outside_of_the_support_to_the_inside(
    engine, family, parameters, window, edge
) -> None:
    c = one(engine, window, family=family, parameters=parameters)
    for segment in c.segments:
        xs = [x for x, _ in segment]
        for e in edge:
            if e is not None:  # a point on the edge belongs to either side; none strictly on both
                assert not (any(x < e for x in xs) and any(x > e for x in xs)), (family, e)


def test_a_variable_named_like_a_parameter_is_still_the_variable(engine) -> None:
    c = one(engine, family="normal", parameters={"mu": "0", "sigma": "1"}, variable="mu")
    ys = [y for _, y in points(c)]
    assert max(ys) - min(ys) > 0.3  # not the constant 1/sqrt(2 pi)
    assert c.variable == "mu"


def test_the_cauchy_window_is_its_quantile_from_minus_infinity(engine) -> None:
    c = one(engine, family="cauchy", parameters={"loc": "0", "scale": "1"})
    # the 5e-7 quantile of the standard Cauchy is -cot(pi * 5e-7) = -636619.77...
    assert c.lower == pytest.approx(-636619.77, rel=1e-4) and c.upper == pytest.approx(
        636619.77, rel=1e-4
    )
    assert c.tail_mass == pytest.approx(1e-6, rel=1e-3)


def test_a_very_narrow_normal_gets_its_own_window(engine) -> None:
    c = one(engine, family="normal", parameters={"mu": "1/10", "sigma": "10^(-8)"})
    assert c.lower == pytest.approx(0.1 - 4.8916385e-8, abs=1e-12)
    assert c.upper == pytest.approx(0.1 + 4.8916385e-8, abs=1e-12)
    assert c.tail_mass == pytest.approx(1e-6, rel=1e-3)


def test_a_window_too_large_for_a_float_is_refused_not_a_crash(engine) -> None:
    for curve in (
        {"family": "poisson", "parameters": {"lam": "1"}},
        {"expression": "1/(1+x^2)", "variable": "x"},
    ):
        r = engine.plot(PlotInput(curves=[curve], window=W("0", "10^309")))
        assert (r.status, r.reason) == (Status.PARSE_ERROR, "window_invalid"), r.message
