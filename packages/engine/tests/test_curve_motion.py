"""Curve motion: references derived in this file from first principles, wrong twins, honest refusals.

References (none comes from the module under test):
- straight incline from rest: T = sqrt(2 L / (g sin a));
- radial fall in V = -k/r from r0: t(r) = sqrt(r0^3 / (2k)) (sqrt(x(1-x)) + acos(sqrt(x))), x = r/r0;
- the quarter period of a pendulum on a sphere of radius R: sqrt(R/g) K(sin^2(theta0/2));
- an isochronous curve built here: with arc length s from the bottom, a height y(s) = s^2/(2 L) gives
  y' = s/L, x' = sqrt(1 - y'^2), and the motion along it is harmonic with omega^2 = g/L, so the time
  to the bottom is (pi/2) sqrt(L/g) whatever the start.
"""

import mpmath
import pytest
from minerva_engine import CurveMotionInput, CurveSpec, Status
from minerva_engine.curve_motion import AGREE_TOL, curve_motion, times_agree
from minerva_engine.testing import budget_limits

L = budget_limits()


def run(**kw):  # type: ignore[no-untyped-def]
    kw.setdefault("format", "text")
    kw.setdefault("coordinates", ["x", "y"])
    return curve_motion(CurveMotionInput(**kw), L)


def seconds(result, i=0):  # type: ignore[no-untyped-def]
    return mpmath.mpf(result.times[i].value)


# --- the agreement check and its wrong twin ---------------------------------------------------
def test_agreement_rejects_a_time_off_by_one_in_a_million():
    t = mpmath.mpf("2.221441469079183")
    ok, rel = times_agree(t, t * (1 + mpmath.mpf("1e-6")))
    assert not ok
    assert rel == pytest.approx(1e-6, rel=1e-3)
    assert times_agree(t, t * (1 + mpmath.mpf("1e-12")))[0]
    assert AGREE_TOL <= 1e-8


# --- straight incline, closed form -------------------------------------------------------------
INCLINE = dict(
    coordinates=["x", "y"],
    parameter="u",
    curve={"x": "u", "y": "-u"},
    potential="g*y",
    start="0",
    end="1",
    values={"g": 1},
)


def test_straight_incline_matches_the_closed_form():
    r = run(action="time", **INCLINE)
    assert r.status is Status.OK, r.message
    # 45 degrees, L = sqrt(2), g = 1: T = sqrt(2 L / (g sin a)) = 2
    assert seconds(r) == pytest.approx(2, rel=1e-12)
    assert {c.name for c in r.checks} >= {"quadrature_of_formulation", "equation_of_motion"}
    assert all(c.passed for c in r.checks)
    assert "Euclidean metric in Cartesian coordinates (no metric given)" in r.metric_note


def test_time_is_not_the_true_value_plus_a_perturbation():
    r = run(action="time", **INCLINE)
    assert abs(seconds(r) - 2) < 1e-10
    assert abs(seconds(r) - 2 * (1 + 1e-6)) > 1e-7


def test_time_integral_is_a_formulation_and_is_not_evaluated():
    r = run(action="time_integral", **{**INCLINE, "values": {}})
    assert r.status is Status.OK
    assert r.result_kind == "representation"
    assert r.representation_latex and "\\int" in r.representation_latex
    assert r.times == []
    assert any("V(q(p))" in c for c in r.conditions)


def test_time_integral_with_numbers_is_checked_but_still_unevaluated():
    r = run(action="time_integral", **INCLINE)
    assert r.status is Status.OK and r.times == []
    assert any(c.name == "forms_against_original_input" and c.passed for c in r.checks)


# --- refusals ----------------------------------------------------------------------------------
def test_missing_value_is_named_and_never_invented():
    r = run(action="time", **{**INCLINE, "values": {}})
    assert r.status is Status.CONDITIONS_NOT_SATISFIED
    assert r.reason == "value_missing" and "g" in r.message


def test_potential_has_no_default():
    r = run(action="time", **{**INCLINE, "potential": None})
    assert r.reason == "input_incomplete"


def test_energy_not_sufficient_when_going_uphill():
    r = run(action="time", **{**INCLINE, "curve": {"x": "u", "y": "u"}})
    assert r.status is Status.CONDITIONS_NOT_SATISFIED
    assert r.reason == "energy_not_sufficient"


def test_energy_not_sufficient_when_the_path_climbs_first():
    # height dips then rises above the start before the end
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "u", "y": "u*(u-1)*(u-3)"},
        potential="y",
        start="0",
        end="2",
    )
    # y' (0) = 3 > 0: starts uphill
    assert r.reason == "energy_not_sufficient"


def test_start_at_the_bottom_is_an_equilibrium():
    r = run(
        action="time",
        coordinates=["y"],
        parameter="u",
        curve={"y": "u"},
        potential="y**2/2",
        start="0",
        end="1",
    )
    assert r.reason == "start_is_equilibrium"


def test_too_many_coordinates():
    r = run(
        action="time",
        coordinates=["a", "b", "c", "d"],
        parameter="u",
        curve={"a": "u", "b": "u", "c": "u", "d": "u"},
        potential="a",
        start="0",
        end="1",
    )
    assert r.reason == "too_many_coordinates"


def test_curve_must_give_every_coordinate():
    r = run(action="time", **{**INCLINE, "curve": {"x": "u"}})
    assert r.reason == "curve_incomplete"


def test_curve_must_join_the_given_endpoint():
    r = run(action="time", **INCLINE, end_point={"x": "1", "y": "-2"})
    assert r.reason == "curve_misses_endpoint"
    ok = run(action="time", **INCLINE, end_point={"x": "1", "y": "-1"})
    assert ok.status is Status.OK


def test_metric_not_symmetric_and_degenerate():
    base = {**INCLINE, "values": {"g": 1}}
    r = run(action="time", **base, metric=[["1", "u"], ["0", "1"]])
    assert r.reason == "metric_not_symmetric"
    r = run(action="time", **base, metric=[["1", "0"], ["0", "0"]])
    assert r.reason == "metric_degenerate"


def test_metric_not_positive_on_the_curve():
    r = run(action="time", **INCLINE, metric=[["1", "0"], ["0", "-1"]])
    # g(q', q') = 1 - 1 = 0 on the curve x = u, y = -u
    assert r.reason == "metric_not_positive_on_curve"


# --- uniform gravity: circle arc is not isochronous, the derived curve is ---------------------------
def test_circle_arc_in_uniform_gravity_is_not_isochronous():
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        parameter="t",
        curve={"x": "sin(t)", "y": "-cos(t)"},
        potential="y",
        starts=["pi/6", "pi/3", "pi/2"],
        end="0",
    )
    assert r.status is Status.OK, r.message
    assert r.verdict == "not_isochronous"
    assert r.spread_relative is not None and r.spread_relative > 0.01
    # the pendulum period grows with amplitude: later starts take longer
    ts = [seconds(r, i) for i in range(3)]
    assert ts[0] < ts[1] < ts[2]


def arc_length_curve():  # type: ignore[no-untyped-def]
    # L = 2, g = 1: y = s^2/4, x = (s/2) sqrt(1 - s^2/4) + asin(s/2)
    return {"x": "(s/2)*sqrt(1 - s**2/4) + asin(s/2)", "y": "s**2/4"}


def test_curve_built_from_first_principles_is_consistent_with_isochrony():
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        parameter="s",
        curve=arc_length_curve(),
        potential="y",
        starts=["1/4", "1/2", "1", "3/2"],
        end="0",
    )
    assert r.status is Status.OK, r.message
    assert r.verdict == "consistent_with_isochrony"
    assert r.spread_relative is not None and r.spread_relative < 1e-9
    # (pi/2) sqrt(L/g) with L = 2
    assert seconds(r, 0) == pytest.approx(float(mpmath.pi / 2 * mpmath.sqrt(2)), rel=1e-10)
    assert "evidence" in r.message


def test_start_range_with_count():
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        parameter="s",
        curve=arc_length_curve(),
        potential="y",
        start_range=["1/4", "3/2"],
        count=3,
        end="0",
    )
    assert r.verdict == "consistent_with_isochrony" and len(r.times) == 3


def test_a_slightly_wrong_curve_is_not_called_isochronous():
    # y = s^2/4 + s^3/50: anharmonic by a few percent
    curve = {"x": "(s/2)*sqrt(1 - s**2/4) + asin(s/2)", "y": "s**2/4 + s**3/50"}
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        parameter="s",
        curve=curve,
        potential="y",
        starts=["1/4", "3/2"],
        end="0",
    )
    assert r.verdict in ("not_isochronous", "undecided")
    assert r.verdict != "consistent_with_isochrony"


def test_isochrony_needs_two_starts():
    r = run(action="isochrony", **{k: v for k, v in INCLINE.items() if k != "start"}, starts=["1"])
    assert r.reason == "input_incomplete"


# --- compare ------------------------------------------------------------------------------------
def test_compare_ranks_candidates_and_matches_independent_times():
    r = run(
        action="compare",
        coordinates=["x", "y"],
        parameter="u",
        potential="y",
        curves=[
            CurveSpec(label="line", curve={"x": "u", "y": "-u"}, start="0", end="1").model_dump(),
            CurveSpec(
                label="steep", curve={"x": "u**2", "y": "-u"}, start="0", end="1"
            ).model_dump(),
        ],
    )
    assert r.status is Status.OK, r.message
    assert r.verdict == "fastest_of_these_candidates"
    # straight line: sqrt(2 L / (g sin a)) with L = sqrt 2 and sin a = 1/sqrt 2: 2
    mine = {e.label: mpmath.mpf(e.value) for e in r.times}
    assert mine["line"] == pytest.approx(2, rel=1e-12)
    # steep: independent quadrature written here; the substitution u = w^2 removes the 1/sqrt endpoint
    steep = mpmath.quad(lambda w: mpmath.sqrt(4 * w**4 + 1) * 2 * w / mpmath.sqrt(2 * w**2), [0, 1])
    assert mine["steep"] == pytest.approx(float(steep), rel=1e-10)
    assert [e.label for e in r.times] == sorted(mine, key=mine.get)  # type: ignore[arg-type]
    assert "nothing about curves that were not compared" in r.message


def test_compare_refuses_curves_with_different_ends():
    r = run(
        action="compare",
        coordinates=["x", "y"],
        parameter="u",
        potential="y",
        curves=[
            CurveSpec(label="a", curve={"x": "u", "y": "-u"}, start="0", end="1").model_dump(),
            CurveSpec(label="b", curve={"x": "u", "y": "-2*u"}, start="0", end="1").model_dump(),
        ],
    )
    assert r.reason == "curves_do_not_share_endpoints"


# --- inverse-square field, cross-checked by both legs and by a closed form ------------------------
def test_radial_fall_in_an_inverse_square_field_matches_the_closed_form():
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "u", "y": "0"},
        potential="-k/sqrt(x**2 + y**2)",
        start="2",
        end="1",
        values={"k": 1},
    )
    assert r.status is Status.OK, r.message
    r0 = 2
    expected = mpmath.sqrt(mpf_(r0) ** 3 / 2) * (
        0.5 + mpmath.pi / 4
    )  # x = 1/2: sqrt(1/4) + acos(sqrt(1/2))
    assert seconds(r) == pytest.approx(float(expected), rel=1e-11)


def mpf_(x):  # type: ignore[no-untyped-def]
    return mpmath.mpf(x)


def test_curved_path_in_an_inverse_square_field_passes_both_legs():
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "2 - u", "y": "u**2/4"},
        potential="-k/sqrt(x**2 + y**2)",
        start="0",
        end="1.5",
        values={"k": 1},
    )
    # from (2, 0) the path moves inward along a parabola, so the potential falls and the mass can follow it
    assert r.status is Status.OK, r.message
    legs = {c.name: c for c in r.checks}
    assert legs["quadrature_of_formulation"].passed and legs["equation_of_motion"].passed


def test_spiral_in_an_inverse_square_field_agrees_between_legs():
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "(2 - u/2)*cos(u/2)", "y": "(2 - u/2)*sin(u/2)"},
        potential="-k/sqrt(x**2 + y**2)",
        start="0",
        end="2",
        values={"k": 3},
    )
    assert r.status is Status.OK, r.message
    legs = {c.name: c for c in r.checks}
    assert legs["equation_of_motion"].passed
    assert legs["equation_of_motion"].relative_difference is not None
    assert legs["equation_of_motion"].relative_difference < 1e-8


# --- a curved surface: a meridian of a sphere ------------------------------------------------------
def test_pendulum_on_a_sphere_matches_the_elliptic_integral():
    theta0 = mpmath.pi / 3
    r = run(
        action="time",
        coordinates=["theta", "phi"],
        metric=[["R**2", "0"], ["0", "R**2*sin(theta)**2"]],
        parameter="u",
        curve={"theta": "u", "phi": "0"},
        potential="-g*R*cos(theta)",
        start="pi/3",
        end="0",
        values={"R": 2, "g": 1},
    )
    assert r.status is Status.OK, r.message
    expected = mpmath.sqrt(2) * mpmath.ellipk(mpmath.sin(theta0 / 2) ** 2)
    assert seconds(r) == pytest.approx(float(expected), rel=1e-10)
    assert "Euclidean" not in r.metric_note


def test_wrong_metric_gives_a_different_time():
    good = dict(
        action="time",
        coordinates=["theta", "phi"],
        parameter="u",
        curve={"theta": "u", "phi": "0"},
        potential="-g*R*cos(theta)",
        start="pi/3",
        end="0",
        values={"R": 2, "g": 1},
    )
    a = run(**good, metric=[["R**2", "0"], ["0", "R**2*sin(theta)**2"]])
    b = run(**good, metric=[["R**2*(1+1/1000000)", "0"], ["0", "R**2*sin(theta)**2"]])
    ok, rel = times_agree(seconds(a), seconds(b), tol=1e-8)
    assert not ok and rel > 1e-7


def test_turning_point_end_is_a_half_swing():
    # pendulum from pi/3 to the other turning point -pi/3: half a period = 2 K sqrt(R/g)
    r = run(
        action="time",
        coordinates=["theta"],
        metric=[["R**2"]],
        parameter="u",
        curve={"theta": "u"},
        potential="-g*R*cos(theta)",
        start="pi/3",
        end="-pi/3",
        values={"R": 2, "g": 1},
    )
    assert r.status is Status.OK, r.message
    expected = 2 * mpmath.sqrt(2) * mpmath.ellipk(mpmath.sin(mpmath.pi / 6) ** 2)
    assert seconds(r) == pytest.approx(float(expected), rel=1e-9)


# --- arc length ------------------------------------------------------------------------------------
def test_arc_length_closed_form_on_a_sphere_meridian():
    r = run(
        action="arc_length",
        coordinates=["theta", "phi"],
        metric=[["R**2", "0"], ["0", "R**2*sin(theta)**2"]],
        parameter="u",
        curve={"theta": "u", "phi": "0"},
        start="0",
        end="pi/2",
        values={"R": 3},
        assumptions={"R": ["positive"]},
    )
    assert r.status is Status.OK, r.message
    assert mpmath.mpf(r.length) == pytest.approx(float(3 * mpmath.pi / 2), rel=1e-14)
    assert r.result_kind in ("closed_form", "representation")
    if r.result_kind == "closed_form":
        assert r.result_latex


def test_arc_length_without_values_is_an_unevaluated_representation():
    r = run(
        action="arc_length",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "a*u", "y": "u**2"},
        start="0",
        end="1",
    )
    assert r.status is Status.OK
    assert r.result_kind == "representation" and r.length is None
    assert r.representation_latex and "\\int" in r.representation_latex


def test_arc_length_of_a_helix_checks_against_known_value():
    r = run(
        action="arc_length",
        coordinates=["x", "y", "z"],
        parameter="u",
        curve={"x": "cos(u)", "y": "sin(u)", "z": "u"},
        start="0",
        end="2*pi",
    )
    assert mpmath.mpf(r.length) == pytest.approx(float(2 * mpmath.pi * mpmath.sqrt(2)), rel=1e-14)


def test_engine_entry_point_runs_in_the_sandbox():
    from minerva_engine import Engine

    r = Engine(L).curve_motion(CurveMotionInput(action="time", format="text", **INCLINE))
    assert r.status is Status.OK, r.message
    assert seconds(r) == pytest.approx(2, rel=1e-12)


# --- the parameter may be left out when exactly one symbol can be it -----------------------------
CIRCLE = {"x": "sin(t)", "y": "-cos(t)"}


def _circle(**kw):  # type: ignore[no-untyped-def]
    return run(
        action="isochrony",
        coordinates=["x", "y"],
        curve=CIRCLE,
        potential="y",
        starts=["pi/6", "pi/3"],
        end="0",
        **kw,
    )


def test_a_one_symbol_curve_needs_no_parameter_and_says_so():
    r = _circle()
    assert r.status is Status.OK, r.message
    assert any("parameter read as t" in n for n in r.notes)
    explicit = _circle(parameter="t")
    assert [t.value for t in r.times] == [t.value for t in explicit.times]
    assert r.verdict == explicit.verdict
    assert not any("parameter read as" in n for n in explicit.notes)


def test_two_candidate_symbols_are_refused_and_named():
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        curve={"x": "R*sin(t)", "y": "-R*cos(t)"},
        potential="y",
        starts=["pi/6", "pi/3"],
        end="0",
    )
    assert r.status is Status.PARSE_ERROR
    assert r.reason == "input_incomplete"
    assert "R" in r.message and "t" in r.message and "parameter" in r.message


def test_a_symbol_of_the_potential_or_a_value_is_not_the_parameter():
    r = run(
        action="isochrony",
        coordinates=["x", "y"],
        curve={"x": "R*sin(t)", "y": "-R*cos(t)"},
        potential="g*y",
        values={"g": 1, "R": 1},
        starts=["pi/6", "pi/3"],
        end="0",
    )
    assert r.status is Status.OK, r.message
    assert any("parameter read as t" in n for n in r.notes)
    # the potential's constant is never the parameter, even when it is the only free symbol
    r2 = run(
        action="isochrony",
        coordinates=["x", "y"],
        curve={"x": "g", "y": "g"},
        potential="g*y",
        starts=["1", "2"],
        end="0",
    )
    assert r2.status is Status.PARSE_ERROR and r2.reason == "input_incomplete"


def test_no_free_symbol_means_no_parameter():
    r = run(action="arc_length", coordinates=["x"], curve={"x": "3"}, start="0", end="1")
    assert r.status is Status.PARSE_ERROR and "parameter" in r.message


# --- the cycloid from its cusp (g(q', q') = 0 at theta = 0) --------------------------------------
CYCLOID = dict(
    coordinates=["x", "y"],
    parameter="theta",
    curve={"x": "R*(theta-sin(theta))", "y": "R*(1-cos(theta))"},
    potential="-g*y",
    values={"g": "9.81", "R": "1"},
)
# independent: the tautochrone time pi sqrt(R/g) (Huygens), from any start down to the bottom
CYCLOID_T = mpmath.pi * mpmath.sqrt(mpmath.mpf(1) / mpmath.mpf("9.81"))


def test_cycloid_from_the_cusp_gives_the_huygens_time():
    r = run(action="time", start="0", end="pi", **CYCLOID)
    assert r.status is Status.OK, r.message
    assert seconds(r) == pytest.approx(CYCLOID_T, rel=1e-12)
    assert float(CYCLOID_T) == pytest.approx(1.00303334, abs=1e-8)
    assert all(c.passed in (True, None) for c in r.checks)
    # wrong twin: a time off by one in a million is not this one
    assert abs(seconds(r) - CYCLOID_T * (1 + mpmath.mpf("1e-6"))) > 1e-7


def test_a_cusp_that_is_really_an_equilibrium_is_still_refused():
    # x = u^2 along y = u^2 in V = y^2: g(q',q') = 8 u^2 = 0 at 0 and the force along the arc there is 0
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "u**2", "y": "u**2"},
        potential="y**2",
        start="0",
        end="1",
    )
    assert r.reason == "start_is_equilibrium"


def test_cycloid_beats_line_and_circle_between_the_same_two_points():
    # y points down: V = -g y. Endpoints (0, 0) and (pi R, 2 R), R = 1.
    # the circle is the quarter arc about C = (a, b), a = pi/2 + 1, b = 1 - pi/2, rotated by -t from P0
    a, b = "(pi/2+1)", "(1-pi/2)"
    circle = {
        "x": f"{a} + (-{a}*cos(t) - {b}*sin(t))",
        "y": f"{b} + ({a}*sin(t) - {b}*cos(t))",
    }
    r = run(
        action="compare",
        coordinates=["x", "y"],
        potential="-g*y",
        values={"g": "9.81"},
        curves=[
            CurveSpec(
                label="line", parameter="u", curve={"x": "pi*u", "y": "2*u"}, start="0", end="1"
            ),
            CurveSpec(label="circle", parameter="t", curve=circle, start="0", end="pi/2"),
            CurveSpec(
                label="cycloid",
                parameter="theta",
                curve={"x": "theta-sin(theta)", "y": "1-cos(theta)"},
                start="0",
                end="pi",
            ),
        ],
    )
    assert r.status is Status.OK, r.message
    assert r.verdict == "fastest_of_these_candidates"
    assert next(t.label for t in r.times) == "cycloid"
    by_label = {t.label: mpmath.mpf(t.value) for t in r.times}
    assert by_label["cycloid"] == pytest.approx(CYCLOID_T, rel=1e-12)
    # the straight line: T = sqrt(2 L^2 / (g h)), L^2 = pi^2 + 4, h = 2
    line = mpmath.sqrt(2 * (mpmath.pi**2 + 4) / (mpmath.mpf("9.81") * 2))
    assert by_label["line"] == pytest.approx(line, rel=1e-12)
    assert by_label["cycloid"] < by_label["circle"] and by_label["cycloid"] < by_label["line"]


def test_cycloid_is_consistent_with_isochrony_and_works_from_the_cusp():
    for starts in (["0.5", "1.5", "2.5"], ["0", "1", "2"]):
        r = run(action="isochrony", end="pi", starts=starts, **CYCLOID)
        assert r.status is Status.OK, r.message
        assert r.verdict == "consistent_with_isochrony"
        for i in range(len(starts)):
            assert seconds(r, i) == pytest.approx(CYCLOID_T, rel=1e-10)


# --- a curve written as a graph y = f(x) ------------------------------------------------------------
GRAPH = dict(
    coordinates=["x", "y"],
    potential="g*y",
    values={"g": "9.81"},
    start="0",
    end="-1",
)
# a straight incline of length L = sqrt 2 and drop h = 1: T = sqrt(2 L^2 / (g h))
INCLINE_T = mpmath.sqrt(2 * 2 / mpmath.mpf("9.81"))


def test_graph_form_with_the_coordinate_as_parameter():
    for curve in ({"y": "x"}, {"x": "x", "y": "x"}):
        r = run(action="time", parameter="x", curve=curve, **GRAPH)
        assert r.status is Status.OK, r.message
        assert seconds(r) == pytest.approx(INCLINE_T, rel=1e-12)
        assert abs(seconds(r) - INCLINE_T * (1 + mpmath.mpf("1e-6"))) > 1e-7


def test_graph_form_is_read_when_exactly_one_coordinate_is_missing():
    r = run(action="time", curve={"y": "x"}, **GRAPH)
    assert r.status is Status.OK, r.message
    assert seconds(r) == pytest.approx(INCLINE_T, rel=1e-12)
    assert any(
        n.startswith("parameter read as x (the curve is given as a graph over x)") for n in r.notes
    )


def test_graph_form_potential_and_metric_substitute_simultaneously():
    # y = -x^2/... a parabola y = a x^2 with the potential also written in x and y
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="x",
        curve={"y": "-x*(2-x)"},
        potential="g*y + 0*x",
        values={"g": "9.81"},
        start="0",
        end="1",
    )
    assert r.status is Status.OK, r.message

    # independent: energy conservation along the graph, v = sqrt(2 g (-y)), ds = sqrt(1 + y'^2) dx
    def f(x):  # type: ignore[no-untyped-def]
        y = -x * (2 - x)
        dy = -2 + 2 * x
        return mpmath.sqrt(1 + dy**2) / mpmath.sqrt(2 * mpmath.mpf("9.81") * (-y))

    ref = mpmath.quad(f, [0, 1])
    assert seconds(r) == pytest.approx(ref, rel=1e-9)


def test_graph_form_refuses_a_coordinate_that_is_not_the_parameter():
    r = run(action="time", parameter="x", curve={"x": "2*x", "y": "x"}, **GRAPH)
    assert r.status is Status.PARSE_ERROR and r.reason == "input_incomplete"
    # two missing coordinates cannot be a graph over one of them
    r2 = run(
        action="time",
        coordinates=["x", "y", "z"],
        curve={"y": "x"},
        potential="g*y",
        values={"g": 1},
        start="0",
        end="1",
        parameter="x",
    )
    assert r2.reason == "curve_incomplete"


def test_graph_form_in_compare():
    r = run(
        action="compare",
        coordinates=["x", "y"],
        potential="g*y",
        values={"g": "9.81"},
        curves=[
            CurveSpec(label="line", curve={"y": "-x"}, start="0", end="1"),
            CurveSpec(label="steep", curve={"y": "-x*(2-x)"}, parameter="x", start="0", end="1"),
        ],
    )
    assert r.status is Status.OK, r.message
    by = {t.label: mpmath.mpf(t.value) for t in r.times}
    assert by["line"] == pytest.approx(INCLINE_T, rel=1e-12)
    assert by["steep"] < by["line"]
    assert any("graph over x" in n for n in r.notes)


# --- LaTeX and Unicode names for the parameter --------------------------------------------------
LATEX_CYCLOID = dict(
    format="latex",
    coordinates=["x", "y"],
    curve={"x": "R(\\theta-\\sin\\theta)", "y": "R(1-\\cos\\theta)"},
    potential="-g y",
    assumptions={"g": ["positive"], "R": ["positive"]},
    start="0",
    end="\\pi",
)


def test_latex_parameter_name_is_the_symbol_the_parser_reads():
    for name in ("\\theta", "θ"):
        r = run(action="time_integral", parameter=name, **LATEX_CYCLOID)
        assert r.status is Status.OK, r.message
        assert "\\sqrt{0}" not in r.representation_latex
        assert "\\theta" in r.representation_latex
        assert not any("theta" in c and "no value" in c for c in r.conditions)
        assert any("R" in c and "g" in c for c in r.conditions)  # only g and R lack values


def test_latex_cycloid_time_with_values_and_latex_named_keys():
    r = run(
        action="time",
        parameter="\\theta",
        **{**LATEX_CYCLOID, "values": {"g": "9.81", "R": "1"}},
    )
    assert r.status is Status.OK, r.message
    assert seconds(r) == pytest.approx(CYCLOID_T, rel=1e-12)


# --- the formulation is shown tidily, the checks read the original ------------------------------
def test_formulation_shows_the_simplified_energy_difference():
    r = run(
        action="time_integral",
        **{**INCLINE, "curve": {"x": "t", "y": "-t"}, "parameter": "t", "values": {}},
    )
    assert r.status is Status.OK, r.message
    assert "\\sqrt{2 g t}" in r.representation_latex
    assert "0 -" not in r.representation_latex
    assert r.times == []
    # with numbers the original input is still what is checked, and the time is still the same
    r2 = run(
        action="time_integral", **{**INCLINE, "curve": {"x": "t", "y": "-t"}, "parameter": "t"}
    )
    assert any(c.name == "forms_against_original_input" and c.passed for c in r2.checks)


def test_time_integral_keeps_a_symbolic_end_of_a_graph():
    """y = a x^2 from 0 to b: the user's b stays a symbol in the formulation, nothing is evaluated."""
    r = run(
        action="time_integral",
        coordinates=["x", "y"],
        potential="-g*y",
        format="text",
        assumptions={"g": ["positive"], "a": ["positive"], "b": ["positive"]},
        parameter="x",
        curve={"y": "a*x**2"},
        start="0",
        end="b",
    )
    assert r.status == Status.OK, r.message
    assert r.representation_latex is not None
    assert "\\int_{0}^{b}" in r.representation_latex
    assert any("no value was given for" in c and "b" in c for c in r.conditions)


def test_time_integral_end_order_not_decided_is_said():
    r = run(
        action="time_integral",
        coordinates=["x", "y"],
        potential="-g*y",
        format="text",
        assumptions={"g": ["positive"]},
        parameter="t",
        curve={"x": "t", "y": "t"},
        start="0",
        end="c",
    )
    assert r.status == Status.OK, r.message
    assert any("do not decide which is smaller" in c for c in r.conditions)


def test_time_with_a_symbolic_end_is_still_refused():
    r = run(
        action="time",
        coordinates=["x", "y"],
        potential="-g*y",
        format="text",
        values={"g": "9.81"},
        parameter="t",
        curve={"x": "t", "y": "t"},
        start="0",
        end="b",
    )
    assert r.status != Status.OK


# --- the mass: V is per unit mass unless the user gives the mass --------------------------------
def test_a_potential_energy_with_its_mass_gives_the_time_of_the_potential_per_unit_mass():
    energy = {**INCLINE, "potential": "m*g*y", "values": {"g": 1, "m": 3}}
    r = run(action="time", mass="m", **energy)
    assert r.status is Status.OK, r.message
    assert seconds(r) == pytest.approx(2, rel=1e-12)  # the mass drops out: the incline above
    assert any("potential energy of the mass" in n for n in r.notes)
    # A spring does not lose its mass: V = k y^2/2 released at y = -1... the quarter period is (pi/2) sqrt(m/k).
    spring = dict(
        coordinates=["y"], parameter="u", curve={"y": "u"}, potential="k*y^2/2", start="1", end="0"
    )
    r = run(action="time", mass="m", values={"k": 2, "m": 18}, **spring)
    assert seconds(r) == pytest.approx(float(mpmath.pi) / 2 * 3, rel=1e-10)


def test_a_mass_in_the_potential_without_a_mass_is_asked_for():
    """The wrong twin: V = m g y read per unit mass gives a time wrong by sqrt(3)."""
    heavy = {**INCLINE, "potential": "m*g*y", "values": {"g": 1, "m": 3}}
    asked = run(action="time", **heavy)
    assert asked.status is Status.PARSE_ERROR and asked.reason == "input_incomplete"
    assert not asked.times and 'mass = "m"' in asked.message
    assert seconds(run(action="time", mass="m", **heavy)) == pytest.approx(2, rel=1e-10)
    assert seconds(run(action="time", mass="1", **heavy)) == pytest.approx(2 / 3**0.5, rel=1e-10)
    assert run(action="time", **INCLINE).notes == []


def test_the_formulation_with_a_mass_is_the_speed_of_that_mass():
    r = run(action="time_integral", mass="m", **{**INCLINE, "potential": "m*g*y", "values": {}})
    assert r.status is Status.OK, r.message
    assert "m" not in r.representation_latex.replace("\\sqrt", "")


@pytest.mark.parametrize(
    ("mass", "status"),
    [("0", "conditions_not_satisfied"), ("-2", "conditions_not_satisfied"), ("y", "parse_error")],
)
def test_a_mass_that_is_not_a_positive_constant_is_refused(mass, status):
    r = run(action="time", mass=mass, **INCLINE)
    assert r.status.value == status and not r.times


# --- ends that agree within the rounding of the typed decimals ------------------------------------
LINE_AND = {"label": "line", "curve": {"x": "u", "y": "-u"}, "start": "0", "end": "1"}


def _against_line(**spec):
    other = {"label": "cycloid", "parameter": "t", "start": "0", **spec}
    return run(
        action="compare",
        coordinates=["x", "y"],
        parameter="u",
        potential="9.81*y",
        curves=[LINE_AND, other],
    )


def test_compare_accepts_a_cycloid_whose_typed_numbers_are_rounded():
    r = _against_line(
        curve={"x": "0.572917*(t - sin(t))", "y": "-0.572917*(1 - cos(t))"}, end="2.41201"
    )
    assert r.status is Status.OK, r.message
    assert r.verdict == "fastest_of_these_candidates" and r.times[0].label == "cycloid"
    note = next(n for n in r.notes if "within the rounding" in n)
    assert "differ by" in note and "(1.0, -1.0)" in note


def test_compare_reads_the_rounded_radius_from_the_values():
    curves = [
        LINE_AND,
        {
            "label": "cycloid",
            "parameter": "t",
            "curve": {"x": "R*(t - sin(t))", "y": "-R*(1 - cos(t))"},
            "start": "0",
            "end": "2.41201",
        },
    ]
    shared = {"action": "compare", "coordinates": ["x", "y"], "parameter": "u", "potential": "y"}
    r = run(**shared, curves=curves, values={"R": "0.572917"})
    assert r.status is Status.OK, r.message
    # an end two units of the last digit away in R is another curve
    r = run(**shared, curves=curves, values={"R": "0.572937"})
    assert r.reason == "curves_do_not_share_endpoints"


@pytest.mark.parametrize(
    ("curve", "end", "shown"),
    [
        ({"x": "1.01*t", "y": "-t"}, "1", "(1.01, -1.0)"),
        ({"x": "1.010000*t", "y": "-t"}, "1", "(1.01, -1.0)"),
        ({"x": "1.0*t", "y": "-t**2"}, "1.01", "(1.01, -1.0201)"),
        ({"x": "t*(1 + 1/1000000)", "y": "-t"}, "1", "(1.000001, -1.0)"),  # exact input
        ({"x": "1.000001*t", "y": "-t"}, "1", "(1.000001, -1.0)"),  # typed to that digit
    ],
)
def test_compare_refuses_ends_that_rounding_does_not_explain_and_shows_both(curve, end, shown):
    r = _against_line(curve=curve, end=end)
    assert r.reason == "curves_do_not_share_endpoints"
    assert shown in r.message and "(1.0, -1.0)" in r.message


def test_a_lead_smaller_than_the_rounding_of_the_ends_is_undecided():
    r = _against_line(curve={"x": "0.9999*t", "y": "-0.9999*t"}, end="1.0001")
    assert r.status is Status.OK, r.message
    assert r.verdict == "undecided" and "undecided" in r.message


def test_a_given_end_point_is_met_within_the_rounding_too():
    shared = {
        "action": "time",
        "coordinates": ["x", "y"],
        "parameter": "t",
        "curve": {"x": "0.572917*(t - sin(t))", "y": "-0.572917*(1 - cos(t))"},
        "potential": "9.81*y",
        "start": "0",
        "end": "2.41201",
    }
    r = run(**shared, end_point={"x": "1", "y": "-1"})
    assert r.status is Status.OK, r.message
    assert any("within the rounding" in n for n in r.notes)
    r = run(**shared, end_point={"x": "1.01", "y": "-1"})
    assert r.reason == "curve_misses_endpoint" and "(1.01, -1.0)" in r.message


@pytest.mark.parametrize(
    ("x", "y", "start", "met"),
    [
        ("2.5708", "1", "pi/2", True),  # 1 + pi/2 = 2.570796...
        ("2.571", "1", "pi/2", True),
        ("2.572", "1", "pi/2", False),
        ("2.57", "1", "pi/2", False),  # three digits are a choice
        ("2.5708", "1", "1.571", True),
        ("2.5708", "1.0001", "pi/2", False),  # each coordinate answers for itself
        ("2.57081", "1", "pi/2", False),
    ],
)
def test_the_digits_of_a_typed_start_point_count(x, y, start, met):
    r = run(
        action="time",
        coordinates=["x", "y"],
        parameter="u",
        curve={"x": "u + sin(u)", "y": "1 - cos(u)"},
        potential="9.81*y",
        start=start,
        end="0",
        start_point={"x": x, "y": y},
    )
    if met:
        assert r.status is Status.OK and any("within the rounding" in n for n in r.notes)
    else:
        assert r.reason == "curve_misses_endpoint" and not r.times


def test_a_value_for_e_is_refused_with_a_name_for_the_charge():
    r = run(action="time", **{**INCLINE, "potential": "e*y", "values": {"e": 2}})
    assert r.status is Status.PARSE_ERROR and "Euler's number" in r.message
    assert r.diagnostic.suggestions == ["q_e"]
    assert run(action="time", **{**INCLINE, "potential": "q_e*y", "values": {"q_e": 2}}).times


# --- the break test: rounded ends, starting speeds, ties, spellings ------------------------------
ROLLING = dict(parameter="u", curve={"x": "u-sin(u)", "y": "cos(u)"}, potential="y")
SHIFTED = {**ROLLING, "starts": ["0", "1", "2"]}


@pytest.mark.parametrize("end", ["3.14159", "3.14", "3.1416", "3.1"])
def test_a_rounded_lowest_point_is_read_as_the_lowest_point(end):
    r = run(action="isochrony", end=end, **SHIFTED)
    assert r.verdict == "consistent_with_isochrony"
    assert any("lowest point u = pi" in n for n in r.notes)
    for t in r.times:
        assert mpmath.mpf(t.value) == pytest.approx(float(mpmath.pi), rel=1e-10)


def test_an_end_that_is_not_the_lowest_point_keeps_the_verdict_and_says_so():
    """The wrong twin: 3.13 is not pi rounded to three digits; and a rounded end cannot rescue a parabola."""
    r = run(action="isochrony", end="3.13", **SHIFTED)
    assert r.verdict == "not_isochronous" and "not the lowest point" in r.message
    parabola = dict(parameter="u", curve={"x": "u", "y": "(u-pi)**2"}, potential="y")
    r = run(action="isochrony", end="3.14159", starts=["0", "1"], **parabola)
    assert r.verdict == "not_isochronous" and any("lowest point" in n for n in r.notes)


@pytest.mark.parametrize("end", ["6.28318", "6.2831853", "6.283185307179586"])
def test_an_end_just_before_the_next_cusp(end):
    """On x = u - sin u, y = cos u with V = y the time is u itself (sqrt(x'^2+y'^2) = sqrt(2 (1 - cos u)))."""
    assert seconds(run(action="time", start="0", end=end, **ROLLING)) == pytest.approx(
        float(end), rel=1e-12
    )


def test_an_end_past_the_cusp_says_where_the_mass_comes_to_rest():
    r = run(action="time", start="0", end="6.2832", **ROLLING)
    assert r.reason == "energy_not_sufficient" and not r.times
    assert "comes to rest at u = 6.28318" in r.message


def test_a_starting_speed_on_an_incline_is_uniformly_accelerated_motion():
    """s = v0 t + a t^2 / 2 with a = g/sqrt(2), s = sqrt(2), g = 1; the wrong twins are rest and v0 off by 1e-6."""

    def reference(v0):
        a, s = 1 / mpmath.sqrt(2), mpmath.sqrt(2)
        return float((mpmath.sqrt(v0**2 + 2 * a * s) - v0) / a)

    t = float(seconds(run(action="time", start_speed="2", **INCLINE)))
    assert t == pytest.approx(reference(2), rel=1e-11)
    assert t != pytest.approx(reference(0), rel=1e-3)
    assert t != pytest.approx(reference(2 + 2e-6), rel=1e-8)


def test_a_starting_speed_can_carry_the_mass_uphill_only_as_far_as_its_energy():
    uphill = {**INCLINE, "curve": {"x": "u", "y": "u"}}
    a = 1 / 2**0.5
    want = (1.5 - (1.5**2 - 2) ** 0.5) / a
    assert seconds(run(action="time", start_speed="1.5", **uphill)) == pytest.approx(
        want, rel=1e-10
    )
    short = run(action="time", start_speed="1", **uphill)  # rises by v^2/2 = 0.5
    assert short.reason == "energy_not_sufficient" and "comes to rest at u = 0.5" in short.message


def test_a_starting_speed_is_in_the_formulation_and_not_in_an_isochrony_question():
    r = run(action="time_integral", start_speed="w", **{**INCLINE, "values": {}})
    assert r.status is Status.OK and "w^{2}" in r.representation_latex
    r = run(action="isochrony", end="pi", start_speed="1", **SHIFTED)
    assert r.status is Status.UNSUPPORTED and not r.times
    r = run(action="isochrony", end="pi", start_speed="0", **SHIFTED)
    assert r.verdict == "consistent_with_isochrony"


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("v0", "start_speed"),
        ("mu", "friction and drag are not supported"),
        ("R", "nothing here uses it"),
    ],
)
def test_a_number_nothing_uses_is_refused_by_name(name, said):
    r = run(action="time", **{**INCLINE, "values": {"g": 1, name: 2}})
    assert r.reason == "value_unused" and not r.times
    assert name in r.message and said in r.message


def test_an_unknown_argument_is_never_dropped():
    with pytest.raises(ValueError, match="initial_speed"):
        run(action="time", initial_speed="3", **INCLINE)


STRAIGHT = {"curve": {"x": "u", "y": "-u"}, "parameter": "u", "start": "0", "end": "1"}
SAG = {"curve": {"x": "u", "y": "-u*(3-u)/2"}, "parameter": "u", "start": "0", "end": "1"}


def _compare(*curves, **kw):
    kw = {"potential": "g*y", "values": {"g": 1}, **kw}
    return run(action="compare", curves=[CurveSpec(**c) for c in curves], **kw)


def test_a_tie_has_no_winner_and_a_real_difference_has_one():
    r = _compare(STRAIGHT, {**STRAIGHT, "curve": {"x": "u**2", "y": "-u**2"}})
    assert r.verdict == "equal_within_the_check" and "fastest" not in r.message
    assert [t.label for t in r.times] in (["curve 1", "curve 2"], ["curve 2", "curve 1"])
    # the wrong twin: a sag that gains one part in a million is a difference
    bent = {**STRAIGHT, "curve": {"x": "u", "y": "-u-3*u*(1-u)/10**6"}}
    r = _compare(STRAIGHT, bent)
    assert r.verdict == "fastest_of_these_candidates" and r.times[0].label == "curve 2"


def test_six_candidates_and_not_seven():
    r = _compare(*[STRAIGHT] * 5, SAG)
    assert r.verdict == "fastest_of_these_candidates" and len(r.times) == 6
    assert len({t.label for t in r.times}) == 6
    with pytest.raises(ValueError):
        _compare(*[STRAIGHT] * 7)


def test_a_reversed_candidate_is_timed_the_other_way_round_and_said():
    back = {"label": "back", "curve": {"x": "1-u", "y": "u-1"}, "parameter": "u"}
    r = _compare({**SAG, "label": "sag"}, {**back, "start": "0", "end": "1"})
    assert r.verdict == "fastest_of_these_candidates" and r.times[0].label == "sag"
    assert mpmath.mpf(r.times[1].value) == pytest.approx(2, rel=1e-10)
    assert any("'back'" in n and "backwards" in n for n in r.notes)


@pytest.mark.parametrize(
    "change",
    [
        {"values": {"g": "1.0 m/s^2"}},
        {"values": {"g": "1,0"}},
        {"start": "u=0", "end": "u = 1"},
        {"curve": {"y": "-x"}, "parameter": "x", "start": "(0,0)", "end": "(1,-1)"},
        {"curve": {"y": "-2x+1x"}, "parameter": "x"},
        {"end": "π/π"},
    ],
)
def test_everyday_spellings_give_the_same_time(change):
    assert seconds(run(action="time", **{**INCLINE, **change})) == pytest.approx(2, rel=1e-10)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"values": {"g": "981 cm/s^2"}}, "SI units"),
        ({"values": {"g": "9,810"}}, "thousands separator"),
        ({"curve": {"y": "-x"}, "parameter": "x", "end": "(1,-2)"}, "does not pass through"),
        ({"end": "y=1"}, "not one"),
    ],
)
def test_a_spelling_with_two_readings_or_a_wrong_point_is_refused(change, said):
    r = run(action="time", **{**INCLINE, **change})
    assert r.status is not Status.OK and not r.times and said in r.message


def test_degrees_are_radians_and_the_note_says_so():
    swing = dict(curve={"x": "sin(t)", "y": "-cos(t)"}, parameter="t", potential="y", end="0")
    r = run(action="time", start="-60°", **swing)
    assert seconds(r) == seconds(run(action="time", start="-pi/3", **swing))
    assert any("degrees" in n for n in r.notes)


def test_the_sign_of_v_for_an_axis_that_points_down():
    r = run(action="time", **{**INCLINE, "curve": {"x": "u", "y": "u"}})
    assert r.reason == "energy_not_sufficient" and "V = -g y" in r.message


def test_one_uncovered_point_between_two_pieces_that_meet():
    def cut(second):
        curve = {"y": f"Piecewise((-2*x,x<1/2),{second})"}
        return run(action="time", **{**INCLINE, "parameter": "x", "curve": curve})

    r = cut("(-1,x>1/2)")
    whole = run(
        action="time",
        **{**INCLINE, "parameter": "x", "curve": {"y": "Piecewise((-2*x,x<=1/2),(-1,True))"}},
    )
    assert seconds(r) == seconds(whole) and any(
        "no piece of the curve covers" in n for n in r.notes
    )
    # the wrong twins: a gap of positive length, and two pieces that do not meet
    assert cut("(-1,x>0.6)").reason == "path_not_defined"
    assert cut("(-1.1,x>1/2)").reason == "path_not_continuous"


def test_a_curve_that_is_isochronous_to_seven_digits_only_is_not_isochronous():
    """Small swings in a parabola differ by about a part in a million, well above what each time is checked to."""
    bowl = dict(parameter="u", curve={"x": "u", "y": "u**2/2"}, potential="y", end="0")
    r = run(action="isochrony", starts=["0.002", "0.001"], **bowl)
    assert r.verdict == "not_isochronous" and 1e-7 < r.spread_relative < 1e-5
