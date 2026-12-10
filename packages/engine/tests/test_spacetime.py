"""Independent event, light-clock and intersection references for collinear Lorentz calculations."""

import pytest
from minerva_engine import Engine
from minerva_engine.models import Limits, Status
from minerva_engine.spacetime import SpacetimeInput, spacetime_kinematics
from minerva_engine.testing import budget_limits


def run(**arguments):
    return spacetime_kinematics(SpacetimeInput.model_validate(arguments), Limits())


def test_a_translated_clock_and_the_inverse_boost_agree_with_the_rest_clock():
    request = SpacetimeInput.model_validate(
        dict(
            source_frame="lab",
            target_frame="clock",
            boost_velocity="3",
            light_speed="5",
            origin="start",
            events={"start": {"t": "2", "x": "11"}, "end": {"t": "7", "x": "26"}},
            comparisons=[{"events": ["start", "end"], "inertial_clock": True}],
        )
    )
    result = Engine(budget_limits()).spacetime_kinematics(request)
    assert result.status == Status.OK, result.message
    end = result.target_events["end"]
    assert (end.time_latex, end.position_latex) == ("4", "0")
    # The clock moves at 3 for five lab time units, with c=5, so its lapse is 5*4/5.
    comparison = result.comparisons[0]
    assert comparison.inertial_clock_latex == "4"
    assert comparison.interval_squared_latex == "400"
    assert comparison.source_order == comparison.target_order == 1
    inverse = run(
        source_frame="clock",
        target_frame="lab",
        boost_velocity="-3",
        light_speed="5",
        origin="start",
        events={"start": {"t": "0", "x": "0"}, "end": {"t": "4", "x": "0"}},
        comparisons=[{"events": ["end", "start"], "inertial_clock": True}],
    )
    assert inverse.status == Status.OK, inverse.message
    end = inverse.target_events["end"]
    assert (end.time_latex, end.position_latex) == ("5", "15")
    assert inverse.comparisons[0].inertial_clock_latex == "4"
    assert inverse.comparisons[0].target_order == -1


def worldlines(boost="-3/5", assumptions=None):
    return dict(
        boost_velocity=boost,
        light_speed="1",
        origin="left",
        assumptions=assumptions or {},
        events={"left": {"t": "3", "x": "-2"}, "right": {"t": "3", "x": "8"}},
        worldlines={
            name: {"event": name, "before_velocity": boost, "after_velocity": "0"}
            for name in ("left", "right")
        },
        comparisons=[{"events": ["left", "right"]}],
        slices=[
            {"frame": frame, "at_event": event, "worldlines": ["left", "right"]}
            for frame, event in [("target", "left"), ("target", "right"), ("source", "left")]
        ],
    )


def test_a_negative_boost_selects_the_correct_inertial_segments_and_rest_distance():
    result = run(**worldlines())
    assert result.status == Status.OK, result.message
    comparison = result.comparisons[0]
    assert comparison.source_order == 0
    assert comparison.target_order == 1
    assert comparison.interval_squared_latex == "-100"
    early, late, lab = result.slices
    assert early.segments == ("after", "before")
    assert early.separation_latex == r"\frac{25}{2}"
    assert late.segments == ("after", "after")
    # In the moving frame the right join is at (15/2,25/2). The left moves at +3/5
    # thereafter and is at 9/2 at that instant. Lab simultaneity instead gives 10.
    assert late.positions_latex == (r"\frac{9}{2}", r"\frac{25}{2}")
    assert late.separation_latex == "8"
    assert lab.separation_latex == "10"
    assert (early.common_rest, late.common_rest, lab.common_rest) == (False, False, True)


@pytest.mark.parametrize(("boost", "last"), [("-3/5", "right"), ("3/5", "left")])
def test_last_join_depends_on_frame_and_boost_sign(boost, last):
    arguments = worldlines(boost)
    arguments["slices"] = [
        {"frame": frame, "after_all_joins": True, "worldlines": ["left", "right"]}
        for frame in ("target", "source")
    ]
    result = run(**arguments)
    assert result.status == Status.OK, result.message
    moving_frame, lab_frame = result.slices
    assert moving_frame.at_event == last
    assert moving_frame.separation_latex == "8"
    assert moving_frame.segments == ("after", "after")
    assert moving_frame.velocities_latex == (
        (r"\frac{3}{5}",) * 2 if boost.startswith("-") else (r"- \frac{3}{5}",) * 2
    )
    assert not moving_frame.common_rest
    assert lab_frame.at_event == "left"
    assert lab_frame.common_rest and lab_frame.separation_latex == "10"
    assert lab_frame.velocities_latex == ("0", "0")
    assert result.worldlines["right"].after_velocity_latex == "0"


def test_exact_frame_labels_select_the_same_slice_as_source_and_target():
    arguments = worldlines()
    arguments.update(source_frame="lab", target_frame="moving")
    arguments["slices"] = [
        {"frame": frame, "after_all_joins": True, "worldlines": ["left", "right"]}
        for frame in ("lab", "moving")
    ]
    result = run(**arguments)
    assert result.status == Status.OK, result.message
    assert [row.frame for row in result.slices] == ["lab", "moving"]
    assert [row.separation_latex for row in result.slices] == ["10", "8"]


def test_common_rest_can_be_the_target_frame_for_unchanged_inertial_motion():
    arguments = worldlines("3/5")
    for line in arguments["worldlines"].values():
        line["after_velocity"] = "3/5"
    arguments["slices"] = [
        {"frame": frame, "after_all_joins": True, "worldlines": ["left", "right"]}
        for frame in ("source", "target")
    ]
    result = run(**arguments)
    assert result.status == Status.OK, result.message
    source, target = result.slices
    assert source.separation_latex == "10" and not source.common_rest
    assert target.separation_latex == r"\frac{25}{2}" and target.common_rest
    assert target.velocities_latex == ("0", "0")


def test_simultaneous_clock_readings_keep_the_own_clock_zero_events():
    arguments = worldlines()
    arguments["worldlines"] = {
        name: {"event": name, "before_velocity": "0", "after_velocity": "0"}
        for name in ("left", "right")
    }
    arguments["slices"] = [{**query, "clock_readings": True} for query in arguments["slices"]]
    result = run(**arguments)
    assert result.status == Status.OK, result.message
    early, late, lab = result.slices
    # For stationary clocks t' = gamma(t-t0 + 3(x-x0)/5). The simultaneous
    # points differ in lab time by -6; the stationary clocks read that lab time.
    assert early.clock_offsets_latex == ("0", "-6")
    assert late.clock_offsets_latex == ("6", "0")
    assert lab.clock_offsets_latex == ("0", "0")


def test_symbolic_signed_velocity_selects_the_opposite_first_event():
    result = run(**worldlines("v", {"v": "positive"}))
    assert result.status == Status.OK, result.message
    assert result.comparisons[0].target_order == -1
    assert result.slices[1].segments == ("before", "after")
    assert result.slices[0].separation_latex == r"10 \sqrt{1 - v^{2}}"


@pytest.mark.parametrize(
    ("arguments", "status", "reason"),
    [
        (worldlines("v", {"v": "real"}), Status.CONDITIONS_NOT_SATISFIED, "undetermined_branch"),
        (worldlines("1"), Status.CONDITIONS_NOT_SATISFIED, "invalid_speed"),
        (worldlines("-2"), Status.CONDITIONS_NOT_SATISFIED, "invalid_speed"),
        ({**worldlines(), "origin": "unknown"}, Status.PARSE_ERROR, "invalid_setup"),
        (
            {
                **worldlines(),
                "comparisons": [{"events": ["left", "right"], "inertial_clock": True}],
            },
            Status.CONDITIONS_NOT_SATISFIED,
            "invalid_clock",
        ),
        (
            {**worldlines(), "events": {"left": {"t": "0", "x": "(1).__class__"}}},
            Status.PARSE_ERROR,
            "invalid_setup",
        ),
    ],
)
def test_ambiguous_impossible_or_unreadable_inputs_withhold_every_candidate(
    arguments, status, reason
):
    result = run(**arguments)
    assert result.status == status
    assert result.reason == reason
    assert not result.rows and not result.target_events and not result.slices
