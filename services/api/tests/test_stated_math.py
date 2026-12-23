"""Provenance labels: a formula counts as the user's only if it is one whole formula of a message, in any spelling."""

from __future__ import annotations

import time
from typing import Any

import pytest
from minerva_api.agent.curve_tools import CurveMotionArgs, curve_provenance
from minerva_api.agent.mathinput import prepare_arguments
from minerva_api.agent.stated_math import normal_form, states_formula, states_number
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


CASES = r"\begin{cases} t & t < 1/2 \\ 1-t & \text{otherwise} \end{cases}"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("t^2", "take x(t) = t^2 on [0,1]"),
        ("t^2", "x = t²."),
        ("e^{-t}", "x = exp(-t)"),
        (r"\cos(\omega t)", "S for x=cos(ω t), ω=3"),
        (r"\sin(2\pi t)", "x = sin(2πt)"),
        (r"\sin(\frac{\pi t}{2})", r"along $x = \sin(\pi t/2)$ please"),
        (r"\left|t-\frac{1}{3}\right|", "x = |t - 1/3|"),
        (r"\min(t,\frac{1}{2})", "x = min(t, 1/2)"),
        (r"\sqrt{t}", "x=√t"),
        ("t", "compare t and t^3"),
        ("m*g*y", "V = mgy"),
        (r"\pi/2", "from 0 to pi/2"),
        (r"v_0 t - \frac{1}{2} g t^2", "try x = v0 t - 1/2 g t^2, g=9.8"),
        ("v0 t", "$x = v_{0} t$"),
        (r"\theta_0 \cos(\omega_0 t)", "try θ(t)=θ0 cos(ω0 t)"),
        (CASES, f"use $x = {CASES}$ please"),
    ],
)
def test_one_formula_in_two_spellings_is_stated(entry: str, message: str) -> None:
    assert states_formula(entry, [message])


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("t^2", "x = 2 t^2"),
        ("v_0 t", "x = v1 t"),
        ("v_0 t", "x = v t"),
        ("t^2", "x = t2"),
        ("2 v t", "x = v2 t"),
        ("t^2", "x = 3*t^2"),
        ("t^2", "x = a t^2"),
        ("t^2", "x = -  t^2"),
        ("t^2", "x = t^2 + 1"),
        ("t^2", "x = t^2/2"),
        (r"\sin t", r"x = 5 \sin t"),
        (r"\sin t", r"x = A\sin t"),
        ("t", "x = t^3"),
        ("t", "the action over t from 0 to 1, choose a path"),
        ("1-t", "x = 1-t^2"),
        (r"\cos t", "x = exp(t)"),
        (CASES, CASES.replace("1-t", "2-t")),
        (CASES, f"x = 2 {CASES}"),
    ],
)
def test_a_part_of_a_longer_formula_is_not_stated(entry: str, message: str) -> None:
    assert not states_formula(entry, [message])


def test_reading_is_bounded_and_evaluates_nothing() -> None:
    started = time.monotonic()
    assert normal_form("9^{9^{9^{9}}}") is not None
    assert normal_form("(" * 200 + "t" + ")" * 200) is None
    assert normal_form("t+" * 1000 + "t") is None
    assert not states_formula("t^2", ["((x = 1/0 {[ $ t^ " * 400] * 5)
    assert states_number("0.5", ["m = 1/2"]) and not states_number("0.5", ["m = 5"])
    assert time.monotonic() - started < 20  # a runaway guard, not a benchmark


CURVE: dict[str, Any] = {
    "action": "time",
    "coordinates": ["x", "y"],
    "parameter": "u",
    "curve": {"x": "u", "y": "-u**2"},
    "potential": "g*y",
    "start": "0",
    "end": "1",
    "values": {"g": "9.81"},
}


@pytest.mark.parametrize(
    ("said", "listed"),
    [
        ("Time down y = -x^2 from x = 0 to 1 with V = g y and g = 9.81?", []),
        ("Time down y = -2x^2 from x = 0 to 1, V = g y, g = 9.81?", ["y = -u**2"]),
        ("Time down y = -x^2 from 0 to 1 under gravity?", ["g = 9.81"]),
        ("Time down y = -x^2 with V = g y, g = 9.81?", ["start = 0", "end = 1"]),
    ],
)
def test_curve_motion_lists_what_the_user_did_not_write(
    ctx: ToolContext, said: str, listed: list[str]
) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    who, mine = curve_provenance(CurveMotionArgs(**CURVE), chat)
    assert mine == listed and who == ("assistant" if listed else "user")


BEAD = "How long does a bead take to slide down the wire y = -x^2 from x = 0 to 1?"


@pytest.mark.parametrize(
    ("potential", "said", "more"),
    [
        ("9.81*y", f"{BEAD} Use g = 9.81.", {}),
        ("g*y", f"{BEAD} Use g=9.81 m/s^2.", {"values": {"g": "9.81"}}),
        ("g y", BEAD, {}),
        ("m*g*y", f"{BEAD} Its mass is m, g=9.81", {"mass": "m"}),
        ("2*9.81*y", f"{BEAD} Mass 2, $g = 9.81$.", {"mass": "2"}),
        ("9.81*y", "V = g y with g = 9.81, y = -x^2 from 0 to 1", {}),
    ],
)
def test_uniform_gravity_the_user_speaks_of_is_not_an_assumption(
    ctx: ToolContext, potential: str, said: str, more: dict[str, Any]
) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    args = CurveMotionArgs(**{**CURVE, "values": {}, "potential": potential, **more})
    assert curve_provenance(args, chat) == ("user", [])


@pytest.mark.parametrize(
    ("potential", "said", "more"),
    [
        ("9.81*y", BEAD, {}),  # nobody gave g
        ("9.8*y", f"{BEAD} Use g = 9.81.", {}),
        ("9.810001*y", f"{BEAD} Use g = 9.81.", {}),
        ("9.81*y^2", f"{BEAD} Use g = 9.81.", {}),
        ("-9.81*y", f"{BEAD} Use g = 9.81.", {}),
        ("9.81*x", f"{BEAD} Use g = 9.81.", {}),
        ("9.81*y", f"{BEAD} Use g = 9.81, with y measured downwards.", {}),
        ("9.81*y", f"{BEAD} g = 9.81 but on the Moon g = 1.62 please", {}),
        ("m*g*y", BEAD, {}),  # read per unit mass: not the user's gravity
        ("2*g*y", BEAD, {}),
        ("g*y", f"{BEAD} The potential is V = 3 y.", {}),
        ("g*y", "A bead on a wire y = -x^2 from 0 to 1 pulled by a spring", {}),
        ("g*y", "y = -x^2 from 0 to 1", {}),
    ],
)
def test_another_potential_stays_labelled(
    ctx: ToolContext, potential: str, said: str, more: dict[str, Any]
) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    args = CurveMotionArgs(**{**CURVE, "values": {}, "potential": potential, **more})
    assert curve_provenance(args, chat) == ("assistant", [f"V = {potential}"])


def _path(x: str, y: str, end: str = "1", parameter: str | None = "u") -> dict[str, Any]:
    return {**CURVE, "curve": {"x": x, "y": y}, "end": end, "parameter": parameter}


ROOT = r"bead on $y=-\sqrt{x}$ from (0,0) to (1,-1), g=9.81"
CYCLOID = "bead on x=R(t-sin t), y=-R(1-cos t), R=0.572917, t from 0 to 2.41201, g=9.81"
VIA = "bead on straight pieces from (0,0) via (0.5,-0.9) to (1,-1), g=9.81"
BENT = "Piecewise((-1.8*u, u < 0.5), (-0.9 - 0.2*(u - 0.5), True))"


@pytest.mark.parametrize(
    ("sent", "said"),
    [
        (_path("u", "-sqrt(u)"), ROOT),
        (_path("u", "-sqrt(u)", parameter=None), ROOT),
        (_path("u**2", "-u"), ROOT),
        (_path("4*u**2", "-2*u", "1/2"), ROOT),
        (_path("0.572917*(u - sin(u))", "0.572917*(cos(u) - 1)", "2.41201"), CYCLOID),
        (_path("R*(u - sin(u))", "-R*(1 - cos(u))", "2.41201"), CYCLOID),
        (_path("u", BENT), VIA),
        (
            _path(
                "u", r"\begin{cases} -1.8u & u \le 0.5 \\ -0.8-0.2u & \text{otherwise} \end{cases}"
            ),
            VIA,
        ),
        (_path("u", "-u"), "bead on the straight line from (0,0) to (1,-1), g = 9.81"),
    ],
)
def test_the_users_own_curve_in_another_parameter_is_theirs(
    ctx: ToolContext, sent: dict[str, Any], said: str
) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    assert curve_provenance(CurveMotionArgs(**sent), chat) == ("user", [])


@pytest.mark.parametrize(
    ("sent", "said"),
    [
        (_path("u", "-u**2"), ROOT),
        (_path("u", "-1.000001*sqrt(u)"), ROOT),
        (_path("u**2", "-u**2"), ROOT),
        (_path("u", "sqrt(u)"), ROOT),
        (_path("0.57*(u - sin(u))", "-0.57*(1 - cos(u))", "2.41201"), CYCLOID),
        (_path("R*(u + sin(u))", "-R*(1 - cos(u))", "2.41201"), CYCLOID),
        (_path("u", BENT.replace("0.9 -", "0.8 -").replace("0.2", "0.4")), VIA),
        (_path("u", BENT.replace("u < 0.5", "u < 0.6")), VIA),
        (_path("u", "-u"), "bead from (0,0) to (1,-1), choose your curve, g = 9.81"),
    ],
)
def test_another_curve_stays_labelled(ctx: ToolContext, sent: dict[str, Any], said: str) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    _, mine = curve_provenance(CurveMotionArgs(**sent), chat)
    assert any(m.startswith("y = ") for m in mine) or any(m.startswith("x = ") for m in mine)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("0.5", "a wire of length 50 cm"),
        ("0.5", r"$R = 50\,\text{cm}$"),
        ("1500", "1.5 km away"),
        ("pi/6", "released from 30°"),
        (r"\pi/4", r"at $45^\circ$"),
        ("0.5236", "an angle of 30 degrees"),
        ("0.25", "mass 250 grams"),
    ],
)
def test_a_quantity_in_another_unit_is_stated(text: str, said: str) -> None:
    assert states_number(text, [said])


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("0.05", "a wire of length 50 cm"),
        ("0.500001", "a wire of length 50 cm"),
        ("pi/3", "released from 30°"),
        ("-pi/6", "released from 30°"),
        ("0.5237", "an angle of 30 degrees"),
        ("9.8", "9.81 m/s^2"),
        ("0.02", "2 cm^2"),
    ],
)
def test_another_quantity_is_not_stated(text: str, said: str) -> None:
    assert not states_number(text, [said])


def test_a_radius_in_centimetres_and_a_start_at_the_origin_are_the_users(ctx: ToolContext) -> None:
    said = "bead from the origin on x=R(t-sin t), y=-R(1-cos t), R = 50 cm, down to t = 2, g=9.81"
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    half = _path("0.5*(u - sin(u))", "-0.5*(1 - cos(u))", "2")
    assert curve_provenance(CurveMotionArgs(**half), chat) == ("user", [])
    other = _path("0.05*(u - sin(u))", "-0.05*(1 - cos(u))", "2")
    assert curve_provenance(CurveMotionArgs(**other), chat)[0] == "assistant"
    late = {**half, "start": "1.5"}
    assert "start = 1.5" in curve_provenance(CurveMotionArgs(**late), chat)[1]


def test_a_plain_gravity_run_asks_for_no_confirmation(ctx: ToolContext) -> None:
    said = "How long does a bead take down the wire y = -x from (0,0) to (1,-1)? g = 9.81"
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    out = execute("curve_motion", _path("u", "-u") | {"potential": "9.81*y", "values": {}}, chat)
    assert out.status == "ok" and "values_chosen_by" not in out.card.data
    assert "confirm" not in out.for_model and "no metric given" not in out.for_model
    assert out.for_model.count("V = 9.81*y, y upward") == 1


def test_the_curve_card_and_the_model_are_told_and_nothing_is_refused(ctx: ToolContext) -> None:
    line = {**CURVE, "curve": {"x": "u", "y": "-u"}}
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=["time to slide down y = -x"])
    out = execute("curve_motion", line, chat)
    assert out.status == "ok"
    assert out.card.data["values_chosen_by"] == "assistant"
    assert "g = 9.81" in out.card.data["assistant_values"]
    assert "values the user did not write" in out.for_model
    assert "values_chosen_by" not in execute("curve_motion", line, ctx).card.data


def test_huge_numbers_in_a_message_break_nothing(ctx: ToolContext) -> None:
    said = r"bead, g = 9.81, R = 9999999^{12} \cdot 9999999^{12} \cdot 9999999^{12} \cdot 9999999^{12}, (1e19^12*1e19^12, 1)"
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said, "y = 9^{9^{9^9}} x"])
    _, mine = curve_provenance(CurveMotionArgs(**CURVE), chat)
    assert "y = -u**2" in mine


def test_prefixes_and_wrappers_of_nested_formulas_are_cleaned_and_shown() -> None:
    args, notes = prepare_arguments(
        "variation",
        {"functions": ["x"], "paths": [{"label": "p", "analytic": {"x(t)": "$x(t) = t^2$"}}]},
    )
    assert args["paths"] == [{"label": "p", "analytic": {"x": "t^2"}}]
    assert any(n.source == "x(t) =" for n in notes)
    args, notes = prepare_arguments(
        "curve_motion",
        {
            "coordinates": ["x", "y"],
            "potential": "V(y) = g*y",
            "curve": {"x": "u", "y": "$y = -u$"},
            "curves": [{"label": "a", "curve": {"y": "y = -x"}}],
        },
    )
    assert args["potential"] == "g*y" and args["curve"] == {"x": "u", "y": "-u"}
    assert args["curves"][0]["curve"] == {"y": "-x"} and notes


@pytest.mark.parametrize("value", ["z = t^2", "x = y = t", "x == t"])
def test_another_left_side_is_not_dropped(value: str) -> None:
    sent = {"functions": ["x"], "paths": [{"analytic": {"x": value}}]}
    assert prepare_arguments("variation", sent)[0]["paths"][0]["analytic"] == {"x": value}


def test_variation_never_advises_a_format_it_has_no_field_for(ctx: ToolContext) -> None:
    # a path in text syntax is read as text; one that neither syntax reads is refused without that advice
    for path, status in (
        ("abs(t)", "ok"),
        ("theta*sqrt(t)*sin(t)", "ok"),
        ("sin(t", "parse_error"),
        ("theta**(t", "parse_error"),
    ):
        out = execute(
            "variation",
            {
                "action": "evaluate",
                "integrand": r"\dot{x}^2",
                "functions": ["x"],
                "lower": "0",
                "upper": "1",
                "paths": [{"analytic": {"x": path}}],
                "values": {"theta": "2"} if "theta" in path else {},
            },
            ctx,
        )
        assert out.status == status and "format text" not in out.for_model, path
