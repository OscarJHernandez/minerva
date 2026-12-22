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
        (CASES, f"use $x = {CASES}$ please"),
    ],
)
def test_one_formula_in_two_spellings_is_stated(entry: str, message: str) -> None:
    assert states_formula(entry, [message])


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("t^2", "x = 2 t^2"),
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
        ("Time down y = -x^2 from 0 to 1 under gravity?", ["g = 9.81", "V = g*y"]),
        ("Time down y = -x^2 with V = g y, g = 9.81?", ["start = 0", "end = 1"]),
    ],
)
def test_curve_motion_lists_what_the_user_did_not_write(
    ctx: ToolContext, said: str, listed: list[str]
) -> None:
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    who, mine = curve_provenance(CurveMotionArgs(**CURVE), chat)
    assert mine == listed and who == ("assistant" if listed else "user")


def test_the_curve_card_and_the_model_are_told_and_nothing_is_refused(ctx: ToolContext) -> None:
    line = {**CURVE, "curve": {"x": "u", "y": "-u"}}
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=["time to slide down y = -x"])
    out = execute("curve_motion", line, chat)
    assert out.status == "ok"
    assert out.card.data["values_chosen_by"] == "assistant"
    assert "g = 9.81" in out.card.data["assistant_values"]
    assert "values the user did not write" in out.for_model
    assert "values_chosen_by" not in execute("curve_motion", line, ctx).card.data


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
    for path in ("abs(t)", "sin(t)", "theta*t", "sqrt(t)*sin(t)"):
        out = execute(
            "variation",
            {
                "action": "evaluate",
                "integrand": r"\dot{x}^2",
                "functions": ["x"],
                "lower": "0",
                "upper": "1",
                "paths": [{"analytic": {"x": path}}],
            },
            ctx,
        )
        assert out.status == "parse_error" and "format text" not in out.for_model, path
