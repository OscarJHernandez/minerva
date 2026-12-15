"""`complex_plane_text`: a message that is entirely the complex-plane text grammar runs the engine first (issue #306).

The grammar is the workbench's (`apps/web/src/lib/complex-plane-text.ts`); this file holds the Python reader to it,
the route (structure: every statement reads; words: a verb of the grammar or the `window` line), the wrong twins that
must leave the model to plan, and the loop with the routed card before the model's text.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent.complex_text import main_call, read_complex_text
from minerva_api.agent.loop import AgentLimits, TurnInfo, run_agent
from minerva_api.agent.replay import ReplayLLM, say
from minerva_api.agent.routing import RULES, complex_plane_text, plan_route
from minerva_api.agent.tools import ToolContext, execute
from minerva_api.agent.tracing import RouteReason
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

MULTI = "f = 1/(z^2+1)\nwindow -3..3, -3..3\ncontour |z - i| = 1\nintegrate"
ONE_LINE = "f = 1/(z^2+1); window -3..3, -3..3; contour |z - i| = 1; integrate"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def _call(text: str) -> dict[str, Any]:
    model = read_complex_text(text)
    assert model is not None, text
    call = main_call(model)
    assert call is not None, text
    return call


# ------------------------------------------------------------------------------------- the reader


@pytest.mark.parametrize(
    ("line", "spec"),
    [
        ("|z - i| = 1", {"kind": "circle", "center": "I", "radius": "1"}),
        ("|z| = 2", {"kind": "circle", "center": "0", "radius": "2"}),
        ("|z + 2i| = 1.5", {"kind": "circle", "center": "-(2*I)", "radius": "1.5"}),
        ("|z - 1| = 1 cw", {"kind": "circle", "center": "1", "radius": "1", "orientation": "cw"}),
        (
            "arc |z| = 1 from 0 to pi/2",
            {
                "kind": "arc",
                "center": "0",
                "radius": "1",
                "theta_start": "0",
                "theta_end": "pi/2",
            },
        ),
        (
            "rectangle -2..2, -1..1",
            {"kind": "rectangle", "re_lo": "-2", "re_hi": "2", "im_lo": "-1", "im_hi": "1"},
        ),
        (
            "rectangle -2..2, -1..1 cw",
            {
                "kind": "rectangle",
                "re_lo": "-2",
                "re_hi": "2",
                "im_lo": "-1",
                "im_hi": "1",
                "orientation": "cw",
            },
        ),
        (
            "polygon 0, 1, 1+i, i closed",
            {"kind": "polygon", "points": ["0", "1", "1+I", "I"], "closed": True},
        ),
        ("polygon 0, 1+i", {"kind": "polygon", "points": ["0", "1+I"], "closed": False}),
        (
            "semicircle upper center 0 radius 2",
            {"kind": "semicircle", "center_re": "0", "radius": "2", "half": "upper"},
        ),
        (
            "indented upper over radius 3 indent 0 eps 0.1 indent 1 eps 0.2",
            {
                "kind": "indented_semicircle",
                "radius": "3",
                "half": "upper",
                "side": "over",
                "indents": [{"at": "0", "eps": "0.1"}, {"at": "1", "eps": "0.2"}],
            },
        ),
        (
            "keyhole radius 3 eps 0.1 cut 0 gap 0.01",
            {"kind": "keyhole", "radius": "3", "eps": "0.1", "cut_angle": "0", "gap": "0.01"},
        ),
        ("wedge radius 2 angle pi/3", {"kind": "wedge", "radius": "2", "angle": "pi/3"}),
        (
            "dogbone a -1 b 1 eps 0.1 gap 0.01",
            {"kind": "dogbone", "a": "-1", "b": "1", "eps": "0.1", "gap": "0.01"},
        ),
        (
            "bromwich c 1 height 50 close left radius 50",
            {"kind": "bromwich", "c": "1", "height": "50", "close": "left", "radius": "50"},
        ),
        ("bromwich c 1 height 50", {"kind": "bromwich", "c": "1", "height": "50", "close": "none"}),
        (
            "hankel eps 0.1 length 5 cut 2*pi gap 0.01",
            {
                "kind": "hankel",
                "eps": "0.1",
                "length": "5",
                "cut_angle": "2*pi",
                "gap": "0.01",
            },
        ),
        (
            "z(t) = exp(I*t) for t in 0..2*pi closed",
            {
                "kind": "parametric",
                "z_of_t": "exp(I*t)",
                "t_lo": "0",
                "t_hi": "2*pi",
                "closed": True,
            },
        ),
    ],
)
def test_every_contour_kind_reads_with_and_without_the_word_contour(
    line: str, spec: dict[str, Any]
) -> None:
    for prefix in ("contour ", ""):
        model = read_complex_text(f"f = 1/z\n{prefix}{line}\nintegrate")
        assert model is not None and model.contour == spec, prefix + line


def test_the_whole_grammar_in_one_message() -> None:
    model = read_complex_text(
        "f = 1/(z^2+a)\na = 2; window -3..3, -2.5..2.5\nresolution 96  # coarse\n"
        "cut pow 2*pi; cut log -1.5\ncontour |z - i| = 1\nintegrate\nresidue at 0 terms 3\nlevels"
    )
    assert model is not None
    assert model.parameters == {"a": "2"} and model.window == {
        "re": ["-3", "3"],
        "im": ["-2.5", "2.5"],
    }
    assert model.resolution == 96 and model.branch_cuts == {"pow": "2*pi", "log": "-1.5"}
    assert model.integrate and model.levels and model.residues == [("0", 3)]


def test_the_verbs_pick_one_call_integrate_then_residue_then_winding_then_picture() -> None:
    assert _call(MULTI)["action"] == "integrate"
    # the typed window goes with the integral, so the card is drawn on it and not on a frame of its own
    assert _call(MULTI)["window"] == {"re": ["-3", "3"], "im": ["-3", "3"]}
    assert "window" not in _call("f = 1/z; contour |z| = 1; integrate")
    assert _call("f = 1/z; residue at 0; window -1..1, -1..1")["action"] == "residue"
    assert _call("f = 1/z; contour |z| = 1; winding")["action"] == "contour"
    assert _call("f = 1/z; window -1..1, -1..1; levels")["action"] == "picture"
    # a value outranks a winding count and a picture, and yields to a residue and an integral
    v = _call("f = zeta(z); value at 2; window -3..3, -3..3")
    assert v["action"] == "value" and v["point"] == "2" and v["window"]["re"] == ["-3", "3"]
    assert _call("f = 1/z; value at 1+2i; contour |z| = 1; winding")["action"] == "value"
    assert _call("f = 1/z; value at 1; residue at 0")["action"] == "residue"
    assert _call("f = 1/z; value at 1; contour |z| = 1; integrate")["action"] == "integrate"
    # a symbol called value is still a parameter
    assert _call("f = 1/(z+value); value = 2; window -1..1, -1..1")["action"] == "picture"
    both = _call("f = 1/z; contour |z| = 1; integrate; winding; residue at 0")
    assert both["action"] == "integrate"


def test_a_latex_formula_keeps_its_format_and_a_text_one_is_sent_as_written() -> None:
    assert _call("f = \\frac{1}{z^2+1}; window -3..3, -3..3")["format"] == "latex"
    call = _call(ONE_LINE)
    assert call["format"] == "text" and call["expression"] == "1/(z^2+1)"
    assert _call("f(z) = 1/z; window -1..1, -1..1")["expression"] == "1/z"


def test_numbers_are_the_users_text_and_only_the_unit_is_respelt() -> None:
    call = _call("f = 1/z; contour |z - 2i| = 3pi; integrate")
    assert call["contour"] == {"kind": "circle", "center": "2*I", "radius": "3*pi"}
    assert _call("f = 1/z; residue at 1+2i")["point"] == "1+2*I"
    assert _call("f = 1/z; residue at pi/2 terms 2")["laurent_order"] == 2
    assert _call("f = 1/z; value at 1+2i")["point"] == "1+2*I"


# ------------------------------------------------------------------------- wrong twins: the model plans


@pytest.mark.parametrize(
    "message",
    [
        # prose around the grammar
        "Please integrate f = 1/(z^2+1) on |z - i| = 1",
        "f = 1/(z^2+1)\nwindow -3..3, -3..3\nwhat does this show?",
        "f = 1/(z^2+1); window -3..3, -3..3; and tell me about the poles",
        "f = 1/z is my function and I want a picture",
        # a number is missing: never filled in
        "f = 1/(z^2+1); contour |z - i| =; integrate",
        "f = 1/(z^2+1); contour |z - i|; integrate",
        "f = 1/z; contour circle; integrate",
        "f = 1/z; contour keyhole radius 3 eps 0.1 cut 0; integrate",  # no gap
        "f = 1/z; window -3..3; levels",  # one range
        "f = 1/z; window -3..3, 5..2",  # backwards range
        "f = 1/z; contour rectangle -2..2; integrate",
        "f = 1/z; contour polygon 0; integrate",
        "f = 1/z; residue at; levels",
        "f = 1/z; value at; levels",
        "f = 1/z; value 2; levels",
        "f = 1/z; value at two",
        "f = 1/z; contour semicircle center 0 radius 2; integrate",  # upper or lower not said
        # a window without f, a verb without f or without a contour
        "window -3..3, -3..3",
        "window -3..3, -3..3\ncontour |z| = 1\nintegrate",
        "integrate",
        "f = 1/z; integrate",
        "f = 1/z; winding",
        # f alone, or a contour with no verb and no window: nothing asks for an operation
        "f = 1/(z^2+1)",
        "f = 1/z; contour |z| = 1",
        # a typo'd keyword
        "f = 1/z; windwo -3..3, -3..3",
        "f = 1/z; contour |z| = 1; integreat",
        "f = 1/z; contour circel |z| = 1; integrate",
        "f = 1/z; resdue at 0",
        # a symbol that is not a number, a second f, a second contour, bad ranges of the options
        "f = 1/(z^2+a); a = two; window -1..1, -1..1",
        "f = 1/z; f = 1/z^2; window -1..1, -1..1",
        "f = 1/z; contour |z| = 1; contour |z| = 2; integrate",
        "f = 1/z; resolution 5; window -1..1, -1..1",
        "f = 1/z; cut tan 2; window -1..1, -1..1",
        "f = 1/z; residue at 0 terms 9",
        "f = 1/z; contour bromwich c 1 height 5 close up; integrate",
        "",
        "   \n  ",
    ],
)
def test_anything_that_is_not_entirely_the_grammar_or_lacks_a_number_is_not_routed(
    message: str,
) -> None:
    assert complex_plane_text(message) is None
    assert plan_route(message) is None


def test_the_route_is_what_the_reader_reads() -> None:
    for message in (MULTI, ONE_LINE):
        route = complex_plane_text(message)
        assert route is not None and route.tool == "complex_plane"
        assert route.reason == "complex_plane_text" and route.answers == {"ok", "unsupported"}
        assert route.arguments == _call(message)
        assert plan_route(message) is not None


def test_the_rule_has_a_reason_the_tracer_knows() -> None:
    assert complex_plane_text in RULES
    assert "complex_plane_text" in {r.value for r in RouteReason}


# ------------------------------------------------ the real tool runs on what the reader produced


@pytest.mark.parametrize(
    ("message", "action"),
    [
        (MULTI, "integrate"),
        (ONE_LINE, "integrate"),
        ("f = 1/(z^2+1); window -3..3, -3..3", "picture"),
        ("f = 1/(z^2+1); window -3..3, -3..3; levels; resolution 64", "picture"),
        ("f = 1/(z^2+1); residue at i terms 3", "residue"),
        ("f = 1/(z^2+1); contour |z - i| = 1; winding", "contour"),
        ("f = log(z); cut log 2*pi; window -3..3, -3..3", "picture"),
        ("f = 1/(z^2+a); a = 2; residue at i*sqrt(2)", "residue"),
    ],
)
def test_the_tool_runs_ok_on_the_arguments_of_each_example(
    ctx: ToolContext, message: str, action: str
) -> None:
    route = complex_plane_text(message)
    if route is None:  # `i*sqrt(2)` is not in the grammar's number reader: the model plans
        assert "sqrt" in message
        return
    assert route.arguments["action"] == action
    out = execute("complex_plane", route.arguments, ctx)
    assert out.status == "ok", out.for_model


@pytest.mark.parametrize("message", [MULTI, ONE_LINE, "f = 1/(z^2+1)\nresidue at i terms 3"])
def test_nothing_is_labelled_assumed_when_every_value_is_in_the_message(
    ctx: ToolContext, message: str
) -> None:
    route = complex_plane_text(message)
    assert route is not None
    with_message = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[message])
    out = execute("complex_plane", route.arguments, with_message)
    assert out.status == "ok", out.for_model
    provenance = out.card.data["provenance"]
    assert provenance == {"who": "user", "values": [], "label": None}, provenance
    assert "assumed by the assistant" not in out.for_model


def test_a_window_with_decimals_and_a_shifted_centre_are_still_the_users(ctx: ToolContext) -> None:
    message = "f = 1/(z^2+1); window -2.5..2.5, -1.5..3.5; contour |z + 2i| = 1.5; winding"
    route = complex_plane_text(message)
    assert route is not None
    out = execute(
        "complex_plane",
        {**route.arguments, "window": {"re": ["-2.5", "2.5"], "im": ["-1.5", "3.5"]}},
        ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[message]),
    )
    assert out.card.data["provenance"]["who"] == "user", out.card.data["provenance"]


# --------------------------------------------------------------------------- through the loop


def run(
    llm: ReplayLLM, ctx: ToolContext, message: str, routing: bool = True
) -> list[dict[str, Any]]:
    async def go() -> list[dict[str, Any]]:
        return [
            e
            async for e in run_agent(
                llm,
                [{"role": "user", "content": message}],
                ctx,
                AgentLimits(retry_delay_seconds=0),
                info=TurnInfo(routing=routing),
            )
        ]

    return asyncio.run(go())


def test_the_card_comes_first_then_the_model_explains(ctx: ToolContext) -> None:
    llm = ReplayLLM([say("The pole at $i$ lies inside the circle, so the integral is $\\pi$.")])
    events = run(llm, ctx, MULTI)
    names = [e["event"] for e in events]
    assert "card" in names and "message" in names
    assert names.index("card") < names.index("message")
    card = next(e["data"] for e in events if e["event"] == "card")
    assert card["type"] == "complex_plane"
    assert card["data"]["provenance"]["who"] == "user"
    message = next(e["data"] for e in events if e["event"] == "message")
    (step,) = message["trace"]
    assert step["name"] == "complex_plane" and step["routed"] is True and step["status"] == "ok"
    assert message["debug"]["routing"]["reason"] == "complex_plane_text"
    assert len(message["debug"]["llm_calls"]) == 1  # the model only writes the answer
    kinds = [b["kind"] for b in message["blocks"]]
    assert kinds == ["card", "text"]  # the card is stored before the reply that explains it
    assert "integral" in str(message["blocks"])
    assert "VALUE" in llm.seen[0][-1]["content"]  # it was given the engine's own result


def test_a_grammar_message_with_prose_is_left_to_the_model(ctx: ToolContext) -> None:
    llm = ReplayLLM([say("Which radius would you like?")])
    events = run(llm, ctx, "Integrate f = 1/(z^2+1) on |z - i| = 1 please")
    message = next(e["data"] for e in events if e["event"] == "message")
    assert message["trace"] == [] and message["debug"]["routing"] == {}


def test_routing_off_leaves_the_grammar_to_the_model(ctx: ToolContext) -> None:
    llm = ReplayLLM([say("I would look at that.")])
    events = run(llm, ctx, MULTI, routing=False)
    message = next(e["data"] for e in events if e["event"] == "message")
    assert message["trace"] == []
