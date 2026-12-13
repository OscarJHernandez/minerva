"""The `plot` tool (issue #235, part 2): schema, results, refusals, provenance, a chat turn and the direct route.

A plot shows samples: no formula of it is ever verified or quoted, the window and every number are the user's,
a refusal carries its reason and the question the model must ask, and the card's range form posts through a
route that never involves the model and never reaches another user's conversation.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.plot_tools import ASSUMED_LABEL, DELEGATED_LABEL, NOT_A_PROOF
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .conftest import build_app, register
from .test_chat import cards_of, chat_client, sse  # noqa: F401

SIN: dict[str, Any] = {
    "curves": [{"expression": "sin(x)", "variable": "x"}],
    "window": {"lower": "0", "upper": "6"},
}
NORMAL: dict[str, Any] = {"curves": [{"family": "normal", "parameters": {"mu": "0", "sigma": "1"}}]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def with_messages(ctx: ToolContext, *messages: str) -> ToolContext:
    return ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=list(messages))


# ---------------------------------------------------------------------------------- schema


def test_the_window_and_the_numbers_have_no_default() -> None:
    schema = TOOLS["plot"].schema()["function"]["parameters"]
    assert "required" not in schema  # curves or one contour: checked by the arguments' validator
    assert schema["properties"]["window"]["default"] is None
    assert schema["properties"]["curves"]["maxItems"] == 4
    assert "ask" in schema["properties"]["window"]["description"]
    curve = schema["$defs"]["PlotCurveArgs"]["properties"]
    assert (
        "USER" in curve["parameters"]["description"]
        and "Never invent" in curve["parameters"]["description"]
    )
    assert "source" not in curve  # the model cannot call a picture a verified result


def test_it_has_its_own_group_and_is_not_core_and_has_no_handle() -> None:
    assert GROUP_TOOLS["plot"] == ("plot",)
    for phrase in ("plot sin(x)", "graph it", "sketch the curve", "draw the density of a normal"):
        assert re.search(GROUP_KEYWORDS["plot"], phrase), phrase
    assert "plot" not in REFERENCEABLE_TOOLS


# ---------------------------------------------------------------------------------- results


def test_a_function_is_drawn_and_nothing_is_a_formula(ctx: ToolContext) -> None:
    out = execute("plot", SIN, ctx)
    assert out.status == "ok" and out.card.type == "plot"
    assert out.known_latex == [] and out.quoted_latex == []
    assert out.evidence is not None and out.evidence.check == "none"
    # a picture of samples: never "verified", never counted as an accepted result
    assert out.evidence.reason == "sampled" and out.evidence.accepted is False
    (curve,) = out.card.data["result"]["curves"]
    assert curve["kind"] == "function" and curve["segments"] and curve["lower"] == 0.0
    assert NOT_A_PROOF in out.for_model and "curve 1: function of x on [0, 6]" in out.for_model
    assert "verified" not in out.for_model.replace("no formula of a plot is verified", "")
    assert out.card.data["provenance"]["who"] == "user"


def test_a_pole_is_named_with_its_reason(ctx: ToolContext) -> None:
    out = execute(
        "plot",
        {
            "curves": [{"expression": "1/x", "variable": "x"}],
            "window": {"lower": "-1", "upper": "1"},
        },
        ctx,
    )
    assert out.status == "ok"
    assert "(pole)" in out.for_model
    assert out.known_latex == [] and out.quoted_latex == []


def test_a_density_with_an_engine_window_reports_the_tail(ctx: ToolContext) -> None:
    out = execute("plot", NORMAL, ctx)
    assert out.status == "ok"
    (curve,) = out.card.data["result"]["curves"]
    assert curve["kind"] == "density" and curve["window_chosen_by_engine"] is True
    assert curve["tail_mass"] is not None
    assert "window chosen by Minerva, not by the user; probability outside it:" in out.for_model
    assert out.known_latex == [] and out.quoted_latex == []


def test_numbers_where_the_schema_wants_text_are_the_same_thing(ctx: ToolContext) -> None:
    out = execute(
        "plot",
        {
            "curves": [{"family": "normal", "parameters": {"mu": 0, "sigma": 1}}],
            "window": {"lower": -3, "upper": 3},
        },
        ctx,
    )
    assert out.status == "ok"
    assert out.card.data["request"]["window"] == {"lower": "-3", "upper": "3"}


# ---------------------------------------------------------------------------------- refusals


def test_a_missing_window_makes_the_text_tell_the_model_to_ask(ctx: ToolContext) -> None:
    out = execute("plot", {"curves": SIN["curves"]}, ctx)
    assert out.status != "ok" and out.card.type == "plot"
    assert "reason=window_missing" in out.for_model
    assert (
        "Ask the user for the lower and upper end of the window; do not choose one" in out.for_model
    )
    assert out.known_latex == [] and out.quoted_latex == []
    assert out.card.data["result"]["curves"] == []


def test_a_symbol_without_a_number_is_a_question_not_a_default(ctx: ToolContext) -> None:
    out = execute(
        "plot",
        {
            "curves": [{"expression": "a*x", "variable": "x"}],
            "window": {"lower": "0", "upper": "1"},
        },
        ctx,
    )
    assert out.status != "ok" and "reason=not_numeric" in out.for_model
    assert "Ask the user for the value" in out.for_model
    assert out.known_latex == [] and out.quoted_latex == []


def test_a_missing_parameter_and_an_unknown_family_are_refused_with_reasons(
    ctx: ToolContext,
) -> None:
    missing = execute("plot", {"curves": [{"family": "normal", "parameters": {"mu": "0"}}]}, ctx)
    assert missing.status != "ok" and "reason=parameter_missing" in missing.for_model
    unknown = execute("plot", {"curves": [{"family": "zipf7", "parameters": {"s": "2"}}]}, ctx)
    assert unknown.status != "ok" and "reason=unsupported_family" in unknown.for_model
    assert "No picture is made" in unknown.for_model


def test_too_many_curves_are_refused_before_any_work(ctx: ToolContext) -> None:
    curves = [{"expression": "x", "variable": "x"}] * 5
    out = execute("plot", {"curves": curves, **{"window": SIN["window"]}}, ctx)
    assert out.status == "error" and out.arguments_valid is False


def test_a_declared_matrix_is_never_sampled_as_a_number(ctx: ToolContext) -> None:
    declared = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    out = execute(
        "plot",
        {"curves": [{"expression": "A**2", "variable": "A"}], "window": SIN["window"]},
        declared,
    )
    assert out.status != "ok" and "declared as a matrix" in out.for_model
    assert out.known_latex == []


# ---------------------------------------------------------------------------------- provenance


def test_a_window_the_user_never_wrote_is_labelled_as_assumed(ctx: ToolContext) -> None:
    out = execute("plot", SIN, with_messages(ctx, "Plot sin(x) for me."))
    assert out.card.data["provenance"]["who"] == "assistant"
    assert set(out.card.data["provenance"]["values"]) == {"0", "6"}
    assert ASSUMED_LABEL in out.for_model


def test_a_window_the_user_wrote_is_theirs(ctx: ToolContext) -> None:
    out = execute("plot", SIN, with_messages(ctx, "Plot sin(x) from 0 to 6."))
    assert out.card.data["provenance"]["who"] == "user"
    assert ASSUMED_LABEL not in out.for_model


def test_a_hand_over_in_words_is_labelled_as_chosen_by_the_assistant(ctx: ToolContext) -> None:
    out = execute("plot", SIN, with_messages(ctx, "Plot sin(x); you choose the window."))
    assert out.card.data["provenance"]["who"] == "assistant_delegated"
    assert DELEGATED_LABEL in out.for_model


# ---------------------------------------------------------------------------------- contours

CONTOUR: dict[str, Any] = {
    "contour": {
        "mean": ["0", "0"],
        "covariance": [["2", "1"], ["1", "2"]],
        "probabilities": ["0.5", "0.9"],
    }
}


def test_contours_are_drawn_with_their_levels_and_axes_and_nothing_is_a_formula(
    ctx: ToolContext,
) -> None:
    out = execute("plot", CONTOUR, ctx)
    assert out.status == "ok", out.for_model
    assert "contours=2" in out.for_model and "contour p=0.5" in out.for_model
    assert "the contours are checked against the exact ellipse" in out.for_model
    assert out.known_latex == [] and out.quoted_latex == [] and NOT_A_PROOF in out.for_model
    result = out.card.data["result"]
    assert len(result["contours"]) == 2 and result["contour_view"]["grid"]["x"]
    assert out.card.data["request"]["contour"]["probabilities"] == ["0.5", "0.9"]


def test_the_probabilities_have_no_default_and_the_model_is_told_to_ask(ctx: ToolContext) -> None:
    schema = TOOLS["plot"].schema()["function"]["parameters"]
    contour = schema["$defs"]["PlotContourArgs"]["properties"]
    assert (
        "No default" in contour["probabilities"]["description"]
        and "ask" in contour["probabilities"]["description"]
    )
    none = {"contour": {**CONTOUR["contour"], "probabilities": []}}
    out = execute("plot", none, ctx)
    assert out.status != "ok" and "reason=probability_missing" in out.for_model
    assert "do not choose them" in out.for_model


def test_numbers_sent_as_numbers_are_read_as_text(ctx: ToolContext) -> None:
    sent = {"contour": {"mean": [0, 1], "covariance": [[2, 1], [1, 2]], "probabilities": [0.5]}}
    assert execute("plot", sent, ctx).status == "ok"


def test_a_bad_covariance_is_refused_with_the_question(ctx: ToolContext) -> None:
    bad = {"contour": {**CONTOUR["contour"], "covariance": [["1", "2"], ["2", "1"]]}}
    out = execute("plot", bad, ctx)
    assert "reason=not_positive_definite" in out.for_model and "No picture is made" in out.for_model


def test_curves_and_a_contour_together_are_refused_as_arguments(ctx: ToolContext) -> None:
    out = execute("plot", {**SIN, **CONTOUR}, ctx)
    assert out.status == "error" and out.arguments_valid is False
    assert execute("plot", {}, ctx).arguments_valid is False


def test_a_contour_number_no_user_message_wrote_is_labelled_as_assumed(ctx: ToolContext) -> None:
    said = "Draw contours of a bivariate normal with mean 0, 0 and covariance 2, 1, 1, 2."
    out = execute("plot", CONTOUR, with_messages(ctx, said))
    # the user named a mean and a covariance but no probability: 0.5 and 0.9 are the assistant's
    assert out.card.data["provenance"]["who"] == "assistant"
    assert set(out.card.data["provenance"]["values"]) == {"0.5", "0.9"}
    assert ASSUMED_LABEL in out.for_model
    wrote = execute("plot", CONTOUR, with_messages(ctx, said + " Enclose 0.5 and 0.9."))
    assert wrote.card.data["provenance"]["who"] == "user"
    different = {"contour": {**CONTOUR["contour"], "mean": ["3", "0"]}}
    other = execute("plot", different, with_messages(ctx, said + " Enclose 0.5 and 0.9."))
    assert set(other.card.data["provenance"]["values"]) == {"3"}


def test_contour_keywords_load_the_plot_group() -> None:
    assert re.search(GROUP_KEYWORDS["plot"], "draw the contours of this normal")


# ---------------------------------------------------------------------------------- a chat and the direct route


def test_the_scripted_model_plots_sin_on_the_users_window(
    chat_client: tuple[TestClient, str],  # noqa: F811
) -> None:
    client, cid = chat_client
    message = next(d for e, d in sse(client, cid, "Plot sin(x) from 0 to 6.") if e == "message")
    (card,) = cards_of(message)
    assert card["type"] == "plot" and card["data"]["result"]["status"] == "ok"
    assert card["data"]["request"]["window"] == {"lower": "0", "upper": "6"}
    assert card["data"]["provenance"]["who"] == "user"
    assert message["trace"][0]["verified_latex"] == [] and message["trace"][0]["quoted"] == {}
    assert card.get("numbers", {}) == {}  # a picture is not numbered


def test_the_scripted_model_asks_for_the_window_instead_of_choosing_one(
    chat_client: tuple[TestClient, str],  # noqa: F811
) -> None:
    client, cid = chat_client
    message = next(d for e, d in sse(client, cid, "Plot sin(x) please.") if e == "message")
    assert cards_of(message) == []


def test_the_card_form_posts_a_new_window_without_the_model() -> None:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as client:
        register(client)
        cid = client.post("/v1/chat/conversations", json={}).json()["id"]
        r = client.post(f"/v1/chat/conversations/{cid}/tools/plot", json=SIN)
        assert r.status_code == 201
        (card,) = cards_of(r.json()["content"])
        assert card["type"] == "plot" and card["data"]["result"]["status"] == "ok"
        assert r.json()["content"]["debug"]["mode"] == "direct"
        # a statistics card's family and numbers
        r = client.post(f"/v1/chat/conversations/{cid}/tools/plot", json=NORMAL)
        (card,) = cards_of(r.json()["content"])
        assert card["data"]["result"]["curves"][0]["kind"] == "density"
        # a refusal is a stored card, not a server error
        r = client.post(f"/v1/chat/conversations/{cid}/tools/plot", json={"curves": SIN["curves"]})
        assert r.status_code == 201
        (card,) = cards_of(r.json()["content"])
        assert card["data"]["result"]["reason"] == "window_missing"
        assert client.post(f"/v1/chat/conversations/{cid}/tools/plot", json={}).status_code == 422


def test_another_users_conversation_is_not_found() -> None:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        assert b.post(f"/v1/chat/conversations/{cid}/tools/plot", json=SIN).status_code == 404


def test_the_evaluation_window_check_reads_numbers_and_numeric_text_alike() -> None:
    from minerva_api.agent.evaluation.cases import ArgCheck

    check = ArgCheck(equals={"window": {"lower": "0", "upper": "6"}})
    assert check.holds({"window": {"lower": 0, "upper": 6}})
    assert check.holds({"window": {"lower": "0", "upper": "6.0"}})
    assert not check.holds({"window": {"lower": "0", "upper": "7"}})
    assert not check.holds({"window": {"lower": "-10", "upper": "10"}})
    assert not ArgCheck(equals={"x": "abc"}).holds({"x": "abd"})


def test_several_plots_in_one_turn_do_not_stop_it_as_repeated_calls(ctx: ToolContext) -> None:
    """Review finding: a plot is never an accepted result, so the loop counted every one as unproductive."""
    import asyncio

    from minerva_api.agent.loop import AgentLimits, run_agent
    from minerva_api.agent.replay import ReplayLLM, call, say

    replies = [
        call(
            "plot",
            {
                "curves": [{"expression": f, "variable": "x"}],
                "window": {"lower": "0", "upper": "1"},
            },
        )
        for f in ("sin(x)", "cos(x)", "x**2", "x**3")
    ]
    messages = [{"role": "user", "content": "plot sin(x), cos(x), x^2 and x^3 from 0 to 1"}]

    async def go() -> list[dict]:  # type: ignore[type-arg]
        llm = ReplayLLM([*replies, say("Done.")])
        return [e async for e in run_agent(llm, messages, ctx, AgentLimits(retry_delay_seconds=0))]

    message = next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")
    assert [t["status"] for t in message["trace"]] == ["ok"] * 4
    assert message["stop_reason"] == "completed"


@pytest.mark.parametrize(
    ("message", "window", "expression", "assumed"),
    [
        ("Plot sin(x) over one period", ("-pi", "pi"), "sin(x)", ["-pi", "pi"]),
        ("Plot sin(x)", ("-1e1", "1e1"), "sin(x)", ["-1e1", "1e1"]),
        ("Plot sin(a x)", ("0", "1"), "sin(3*x)", ["0", "1", "3 (in sin(3*x))"]),
        ("Plot sin(x) from -pi to pi", ("-pi", "pi"), "sin(x)", []),
        ("Plot x^2 + 3x from 0 to 2", ("0", "2"), "x^2 + 3*x", []),
    ],
)
def test_a_value_no_user_message_wrote_is_labelled_whatever_its_form(
    ctx: ToolContext, message: str, window: tuple[str, str], expression: str, assumed: list[str]
) -> None:
    """Review finding: pi, 1e1 and a number put into the expression were never labelled."""
    from minerva_api.agent.plot_tools import PlotArgs, provenance

    args = PlotArgs(
        curves=[{"expression": expression, "variable": "x"}],
        window={"lower": window[0], "upper": window[1]},
    )
    context = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[message])
    who, values = provenance(args, context)
    assert values == assumed and who == ("assistant" if assumed else "user")


def test_an_overlay_is_a_follow_up_turn_that_keeps_the_first_curve_and_the_users_numbers(
    ctx: ToolContext,
) -> None:
    """Issue #235, "Overlay the density with standard deviation 1": the second call lists both curves, and both
    parameters are the user's own words from two different messages (nothing is labelled as assumed)."""
    import asyncio

    from minerva_api.agent.loop import AgentLimits, run_agent
    from minerva_api.agent.replay import ReplayLLM, call, say

    first = "Plot the Normal density with mean 0 and standard deviation 2."
    second = "Overlay the density with standard deviation 1."
    both = [
        {"family": "normal", "parameters": {"mu": "0", "sigma": "2"}},
        {"family": "normal", "parameters": {"mu": "0", "sigma": "1"}},
    ]
    messages = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Here is the density."},
        {"role": "user", "content": second},
    ]
    tool_ctx = with_messages(ctx, first, second)

    async def go() -> list[dict]:  # type: ignore[type-arg]
        llm = ReplayLLM([call("plot", {"curves": both}), say("Both densities are drawn.")])
        return [
            e async for e in run_agent(llm, messages, tool_ctx, AgentLimits(retry_delay_seconds=0))
        ]

    events = asyncio.run(go())
    message = next(e["data"] for e in events if e["event"] == "message")
    cards = [e["data"] for e in events if e["event"] == "card"]
    (card,) = [c for c in cards if c.get("type") == "plot"]
    result = card["data"]["result"]
    assert result["status"] == "ok" and len(result["curves"]) == 2
    assert [c["kind"] for c in result["curves"]] == ["density", "density"]
    assert card["data"]["provenance"]["who"] == "user"
    assert card.get("numbers", {}) == {}
    assert message["stop_reason"] == "completed"
