"""The `complex_plane` tool, its compute route and its direct chat route (issue #306).

A picture is samples (never accepted evidence, no formula); an integral is a value only when the engine's two routes
agree, and only an integral with exact residues has a result the equation numbering may name. The window, the
contour and every number are the user's, so a missing one is a question and a contour that touches a pole is refused.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.complex_tools import ASSUMED_LABEL, NOT_EVIDENCE
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .conftest import build_app, register
from .test_chat import cards_of

PICTURE: dict[str, Any] = {
    "action": "picture",
    "expression": "1/(z**2+1)",
    "window": {"re": ["-3", "3"], "im": ["-3", "3"]},
    "resolution": 64,
}
INTEGRAL: dict[str, Any] = {
    "action": "integrate",
    "expression": "1/(z**2+1)",
    "contour": {"kind": "circle", "center": "I", "radius": "1"},
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def with_messages(ctx: ToolContext, *messages: str) -> ToolContext:
    return ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=list(messages))


# ---------------------------------------------------------------------------------- schema and groups


def test_it_is_in_exactly_one_group_with_its_rule_block_and_has_no_handle() -> None:
    assert GROUP_TOOLS["complex"] == ("complex_plane",)
    assert [g for g, tools in GROUP_TOOLS.items() if "complex_plane" in tools] == ["complex"]
    for phrase in (
        "compute this contour integral",
        "what is the residue of tan z at pi/2",
        "draw the keyhole contour",
        "the winding number about the origin",
        "domain colouring of sin z",
        "where is the branch cut",
    ):
        assert re.search(GROUP_KEYWORDS["complex"], phrase, re.IGNORECASE), phrase
    assert "complex_plane" not in REFERENCEABLE_TOOLS


def test_the_window_and_the_contour_have_no_default() -> None:
    schema = TOOLS["complex_plane"].schema()["function"]["parameters"]
    props = schema["properties"]
    assert props["window"]["default"] is None and props["contour"]["default"] is None
    assert (
        "never" in props["window"]["description"].lower() or "ask" in props["window"]["description"]
    )
    assert (
        "ask" in props["contour"]["description"] and "never fill" in props["contour"]["description"]
    )
    assert "required" in schema and schema["required"] == ["action"]


# ---------------------------------------------------------------------------------- results


def test_a_picture_is_samples_never_accepted_and_has_no_formula(ctx: ToolContext) -> None:
    out = execute("complex_plane", PICTURE, ctx)
    assert out.status == "ok" and out.card.type == "complex_plane", out.for_model
    assert out.known_latex == [] and out.quoted_latex == []
    assert out.evidence is not None and out.evidence.check == "none"
    assert out.evidence.reason == "sampled" and out.evidence.accepted is False
    result = out.card.data["result"]
    assert result["grid"]["width"] == 64 and {p["kind"] for p in result["points"]} == {"pole"}
    assert NOT_EVIDENCE in out.for_model
    assert out.card.data["result_latex"] is None


def test_an_exact_integral_is_a_value_and_names_one_result(ctx: ToolContext) -> None:
    out = execute("complex_plane", INTEGRAL, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.data["result"]["evidence"] == "symbolic_residues"
    assert out.card.data["result_latex"] == r"\pi" and out.known_latex == [r"\pi"]
    assert out.evidence is not None and out.evidence.accepted is True
    assert "evidence: symbolic_residues; agree: True" in out.for_model


def test_an_estimate_is_not_a_result_a_number_may_name(ctx: ToolContext) -> None:
    args = {
        "action": "integrate",
        "expression": "exp(z)",
        "contour": {"kind": "polygon", "points": ["0", "1+I"], "closed": False},
    }
    out = execute("complex_plane", args, ctx)
    assert out.status == "ok" and out.card.data["result"]["evidence"] == "numerical_estimate"
    assert out.card.data["result_latex"] is None and out.known_latex == []


def test_a_residue_has_an_order_and_laurent_terms(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {"action": "residue", "expression": "exp(z)/z**3", "point": "0", "laurent_order": 3},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.card.data["result"]["order"] == 3
    assert out.card.data["result_latex"] is None  # a residue is not an integral value
    assert "c_-3 = 1" in out.for_model


def test_a_contour_alone_reports_winding_numbers(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {
            "action": "contour",
            "contour": {"kind": "circle", "center": "0", "radius": "2"},
            "winding_points": ["1", "3"],
        },
        ctx,
    )
    assert out.status == "ok"
    assert [w["n"] for w in out.card.data["result"]["winding"]] == [1, 0]
    assert out.evidence is not None and out.evidence.reason == "sampled"


def test_numbers_sent_as_numbers_are_the_same_thing_as_text(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {**INTEGRAL, "contour": {"kind": "circle", "center": "I", "radius": 1}},
        ctx,
    )
    assert out.status == "ok" and out.card.data["result_latex"] == r"\pi"


# ---------------------------------------------------------------------------------- refusals


def test_a_missing_window_is_a_question(ctx: ToolContext) -> None:
    out = execute("complex_plane", {"action": "picture", "expression": "z"}, ctx)
    assert out.status != "ok" and "reason=window_missing" in out.for_model
    assert "Ask the user for the real and imaginary range" in out.for_model
    assert out.known_latex == [] and out.card.data["result"]["grid"] is None


def test_a_missing_contour_is_a_question(ctx: ToolContext) -> None:
    out = execute("complex_plane", {"action": "integrate", "expression": "1/z"}, ctx)
    assert "reason=contour_missing" in out.for_model and "do not choose one" in out.for_model


def test_a_contour_through_a_pole_is_refused_and_not_moved(ctx: ToolContext) -> None:
    args = {**INTEGRAL, "contour": {"kind": "circle", "center": "0", "radius": "1"}}
    out = execute("complex_plane", args, ctx)
    assert out.status != "ok" and "reason=contour_through_pole" in out.for_model
    assert "do not move it yourself" in out.for_model
    assert out.card.data["result"]["quadrature"] is None and out.known_latex == []


def test_a_contour_across_a_cut_is_refused(ctx: ToolContext) -> None:
    args = {
        "action": "integrate",
        "expression": "sqrt(z)",
        "contour": {"kind": "circle", "center": "0", "radius": "1"},
    }
    out = execute("complex_plane", args, ctx)
    assert "reason=crosses_branch_cut" in out.for_model


def test_a_declared_matrix_is_never_treated_as_a_number(ctx: ToolContext) -> None:
    declared = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    out = execute("complex_plane", {**PICTURE, "expression": "A**2/(z-1)"}, declared)
    assert out.status != "ok" and "declared as a matrix" in out.for_model


def test_bad_arguments_are_refused_before_any_work(ctx: ToolContext) -> None:
    assert execute("complex_plane", {}, ctx).arguments_valid is False
    assert execute("complex_plane", {"action": "teleport"}, ctx).arguments_valid is False


# ---------------------------------------------------------------------------------- provenance


def test_a_window_the_user_never_wrote_is_labelled_as_assumed(ctx: ToolContext) -> None:
    out = execute("complex_plane", PICTURE, with_messages(ctx, "Draw 1/(z^2+1) for me."))
    assert out.card.data["provenance"]["who"] == "assistant"
    assert {"-3", "3"} <= set(out.card.data["provenance"]["values"])
    assert ASSUMED_LABEL in out.for_model


def test_numbers_the_user_wrote_are_theirs(ctx: ToolContext) -> None:
    said = "Integrate 1/(z^2+1) on the circle with centre I and radius 1."
    out = execute("complex_plane", INTEGRAL, with_messages(ctx, said))
    assert out.card.data["provenance"]["who"] == "user", out.card.data["provenance"]


# ---------------------------------------------------------------------------------- routes

ROUTE = "/v1/compute/complex-plane"


def test_the_compute_route_needs_a_login_and_serialises_cuts_as_from(client: TestClient) -> None:
    assert client.post(ROUTE, json=PICTURE).status_code == 401
    register(client)
    r = client.post(
        ROUTE,
        json={
            "action": "picture",
            "expression": "sqrt(z)",
            "window": {"re": ["-2", "2"], "im": ["-2", "2"]},
            "resolution": 48,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["cuts"] and "from" in body["cuts"][0]
    out = client.post(ROUTE, json=INTEGRAL).json()
    assert out["status"] == "ok" and out["result_latex"] == r"\pi"
    refused = client.post(ROUTE, json={"action": "integrate", "expression": "1/z"}).json()
    assert refused["reason"] == "contour_missing" and refused["quadrature"] is None


def test_the_card_posts_a_contour_without_the_model() -> None:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as client:
        register(client)
        cid = client.post("/v1/chat/conversations", json={}).json()["id"]
        r = client.post(f"/v1/chat/conversations/{cid}/tools/complex_plane", json=INTEGRAL)
        assert r.status_code == 201, r.text
        (card,) = cards_of(r.json()["content"])
        assert card["type"] == "complex_plane" and card["data"]["result"]["status"] == "ok"
        assert card["data"]["result"]["evidence"] == "symbolic_residues"
        assert r.json()["content"]["debug"]["mode"] == "direct"
        r = client.post(f"/v1/chat/conversations/{cid}/tools/complex_plane", json=PICTURE)
        (card,) = cards_of(r.json()["content"])
        assert card["data"]["result"]["grid"]["width"] == 64
        assert (
            client.post(f"/v1/chat/conversations/{cid}/tools/complex_plane", json={}).status_code
            == 422
        )


def test_another_users_conversation_is_not_found() -> None:
    app = build_app(llm_mode="scripted")
    with TestClient(app) as a, TestClient(app) as b:
        register(a, "a@example.com")
        register(b, "b@example.com")
        cid = a.post("/v1/chat/conversations", json={}).json()["id"]
        r = b.post(f"/v1/chat/conversations/{cid}/tools/complex_plane", json=INTEGRAL)
        assert r.status_code == 404
