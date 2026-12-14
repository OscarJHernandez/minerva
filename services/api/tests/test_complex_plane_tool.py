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


def test_a_value_is_evaluated_numerically_with_no_number_and_no_handle(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {"action": "value", "expression": "zeta(z)", "point": "2"},
        with_messages(ctx, "what is zeta at 2?"),
    )
    assert out.status == "ok", out.for_model
    assert out.card.data["result"]["value_re"] == pytest.approx(1.6449340668482264, rel=1e-13)
    assert "evaluated numerically" in out.for_model and "not a proof" in out.for_model
    assert out.card.data["result_latex"] is None
    assert out.known_latex == [] and out.quoted_latex == []
    assert out.evidence is not None and out.evidence.check == "numeric"
    # the number is never named: it has no equation row and no result id
    from minerva_api.agent import card_equations

    assert card_equations.result_formula("complex_plane", out.card.data) is None


def test_the_model_is_told_the_point_with_every_digit_it_sent(ctx: ToolContext) -> None:
    """Live QA: a 20-digit point came back to the model as `f(0.5+14.1347i)`."""
    digits = "14.134725141734693790"
    for point in (f"0.5+{digits}*I", ["0.5", digits]):
        out = execute(
            "complex_plane",
            {"action": "value", "expression": "zeta(z)", "point": point},
            with_messages(ctx, f"value at 0.5+{digits}i"),
        )
        assert out.status == "ok", out.for_model
        assert f"f(0.5+{digits}i) evaluated numerically" in out.for_model


def test_the_model_is_told_an_integral_to_twelve_digits(ctx: ToolContext) -> None:
    """Live QA: the model was told -5.89079i and derived zeta'(2) = -0.93754835 (true -0.93754825...)."""
    out = execute(
        "complex_plane",
        {
            "action": "integrate",
            "expression": "zeta(z)/(z-2)^2",
            "contour": {"kind": "circle", "center": "2", "radius": "0.5"},
        },
        with_messages(ctx, "integrate zeta(z)/(z-2)^2 around |z-2| = 0.5"),
    )
    assert out.status == "ok", out.for_model
    told = re.search(r"integral by quadrature: 0-(\d\.\d+)i", out.for_model)
    assert told is not None, out.for_model
    assert len(told.group(1).replace(".", "")) == 12
    zeta_prime_2 = -0.93754825431584375
    assert -float(told.group(1)) / (2 * 3.141592653589793) == pytest.approx(zeta_prime_2, rel=1e-11)
    assert "5.89079i" not in out.for_model  # wrong twin: the old 6-digit text


def test_other_tools_refuse_zeta_instead_of_reading_a_product(ctx: ToolContext) -> None:
    """Live QA: differentiate answered "zeta" for \\zeta(z) (the letter times z); now a refusal that names the tool."""
    out = execute("differentiate", {"latex": "\\zeta(z)", "variables": [{"name": "z"}]}, ctx)
    assert out.status != "ok"
    assert "special_function_not_read_here" in out.for_model
    assert "complex_plane" in out.for_model


def test_a_value_at_a_pole_is_a_refusal_with_a_reason_never_a_number(ctx: ToolContext) -> None:
    out = execute("complex_plane", {"action": "value", "expression": "zeta(z)", "point": "1"}, ctx)
    assert out.status != "ok"
    assert out.card.data["result"].get("value_re") is None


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


def _circle(center: Any, radius: str) -> dict[str, Any]:
    return {"action": "contour", "contour": {"kind": "circle", "center": center, "radius": radius}}


def _assumed(out: Any) -> list[str]:
    return list(out.card.data["provenance"]["values"])


@pytest.mark.parametrize(
    ("said", "center"),
    [
        ("Draw a circle centred at 2+2i with radius 1.", "2+2*I"),
        ("Draw a circle centred at 2 + 2*I with radius 1.", "2+2i"),
        ("Draw a circle centred at $2+2i$ with radius 1.", "(2)+(2)*I"),
        ("Draw a circle centred at -i with radius 1.", "-I"),
        ("Draw a circle centred at -I with radius 1.", "-i"),
    ],
)
def test_a_number_written_in_another_spelling_is_still_the_users(
    ctx: ToolContext, said: str, center: str
) -> None:
    out = execute("complex_plane", _circle(center, "1"), with_messages(ctx, said))
    assert out.card.data["provenance"]["who"] == "user", _assumed(out)
    assert ASSUMED_LABEL not in out.for_model


@pytest.mark.parametrize(
    ("said", "center"),
    [("the contour |z-i|=1", "I"), ("the contour $|z|=1$", "0"), ("|z + 2i| < 1", "-2*I")],
)
def test_the_centre_and_radius_of_a_modulus_equation_are_the_users(
    ctx: ToolContext, said: str, center: str
) -> None:
    out = execute("complex_plane", _circle(center, "1"), with_messages(ctx, said))
    assert out.card.data["provenance"]["who"] == "user", _assumed(out)


def test_a_number_the_user_never_gave_is_still_labelled_as_assumed(ctx: ToolContext) -> None:
    said = "Draw a circle centred at 2+2i with radius 1."
    out = execute("complex_plane", _circle("3+3*I", "1"), with_messages(ctx, said))
    assert out.card.data["provenance"]["who"] == "assistant"
    assert _assumed(out) == ["3+3*I"] and ASSUMED_LABEL in out.for_model
    out = execute("complex_plane", _circle("I", "2"), with_messages(ctx, "the contour |z-i|=1"))
    assert _assumed(out) == ["2"]
    out = execute("complex_plane", _circle("-I", "1"), with_messages(ctx, "the contour |z-i|=1"))
    assert _assumed(out) == ["-I"]  # the sign matters: |z+i| is another circle
    # a pronoun is not the unit
    out = execute(
        "complex_plane", _circle("I", "1"), with_messages(ctx, "I want a circle of radius 1")
    )
    assert _assumed(out) == ["I"]


# ---------------------------------------------------------------------------------- what the card keeps


def test_the_stored_request_holds_numbers_not_text(ctx: ToolContext) -> None:
    out = execute("complex_plane", PICTURE, ctx)
    request = out.card.data["request"]
    assert request["window"] == {"re": [-3, 3], "im": [-3, 3]}
    out = execute(
        "complex_plane",
        {**INTEGRAL, "contour": {"kind": "circle", "center": ["0", "1"], "radius": "1.5"}},
        ctx,
    )
    assert out.card.data["request"]["contour"]["radius"] == 1.5
    assert out.card.data["request"]["contour"]["center"] == [0, 1]
    # a value that is not a plain number stays the user's text
    out = execute("complex_plane", {**PICTURE, "parameters": {"a": "2"}}, ctx)
    assert out.card.data["request"]["parameters"] == {"a": "2"}


# ---------------------------------------------------------------------------------- verified values and the model's text


def test_a_verified_residue_and_its_laurent_coefficients_are_trusted(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {"action": "residue", "expression": "exp(z)/z**3", "point": "0", "laurent_order": 3},
        ctx,
    )
    assert out.status == "ok"
    assert r"\frac{1}{2}" in out.known_latex
    assert "c_{-3} = 1" in out.known_latex and r"c_{-1} = \frac{1}{2}" in out.known_latex
    assert "1" not in out.known_latex  # a bare integer would mark every `$1$` as verified
    assert out.places == {"variable": "z", "points": [[0.0, 0.0]], "circles": []}


def test_a_refused_or_estimated_call_trusts_nothing_and_names_no_place(ctx: ToolContext) -> None:
    bad = execute(
        "complex_plane",
        {**INTEGRAL, "contour": {"kind": "circle", "center": "0", "radius": "1"}},
        ctx,
    )
    assert bad.status != "ok" and bad.known_latex == [] and bad.places is None


def test_the_value_of_a_contour_integral_already_has_its_two_pi_i(ctx: ToolContext) -> None:
    args = {
        "action": "integrate",
        "expression": "z**(-1/2)/(1+z)",
        "branch_cuts": {"pow": "2*pi"},
        "contour": {
            "kind": "keyhole",
            "radius": "3",
            "eps": "0.1",
            "cut_angle": "0",
            "gap": "0.01",
        },
    }
    out = execute("complex_plane", args, ctx)
    assert out.status == "ok", out.for_model
    line = next(ln for ln in out.for_model.splitlines() if ln.startswith("VALUE:"))
    assert r"IS 2 \pi." in line and "already included" in line
    assert "do not multiply it by 2 pi i" in line


def test_the_places_of_a_verified_call_reach_the_claim_check(ctx: ToolContext) -> None:
    from minerva_api.agent.loop import place_evidence

    out = execute(
        "complex_plane",
        {"action": "contour", "contour": {"kind": "circle", "center": "0", "radius": "1"}},
        ctx,
    )
    assert out.places is not None and out.places["circles"] == [[0.0, 0.0, 1.0]]
    # a stored row carries it to the next turn; a failed or absent record contributes nothing
    prior = [{"places": out.places, "status": "ok", "result_id": "r1"}, {"status": "ok"}]
    found = place_evidence([], prior)
    assert [p.source for p in found] == ["r1"]
    assert place_evidence([], [{"places": out.places, "status": "not_verified"}]) == []
    checks = ctx.engine.check_claims([r"\left|z\right| = 1"], relations=["z = 0"], places=found)
    assert [c.status for c in checks] == ["unverified"]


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


def test_a_centre_is_one_value_and_two_pi_written_with_the_symbol_is_the_users(
    ctx: ToolContext,
) -> None:
    # the centre i of |z - i| = 1 is compared as i, never as its parts 0 and 1
    out = execute(
        "complex_plane", _circle(["0", "1"], "1"), with_messages(ctx, "the contour |z-i|=1")
    )
    assert out.card.data["provenance"]["who"] == "user"
    out = execute(
        "complex_plane", _circle(["0", "2"], "1"), with_messages(ctx, "the contour |z-i|=1")
    )
    assert out.card.data["provenance"]["who"] == "assistant"
    said = "take arg z in (0, 2π), i.e. $\\arg z \\in (0, 2\\pi)$"
    out = execute(
        "complex_plane",
        {**PICTURE, "branch_cuts": {"pow": "2*pi"}},
        with_messages(ctx, said + " on [-3,3]x[-3,3]"),
    )
    assert "2*pi" not in _assumed(out)


def test_a_centre_sent_as_one_number_is_stored_as_a_pair(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        {**INTEGRAL, "contour": {"kind": "circle", "center": 0, "radius": 1}},
        ctx,
    )
    assert out.card.data["request"]["contour"]["center"] == [0, 0]


def test_an_integral_on_a_window_draws_that_window_beside_it(ctx: ToolContext) -> None:
    said = "f = 1/(z^2+1); window -3..3, -3..3; contour |z - i| = 1; integrate"
    args = {**INTEGRAL, "window": {"re": ["-3", "3"], "im": ["-3", "3"]}, "resolution": 64}
    out = execute("complex_plane", args, with_messages(ctx, said))
    assert out.status == "ok", out.for_model
    drawn = out.card.data["picture"]
    assert drawn["action"] == "picture" and drawn["grid"]["re"] == [-3, 3]
    # the answer is the integral's own, unchanged, and the picture is not evidence
    assert out.card.data["result"]["action"] == "integrate" and out.known_latex == [r"\pi"]
    assert "domain colouring of f on the user's window" in out.for_model
    # no window: nothing is drawn beside it
    assert "picture" not in execute("complex_plane", INTEGRAL, with_messages(ctx, said)).card.data


def test_a_direction_nobody_named_is_said_on_the_card(ctx: ToolContext) -> None:
    said = "Integrate 1/(z^2+1) on the circle with centre I and radius 1."
    out = execute("complex_plane", INTEGRAL, with_messages(ctx, said))
    assert out.card.data["orientation_default"] == "ccw"
    assert "anticlockwise, the default" in out.for_model
    cw = {**INTEGRAL, "contour": {**INTEGRAL["contour"], "orientation": "cw"}}
    out = execute("complex_plane", cw, with_messages(ctx, said))
    assert out.card.data["orientation_default"] == "cw"
    assert "clockwise, chosen by the assistant" in out.for_model
    for named in (
        said + " Go anticlockwise.",
        said + " counter-clockwise",
        "contour |z - i| = 1 cw",
    ):
        out = execute("complex_plane", INTEGRAL, with_messages(ctx, named))
        assert "orientation_default" not in out.card.data, named
    # a polygon's direction is its corners' order: nothing to say
    poly = {
        **INTEGRAL,
        "contour": {
            "kind": "polygon",
            "points": [["2", "0"], ["0", "2"], ["-2", "0"]],
            "closed": True,
        },
    }
    assert (
        "orientation_default"
        not in execute("complex_plane", poly, with_messages(ctx, said)).card.data
    )


def test_the_keyhole_gap_and_the_indent_eps_are_described_for_the_model() -> None:
    from minerva_api.agent.complex_tools import ComplexPlaneArgs

    text = str(ComplexPlaneArgs.model_json_schema())
    assert "distance of EACH straight segment from the cut" in text
    assert "no top-level eps" in text


@pytest.mark.parametrize(
    "text",
    [
        "plot the Riemann zeta function ζ(s) over the window \u221220 ≤ Re(s) ≤ 20, \u22125 ≤ Im(s) ≤ 30",
        r"Draw $\zeta(s)$ near the critical line",
        "where are the non-trivial zeros of the zeta function?",
        "the polylog Li_2 on the unit disk",
    ],
)
def test_zeta_words_load_the_complex_group(text: str) -> None:
    """Live QA: a prose request for a zeta picture never loaded `complex_plane`, so the model said it could not plot."""
    from minerva_api.agent.toolsets import groups_in_text

    assert "complex" in groups_in_text(text)


def test_a_damping_ratio_called_zeta_does_not_load_it() -> None:
    from minerva_api.agent.toolsets import groups_in_text

    assert "complex" not in groups_in_text("a damped oscillator with damping ratio zeta = 0.3")


def test_a_bad_value_shows_the_user_the_field_not_the_schema(ctx: ToolContext) -> None:
    """Live QA: `side: "upper"` showed the whole tool schema on the "Could not run" card."""
    out = execute(
        "complex_plane",
        {
            "expression": "1/z",
            "action": "integrate",
            "contour": {"kind": "semicircle", "center": "0", "radius": "1", "side": "upper"},
        },
        ctx,
    )
    assert out.arguments_valid is False
    shown = out.card.data["message"]
    assert "contour.side" in shown and "over" in shown
    assert "It must be" not in shown and "orientation" not in shown and len(shown) < 300
    assert "It must be" in out.for_model  # the model still gets the shape to fix its call
