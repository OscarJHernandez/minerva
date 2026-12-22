"""The `curve_motion` tool: schema, results as the model is shown them, refusals, wiring and numbering.

The engine builds and checks (`packages/engine/tests/test_curve_motion.py` holds the wrong twins); here: that the
curve, potential, metric and numbers are never the model's choice, that a time_integral stays a formulation, that
isochrony and comparison are worded as evidence on given inputs (never a proof, never "optimal"), and that only a
verified closed-form arc length is numbered (nothing is referenceable).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.card_equations import SINGLE_RESULT, result_formula
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_RULES, GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


INCLINE = {
    "coordinates": ["x", "y"],
    "parameter": "u",
    "curve": {"x": "u", "y": "-u"},
    "potential": "g*y",
    "start": "0",
    "end": "1",
    "values": {"g": 1},
    "format": "text",
}


def test_it_has_its_own_group_and_only_a_closed_form_is_numbered() -> None:
    assert GROUP_TOOLS["curves"] == ("curve_motion",)
    assert "curve_motion" not in CORE_TOOLS and group_of("curve_motion") == "curves"
    assert "curves" in GROUP_RULES and "curves" in GROUP_KEYWORDS
    assert "curve_motion" not in REFERENCEABLE_TOOLS and "curve_motion" in SINGLE_RESULT
    rule = " ".join(GROUP_RULES["curves"])
    for phrase in ("formulation", "never invent", "never call one optimal", "never a proof"):
        assert phrase in rule, phrase


@pytest.mark.parametrize(
    "text",
    [
        "Is the cycloid a tautochrone?",
        "How long does a bead take to slide down this wire?",
        "Compute the descent time along y = x^2",
        "Find the arc length of the curve",
        "Set up the travel time integral along the curve",
        "Is this curve isochronous?",
    ],
)
def test_the_keywords_load_the_group(text: str) -> None:
    assert "curves" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Differentiate $x^2$ with respect to x",
        "Show my slides",
        "What is the rate limit of the API?",
    ],
)
def test_ordinary_requests_do_not_load_it(text: str) -> None:
    assert "curves" not in groups_in_text(text)


def test_the_schema_leaves_the_curve_potential_metric_and_numbers_to_the_user() -> None:
    parameters = TOOLS["curve_motion"].schema()["function"]["parameters"]
    props = parameters["properties"]
    assert parameters["required"] == ["action", "coordinates"]
    for name in ("coordinates", "potential", "curve", "start", "end", "starts", "values", "curves"):
        assert "USER" in props[name]["description"].upper(), name
    assert "never" in props["potential"]["description"].lower()
    assert "never" in props["metric"]["description"].lower()
    assert "never propose" in props["curve"]["description"].lower()
    assert props["metric"]["anyOf"][1] == {"type": "null"}  # omitted unless the user gave one
    assert props["action"]["enum"] == [
        "arc_length",
        "time_integral",
        "time",
        "isochrony",
        "compare",
    ]


def test_a_time_integral_is_a_formulation_never_evaluated_or_numbered(ctx: ToolContext) -> None:
    out = execute("curve_motion", {**INCLINE, "action": "time_integral"}, ctx)
    assert out.status == "ok", out.for_model
    assert "FORMULATED, not evaluated" in out.for_model and "Do not evaluate it" in out.for_model
    assert "without claiming quadrature or a computed time" in out.for_model
    assert out.card.data["result_kind"] == "representation"
    assert out.card.data["representation_latex"] and out.card.data["result_latex"] is None
    assert result_formula("curve_motion", out.card.data) is None and out.known_latex == []


def test_a_time_is_checked_numerically_by_two_legs_and_not_numbered(ctx: ToolContext) -> None:
    out = execute("curve_motion", {**INCLINE, "action": "time"}, ctx)
    assert out.status == "ok", out.for_model
    assert "checked numerically" in out.for_model and "two independent legs" in out.for_model
    assert "THIS curve only" in out.for_model
    assert out.card.data["value_latex"].startswith("T \\approx")
    assert (
        out.card.data["result_latex"] is None
    )  # a numerical value is not a formula a number may name
    assert result_formula("curve_motion", out.card.data) is None and out.known_latex == []
    assert out.evidence is not None and out.evidence.accepted and out.evidence.symbolic_zero is None


def test_a_closed_form_arc_length_is_numbered_as_a_name(ctx: ToolContext) -> None:
    out = execute(
        "curve_motion",
        {
            "action": "arc_length",
            "coordinates": ["x", "y"],
            "parameter": "u",
            "curve": {"x": "u", "y": "u**2"},
            "start": "0",
            "end": "1",
            "format": "text",
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.card.data["result_kind"] == "closed_form"
    formula = out.card.data["result_latex"]
    assert (
        formula
        and formula.startswith("s(u)")
        and result_formula("curve_motion", out.card.data) == formula
    )
    assert formula in out.known_latex
    assert "Euclidean" in out.for_model  # the default metric is stated, not silent


def test_isochrony_is_evidence_on_the_given_starts_never_a_proof(ctx: ToolContext) -> None:
    out = execute(
        "curve_motion",
        {
            "action": "isochrony",
            "coordinates": ["x", "y"],
            "parameter": "t",
            "curve": {"x": "sin(t)", "y": "-cos(t)"},
            "potential": "y",
            "starts": ["pi/6", "pi/3", "pi/2"],
            "end": "0",
            "format": "text",
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert (
        out.card.data["verdict"] == "not_isochronous"
    )  # a circle arc is not isochronous in uniform gravity
    assert "Evidence on these sampled starts only" in out.for_model
    assert result_formula("curve_motion", out.card.data) is None


def test_compare_ranks_only_the_given_curves_and_never_says_optimal(ctx: ToolContext) -> None:
    common = {"coordinates": ["x", "y"], "parameter": "u", "format": "text", "potential": "g*y"}
    out = execute(
        "curve_motion",
        {
            **common,
            "action": "compare",
            "values": {"g": 1},
            "curves": [
                {"label": "line", "curve": {"x": "u", "y": "-u"}, "start": "0", "end": "1"},
                {"label": "arc", "curve": {"x": "u", "y": "-(2*u-u**2)"}, "start": "0", "end": "1"},
            ],
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert (
        "GIVEN candidates only" in out.for_model and "Never call a curve optimal" in out.for_model
    )
    assert [t["label"] for t in out.card.data["times"]] and out.card.data[
        "verdict"
    ] == "fastest_of_these_candidates"
    assert result_formula("curve_motion", out.card.data) is None


def test_a_missing_value_or_an_unreachable_end_is_a_refusal_with_a_reason(ctx: ToolContext) -> None:
    no_value = execute("curve_motion", {**INCLINE, "action": "time", "values": {}}, ctx)
    assert no_value.status != "ok" and "do not give a number yourself" in no_value.for_model
    assert no_value.card.data["reason"] == "value_missing"
    uphill = execute(
        "curve_motion",
        {**INCLINE, "action": "time", "curve": {"x": "u", "y": "u"}, "potential": "y"},
        ctx,
    )
    assert uphill.status != "ok" and uphill.card.data["reason"] == "energy_not_sufficient"
    assert uphill.card.data["value_latex"] is None


def test_a_declared_matrix_does_not_change_a_numeric_action(ctx: ToolContext) -> None:
    # classified MATRIX_SAFE: its symbols need numbers (`value_missing`), so a matrix is never sampled as one
    out = execute("curve_motion", {**INCLINE, "action": "time", "values": {}}, ctx)
    assert out.card.data["reason"] == "value_missing"


# --- the direct route
BODY = {
    "action": "time",
    "format": "text",
    "coordinates": ["x", "y"],
    "parameter": "u",
    "curve": {"x": "u", "y": "-u"},
    "potential": "g*y",
    "start": "0",
    "end": "1",
    "values": {"g": 1},
}


def test_the_direct_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/curve-motion", json=BODY)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok" and data["result_kind"] == "numeric"
    refused = authed.post("/v1/compute/curve-motion", json={**BODY, "values": {}})
    assert refused.status_code == 200 and refused.json()["reason"] == "value_missing"


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/curve-motion", json=BODY).status_code == 401


def test_a_potential_energy_takes_the_users_mass_and_without_it_is_asked(
    ctx: ToolContext,
) -> None:
    energy = {**INCLINE, "action": "time", "potential": "m*g*y", "values": {"g": 1, "m": 4}}
    with_mass = execute("curve_motion", {**energy, "mass": "m"}, ctx)
    assert with_mass.status == "ok" and "2.0" in with_mass.for_model
    without = execute("curve_motion", energy, ctx)
    assert without.status == "parse_error" and 'mass = "m"' in without.for_model


def test_a_typed_cycloid_joins_the_line_within_its_rounding_and_nothing_is_asked(
    ctx: ToolContext,
) -> None:
    said = (
        "A bead slides from (0,0) to (1,-1), g=9.81. Compare the straight line with the cycloid "
        "x=R(t-sin t), y=-R(1-cos t), R=0.572917, t from 0 to 2.41201."
    )
    cycloid = {
        "label": "cycloid",
        "parameter": "t",
        "curve": {"x": r"0.572917(t-\sin t)", "y": r"-0.572917(1-\cos t)"},
        "start": "0",
        "end": "2.41201",
    }
    line = {"label": "line", "parameter": "u", "curve": {"x": "u", "y": "-u"}}
    call = {
        "action": "compare",
        "coordinates": ["x", "y"],
        "potential": "9.81y",
        "curves": [{**line, "start": "0", "end": "1"}, cycloid],
    }
    chat = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[said])
    out = execute("curve_motion", call, chat)
    assert out.status == "ok", out.for_model
    assert "within the rounding" in out.for_model and "confirm" not in out.for_model
    assert any("within the rounding" in n for n in out.card.data["notes"])
    call["curves"] = [call["curves"][0], {**cycloid, "end": "2.42201"}]
    out = execute("curve_motion", call, chat)
    assert out.status != "ok" and "(1.0, -1.0)" in out.for_model


def _chat(ctx: ToolContext, *said: str) -> ToolContext:
    return ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=list(said))


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        ({"initial_speed": "3"}, "`start_speed`"),
        ({"v0": 3}, "`start_speed`"),
        ({"friction": 0.2}, "not supported"),
        ({"radius": 2}, "radius"),
        ({"curves": [{"curve": {}, "start": "0", "end": "1", "mu": "0.1"}]}, "not supported"),
    ],
)
def test_a_condition_the_tool_does_not_have_is_refused_by_name(
    ctx: ToolContext, extra: dict[str, object], said: str
) -> None:
    out = execute("curve_motion", {"action": "time", **INCLINE, **extra}, ctx)
    assert out.status == "error" and said in out.for_model, out.for_model
    assert "nothing was computed" in out.for_model and not out.arguments_valid
    assert "ignored" not in out.for_model  # the call was refused: nothing was ignored


def test_an_unused_value_gives_no_time(ctx: ToolContext) -> None:
    out = execute("curve_motion", {"action": "time", **INCLINE, "values": {"g": 1, "mu": 0.1}}, ctx)
    assert out.status == "parse_error" and "friction and drag are not supported" in out.for_model
    assert not out.card.data["times"]


def test_a_starting_speed_is_said_and_labelled_when_it_is_not_the_users(ctx: ToolContext) -> None:
    call = {"action": "time", **INCLINE, "start_speed": "2"}
    said = "Time down y = -x from (0,0) to (1,-1), V = g y, g = 1"
    out = execute("curve_motion", call, _chat(ctx, f"{said}, with an initial speed 2"))
    assert out.status == "ok" and "with the given starting speed" in out.for_model
    assert "from rest" not in out.for_model.split("\n")[0]
    assert "assistant_values" not in out.card.data
    out = execute("curve_motion", call, _chat(ctx, said))
    assert out.card.data["assistant_values"] == ["starting speed = 2"]


def test_a_tie_names_no_fastest_candidate(ctx: ToolContext) -> None:
    line = {"curve": {"x": "u", "y": "-u"}, "start": "0", "end": "1"}
    twin = {"curve": {"x": "u**2", "y": "-u**2"}, "start": "0", "end": "1"}
    shared = {k: v for k, v in INCLINE.items() if k not in ("curve", "start", "end")}
    out = execute("curve_motion", {"action": "compare", **shared, "curves": [line, twin]}, ctx)
    assert out.card.data["verdict"] == "equal_within_the_check"
    assert "EQUAL to the accuracy" in out.for_model and "fastest first" not in out.for_model
    sag = {**line, "curve": {"x": "u", "y": "-u*(3-u)/2"}}
    out = execute("curve_motion", {"action": "compare", **shared, "curves": [line, sag]}, ctx)
    assert "fastest first" in out.for_model and "EQUAL" not in out.for_model


def test_the_reading_of_a_rounded_lowest_point_and_the_symbolic_attempt_are_told(
    ctx: ToolContext,
) -> None:
    rolling = {**INCLINE, "curve": {"x": "u-sin(u)", "y": "cos(u)"}, "start": None}
    out = execute(
        "curve_motion",
        {"action": "isochrony", **rolling, "starts": ["0", "1"], "end": "3.14159"},
        ctx,
    )
    assert "verdict=consistent_with_isochrony" in out.for_model
    assert "lowest point u = pi" in out.for_model
    assert "a separate symbolic attempt:" in out.for_model


@pytest.mark.parametrize(
    ("said", "status"),
    [
        ("A bead of mass m on y = -x, V = m g y", "ok"),
        ("m is the mass, V = m g y", "ok"),
        ("V = m g y on y = -x with m = 3", "parse_error"),
        ("A massive bead, V = m g y", "parse_error"),
    ],
)
def test_m_is_the_mass_only_when_the_user_says_so(ctx: ToolContext, said: str, status: str) -> None:
    call = {"action": "time", **INCLINE, "potential": "m*g*y", "values": {"g": 1, "m": 3}}
    out = execute("curve_motion", call, _chat(ctx, said))
    assert out.status == status
    if status == "ok":
        assert float(out.card.data["times"][0]["value"]) == pytest.approx(2, rel=1e-10)
        assert "m is the mass, as the user says" in out.for_model
    else:
        assert 'mass = "m"' in out.for_model


def test_an_argument_another_tool_does_not_have_is_named_as_ignored(ctx: ToolContext) -> None:
    call = {"latex": "x^2", "variable": "x"}
    out = execute("integrate", {**call, "friction": 1, "speed": "2"}, ctx)
    assert out.status == "ok"
    assert "ignored arguments: `friction`, `speed`" in out.for_model and "'2'" not in out.for_model
    assert "ignored arguments" not in execute("integrate", call, ctx).for_model
