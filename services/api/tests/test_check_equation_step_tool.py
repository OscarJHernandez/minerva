"""`check_equation_step` in the chat: the verdict the model reads, the domain that is never invented, the values withheld."""

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.evidence import evidence_for
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.tools import SCALAR_TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

SQUARING = {"before": r"\sqrt{x+2} = x", "after": "x + 2 = x^2", "variable": "x", "domain": "real"}
DIVIDING = {"before": "x^2 = x", "after": "x = 1", "variable": "x", "domain": "real"}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_the_extra_solution_is_withheld_unless_asked(ctx: ToolContext) -> None:
    out = execute("check_equation_step", SQUARING, ctx)
    assert out.status == "ok" and out.arguments_valid and out.card.type == "equation_step"
    assert "verdict=forward_only" in out.for_model and "reason: squared_both_sides" in out.for_model
    assert "withheld" in out.for_model
    assert "-1" not in out.for_model and out.known_latex == []
    assert out.card.data["witness"] is None and "-1" not in str(out.card.data["message"])
    shown = execute("check_equation_step", {**SQUARING, "show_witness": True}, ctx)
    assert "$-1$" in shown.for_model and shown.card.data["witness"]["introduced"] == "-1"


def test_lost_solution_and_the_users_own_factor(ctx: ToolContext) -> None:
    out = execute("check_equation_step", DIVIDING, ctx)
    assert "verdict=backward_only" in out.for_model and "user's own factor: $x$" in out.for_model
    assert "$0$" not in out.for_model


def test_only_an_exact_verdict_is_symbolic_evidence(ctx: ToolContext) -> None:
    ok = execute("check_equation_step", DIVIDING, ctx)
    assert evidence_for("check_equation_step", ok.status, ok.card.data).check == "symbolic_zero"
    undecided = execute("check_equation_step", {**DIVIDING, "before": "\\sin(x) = 0"}, ctx)
    assert "verdict=not_verified" in undecided.for_model
    assert (
        evidence_for("check_equation_step", undecided.status, undecided.card.data).check
        != "symbolic_zero"
    )
    conditional = execute(
        "check_equation_step",
        {
            "before": "a x = a",
            "after": "x = 1",
            "variable": "x",
            "domain": "real",
            "parameters": {"a": ["real"]},
        },
        ctx,
    )
    assert "verdict=conditional" in conditional.for_model
    assert (
        evidence_for("check_equation_step", conditional.status, conditional.card.data).check
        != "symbolic_zero"
    )


def test_a_missing_domain_is_a_question_never_a_default(ctx: ToolContext) -> None:
    out = execute("check_equation_step", {**DIVIDING, "domain": None}, ctx)
    assert "verdict=domain_missing" in out.for_model and out.status != "ok"
    assert evidence_for("check_equation_step", out.status, out.card.data).check != "symbolic_zero"


def test_the_tool_is_scalar_and_lives_in_the_identity_group_not_the_core() -> None:
    assert "check_equation_step" in SCALAR_TOOLS
    assert "check_equation_step" in GROUP_TOOLS["identity"]
    assert "identity" in groups_in_text(
        "Is this a valid step? It has extraneous roots after squaring."
    )


def test_the_direct_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/equation-step", json={**SQUARING, "show_witness": True})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["verdict"] == "forward_only" and data["witness"]["introduced"] == "-1"
    hidden = authed.post("/v1/compute/equation-step", json={**SQUARING}).json()
    assert hidden["witness"] is None
    question = authed.post(
        "/v1/compute/equation-step", json={"before": "x^3 = 1", "after": "x = 1", "variable": "x"}
    ).json()
    assert question["verdict"] == "domain_missing"


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/equation-step", json=SQUARING).status_code == 401


def test_a_cancelled_pole_is_not_called_equivalent_in_chat(ctx: ToolContext) -> None:
    # 1/x = 1/x is undefined at 0, x = x is not: 0 is introduced (forward_only), never equivalent.
    out = execute(
        "check_equation_step",
        {"before": "1/x = 1/x", "after": "x = x", "variable": "x", "domain": "real"},
        ctx,
    )
    assert "verdict=forward_only" in out.for_model and "verdict=equivalent" not in out.for_model
    assert out.card.data["solution_introduced"] is True


def test_a_multiplicity_only_change_says_so_in_chat(ctx: ToolContext) -> None:
    out = execute(
        "check_equation_step",
        {
            "before": "x^3 = 0",
            "after": "x = 0",
            "variable": "x",
            "domain": "real",
            "multiplicity": True,
        },
        ctx,
    )
    assert "multiplicity_changed" in out.for_model
    assert "was lost" not in str(out.card.data["message"])


def test_an_irrational_lost_root_is_withheld_unless_asked(ctx: ToolContext) -> None:
    # x^2 = 2 has the solutions +-sqrt2; x = sqrt2 loses -sqrt2 (hand-derived)
    args = {"before": "x^2 = 2", "after": r"x = \sqrt{2}", "variable": "x", "domain": "real"}
    out = execute("check_equation_step", args, ctx)
    assert out.status == "ok" and "verdict=backward_only" in out.for_model
    assert "withheld" in out.for_model and "- \\sqrt{2}" not in out.for_model
    assert out.card.data["witness"] is None
    shown = execute("check_equation_step", {**args, "show_witness": True}, ctx)
    assert shown.card.data["witness"]["lost"] == "- \\sqrt{2}"


def test_a_parameter_that_zeroes_a_denominator_is_conditional(ctx: ToolContext) -> None:
    # x/a = 1 -> x = a: equivalent for a != 0; at a = 0 the first equation has no solution and x = 0 has one
    args = {
        "before": "x/a = 1",
        "after": "x = a",
        "variable": "x",
        "domain": "real",
        "parameters": {"a": ["real"]},
    }
    out = execute("check_equation_step", args, ctx)
    assert out.status == "ok" and "verdict=conditional" in out.for_model
    assert [c["verdict"] for c in out.card.data["parameter_cases"]] == [
        "equivalent",
        "forward_only",
        "equivalent",
    ]
