"""`finite_domains` through the chat tools: the domain used is listed to the model, a pass is exact for those
values only, a failure is the first failing assignment, and the cap is a typed resource limit."""

import pytest
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

BIN = {"x_u": [0, 1], "x_v": [0, 1]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_the_graph_cut_identity_reaches_the_model_with_its_domain(ctx: ToolContext) -> None:
    out = execute(
        "check_identity",
        {"latex": r"x_u (1 - x_v) + x_v (1 - x_u) = x_u + x_v - 2 x_u x_v", "finite_domains": BIN},
        ctx,
    )
    assert out.status == "ok" and out.arguments_valid
    assert "verdict=holds_on_all" in out.for_model
    assert "x_u, x_v in {0, 1}" in out.for_model and "4 of 4 assignments" in out.for_model
    assert "EXACT" in out.for_model and "nothing about other values" in out.for_model
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check == "symbolic_zero"
    assert out.card.data["enumeration"]["assignments_total"] == 4


def test_a_wrong_identity_is_reported_with_the_exact_assignment(ctx: ToolContext) -> None:
    out = execute(
        "check_identity",
        {"latex": r"x_u (1 - x_v) + x_v (1 - x_u) = x_u + x_v - x_u x_v", "finite_domains": BIN},
        ctx,
    )
    assert out.status == "ok" and "verdict=fails_on_assignment" in out.for_model
    assert "$x_u = 1$" in out.for_model and "$x_v = 1$" in out.for_model
    assert "no sampling" in out.for_model and "60 and 120" not in out.for_model


def test_the_default_is_unchanged_without_finite_domains(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": r"x^2 = x"}, ctx)
    assert "verdict=not_identity" in out.for_model and "enumeration" not in out.card.data.get(
        "message", ""
    )
    assert out.card.data["enumeration"] is None


def test_an_inequality_over_binary_variables(ctx: ToolContext) -> None:
    holds = execute(
        "check_inequality", {"latex": r"x_u x_v \le x_u", "finite_domains": BIN}, ctx
    )
    assert holds.status == "ok" and "verdict=holds_on_all" in holds.for_model
    fails = execute(
        "check_inequality", {"latex": r"x_u + x_v \le 1", "finite_domains": BIN}, ctx
    )
    assert "verdict=fails_on_assignment" in fails.for_model
    assert "$x_u = 1$" in fails.for_model and fails.card.data["enumeration"] is not None


def test_the_cap_is_a_resource_limit_with_a_typed_reason(ctx: ToolContext) -> None:
    domains = {f"x_{c}": list(range(20)) for c in "abc"}  # 8000 assignments
    out = execute("check_identity", {"latex": r"x_a = x_a", "finite_domains": domains}, ctx)
    assert out.status == "resource_limit"
    assert out.reason_code == "finite_domain_too_large"
    many = {f"x_{c}": [0, 1] for c in "abcdefghijklm"}  # more than 12 variables: refused by the schema
    refused = execute("check_identity", {"latex": r"x_a = x_a", "finite_domains": many}, ctx)
    assert not refused.arguments_valid


def test_a_leftover_symbol_is_not_decided(ctx: ToolContext) -> None:
    out = execute("check_inequality", {"latex": r"x_u + y \ge 0", "finite_domains": BIN}, ctx)
    assert out.status == "not_verified" and "verdict=" not in out.for_model
    assert out.reason_code == "finite_symbols_left"


def test_the_schema_says_the_domain_is_the_users() -> None:
    for name in ("check_identity", "check_inequality"):
        text = str(TOOLS[name].schema())
        assert "finite_domains" in text and "Never invent a domain" in text
