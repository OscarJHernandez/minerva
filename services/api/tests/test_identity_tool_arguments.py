"""Argument handling of check_identity, check_inequality, expectation and sums (tutoring QA run, ch08/164/ch22/ch04/ch02/ch10)."""

from __future__ import annotations

import pytest
from minerva_api.agent.arguments import repair_arguments
from minerva_api.agent.refs import ResultStore
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .test_reference_types import _store


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def _long_side(terms: int) -> str:
    return " + ".join(f"a_{{{i}}} x^{{{i}}}" for i in range(1, terms + 1))


def test_a_long_equation_is_accepted_and_still_decided(ctx: ToolContext) -> None:
    side = _long_side(120)
    assert 2000 < len(f"{side} = {side}") < 8000
    ok = execute("check_identity", {"latex": f"{side} = {side}"}, ctx)
    assert ok.arguments_valid and ok.status != "error"
    assert (
        "too long" not in ok.for_model
    )  # past the old cap, decided (or cut short by the clock), never refused
    # a wrong twin of the long one is not called an identity
    wrong = execute("check_identity", {"latex": f"{side} = {side} + 1"}, ctx)
    assert wrong.arguments_valid and "proved_equal" not in wrong.for_model
    assert "numerically_equal" not in wrong.for_model


def test_an_input_past_the_cap_is_refused_by_the_schema_not_crashed(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": "x = " + "x + " * 2100 + "x"}, ctx)
    assert not out.arguments_valid and out.status == "error"


def test_the_tool_text_says_handles_may_stand_on_either_side() -> None:
    schema = TOOLS["check_identity"].args_model.model_json_schema()
    assert "@r3 = @r5" in schema["properties"]["latex"]["description"]


def test_result_handles_may_stand_on_both_sides_of_the_equation() -> None:
    store = ResultStore(results={"r3": "x^2 + 1", "r5": "1 + x^2"})
    both = store.resolve({"latex": "@r3 = @r5"}, "check_identity")
    assert both.error is None
    assert both.arguments["latex"] == r"\left(x^2 + 1\right) = \left(1 + x^2\right)"
    diff = store.resolve({"latex": "@r3 - (x^2 + 1) = 0"}, "check_identity")
    assert diff.error is None and diff.arguments["latex"].endswith("- (x^2 + 1) = 0")


def test_the_composite_with_an_expression_reference_works_but_the_bare_one_is_refused() -> None:
    store = _store(("x^2 - 1", "from_tool"))
    assert store.resolve({"latex": "@e1 = (x-1)(x+1)"}, "check_identity").error is None
    bare = store.resolve({"latex": "@e1"}, "check_identity")
    assert bare.diagnostic is not None and bare.error is not None


def test_handles_are_checked_end_to_end(ctx: ToolContext) -> None:
    store = ResultStore(results={"r3": r"\left(x+1\right)^2", "r5": "x^2 + 2 x + 1"})
    good = execute("check_identity", store.resolve({"latex": "@r3 = @r5"}).arguments, ctx)
    assert "proved_equal" in good.for_model
    wrong = ResultStore(results={"r3": r"\left(x+1\right)^2", "r5": "x^2 + 2 x + 2"})
    bad = execute("check_identity", wrong.resolve({"latex": "@r3 = @r5"}).arguments, ctx)
    assert "not_identity" in bad.for_model


def test_a_list_of_names_for_assumptions_of_an_inequality_is_read_as_real() -> None:
    model = TOOLS["check_inequality"].args_model
    fixed, notes = repair_arguments(model, {"latex": "x^2 \\ge 0", "assumptions": ["x", "y"]})
    assert fixed["assumptions"] == {"x": ["real"], "y": ["real"]}
    assert [n.source.split(":")[0] for n in notes] == ["assumptions"]
    model(**fixed)


def test_a_list_of_names_is_not_repaired_elsewhere_or_when_it_is_not_names() -> None:
    simplify = TOOLS["simplify"].args_model
    same, notes = repair_arguments(simplify, {"latex": "x", "assumptions": ["x"]})
    assert same["assumptions"] == ["x"] and not notes
    ineq = TOOLS["check_inequality"].args_model
    odd, notes = repair_arguments(ineq, {"latex": "x \\ge 0", "assumptions": ["x > 0"]})
    assert odd["assumptions"] == ["x > 0"] and not notes


def test_the_inequality_call_runs_after_the_repair(ctx: ToolContext) -> None:
    out = execute("check_inequality", {"latex": r"x^2 \ge 0", "assumptions": {"x": ["real"]}}, ctx)
    assert out.status == "ok" and "proved" in out.for_model


@pytest.mark.parametrize(
    "latex",
    [
        r"\min(a,c) + \min(b,d) \le \min(a,d) + \min(b,c)",
        r"a \leq b",
        r"a \geq b",
        "a < b",
        "a > b",
    ],
)
def test_an_inequality_sent_to_check_identity_names_check_inequality(
    ctx: ToolContext, latex: str
) -> None:
    out = execute("check_identity", {"latex": latex}, ctx)
    assert out.status == "parse_error"
    assert "inequality" in out.for_model and "check_inequality" in out.for_model
    assert "domain" in out.for_model


def test_a_plain_non_equation_keeps_the_old_message(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": "x^2 + 1"}, ctx)
    assert "single `=`" in out.for_model and "check_inequality" not in out.for_model


def test_expectation_given_an_equation_says_what_to_send(ctx: ToolContext) -> None:
    out = execute(
        "expectation",
        {
            "latex": r"\operatorname{Var}(U - V) = \operatorname{Var}(U) + \operatorname{Var}(V)",
            "random": ["U", "V"],
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert "ONE expression" in out.for_model and "each side" in out.for_model
    fine = execute(
        "expectation", {"latex": r"\operatorname{Var}(U - V)", "random": ["U", "V"]}, ctx
    )
    assert fine.status == "ok" and "hint:" not in fine.for_model


def test_sums_names_the_action_it_assumed(ctx: ToolContext) -> None:
    eq = execute(
        "sums",
        {"latex": r"\sum_{i=1}^{n} a_i = 3", "assumptions": {"n": ["integer", "positive"]}},
        ctx,
    )
    assert (
        eq.status == "parse_error"
        and "action `expand`" in eq.for_model
        and "equation" in eq.for_model
    )
    over_set = execute("sums", {"latex": r"\sum_{x} p(x)\log q(x)"}, ctx)
    assert over_set.status == "parse_error" and "action `expand`" in over_set.for_model
    assert "sum_{i=1}" in over_set.for_model


def test_product_and_conditional_notation_in_check_identity_point_to_sums(ctx: ToolContext) -> None:
    out = execute(
        "check_identity", {"latex": r"p(f=0 \mid d) = \prod_{i=1}^{n} \exp(-t_i d_i)"}, ctx
    )
    assert out.status != "ok" and "hint:" in out.for_model
    assert "`sums`" in out.for_model and r"\mid" in out.for_model


def test_a_comparison_past_the_cap_says_to_use_a_handle_and_to_split(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": "x = " + "x + " * 2100 + "x"}, ctx)
    assert not out.arguments_valid
    assert "@r3" in out.for_model and "split it into smaller identities" in out.for_model


def test_the_engine_refusal_for_length_names_the_length_and_the_limit() -> None:
    from minerva_engine.identity_check import check_identity
    from minerva_engine.models import Limits

    side = _long_side(40)
    result = check_identity(f"{side} = {side}", {}, Limits(max_input_chars=500))
    assert result.status.value == "resource_limit"
    assert "characters; at most 500" in result.message
