"""The new statistical_model families and actions through the chat tool entry point."""

import pytest
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_schema_lists_new_actions_and_function_field() -> None:
    props = TOOLS["statistical_model"].schema()["function"]["parameters"]["properties"]
    assert {"cramer_rao", "exponential_family", "delta_method"} <= set(props["action"]["enum"])
    assert "function" in props
    assert "weibull" in props["family"]["description"]


def test_cramer_rao_poisson_is_conditional_and_states_the_bound(ctx: ToolContext) -> None:
    out = execute(
        "statistical_model",
        {
            "family": "poisson",
            "action": "cramer_rao",
            "estimate": ["lam"],
            "function": "lam**2",
            "sample_size": "n",
            "iid": True,
        },
        ctx,
    )
    assert out.status == "ok"
    assert "4*lam**3/n" in out.for_model.replace(" ", "") or "lam^{3}" in out.for_model
    assert not out.known_latex


def test_delta_method_is_labelled_asymptotic(ctx: ToolContext) -> None:
    out = execute(
        "statistical_model",
        {
            "family": "poisson",
            "action": "delta_method",
            "estimate": ["lam"],
            "function": "exp(-lam)",
            "sample_size": "n",
            "iid": True,
        },
        ctx,
    )
    assert out.status == "ok"
    assert "asymptotic" in out.for_model.lower()
    assert not out.known_latex


def test_exponential_family_refuses_cauchy(ctx: ToolContext) -> None:
    out = execute(
        "statistical_model",
        {"family": "cauchy", "action": "exponential_family", "estimate": ["theta"]},
        ctx,
    )
    assert out.status != "ok"


def test_new_family_moments_and_wrong_family_refusal(ctx: ToolContext) -> None:
    ok = execute(
        "statistical_model",
        {"family": "exponential", "action": "moments", "parameters": {"lam": "2"}},
        ctx,
    )
    assert ok.status == "ok"
    bad = execute("statistical_model", {"family": "gumbel", "action": "moments"}, ctx)
    assert bad.status != "ok"
