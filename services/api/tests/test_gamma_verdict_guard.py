"""A gamma-matrix identity the user states is not called wrong on the strength of a d-dimensional `contract`
(QA 2026-12-16): the tool says so to the model, and a reply that still says "wrong" with no `equivalent` call
is counted (`debug.uncompared_gamma_verdicts`); nothing is rewritten."""

from __future__ import annotations

import pytest
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext, execute
from minerva_api.agent.verification_claims import (
    GAMMA_VERDICT_TOOL_NOTE,
    count_wrong_verdicts,
    states_gamma_equation,
)
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import final, play

USER = r"Is $\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma\gamma_\mu = -2\gamma^\sigma\gamma^\rho\gamma^\nu$ in 4 dimensions?"
CONV = {"signature": "+---", "clifford": "+"}
EXPR = r"\gamma^\mu\gamma^\nu\gamma^\rho\gamma^\sigma\gamma_\mu"
CONTRACT = {"action": "contract", **CONV, "dimension": "d", "expression": EXPR}
EQUIVALENT = {
    "action": "equivalent",
    **CONV,
    "dimension": "4",
    "expression": EXPR,
    "other": r"-2\gamma^\sigma\gamma^\rho\gamma^\nu",
}
LIMITS = AgentLimits(max_steps=6)


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


def test_what_counts_as_a_gamma_equation_and_a_wrong_verdict() -> None:
    assert states_gamma_equation(USER)
    assert not states_gamma_equation(r"Simplify $x^2 = 4$")
    assert not states_gamma_equation(r"What is \gamma?")
    assert count_wrong_verdicts("No, that is not right: the sign differs.") >= 1
    assert count_wrong_verdicts("Your identity is incorrect.") == 1
    assert count_wrong_verdicts("Your identity is not wrong; it holds.") == 0
    assert count_wrong_verdicts("The identity holds in four dimensions.") == 0


def test_a_contract_result_carries_the_dimension_note_only_for_a_stated_gamma_equation(
    ctx: ToolContext,
) -> None:
    stated = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=[USER])
    out = execute("dirac_algebra", CONTRACT, stated)
    assert out.status == "ok" and GAMMA_VERDICT_TOOL_NOTE in out.for_model
    other = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=["contract these for me"])
    assert GAMMA_VERDICT_TOOL_NOTE not in execute("dirac_algebra", CONTRACT, other).for_model
    # an `equivalent` verdict is the right check: no warning on it
    eq = execute("dirac_algebra", EQUIVALENT, stated)
    assert eq.status == "ok" and GAMMA_VERDICT_TOOL_NOTE not in eq.for_model


WRONG = "No, that is not right: the contraction gives a different sign."


def test_wrong_verdict_without_equivalent_is_counted_and_the_reply_is_unchanged(
    ctx: ToolContext,
) -> None:
    llm = ReplayLLM([call("dirac_algebra", CONTRACT), say(WRONG)])
    chat_ctx = ToolContext(
        engine=ctx.engine, kb=ctx.kb, user_messages=[USER]
    )  # as the chat route sets it
    msg = final(play(llm, chat_ctx, text=USER, limits=LIMITS))
    assert msg["debug"]["uncompared_gamma_verdicts"] >= 1
    assert WRONG in msg["text"]
    # the model saw the note with the contract result
    assert any(GAMMA_VERDICT_TOOL_NOTE in str(m.get("content")) for m in llm.seen[-1])


def test_wrong_verdict_after_equivalent_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("dirac_algebra", EQUIVALENT), say(WRONG)])
    msg = final(play(llm, ctx, text=USER, limits=LIMITS))
    assert msg["debug"]["uncompared_gamma_verdicts"] == 0


def test_no_gamma_equation_from_the_user_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([say(WRONG)])
    msg = final(play(llm, ctx, text="Is my algebra right?", limits=LIMITS))
    assert msg["debug"]["uncompared_gamma_verdicts"] == 0
