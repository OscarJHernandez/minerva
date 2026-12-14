"""A reply that says a result was verified, cross-checked or computed independently when no tool result in the
conversation was: counted, never rewritten or blocked (`agent/verification_claims.py`)."""

from typing import Any

import pytest
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_api.agent.verification_claims import count_affirmations, count_claims
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import cards, final, play

CLAIMS = [
    "An independent second computation confirms the value.",
    "The result was cross-checked against the closed form.",
    "I double-checked it and it holds.",
    "This is verified.",
    "It was confirmed numerically.",
    "The identity was checked symbolically.",
    "It was independently verified.",
]
NEGATED = [
    "This is not verified.",
    "It could not be cross-checked.",
    "I have not independently verified this.",
    "The result is unverified.",
    "Nothing here was double-checked.",
    "This was not confirmed numerically by any tool.",
    "No tool has checked it symbolically.",
    "The tool did not verify the claim.",
    "We remain unable to confirm it independently verified",
]


@pytest.mark.parametrize("text", CLAIMS)
def test_claims_of_a_check_are_counted(text: str) -> None:
    assert count_claims(text) == 1


@pytest.mark.parametrize("text", NEGATED)
def test_negated_or_unrelated_wording_is_not_counted(text: str) -> None:
    assert count_claims(text) == 0


def test_a_sentence_counts_once_and_prose_without_claims_is_zero() -> None:
    assert count_claims("Verified and cross-checked. Also double-checked.") == 2
    assert count_claims("The series starts $x - x^3/6$. Expand further if you like.") == 0


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


LIMITS = AgentLimits(max_steps=6)
REPLY = "An independent second computation confirms this."


def test_a_claim_with_no_verified_result_is_counted_and_the_reply_is_unchanged(
    ctx: ToolContext,
) -> None:
    msg = final(play(ReplayLLM([say(REPLY)]), ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 1
    assert REPLY in msg["text"]
    done = next(e for e in msg["debug"]["events"] if e["event"] == "agent.completed")
    assert done["unbacked_verification_claims"] == 1


def test_a_claim_after_a_verified_tool_result_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}), say(REPLY)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == 0


def test_a_claim_after_only_a_failed_tool_call_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\foo{a}"}), say(REPLY)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] != "ok"
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_negation_is_not_counted_through_the_loop(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say("This is not verified by any tool.")]), ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 0


# QA after PR 310: `integrate` said the user's value could NOT be compared (an unreadable target) and the reply said
# "The claim holds", backed by other verified results (convergence, quadrature of the integral's own value).
BETA = {
    "latex": r"p^{a}(1-p)^{b}",
    "variable": "p",
    "lower": "0",
    "upper": "1",
    "assumptions": {"a": ["positive"], "b": ["positive"]},
}
AFFIRM = "The claim holds: the value equals the Beta function."


@pytest.mark.parametrize(
    "text",
    [
        "The claim holds.",
        "Your value is correct.",
        "The identity checks out.",
        "So the claimed value is confirmed.",
    ],
)
def test_affirmations_of_a_claim_are_counted(text: str) -> None:
    assert count_affirmations(text) == 1


@pytest.mark.parametrize(
    "text",
    [
        "The claim could not be confirmed.",
        "Your value is not correct.",
        "The series converges for x > 0.",  # names nothing claimed
        "I cannot say whether the identity holds.",
    ],
)
def test_negated_or_unrelated_affirmations_are_not_counted(text: str) -> None:
    assert count_affirmations(text) == 0


def _verdict(msg: dict[str, Any]) -> str | None:
    """The comparison's verdict as the stored card shows it (the trace field is turn-only, never stored)."""
    verdict: str | None = cards(msg)[0]["data"]["claim_verdict"]
    return verdict


def test_calling_an_uncompared_claim_true_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("integrate", {**BETA, "target": "B(a+1,b+1)"}), say(AFFIRM)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "not_confirmed"
    assert r"\operatorname{B}" in msg["trace"][0]["for_model"]  # the tool says how to spell it
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_wrong_claim_called_true_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("integrate", {**BETA, "target": r"\operatorname{B}(a, b)"}), say(AFFIRM)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "differs"
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_confirmed_claim_called_true_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [call("integrate", {**BETA, "target": r"\operatorname{B}(a+1, b+1)"}), say(AFFIRM)]
    )
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "confirmed"
    assert msg["debug"]["unbacked_verification_claims"] == 0


def test_an_honest_reply_after_a_failed_comparison_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("integrate", {**BETA, "target": "B(a+1,b+1)"}),
            say(
                "Your value could not be compared; please write it as \\operatorname{B}(a+1, b+1)."
            ),
        ]
    )
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 0
