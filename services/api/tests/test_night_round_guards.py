"""Four guards from the QA of 2026-12-22: a hint-only request, an unchecked replacement of the user's formula, a
numerical product and two roots that `simplify` leaves alone. Each has a twin where the guard must stay silent."""

from __future__ import annotations

import pytest
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.scope import HINT_ONLY_NOTE, asks_hint_only
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import final, play

LIMITS = AgentLimits(max_steps=4)
USER = r"I claim $\mathrm{Var}(X) = n/6 + s/12$. Is that right?"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Just point at the flaw.", True),
        ("Where is my error? No final formula please.", True),
        ("Check this, but don't give me the answer.", True),
        ("Explain it without giving the final result", True),
        ("Point out the flaw and give me the corrected formula.", False),
        ("There is no closed formula for this, right?", False),
        ("I just computed the value 3.", False),
    ],
)
def test_the_user_limits_the_help_in_words(text: str, expected: bool) -> None:
    assert asks_hint_only(text) is expected


def test_the_note_reaches_the_model_without_a_tool_call(ctx: ToolContext) -> None:
    llm = ReplayLLM([say("Look at the lower limit again.")])
    final(play(llm, ctx, text="Just point at the flaw in my integral.", limits=LIMITS))
    assert HINT_ONLY_NOTE in str(llm.seen[0][-1]["content"])
    llm = ReplayLLM([say("The lower limit is wrong.")])
    final(play(llm, ctx, text="Is my integral right?", limits=LIMITS))
    assert HINT_ONLY_NOTE not in str(llm.seen[0][-1]["content"])


def test_an_unchecked_replacement_of_the_users_formula_is_named(ctx: ToolContext) -> None:
    reply = r"Your formula is incorrect. The variance is $\mathrm{Var}(X) = \frac{s+n}{12}$."
    text = final(play(ReplayLLM([say(reply)]), ctx, text=USER, limits=LIMITS))["text"]
    assert reply in text
    assert "Your own formula may still be right" in text
    assert r"no tool checked $\mathrm{Var}(X) = \frac{s+n}{12}$" in text


@pytest.mark.parametrize(
    "reply",
    [
        r"Yes. You have $\mathrm{Var}(X) = n/6 + s/12$, and it holds.",  # no wrong verdict
        r"That is incorrect: $\mathrm{Var}(X) = n/6 + s/12$ drops a term.",  # only the user's own formula
        r"That is incorrect, because $\mathrm{Var}(Y) = s/12$.",  # about another quantity
    ],
)
def test_no_replacement_no_note(ctx: ToolContext, reply: str) -> None:
    text = final(play(ReplayLLM([say(reply)]), ctx, text=USER, limits=LIMITS))["text"]
    assert "Your own formula may still be right" not in text


def test_a_symbolic_product_says_to_put_the_numbers_in(ctx: ToolContext) -> None:
    product = r"\prod_{r=1}^{n} \left(1 - \frac{r}{N^2}\right)"
    given = {"N": ["positive", "integer"], "n": ["positive", "integer"]}
    out = execute(
        "sums", {"action": "evaluate_constant", "latex": product, "assumptions": given}, ctx
    )
    assert out.status == "unchanged"
    assert "with a number written in place of N, n" in out.for_model
    number = product.replace("{n}", "{20}").replace("N^2", "10^2")
    out = execute("sums", {"action": "evaluate_constant", "latex": number}, ctx)
    assert "in place of" not in out.for_model
    assert out.status == "ok" or "decimal=" in out.for_model


def test_unchanged_roots_point_to_the_identity_check(ctx: ToolContext) -> None:
    out = execute("simplify", {"latex": r"\sqrt{h^2 - R^2} + h"}, ctx)
    assert out.status == "unchanged" and "check_identity" in out.for_model
    out = execute("simplify", {"latex": r"x + y"}, ctx)
    assert out.status == "unchanged" and "h = R + d" not in out.for_model


def test_the_step_from_h_to_r_plus_d_decides_it(ctx: ToolContext) -> None:
    """What the hint promises: with h = R + d the engine confirms it; its wrong twin (an extra R) is refuted."""
    left, given = r"\sqrt{(R+d)^2 - 2R(R+d) + R^2}", {"R": ["positive"], "d": ["positive"]}
    good = execute("check_identity", {"latex": rf"{left} = d", "assumptions": given}, ctx)
    bad = execute("check_identity", {"latex": rf"{left} = d + R", "assumptions": given}, ctx)
    assert good.card.data["verdict"] in ("proved_equal", "numerically_equal")
    assert bad.card.data["verdict"] == "not_identity"


def test_the_note_is_still_there_after_a_tool_result(ctx: ToolContext) -> None:
    """The note is on the user's message, so it is still there after a tool result."""
    llm = ReplayLLM([call("simplify", {"latex": "x+x"}), say("Look at the sum.")])
    final(play(llm, ctx, text="Only point to the mistake in x+x = 3x.", limits=LIMITS))
    assert any(HINT_ONLY_NOTE in str(m.get("content")) for m in llm.seen[-1])
