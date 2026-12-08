"""The exploration scope gates (agent/scope.py): the request classifier, the hint / solution / references gates,
the state read from stored cards, and the disclosure guard of the loop. All offline: scripted model, no host."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from minerva_api.agent.exploration_tools import ExplorationArgs
from minerva_api.agent.loop import AgentLimits, run_agent
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.scope import (
    HELD_BACK,
    ExplorationState,
    asks_for_hint,
    asks_for_references,
    asks_for_solution,
    exploration_of_blocks,
    request_kind,
    violated_markers,
    with_turn_calls,
)
from minerva_api.agent.tools import ToolContext, execute
from minerva_api.agent.toolsets import groups_in_text
from minerva_api.agent.turn_context import turn_context
from minerva_engine import Engine
from minerva_engine.notation.models import InputCode
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase
from minerva_knowledge.problems import disclosure_markers, list_problems

FAST = AgentLimits(retry_delay_seconds=0)
BRACH = "brachistochrone_classical"
CHAIN = "hanging_chain"


@pytest.fixture(scope="module")
def base() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def ctx_for(
    base: ToolContext, *messages: str, state: ExplorationState | None = None
) -> ToolContext:
    c = ToolContext(engine=base.engine, kb=base.kb)
    c.user_messages = list(messages)
    c.exploration = state or ExplorationState()
    return c


# --- the classifier, both directions -----------------------------------------------------------------------------
KINDS = {
    "Explore the tautochrone problem": "explore",
    "Let's explore the brachistochrone": "explore",
    "I want to solve it myself": "explore",
    "I will solve it myself, thanks": "explore",
    "Can you show me a hint?": "hint",
    "give me a hint please": "hint",
    "I'm stuck, where do I start?": "hint",
    "Give me a hint without spoiling the solution": "hint",
    "I don't need the solution, just a hint": "hint",
    "Show me the solution": "solve",
    "Tell me the full solution": "solve",
    "what is the solution to the tautochrone problem?": "solve",
    "Can I see the answer?": "solve",
    "Please just solve it for me": "solve",
    "I want you to solve it": "solve",
    "No hints, just the solution": "solve",
    "check my solution: y = x^2": "verify",
    "Is my derivation correct? I got T = 2 pi sqrt(a/g)": "verify",
    "Where did I go wrong?": "verify",
    "Can you check whether my step is right?": "verify",
    "Verify that y=cos x satisfies y''=-y": "verify",
    "give the integral for the descent time but do not evaluate it": "compute",
    "Write the ODE, don't solve it": "compute",
    "Compute the derivative of x^2": "compute",
    "what is the solution set of x^2=1": "compute",
    "what is the solution of the ODE y'=y": "compute",
    # traps: negations and look-alikes are not requests
    "no hints please": "other",
    "Please don't give me a hint": "other",
    "I don't want the solution": "other",
    "don't give me the solution": "other",
    "Please don't give hints, spoilers or the solution": "other",
    "I'd rather not see the solution yet": "other",
    "Before you give me the solution let me try": "other",
    "What is the answer to 2+2?": "other",
    "Hello": "other",
}


@pytest.mark.parametrize(("text", "kind"), sorted(KINDS.items()))
def test_request_kind(text: str, kind: str) -> None:
    assert request_kind(text) == kind


def test_negated_requests_do_not_open_the_gates() -> None:
    for text in ("I don't want the solution", "No hints please", "Please don't give me a hint"):
        assert not asks_for_solution(text) or "hint" in text.lower()
    assert not asks_for_hint("No hints please")
    assert not asks_for_hint("I don't want the solution")
    assert not asks_for_solution("I don't want the solution to the brachistochrone problem")
    assert asks_for_solution("Show me the solution")
    assert asks_for_hint("a hint, please")


def test_references_request() -> None:
    for text in (
        "What should I read about it?",
        "Can you list references?",
        "Where can I learn more?",
    ):
        assert asks_for_references(text), text
    for text in (
        "no references please",
        "the source of the error is a typo",
        "Describe the problem",
    ):
        assert not asks_for_references(text), text


# --- the gates ---------------------------------------------------------------------------------------------------
def test_hint_needs_a_request(base: ToolContext) -> None:
    c = ctx_for(base, "Tell me about the brachistochrone problem")
    out = execute("exploration_problem", {"action": "hint", "problem": BRACH}, c)
    assert out.status == "not_requested"
    assert out.reason_code == InputCode.HINT_NOT_REQUESTED.value
    assert out.card.type == "error"


def test_hint_level_is_the_server_s(base: ToolContext) -> None:
    c = ctx_for(base, "Give me a hint on the brachistochrone")
    first = execute("exploration_problem", {"action": "hint", "problem": BRACH}, c)
    assert first.status == "ok" and first.card.data["hint"]["level"] == 1
    # there is no level argument for the model to pass
    assert "level" not in ExplorationArgs.model_fields
    state = exploration_of_blocks([[{"kind": "card", "card": first.card.model_dump(mode="json")}]])
    assert state.hints[BRACH] == 1
    c2 = ctx_for(base, "Give me a hint", "Another hint please", state=state)
    second = execute("exploration_problem", {"action": "hint", "problem": BRACH}, c2)
    assert second.card.data["hint"]["level"] == 2


def test_one_hint_per_turn(base: ToolContext) -> None:
    c = ctx_for(base, "A hint please")
    c.exploration = with_turn_calls(
        ExplorationState(), [({"action": "hint", "problem": BRACH}, "ok")]
    )
    out = execute("exploration_problem", {"action": "hint", "problem": BRACH}, c)
    assert out.status == "not_requested"
    assert out.reason_code == InputCode.HINT_ALREADY_GIVEN.value


def test_a_refused_call_is_not_a_delivered_hint() -> None:
    state = with_turn_calls(
        ExplorationState(), [({"action": "hint", "problem": BRACH}, "not_requested")]
    )
    assert state.hints.get(BRACH, 0) == 0 and not state.hinted_this_turn


def test_hints_run_out(base: ToolContext) -> None:
    n = next(p.n_hints for p in list_problems() if p.id == BRACH)
    state = ExplorationState(frozenset({BRACH}), {BRACH: n})
    out = execute(
        "exploration_problem",
        {"action": "hint", "problem": BRACH},
        ctx_for(base, "one more hint", state=state),
    )
    assert out.status == "ok" and out.card.data.get("exhausted")
    assert "hint" not in out.card.data or not out.card.data.get("hint")


def test_solution_needs_an_explicit_request(base: ToolContext) -> None:
    for text in ("Tell me about the problem", "I don't want the solution", "A hint please"):
        out = execute(
            "exploration_problem", {"action": "solution", "problem": BRACH}, ctx_for(base, text)
        )
        assert out.status == "not_requested", text
        assert out.reason_code == InputCode.SOLUTION_NOT_REQUESTED.value
    ok = execute(
        "exploration_problem",
        {"action": "solution", "problem": BRACH},
        ctx_for(base, "Show me the full solution"),
    )
    assert ok.status == "ok" and ok.card.data["solution"]


def test_references_gate_and_the_withheld_rule(base: ToolContext) -> None:
    refused = execute(
        "exploration_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "Describe it"),
    )
    assert refused.reason_code == InputCode.REFERENCES_NOT_REQUESTED.value
    asked = execute(
        "exploration_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "What should I read?"),
    )
    assert asked.status == "ok"
    withheld = asked.card.data["withheld"]
    # asked for the solution too: nothing is withheld
    both = execute(
        "exploration_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "Show me the solution and the references"),
    )
    assert both.card.data["withheld"] == 0
    # two hints delivered also lifts the withholding
    two = execute(
        "exploration_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "references?", state=ExplorationState(frozenset({CHAIN}), {CHAIN: 2})),
    )
    assert two.card.data["withheld"] == 0
    assert withheld >= two.card.data["withheld"]


def test_list_and_statement_need_no_request(base: ToolContext) -> None:
    c = ctx_for(base, "hello")
    assert execute("exploration_problem", {"action": "list"}, c).status == "ok"
    out = execute("exploration_problem", {"action": "statement", "problem": BRACH}, c)
    assert out.status == "ok" and out.card.type == "problem"


# --- state from stored cards, and the pin ---------------------------------------------------------------------
@dataclass
class Stored:
    role: str
    content: dict[str, Any]


def test_turn_context_reads_hints_from_stored_cards(base: ToolContext) -> None:
    c = ctx_for(base, "A hint")
    card = execute("exploration_problem", {"action": "hint", "problem": BRACH}, c).card.model_dump(
        mode="json"
    )
    previous = [
        Stored("user", {"text": "A hint"}),
        Stored("assistant", {"text": "Here.", "blocks": [{"kind": "card", "card": card}]}),
    ]
    tc = turn_context(previous, "Another hint please")
    assert tc.exploration.hints == {BRACH: 1} and tc.exploration.hint_level(BRACH) == 1
    # a conversation without such a card has no exploration state, and its agent kwargs are as before
    plain = turn_context(
        [Stored("user", {"text": "hi"}), Stored("assistant", {"text": "hello", "blocks": []})], "x"
    )
    assert not plain.exploration.active


# --- the disclosure guard ----------------------------------------------------------------------------------------
def run(
    llm: ReplayLLM, base: ToolContext, user: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    c = ctx_for(base, user)

    async def go() -> list[dict[str, Any]]:
        return [e async for e in run_agent(llm, [{"role": "user", "content": user}], c, FAST)]

    events = asyncio.run(go())
    return next(e["data"] for e in events if e["event"] == "message"), events


EXPLORE = "Let's explore the classical brachistochrone problem."
STATEMENT = call("exploration_problem", {"action": "statement", "problem": BRACH})


def shown(events: list[dict[str, Any]]) -> str:
    return "".join(e["data"]["delta"] for e in events if e["event"] == "text")


def test_a_clean_reply_passes(base: ToolContext) -> None:
    llm = ReplayLLM(
        [STATEMENT, say("Here is the setting: a bead slides without friction between two points.")]
    )
    msg, events = run(llm, base, EXPLORE)
    assert "bead slides" in shown(events) and msg["debug"].get("disclosure_guard", 0) == 0


def test_a_reply_that_reveals_is_asked_again_once(base: ToolContext) -> None:
    llm = ReplayLLM(
        [
            STATEMENT,
            say("The answer is a cycloid, of course."),
            say("Here is the setting of the problem."),
        ]
    )
    msg, events = run(llm, base, EXPLORE)
    text = shown(events)
    assert "cycloid" not in text and "setting of the problem" in text
    assert msg["debug"]["disclosure_guard"] == 1
    # the re-ask carries the fixed note and no tools
    assert llm.tools_seen[-1] == []
    for event in msg["debug"]["events"]:
        assert "cycloid" not in str(event)


def test_a_reply_that_still_reveals_is_replaced(base: ToolContext) -> None:
    llm = ReplayLLM([STATEMENT, say("It is a cycloid."), say("Yes, a cycloid indeed.")])
    msg, events = run(llm, base, EXPLORE)
    assert shown(events) == HELD_BACK
    assert "cycloid" not in str(msg["debug"])
    assert [e for e in msg["debug"]["events"] if e["event"] == "agent.disclosure"][-1][
        "held_as"
    ] == "replaced"


def test_what_the_user_wrote_is_not_a_disclosure(base: ToolContext) -> None:
    llm = ReplayLLM(
        [STATEMENT, say("You mention a cycloid; I cannot say whether that is the answer.")]
    )
    _msg, events = run(llm, base, "Let's explore the brachistochrone: is a cycloid involved?")
    assert "cycloid" in shown(events)


def test_a_solution_request_allows_the_markers(base: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("exploration_problem", {"action": "solution", "problem": BRACH}),
            say("The curve is a cycloid."),
        ]
    )
    msg, events = run(llm, base, "Show me the full solution of the brachistochrone problem.")
    assert "cycloid" in shown(events) and msg["debug"].get("disclosure_guard", 0) == 0


def test_markers_unlock_with_the_hint_level() -> None:
    markers = {m.pattern: m.first_allowed for m in disclosure_markers(BRACH)}
    gated = next(p for p, f in markers.items() if isinstance(f, int))
    sample = {"Snell": "Snell's law"}.get(gated, gated.replace("\\b", ""))
    low = violated_markers(sample, ExplorationState(frozenset({BRACH})), [], disclosure_markers)
    high = violated_markers(
        sample, ExplorationState(frozenset({BRACH}), {BRACH: 9}), [], disclosure_markers
    )
    assert low >= 1 and high == 0


# --- group keywords ------------------------------------------------------------------------------------------------
def test_exploration_group_loads_for_problem_talk_only() -> None:
    assert "exploration" in groups_in_text("Let's explore the tautochrone problem")
    assert "exploration" in groups_in_text("Is the hanging chain a catenary?")
    assert "exploration" not in groups_in_text("explore the data in this table")
    assert "exploration" not in groups_in_text("Simplify (x^2-1)/(x-1)")
