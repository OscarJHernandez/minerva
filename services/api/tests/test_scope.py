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
    HELD_BACK_STATEMENT,
    VERIFY_NOTE,
    ExplorationState,
    asks_for_hint,
    asks_for_references,
    asks_for_solution,
    exploration_of_blocks,
    mentioned_problems,
    request_kind,
    verify_note_due,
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
from minerva_knowledge.problems import (
    disclosure_markers,
    list_problems,
    resolve_named,
    variants_named,
)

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


def test_which_shape_it_takes_asks_for_the_answer() -> None:
    assert asks_for_solution("A rope hangs between two hooks. What shape does it take?")
    assert asks_for_solution("which curve will the soap film between the rings form")
    for text in (
        "what shape does it take? I want to find it myself, just give me a hint",
        "How do I set up the problem of the shape it takes?",
        "don't tell me what shape it takes",
    ):
        assert request_kind(text) != "solve", text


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
    out = execute("classic_problem", {"action": "hint", "problem": BRACH}, c)
    assert out.status == "not_requested"
    assert out.reason_code == InputCode.HINT_NOT_REQUESTED.value
    assert out.card.type == "error"


def test_hint_level_is_the_server_s(base: ToolContext) -> None:
    c = ctx_for(base, "Give me a hint on the brachistochrone")
    first = execute("classic_problem", {"action": "hint", "problem": BRACH}, c)
    assert first.status == "ok" and first.card.data["hint"]["level"] == 1
    # there is no level argument for the model to pass
    assert "level" not in ExplorationArgs.model_fields
    state = exploration_of_blocks([[{"kind": "card", "card": first.card.model_dump(mode="json")}]])
    assert state.hints[BRACH] == 1
    c2 = ctx_for(base, "Give me a hint", "Another hint please", state=state)
    second = execute("classic_problem", {"action": "hint", "problem": BRACH}, c2)
    assert second.card.data["hint"]["level"] == 2


def test_one_hint_per_turn(base: ToolContext) -> None:
    c = ctx_for(base, "A hint please")
    c.exploration = with_turn_calls(
        ExplorationState(), [({"action": "hint", "problem": BRACH}, "ok")]
    )
    out = execute("classic_problem", {"action": "hint", "problem": BRACH}, c)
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
        "classic_problem",
        {"action": "hint", "problem": BRACH},
        ctx_for(base, "one more hint", state=state),
    )
    assert out.status == "ok" and out.card.data.get("exhausted")
    assert "hint" not in out.card.data or not out.card.data.get("hint")


def test_solution_needs_an_explicit_request(base: ToolContext) -> None:
    for text in ("Tell me about the problem", "I don't want the solution", "A hint please"):
        out = execute(
            "classic_problem", {"action": "solution", "problem": BRACH}, ctx_for(base, text)
        )
        assert out.status == "not_requested", text
        assert out.reason_code == InputCode.SOLUTION_NOT_REQUESTED.value
    ok = execute(
        "classic_problem",
        {"action": "solution", "problem": BRACH},
        ctx_for(base, "Show me the full solution"),
    )
    assert ok.status == "ok" and ok.card.data["solution"]


def test_references_gate_and_the_withheld_rule(base: ToolContext) -> None:
    refused = execute(
        "classic_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "Describe it"),
    )
    assert refused.reason_code == InputCode.REFERENCES_NOT_REQUESTED.value
    asked = execute(
        "classic_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "What should I read?"),
    )
    assert asked.status == "ok"
    withheld = asked.card.data["withheld"]
    # asked for the solution too: nothing is withheld
    both = execute(
        "classic_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "Show me the solution and the references"),
    )
    assert both.card.data["withheld"] == 0
    # two hints delivered also lifts the withholding
    two = execute(
        "classic_problem",
        {"action": "references", "problem": CHAIN},
        ctx_for(base, "references?", state=ExplorationState(frozenset({CHAIN}), {CHAIN: 2})),
    )
    assert two.card.data["withheld"] == 0
    assert withheld >= two.card.data["withheld"]


def test_statement_needs_no_request_and_takes_the_users_name(base: ToolContext) -> None:
    c = ctx_for(base, "hello")
    out = execute("classic_problem", {"action": "statement", "problem": "the tautochrone"}, c)
    assert out.status == "ok" and out.card.type == "problem"
    assert out.card.data["action"] == "statement"
    assert out.card.data["problem"] == "tautochrone_classical"  # the card carries the resolved id
    out = execute("classic_problem", {"action": "statement", "problem": BRACH}, c)
    assert out.status == "ok" and out.card.data["problem"] == BRACH


def test_the_tool_cannot_list_or_browse() -> None:
    assert "list" not in ExplorationArgs.model_fields["action"].annotation.__args__  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        ExplorationArgs(action="list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExplorationArgs(action="statement")  # type: ignore[call-arg]


def test_a_name_that_is_not_stored_is_an_answer_that_asks_for_formulation(
    base: ToolContext,
) -> None:
    c = ctx_for(base, "State the fastest descent through a tunnel in the Earth")
    out = execute(
        "classic_problem",
        {"action": "statement", "problem": "fastest descent through a tunnel in the Earth"},
        c,
    )
    assert out.status == "ok" and out.error_category is None and out.arguments_valid
    assert out.card.data["action"] == "not_stored" and "problem" not in out.card.data
    text = out.for_model
    assert "no stored statement" in text and "formulate" in text
    assert "do not invent a reference" in text and "do not assume a solution exists" in text
    # nothing of the collection is named
    assert not any(p.title in text or p.id in text for p in list_problems())
    # the same for a hint request: no problem, nothing to give, still an answer
    hint = execute(
        "classic_problem",
        {"action": "hint", "problem": "the three body problem"},
        ctx_for(base, "a hint on the three body problem"),
    )
    assert hint.status == "ok" and hint.card.data["action"] == "not_stored"


def test_an_ambiguous_name_lists_only_the_titles_it_matches(base: ToolContext) -> None:
    out = execute(
        "classic_problem",
        {"action": "statement", "problem": "the isochrone"},
        ctx_for(base, "state the isochrone"),
    )
    assert out.status == "ok" and out.card.data["action"] == "ambiguous"
    titles = {
        p.title
        for p in list_problems()
        if p.id in {"tautochrone_classical", "spherical_potential_radial_period_energy_only"}
    }
    assert set(out.card.data["candidates"]) == titles
    assert all(t in out.for_model for t in titles)
    others = [p.title for p in list_problems() if p.title not in titles]
    assert not any(t in out.for_model for t in others)
    assert "Ask the user which" in out.for_model
    # a bare name with an unknown qualifier: the one candidate, not a statement
    torus = execute(
        "classic_problem",
        {"action": "statement", "problem": "the brachistochrone on a torus"},
        ctx_for(base, "state the brachistochrone on a torus"),
    )
    assert torus.card.data["action"] == "ambiguous"
    assert torus.card.data["candidates"] == ["Quickest descent between two points"]


def test_hint_solution_references_resolve_the_same_name(base: ToolContext) -> None:
    for action, text in (
        ("hint", "give me a hint on Dido's problem"),
        ("solution", "show me the solution of Dido's problem"),
        ("references", "what should I read about Dido's problem?"),
    ):
        out = execute(
            "classic_problem", {"action": action, "problem": "Dido's problem"}, ctx_for(base, text)
        )
        assert out.status == "ok" and out.card.data["problem"] == "dido_isoperimetric", action
    # the gates are unchanged for a name
    refused = execute(
        "classic_problem",
        {"action": "solution", "problem": "Dido's problem"},
        ctx_for(base, "Describe Dido's problem"),
    )
    assert refused.status == "not_requested"


def test_turn_calls_with_a_name_count_for_the_resolved_problem() -> None:
    state = with_turn_calls(
        ExplorationState(),
        [
            ({"action": "hint", "problem": "the brachistochrone"}, "ok"),
            ({"action": "statement", "problem": "the three body problem"}, "ok"),
            ({"action": "statement", "problem": "the isochrone"}, "ok"),
        ],
    )
    assert state.active == {BRACH} and state.hints == {BRACH: 1}
    assert state.hinted_this_turn == {BRACH}


# --- state from stored cards, and the pin ---------------------------------------------------------------------
@dataclass
class Stored:
    role: str
    content: dict[str, Any]


def test_turn_context_reads_hints_from_stored_cards(base: ToolContext) -> None:
    c = ctx_for(base, "A hint")
    card = execute("classic_problem", {"action": "hint", "problem": BRACH}, c).card.model_dump(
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
STATEMENT = call("classic_problem", {"action": "statement", "problem": BRACH})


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
    assert shown(events) == HELD_BACK_STATEMENT  # the card already shows the statement: say so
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
            call("classic_problem", {"action": "solution", "problem": BRACH}),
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


# --- live QA, 2026-12-08: variants, answer requests, gate text, leaks without a tool call, verify ------------------
INV_SQ = "brachistochrone_inverse_square"
INV_SQ_ASK = (
    "In the brachistochrone with an inverse-square attracting centre, give me the closed-form equation of "
    "the quickest curve as an elementary function."
)


def test_a_bare_name_takes_the_variant_the_user_named() -> None:
    assert INV_SQ in {v.id for v in variants_named("brachistochrone")}
    assert resolve_named("brachistochrone", INV_SQ_ASK).match == INV_SQ
    # without qualifiers, or with an unrelated message, the bare name keeps its problem
    assert resolve_named("brachistochrone", "State the brachistochrone.").match == BRACH
    # the context never moves the match to a problem of another name
    assert (
        resolve_named("brachistochrone", "the tautochrone in an inverse-square field").match
        == BRACH
    )


def test_the_tool_states_the_named_variant_and_lists_the_others(base: ToolContext) -> None:
    out = execute(
        "classic_problem",
        {"action": "statement", "problem": "brachistochrone"},
        ctx_for(base, INV_SQ_ASK),
    )
    assert out.status == "ok" and out.card.data["problem"] == INV_SQ
    plain = execute(
        "classic_problem",
        {"action": "statement", "problem": "brachistochrone"},
        ctx_for(base, "State the brachistochrone."),
    )
    assert plain.card.data["problem"] == BRACH
    assert "Other stored problems under this name" in plain.for_model
    assert "never say one of these is not stored" in plain.for_model
    assert "do not retype it" in plain.for_model


@pytest.mark.parametrize(
    "text",
    [
        INV_SQ_ASK,
        "what is the optimal curve?",
        "which curve is the fastest?",
        "show me the explicit curve",
        "Derive the brachistochrone curve.",
        "can you find the fastest path",
    ],
)
def test_asking_for_the_answer_object_is_a_solution_request(text: str) -> None:
    assert request_kind(text) == "solve"


@pytest.mark.parametrize(
    "text",
    [
        "write the equation of motion",
        "write the descent-time integral, do not evaluate it",
        "don't tell me the optimal curve",
        "I want to find the optimal curve myself",
        "check the equation of the curve I found",
        "is my curve the fastest?",
        "let me find the fastest path",
        "I will derive the brachistochrone curve",
    ],
)
def test_look_alikes_of_the_answer_object_are_not(text: str) -> None:
    assert request_kind(text) != "solve"


def test_a_refusal_card_shows_the_user_no_gate_instruction(base: ToolContext) -> None:
    for action, text in (
        ("solution", "Tell me about it"),
        ("hint", "Tell me about it"),
        ("references", "hi"),
    ):
        out = execute("classic_problem", {"action": action, "problem": BRACH}, ctx_for(base, text))
        assert out.status == "not_requested"
        shown_to_user = out.card.data["message"]
        assert "Do not" not in shown_to_user and "available" in shown_to_user.lower(), action
        assert out.for_model.startswith("not shown: the user's latest message")


def test_a_named_problem_is_guarded_before_any_tool_call() -> None:
    assert BRACH in mentioned_problems(["Let's explore the brachistochrone problem."])
    state = ExplorationState()
    reveal = "The answer is a cycloid."
    assert (
        violated_markers(reveal, state, ["Explore the brachistochrone."], disclosure_markers) >= 1
    )
    assert (
        violated_markers(
            reveal, state, ["Is my step for the brachistochrone right?"], disclosure_markers
        )
        >= 1
    )
    # computing or asking for the solution is the user's call; an unrelated chat is not guarded
    assert (
        violated_markers(reveal, state, ["Derive the brachistochrone curve."], disclosure_markers)
        == 0
    )
    assert (
        violated_markers(
            reveal, state, ["Show me the solution of the brachistochrone."], disclosure_markers
        )
        == 0
    )
    assert violated_markers(reveal, state, ["Hello"], disclosure_markers) == 0


def test_a_check_of_the_users_step_gets_the_verdict_note(base: ToolContext) -> None:
    assert verify_note_due(["Is my first integral right? I got F - y' F_{y'} = -1/sqrt(y)"])
    assert not verify_note_due(["Show me the solution"])
    llm = ReplayLLM(
        [call("check_identity", {"equation": "x^2 - 1 = (x-1)(x+1)"}), say("It holds.")]
    )
    run(llm, base, "Can you check whether my step x^2 - 1 = (x-1)(x+1) is right?")
    tool_messages = [m for m in llm.seen[-1] if m.get("role") == "tool"]
    assert tool_messages and VERIFY_NOTE in tool_messages[-1]["content"]


# --- the handbook is not a way around the guard ----------------------------------------------------------------
TAUTO = "tautochrone_classical"
EXPLORE_TAUTO = "Let's explore the classical tautochrone problem."
TAUTO_STATEMENT = call("classic_problem", {"action": "statement", "problem": TAUTO})


def test_a_handbook_card_that_would_reveal_is_withheld(base: ToolContext) -> None:
    # `mech.cycloid_arc_length` names the curve and states s^2 = 8 a y: a card is shown as it is, so the
    # reply guard alone would never see it.
    llm = ReplayLLM(
        [
            TAUTO_STATEMENT,
            call("get_entry", {"id": "mech.cycloid_arc_length"}),
            say("The handbook has the following entry, shown above."),
        ]
    )
    msg, events = run(llm, base, EXPLORE_TAUTO)
    cards = [e["data"] for e in events if e["event"] == "card" and e["data"]["tool"] == "get_entry"]
    assert cards and cards[0]["type"] == "error"
    # An opaque hexadecimal card id can contain "8a" by chance.
    visible = str([{key: value for key, value in card.items() if key != "id"} for card in cards])
    assert "cycloid" not in visible.lower() and "8a" not in visible.replace(" ", "")
    assert "cycloid" not in str(msg["debug"]).lower()


def test_a_handbook_search_that_would_reveal_is_withheld(base: ToolContext) -> None:
    llm = ReplayLLM(
        [
            TAUTO_STATEMENT,
            call("search_handbook", {"query": "cycloid arc length"}),
            say("A hint or the solution is available on request."),
        ]
    )
    _msg, events = run(llm, base, EXPLORE_TAUTO)
    cards = [
        e["data"] for e in events if e["event"] == "card" and e["data"]["tool"] == "search_handbook"
    ]
    assert cards and cards[0]["type"] == "error"
    assert "cycloid" not in str(cards).lower()


def test_a_reply_quoting_the_cycloid_entry_is_held(base: ToolContext) -> None:
    llm = ReplayLLM(
        [
            TAUTO_STATEMENT,
            say("By the handbook, $s = 4a\\sin(\\theta/2)$ on the cycloid, so $s^2 = 8ay$."),
            say("It is a cycloid with s^2 = 8 a y."),
        ]
    )
    msg, events = run(llm, base, EXPLORE_TAUTO)
    assert shown(events) == HELD_BACK_STATEMENT
    assert msg["debug"]["disclosure_guard"] >= 1


def test_the_cycloid_entry_matches_markers_until_the_solution_is_delivered(
    base: ToolContext,
) -> None:
    text = "Cycloid arc length: s = 4a sin(theta/2), s^2 = 8 a y"
    early = ExplorationState(frozenset({TAUTO}))
    late = ExplorationState(frozenset({TAUTO}), solutions=frozenset({TAUTO}))
    assert violated_markers(text, early, [], disclosure_markers) >= 1
    assert violated_markers(text, late, [], disclosure_markers) == 0
