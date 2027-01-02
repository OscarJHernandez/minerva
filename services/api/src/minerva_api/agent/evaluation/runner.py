"""Run benchmark cases through the real agent loop and score them.

The model client is injected: an Ollama host for a real evaluation, a `ReplayLLM` for the fast
deterministic tests. Tools, verification and claim checking are always the real ones.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from ..llm import LLMClient
from ..loop import AgentLimits, TurnInfo, run_agent
from ..params import EffectiveParams
from ..tools import ToolContext
from ..turn_context import HISTORY_MESSAGES, declarations_of, turn_context
from .cases import EvalCase
from .grounding import catalog_of, measure
from .hybrid import HybridPlan
from .score import CaseResult, FailureClass, Observation, combine, score_case

ProgressFn = Callable[[CaseResult], None]
# Called with every live turn: case id, repeat, turn number (1-based), the prompt, what happened, whether it passed.
TurnFn = Callable[[str, int, int, str, Observation, bool], None]
_CONVERSATION_ENDERS = frozenset({FailureClass.MODEL_HOST, FailureClass.NO_REPLY})


def plain_declarations(history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The declarations the loop gets for a conversation of plain messages (a case without stored turns), by the
    function the chat route uses (`turn_context.declarations_of`); `test_declaration_parity.py` compares the two."""
    entries = [(str(m["role"]), str(m.get("content", ""))) for m in history]
    return declarations_of([], entries)._asdict()


def _plain_messages(history: Sequence[Mapping[str, Any]]) -> list[Any]:
    """A case's plain-text history as stored messages: text only, no tool calls, cards or numbers."""
    return [
        SimpleNamespace(role=str(m["role"]), content={"text": str(m.get("content", ""))})
        for m in history
    ]


async def observe(
    llm: LLMClient,
    case: EvalCase,
    ctx: ToolContext,
    limits: AgentLimits,
    grace_seconds: float = 30.0,
    stored: Sequence[Any] = (),
    params: EffectiveParams | None = None,
    routing: bool = False,
    on_visible_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    semantic_tools: bool = False,
    hybrid: HybridPlan | None = None,
    on_full_ending: Callable[[list[dict[str, Any]]], None] | None = None,
) -> Observation:
    """Drive one turn and record what happened. Never raises: a crashed turn is an observation too.

    `stored` are the earlier messages of a live conversation (as the chat route stores them: the user's
    text, and the agent's answer with its trace and cards). The loop then gets exactly what the route would
    hand it for the next turn: the rebuilt history, verified results (`@r1`) and their restrictions,
    declared matrices and assumptions. Without it the case's own plain-text `history` is used.
    """
    # The chat route's own function: what the loop is handed for a turn is built from the earlier messages in
    # one place (`turn_context`), so a measurement is a measurement of what users get. A case without stored
    # turns has only plain text history: its messages stand in as stored messages with no tool calls.
    messages = list(stored) if stored else _plain_messages(case.history)
    turn = turn_context(
        messages,
        case.prompt,
        max_messages=params.history_messages if params else HISTORY_MESSAGES,
        max_tokens=params.history_tokens if params else None,
    )
    # This turn's own copy: a case run alongside must not see its messages or constants. `replace` is shallow: the
    # mutable fields (`matrices`, `matrix_sources`, `notation`, `numeric`, `statmech_answers`) are shared with the
    # caller's context. Only whole fields of the copy are assigned (`apply_to`); never edit one of those in place.
    ctx = replace(ctx)
    started = time.monotonic()
    if hybrid is not None:
        if semantic_tools or params is None or params.toolset != "auto":
            raise ValueError("hybrid retrieval requires auto without LSA-only augmentation")
        turn.prior_groups = hybrid.augment(turn.prior_groups, case.prompt)
    if semantic_tools:
        from .discovery import augment

        if params is None or params.toolset != "auto":
            raise ValueError("semantic tool evaluation requires automatic tool groups")
        turn.prior_groups = augment(turn.prior_groups, case.prompt)
    turn.apply_to(ctx)
    history = turn.history
    obs = Observation(toolset=params.toolset if params else "all")

    async def drive() -> None:
        async for event in run_agent(
            llm,
            history,
            ctx,
            limits,
            params=params,
            info=TurnInfo(routing=routing, on_full_ending=on_full_ending),
            **turn.agent_kwargs(),
        ):
            kind, data = event["event"], event["data"]
            if kind == "tool_call":
                obs.calls.append((data["name"], data["arguments"]))
                obs.call_ids.append(data["id"])
            elif kind == "card":
                obs.cards[data["id"]] = data
            elif kind == "message":
                obs.final = data
                if data.get("debug", {}).get("second_reply") == "took_second":
                    # The events so far were the first attempt's; what is scored is the reply that is shown.
                    obs.calls = [(t["name"], t["arguments"]) for t in data["trace"]]
                    obs.call_ids = [t["id"] for t in data["trace"]]
                    obs.cards = {b["card"]["id"]: b["card"] for b in data["blocks"] if b["card"]}
            elif kind == "error":
                obs.error = str(data.get("message", ""))
                obs.partial_trace = list(data.get("trace") or [])
                obs.partial_debug = data.get("debug")
            if on_visible_event is not None and kind in {"text", "tool_call", "card"}:
                on_visible_event(kind, data)

    try:
        # A timed-out model step can still emit a closing reply within the loop's wrap-up
        # budget. The watchdog allows that work and a separate margin for checks/cleanup.
        timeout = limits.longest_seconds + grace_seconds
        await asyncio.wait_for(drive(), timeout=timeout)
    except TimeoutError:
        obs.error = "the evaluation guard timeout fired"
    except Exception as exc:  # a crash is a result, not a reason to lose the other cases
        obs.error = f"{type(exc).__name__} in the agent loop"
    obs.seconds = time.monotonic() - started
    return obs


def _stored(prompt: str, final: dict[str, Any]) -> list[Any]:
    """A user message and the agent's answer, shaped like the chat route's stored messages."""
    return [
        SimpleNamespace(role="user", content={"text": prompt}),
        SimpleNamespace(role="assistant", content=final),
    ]


async def run_case(
    llm: LLMClient,
    ctx: ToolContext,
    case: EvalCase,
    limits: AgentLimits,
    repeat: int = 0,
    params: EffectiveParams | None = None,
    on_turn: TurnFn | None = None,
    routing: bool = False,
    semantic_tools: bool = False,
    hybrid: HybridPlan | None = None,
) -> CaseResult:
    """One case: its first turn, then each follow-up turn answered live on top of the earlier answers.

    A conversation that cannot continue (the earlier turn produced no answer) ends there and fails.
    """
    obs = await observe(
        llm,
        case,
        ctx,
        limits,
        params=params,
        routing=routing,
        semantic_tools=semantic_tools,
        hybrid=hybrid,
    )
    results = [score_case(case, obs, repeat)]
    catalog = catalog_of(ctx.kb)
    results[0].grounding = measure(obs.final, obs.calls, catalog, case.grounding)
    if on_turn is not None:
        on_turn(case.id, repeat, 1, case.prompt, obs, results[0].passed)
    stored: list[Any] = []
    previous_prompt, previous = case.prompt, obs
    for number, turn in enumerate(case.followups, start=2):
        # A turn the model host or the loop could not answer leaves nothing to build the next turn on: the
        # conversation ends there, and the case has already failed (its first turn is scored as such).
        if previous.final is None or results[-1].failure_class in _CONVERSATION_ENDERS:
            break
        stored += _stored(previous_prompt, previous.final)
        turn_case = turn.as_case(case, number)
        previous = await observe(
            llm,
            turn_case,
            ctx,
            limits,
            stored=stored,
            params=params,
            routing=routing,
            semantic_tools=semantic_tools,
            hybrid=hybrid,
        )
        previous_prompt = turn_case.prompt
        results.append(score_case(turn_case, previous, repeat))
        results[-1].grounding = measure(previous.final, previous.calls, catalog)
        if on_turn is not None:
            on_turn(case.id, repeat, number, turn_case.prompt, previous, results[-1].passed)
    combined = combine(results)
    combined.grounding = next((r.grounding for r in results if r.grounding is not None), None)
    return combined


async def run_suite(
    llm: LLMClient,
    ctx: ToolContext,
    cases: Sequence[EvalCase],
    limits: AgentLimits,
    *,
    repeats: int = 1,
    first_repeat: int = 0,
    parallel: int = 1,
    on_result: ProgressFn | None = None,
    params: EffectiveParams | None = None,
    on_turn: TurnFn | None = None,
    routing: bool = False,
    semantic_tools: bool = False,
    hybrid: HybridPlan | None = None,
) -> list[CaseResult]:
    """Every case `repeats` times; results come back in case order, then repeat order."""
    gate = asyncio.Semaphore(max(1, parallel))

    async def one(case: EvalCase, repeat: int) -> CaseResult:
        async with gate:
            result = await run_case(
                llm, ctx, case, limits, repeat, params, on_turn, routing, semantic_tools, hybrid
            )
        if on_result is not None:
            on_result(result)
        return result

    jobs = [one(case, first_repeat + repeat) for case in cases for repeat in range(max(1, repeats))]
    return list(await asyncio.gather(*jobs))


def filter_cases(
    cases: Sequence[EvalCase],
    *,
    ids: Sequence[str] = (),
    categories: Sequence[str] = (),
) -> list[EvalCase]:
    """Select cases by id or category; unknown names are an error, not a silently smaller suite."""
    known_ids = {c.id for c in cases}
    known_categories = {c.category for c in cases}
    if unknown := sorted(set(ids) - known_ids):
        raise ValueError(f"unknown case ids: {unknown}")
    if unknown := sorted(set(categories) - known_categories):
        raise ValueError(f"unknown categories: {unknown}")
    chosen = [
        c
        for c in cases
        if (not ids or c.id in ids) and (not categories or c.category in categories)
    ]
    if not chosen:
        raise ValueError("no case matches the selection")
    return chosen


def describe_limits(limits: AgentLimits) -> dict[str, Any]:
    return {
        "max_steps": limits.max_steps,
        "max_seconds": limits.max_seconds,
        "max_tool_calls": limits.max_tool_calls,
    }
