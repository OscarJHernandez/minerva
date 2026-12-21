"""A reply that reuses the name of a verified quantity with a provably different right side is shown as
differing from the tool's equation (QA re-test): before, only `debug.claims` said `mismatch` and the reader
saw a plain "not checked" mark. It stays unchecked, never contradicted."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from minerva_api.agent.events import Segment
from minerva_api.agent.llm import Chunk, ToolCall, Usage
from minerva_api.agent.loop import AgentLimits, run_agent
from minerva_api.agent.tools import ToolContext
from minerva_api.tutorqa.minerva import render_reply
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

FERMI_XI = {
    "action": "derive",
    "system": {
        "kind": "occupation",
        "statistics": "fermi",
        "levels": [{"energy": "epsilon", "degeneracy": "2"}],
        "mu": "mu",
    },
    "ensemble": "grand_canonical",
    "quantities": ["Xi", "N"],
    "assumptions": {"epsilon": ["positive"], "mu": ["real"]},
}
RIGHT = r"\Xi = \left(1 + \mathrm{e}^{-\beta(\epsilon - \mu)}\right)^{2}"
WRONG = r"\Xi = 1 + 2 \mathrm{e}^{-\beta(\epsilon - \mu)}"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def turn(ctx: ToolContext, call: ToolCall, reply: str) -> dict[str, Any]:
    class Model:
        name = "scripted"
        provider = "test"

        async def chat(self, messages: Any, tools: Any) -> Any:
            if messages[-1]["role"] == "user":
                yield Chunk(tool_calls=[call])
            else:
                yield Chunk(text=reply)
            yield Chunk(usage=Usage(finish_reason="stop"))

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": "Grand partition function of the fermion level?"}]
        limits = AgentLimits(max_seconds=120, max_thinking_seconds=None)
        return [e async for e in run_agent(Model(), history, ctx, limits)]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


def formulas(message: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        s["value"]: s
        for b in message["blocks"]
        if b["kind"] == "text"
        for s in b["segments"]
        if s["type"] != "text"
    }


def test_a_restated_quantity_that_differs_is_shown_as_differing(ctx: ToolContext) -> None:
    message = turn(
        ctx,
        ToolCall("statistical_mechanics", FERMI_XI),
        f"So $${RIGHT}$$ and, expanded, $${WRONG}$$",
    )
    shown = formulas(message)
    assert shown[RIGHT]["status"] == "from_tool"
    assert "differs" not in shown[RIGHT]  # the stored shape of every other segment is unchanged
    wrong = shown[WRONG]
    assert (
        wrong["status"] == "unchecked"
    )  # never "contradicted": the rule is mismatch, not a refutation
    assert wrong["differs"] is True
    assert "Verification note" in message["text"]
    assert "verified result" in wrong["note"] and "\\Xi" in wrong["note"]
    rule = {c["value"]: c["evidence_rule"] for c in message["debug"]["claims"]}
    assert rule[WRONG] == "mismatch"
    # the reader of the QA harness sees it too, not only "not checked"
    text = render_reply(message)
    assert "[differs from a result Minerva verified:" in text


def test_a_segment_round_trips_with_and_without_the_flag() -> None:
    plain = Segment(type="math", value="a = b", status="unchecked")
    assert "differs" not in plain.model_dump()
    flagged = Segment(type="math", value="a = b", status="unchecked", differs=True, note="n")
    assert Segment.model_validate(flagged.model_dump()).differs is True


# --- QA re-test: statistical-mechanics quantities read as matrices -------------------------------------------

# Restated in another order, so they are linked by the claim check, not by spelling.
MATRIX_SENTENCE = (
    r"With the transfer matrix, $\Xi = \left(\mathrm{e}^{-\beta(\epsilon - \mu)} + 1\right)^{2}$ and "
    r"$\langle N \rangle = \frac{2}{1 + \mathrm{e}^{\beta\epsilon - \beta\mu}}$."
)


def test_a_matrix_sentence_does_not_make_verified_statmech_quantities_matrices(
    ctx: ToolContext,
) -> None:
    """The reply's word "matrix" made every capital of its formulas (`Xi`, `N`) a matrix, so the claims about
    the verified Xi and <N> were skipped as "mentions a declared matrix". (<N> itself is not read by the claim
    parser, `\\langle` is unsupported, so only the reason changes for it.)"""
    message = turn(ctx, ToolCall("statistical_mechanics", FERMI_XI), MATRIX_SENTENCE)
    claims = message["debug"]["claims"]
    assert len(claims) == 2
    assert all("matri" not in str(c["detail"]) for c in claims), claims
    xi = next(c for c in claims if c["value"].startswith("\\Xi"))
    assert xi["status"] == "supported"
    assert formulas(message)[xi["value"]]["status"] == "from_tool"


def test_the_next_turn_does_not_read_them_as_matrices_either() -> None:
    from minerva_api.agent.turn_context import declarations_of

    step = {
        "name": "statistical_mechanics",
        "status": "ok",
        "arguments": {
            "system": {"kind": "chain", "states": ["1", "-1"], "bond": "-J*s*t", "length": "N"},
            "assumptions": {"J": ["real"], "N": ["integer", "positive"]},
        },
        "formula_roles": {
            r"Z = \lambda_{+}^{N} + \lambda_{-}^{N}": "statmech_quantity",
            r"\langle N \rangle = 2": "statmech_quantity",
        },
    }
    reply = r"With the transfer matrix $T$, $Z = \mathrm{tr}\, T^N$ for a ring of $N$ sites."
    entries = [("user", "Ising ring?"), ("assistant", reply)]
    prior = set(declarations_of([step], entries).prior_matrices)
    assert "T" in prior  # the transfer matrix itself is still a matrix for the claim checker
    assert not {"N", "Z", "J"} & prior
    # a user who calls N a matrix is believed
    said = [("user", "Let $N$ be a matrix."), ("assistant", reply)]
    assert "N" in set(declarations_of([step], said).prior_matrices)
    # a refused statmech call types nothing
    refused = {**step, "status": "parse_error"}
    assert "N" in set(declarations_of([refused], entries).prior_matrices)


def test_plain_e_links_to_the_verified_exponential(ctx: ToolContext) -> None:
    plain = r"\Xi = (1 + e^{-\beta(\epsilon-\mu)})^2"
    message = turn(
        ctx, ToolCall("statistical_mechanics", FERMI_XI), "The result is $$" + plain + "$$"
    )
    segment = formulas(message)[plain]
    assert not segment.get("differs")
    assert segment["status"] == "from_tool"
