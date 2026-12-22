"""The `group_theory` tool: schema, wiring, what the model is shown, refusals, and that the card is not a formula.

The engine's correctness (hand-checked groups, wrong twins) is in `packages/engine/tests/test_groups.py`.
"""

from __future__ import annotations

import pytest
from minerva_api.agent.card_equations import EXCLUDED_WITH_REASON
from minerva_api.agent.prompts import GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_wiring() -> None:
    assert GROUP_TOOLS["groups"] == ("group_theory", "lie_algebra", "spin_multiplets")
    assert group_of("group_theory") == "groups" and "group_theory" not in CORE_TOOLS
    assert "group_theory" not in REFERENCEABLE_TOOLS
    assert "group" in EXCLUDED_WITH_REASON
    params = TOOLS["group_theory"].schema()["function"]["parameters"]
    assert params["required"] == ["action"]
    assert "Never invent" in params["properties"]["map"]["description"]
    assert "Never invent" in params["properties"]["subgroup"]["description"]


@pytest.mark.parametrize(
    "text",
    [
        "Is S_4 simple? List its normal subgroups.",
        "Show me the subgroups of D_4 and which are normal",
        "How many necklaces of 6 beads in 2 colours are there up to rotation and reflection?",
        "Why is every group of order 15 cyclic?",
        "Are Z4 and the Klein group isomorphic?",
        "Draw the Cayley table of S3 with cosets of A3",
        "What are the Sylow subgroups of A5?",
    ],
)
def test_the_students_questions_load_the_group(text: str) -> None:
    assert "groups" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Differentiate $x^2$ with respect to x",
        "Group the terms of this sum by parity",
        "Is the quintic x^5-x-1 solvable by radicals?",
    ],
)
def test_unrelated_text_does_not_load_the_group(text: str) -> None:
    assert "groups" not in groups_in_text(text)


def test_a_description_is_read_from_the_card_not_computed(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "describe", "group": "S3"}, ctx)
    assert out.status == "ok", out.for_model
    assert out.card.type == "group" and out.card.tool == "group_theory"
    assert out.card.data["describe"]["subgroup_total"] == 6
    assert "6 subgroups in 4 conjugacy classes" in out.for_model
    assert "never compose them yourself" in out.for_model
    assert "never a proof for other groups" in out.for_model
    assert out.known_latex == []


def test_a_non_normal_subgroup_shows_its_witness(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "subgroup", "group": "S3", "subgroup": "(1 2)"}, ctx)
    assert out.status == "ok"
    assert "NOT normal" in out.for_model and "witness:" in out.for_model


def test_a_wrong_map_is_refused_with_the_failing_pair(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "homomorphism", "group": "Z6", "map": "x mod 4"}, ctx)
    assert "NOT a homomorphism" in out.for_model and "4 does not divide 6" in out.for_model


def test_non_isomorphic_groups_name_the_differing_invariant(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "homomorphism", "group": "Z4", "target": "V4"}, ctx)
    assert "NOT isomorphic" in out.for_model and "exponent" in out.for_model


def test_burnside_is_confirmed_by_listing(ctx: ToolContext) -> None:
    out = execute(
        "group_theory",
        {"action": "action", "action_kind": "cube", "cube_set": "faces", "colours": 2},
        ctx,
    )
    assert "10 distinct colourings" in out.for_model and "confirmed by listing" in out.for_model


def test_the_order_action_separates_derived_from_looked_up(ctx: ToolContext) -> None:
    fifteen = execute("group_theory", {"action": "order", "n": 15}, ctx)
    assert "[derived]" in fifteen.for_model and "C_15" in fifteen.for_model
    eight = execute("group_theory", {"action": "order", "n": 8}, ctx)
    assert "looked up" in eight.for_model and "A000001" in eight.for_model


def test_refusals_are_answers_not_failures(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "describe", "group": "S9"}, ctx)
    assert out.status == "unsupported" and out.card.data["describe"] is None
    unknown = execute("group_theory", {"action": "describe", "group": "the monster"}, ctx)
    assert unknown.status == "parse_error" and "Accepted" in unknown.for_model


def test_character_table_and_decomposition_through_the_tool(ctx: ToolContext) -> None:
    out = execute("group_theory", {"action": "character_table", "group": "Q8"}, ctx)
    assert out.status == "ok" and out.card is not None and out.card.type == "group"
    assert "quaternionic" in out.for_model and "Frobenius-Schur" in out.for_model
    dec = execute(
        "group_theory", {"action": "decompose", "group": "S3", "representation": "natural"}, ctx
    )
    assert dec.status == "ok" and "degree 2" in dec.for_model and "orbits 1" in dec.for_model
    notch = execute(
        "group_theory", {"action": "decompose", "group": "S3", "character_values": [1, 1, -1]}, ctx
    )
    assert "NOT a character" in notch.for_model
    params = TOOLS["group_theory"].schema()["function"]["parameters"]
    assert "Never invent" in params["properties"]["character_values"]["description"]


def test_character_words_load_the_group() -> None:
    assert "groups" in groups_in_text(
        "Give the character table of S_4 and decompose the permutation representation"
    )
