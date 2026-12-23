"""`variation` action `evaluate`: the action along the paths a user plugs in, as the model calls it."""

from __future__ import annotations

import re
from typing import Any

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS
from minerva_api.agent.tools import ToolContext, ToolOutput, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

KINETIC = r"\frac{m}{2}\dot{x}^2"


@pytest.fixture(scope="module")
def tools() -> tuple[Engine, KnowledgeBase]:
    return Engine(budget_limits(max_concurrency=2)), KnowledgeBase.load()


def call(tools: tuple[Engine, KnowledgeBase], said: list[str], **args: Any) -> ToolOutput:
    engine, kb = tools
    ctx = ToolContext(engine=engine, kb=kb, user_messages=tuple(said))
    return execute(
        "variation", {"action": "evaluate", "integrand": KINETIC, "functions": ["x"], **args}, ctx
    )


def trials(out: ToolOutput) -> list[str]:
    return [t["action"] for t in out.card.data["report"]["evaluation"]["trials"]]


def test_a_stated_path_is_evaluated_and_nothing_is_labelled(tools: Any) -> None:
    said = ["What is the action of L = m x'^2/2 along x(t) = |t - 1/3| from t = 0 to 1 with m = 2?"]
    out = call(
        tools,
        said,
        paths=[{"analytic": {"x": r"\left|t-\frac{1}{3}\right|"}}],
        lower="0",
        upper="1",
        values={"m": 2},
    )
    assert out.status == "ok"
    assert trials(out) == ["1.0"]
    assert "values_chosen_by" not in out.card.data
    assert "corner at t = 1/3" in out.for_model
    assert "not claimed to be a minimum" in out.for_model


@pytest.mark.parametrize(
    ("said", "listed"),
    [
        ("Action of the kinetic term along x = t^2 from 0 to 1?", ["m = 5"]),
        ("Action along x = t^2 with m = 5?", ["lower bound 0", "upper bound 1"]),
        ("Action for a parabola from 0 to 1 with m = 5", ["x(t) = t^{2}"]),
        ("Action along x = t^2 + t from 0 to 1 with m = 5", ["x(t) = t^{2}"]),
    ],
)
def test_what_no_message_states_is_labelled(tools: Any, said: str, listed: list[str]) -> None:
    out = call(
        tools,
        [said],
        paths=[{"analytic": {"x": "t^{2}"}}],
        lower="0",
        upper="1",
        values={"m": 5},
    )
    assert out.status == "ok"
    assert out.card.data["values_chosen_by"] == "assistant"
    assert out.card.data["assistant_values"] == listed
    assert out.card.data["report"]["notes"][0].startswith("Assumed by the assistant")
    assert "values the user did not write" in out.for_model


def test_a_missing_value_or_path_is_asked_for(tools: Any) -> None:
    said = ["Action along x = t from 0 to 1"]
    out = call(tools, said, paths=[{"analytic": {"x": "t"}}], lower="0", upper="1")
    assert out.status == "conditions_not_satisfied"
    assert "Numerical values are needed for: m" in out.for_model
    assert call(tools, said, lower="0", upper="1", values={"m": 1}).status == "parse_error"


def test_an_infinite_action_is_said_to_be_infinite(tools: Any) -> None:
    out = call(
        tools,
        ["Action along x = sqrt(t) from 0 to 1, m = 1"],
        paths=[{"analytic": {"x": r"\sqrt{t}"}}],
        lower="0",
        upper="1",
        values={"m": 1},
    )
    assert out.status == "not_verified"
    assert "The action is infinite along this path" in out.for_model
    assert "do not give one yourself" in out.for_model
    assert out.card.data["report"]["evaluation"] is None


def test_paths_are_compared_without_calling_one_a_minimum(tools: Any) -> None:
    out = call(
        tools,
        ["Compare x = t, x = t^2 and x = min(2t, 1) for m = 1 on 0 to 1"],
        paths=[
            {"label": "line", "analytic": {"x": "t"}},
            {"label": "parabola", "analytic": {"x": "t^2"}},
            {"label": "early", "analytic": {"x": r"\min(2t, 1)"}},
        ],
        lower="0",
        upper="1",
        values={"m": 1},
    )
    assert trials(out) == ["0.5", "0.666666666666667", "1.0"]
    assert "values_chosen_by" not in out.card.data
    assert "line < parabola < early" in out.for_model


def test_paths_and_values_are_ignored_by_the_other_actions(tools: Any) -> None:
    out = call(tools, [""], action="second", paths=[{"analytic": {"x": "t"}}], values={"m": 1})
    assert out.card.data["report"]["action"] == "second"
    assert out.card.data["report"]["evaluation"] is None
    assert out.card.data["report"]["second"]["numeric"] is None


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("What is the action along the path x = t^2?", True),
        ("Plug this path into the Lagrangian", True),
        ("Find the shortest path in the graph", False),
        ("Bring a class action against them. The path is long.", False),
    ],
)
def test_the_group_is_loaded_when_a_path_is_plugged_in(text: str, found: bool) -> None:
    assert bool(re.search(GROUP_KEYWORDS["variation"], text, re.IGNORECASE)) is found


TIME = r"\sqrt{\frac{1+\dot{x}^2}{2 g y}}"


def test_first_integrals_judge_the_users_own_path(tools: Any) -> None:
    said = ["Is x(y) = y stationary for the fall time from y = 0 to 2 with g = 9.81?"]
    out = call(
        tools,
        said,
        action="first_integrals",
        integrand=TIME,
        variable="y",
        paths=[{"label": "my line", "analytic": {"x": "y"}}],
        lower="0",
        upper="2",
        values={"g": 9.81},
    )
    assert out.status == "ok"
    assert out.card.data["report"]["along"][0]["verdict"] == "not_stationary"
    assert "my line: not stationary" in out.for_model
    assert "not say minimum" in out.for_model
    assert "arccos" not in out.for_model and "values_chosen_by" not in out.card.data


def test_a_path_the_user_never_gave_is_labelled_for_first_too(tools: Any) -> None:
    out = call(
        tools,
        ["Is my curve stationary?"],
        action="first",
        paths=[{"analytic": {"x": "2t"}}],
        lower="0",
        upper="1",
        values={"m": 2},
    )
    assert out.card.data["values_chosen_by"] == "assistant"
    assert "x(t) = 2t" in out.card.data["assistant_values"]
    assert out.for_model.count("Assumed by the assistant") <= 1


def test_without_paths_the_values_stay_out_of_first(tools: Any) -> None:
    out = call(tools, ["Vary it"], action="first", values={"m": 2})
    assert out.status == "ok" and out.card.data["report"]["along"] is None
    assert "values_chosen_by" not in out.card.data
