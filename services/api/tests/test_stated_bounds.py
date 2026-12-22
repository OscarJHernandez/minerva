"""A numeric bound on a parameter (`a > 1`) reaches `integrate` only as the user's own premise."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from minerva_api.agent.card_equations import premise_labels
from minerva_api.agent.stated_bounds import stated_bounds, unstated
from minerva_api.agent.tools import ToolContext, ToolOutput, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

SIGNS = {"a": ["positive"], "b": ["positive"], "y": ["positive"]}
ASKED = r"Verify that the mean is $b/(a-1)$ for $a>1$."


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine(budget_limits(max_concurrency=2))


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def mean(
    engine: Engine, kb: KnowledgeBase, said: Sequence[str] | None, a: list[str], **more: str
) -> ToolOutput:
    args = {
        "latex": r"\frac{b^a}{\Gamma(a)} y^{-a} e^{-b/y}",
        "variable": "y",
        "lower": "0",
        "upper": r"\infty",
        "assumptions": {**SIGNS, "a": a},
        **more,
    }
    return execute("integrate", args, ToolContext(engine=engine, kb=kb, user_messages=said))


def test_a_bound_the_user_stated_gives_a_quoted_conditional_value(
    engine: Engine, kb: KnowledgeBase
) -> None:
    out = mean(engine, kb, [ASKED], ["positive", ">1"])
    assert out.status == "ok"
    assert "HOLDS ONLY GIVEN $a > 1$" in out.for_model
    assert not any("a - 1" in k for k in out.known_latex)  # quoted, never a verified fact
    assert out.operation is None
    assert premise_labels("integrate", out.card.data) == [
        "$a > 1$, a relation you gave as a premise"
    ]


def test_a_claimed_value_is_confirmed_under_the_stated_bound(
    engine: Engine, kb: KnowledgeBase
) -> None:
    right = mean(engine, kb, [ASKED], [">1"], target=r"\frac{b}{a-1}")
    wrong = mean(engine, kb, [ASKED], [">1"], target=r"\frac{b}{a}")
    assert "the user's value: confirmed" in right.for_model
    assert "HOLDS ONLY GIVEN $a > 1$" in right.for_model
    assert "the user's value: differs" in wrong.for_model


@pytest.mark.parametrize("said", [[], ["What is the mean?"], ["Take $a>0$."], ["Here $b>1$."]])
def test_a_bound_the_user_did_not_state_is_not_used(
    engine: Engine, kb: KnowledgeBase, said: list[str]
) -> None:
    out = mean(engine, kb, said, ["positive", ">1"])
    assert out.status == "conditions_not_satisfied"
    assert "has not stated a >1" in out.for_model
    assert out.card.data["result_latex"] is None


def test_the_refusal_says_how_to_pass_a_stated_bound(engine: Engine, kb: KnowledgeBase) -> None:
    out = mean(engine, kb, [ASKED], ["positive"])
    assert out.status == "conditions_not_satisfied"
    assert '{"a": [">1"]}' in out.for_model
    assert "never supply one they did not state" in out.for_model


@pytest.mark.parametrize(
    ("text", "bound"),
    [
        (r"for $a>1$", ">1"),
        (r"for $a \geq 2$ only", ">1"),
        (r"with $1 < a$", ">1"),
        (r"$1<a<3$", "<3"),
        ("a is greater than 1", ">1"),
        ("$a$ is at least 4", ">=4"),
        ("a must be positive, a exceeds 1", ">1"),
        ("assume $a \u2264 1/2$", "<=1/2"),
    ],
)
def test_ways_a_user_states_a_bound(text: str, bound: str) -> None:
    assert unstated({"a": [bound]}, [text]) == []


@pytest.mark.parametrize(
    ("text", "bound"),
    [
        (r"for $a>1$", ">2"),
        (r"for $a\geq 1$", ">1"),
        (r"for $a<1$", ">1"),
        (r"for $\alpha>1$", ">1"),
        (r"for $a_1>1$", ">1"),
        (r"for $ba>1$", ">1"),
        (r"for $a>1b$", ">1"),
        (r"for $a>1.5x$", ">1"),
        ("a or b is greater than 1", ">1"),
        ("a, the first of more than 1 parameters", ">1"),
    ],
)
def test_what_does_not_state_the_bound(text: str, bound: str) -> None:
    assert unstated({"a": [bound]}, [text]) == [f"a {bound}"]


def test_a_greek_or_indexed_name_is_found() -> None:
    assert stated_bounds("alpha", [r"$\alpha>2$"]) == [(">", 2)]
    assert stated_bounds("n_1", [r"$n_{1}\ge 3$"]) == [(">=", 3)]
