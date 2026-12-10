"""The model sees which vector expression each set of components belongs to."""

import pytest
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .test_agent_units import collect, final


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


@pytest.mark.parametrize(
    ("expression", "parsed", "value", "intermediate"),
    [
        (r"\vec L\times\vec F", r"\mathbf{L} \times \mathbf{F}", r"- b f\,\hat{y}", None),
        (
            r"(\vec L\times\vec F)\times\vec Z",
            r"\left(\mathbf{L} \times \mathbf{F}\right) \times \mathbf{Z}",
            r"- b f\,\hat{x}",
            r"\mathbf{L} \times \mathbf{F} = - b f\,\hat{y}",
        ),
        # Same resulting vector here, but associating the products differently changes the claim.
        (
            r"\vec L\times(\vec F\times\vec Z)",
            r"\mathbf{L} \times \left(\mathbf{F} \times \mathbf{Z}\right)",
            r"- b f\,\hat{x}",
            r"\mathbf{F} \times \mathbf{Z} = - f\,\hat{y}",
        ),
        (
            r"\vec Z\times(\vec L\times\vec F)",
            r"\mathbf{Z} \times \left(\mathbf{L} \times \mathbf{F}\right)",
            r"b f\,\hat{x}",
            r"\mathbf{L} \times \mathbf{F} = - b f\,\hat{y}",
        ),
    ],
)
def test_vector_evaluation_attributes_result_to_the_parsed_expression(
    ctx: ToolContext, expression: str, parsed: str, value: str, intermediate: str | None
) -> None:
    output = execute(
        "vector_calculus",
        {
            "expression": expression,
            "fields": [
                {"name": "L", "kind": "vector", "components": ["0", "0", "-b"]},
                {"name": "F", "kind": "vector", "components": ["f", "0", "0"]},
                {"name": "Z", "kind": "vector", "components": ["0", "0", "1"]},
            ],
            "constants": ["b", "f"],
            "assumptions": {"b": ["positive"], "f": ["positive"]},
        },
        ctx,
    )
    assert output.status == "ok"
    assert f"evaluated expression=${parsed}$; result=${value}$;" in output.for_model
    assert "NO symbolic proof" in output.for_model
    lines = [line for line in output.for_model.splitlines() if "Intermediate only" in line]
    if intermediate is None:
        assert not lines
    else:
        assert lines == [
            f"- Intermediate only: ${intermediate}$ (numerically checked separately at 6 sample points)."
        ]


CHECK_REQUEST = (
    "I define A=(0,0,3), B=(2,0,0), and C=(0,0,1). "
    "Please only check the components of (A \u00d7 B) \u00d7 C."
)
CALL_ARGS = {
    "expression": r"(\vec A\times\vec B)\times\vec C",
    "fields": [
        {"name": "A", "kind": "vector", "components": ["0", "0", "3"]},
        {"name": "B", "kind": "vector", "components": ["2", "0", "0"]},
        {"name": "C", "kind": "vector", "components": ["0", "0", "1"]},
    ],
}


@pytest.mark.parametrize(
    ("text", "server_summary"),
    [
        (CHECK_REQUEST, True),
        (CHECK_REQUEST + " Explain the mechanics as well.", False),
        ("Explain the mechanics. " + CHECK_REQUEST, False),
        (CHECK_REQUEST.replace("(A \u00d7 B) \u00d7 C", "A \u00d7 (B \u00d7 C)"), False),
        (CHECK_REQUEST.replace("A=(0,0,3)", "A=(0,0,4)"), False),
        (CHECK_REQUEST.replace("A=(0,0,3)", "A=(0,0,{3})"), False),
        (CHECK_REQUEST.replace("A=(0,0,3)", "A=(0,0,3), A=(0,0,4)"), False),
        (CHECK_REQUEST.replace("A=(0,0,3)", "A=(0,0,3) m"), False),
        ("Assume the motion is frictionless. " + CHECK_REQUEST, False),
        ("I set the vectors and explain the mechanics. " + CHECK_REQUEST, False),
    ],
)
def test_only_a_matching_bounded_cross_check_gets_a_tool_backed_close(
    ctx: ToolContext, text: str, server_summary: bool
) -> None:
    llm = ReplayLLM([call("vector_calculus", CALL_ARGS), say("Normal model continuation.")])
    events = collect(llm, ctx, [{"role": "user", "content": text}])
    reply = final(events)
    streamed = "".join(e["data"]["delta"] for e in events if e["event"] == "text")

    assert reply["stop_reason"] == "completed"
    assert reply["text"] == streamed
    if server_summary:
        assert len(llm.seen) == 1
        assert reply["debug"]["closing"] == "server_summary"
        assert r"inner cross product $\mathbf{A} \times \mathbf{B}$ gives $6\,\hat{y}$" in streamed
        assert (
            r"requested product $\left(\mathbf{A} \times \mathbf{B}\right) \times \mathbf{C}$ "
            r"gives $6\,\hat{x}$"
        ) in streamed
        assert streamed.count("numerically checked at 6 sample points") == 2
    else:
        assert len(llm.seen) == 2
        assert streamed == "Normal model continuation."


def test_a_right_grouped_check_without_polite_prefix_keeps_its_own_operations(
    ctx: ToolContext,
) -> None:
    text = (
        "C=(0,0,1), B=(2,0,0), and A=(0,0,3). Verify just the components of A \u00d7 (B \u00d7 C)"
    )
    args = {**CALL_ARGS, "expression": r"\vec A\times(\vec B\times\vec C)"}
    llm = ReplayLLM([call("vector_calculus", args)])
    reply = final(collect(llm, ctx, [{"role": "user", "content": text}]))
    assert len(llm.seen) == 1
    assert (
        r"inner cross product $\mathbf{B} \times \mathbf{C}$ gives $-2\,\hat{y}$" in reply["text"]
    )
    assert (
        r"requested product $\mathbf{A} \times \left(\mathbf{B} \times \mathbf{C}\right)$ "
        r"gives $6\,\hat{x}$"
    ) in reply["text"]


def test_an_exploratory_follow_up_after_a_result_only_close_uses_normal_chat(
    ctx: ToolContext,
) -> None:
    first_turn = [{"role": "user", "content": CHECK_REQUEST}]
    first = final(collect(ReplayLLM([call("vector_calculus", CALL_ARGS)]), ctx, first_turn))
    follow_up = [
        *first_turn,
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": "Why does swapping the operands change the result?"},
    ]
    answer = "Swapping the operands reverses the direction of their cross product."
    llm = ReplayLLM([say(answer)])
    reply = final(collect(llm, ctx, follow_up))
    assert len(llm.seen) == 1
    assert reply["text"] == answer


def test_a_component_cannot_be_bound_by_joining_two_numeric_tokens(ctx: ToolContext) -> None:
    fields = [
        {"name": "A", "kind": "vector", "components": ["0", "0", "10"]},
        *CALL_ARGS["fields"][1:],
    ]
    args = {**CALL_ARGS, "fields": fields}
    llm = ReplayLLM([call("vector_calculus", args), say("Normal model continuation.")])
    text = CHECK_REQUEST.replace("A=(0,0,3)", "A=(0,0,1 0)")
    reply = final(collect(llm, ctx, [{"role": "user", "content": text}]))
    assert len(llm.seen) == 2
    assert reply["text"] == "Normal model continuation."
