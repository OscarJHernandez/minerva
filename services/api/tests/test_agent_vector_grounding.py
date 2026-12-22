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


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Can you take divergence of Equation (8)?", True),
        ("Give the charge density for Equation (8).", True),
        ("Find the divergence of equation (8) and integrate it over a ball.", False),
        ("Find the divergence of equation (9).", False),
    ],
)
def test_electric_field_reference_preserves_question_scope(question, expected) -> None:
    from minerva_api.agent.equations import Equation
    from minerva_api.agent.vector_summary import referenced_electric_field

    equation = Equation(8, r"\mathbf{E}=F", "yours")
    assert (referenced_electric_field(question, {8: equation}) == equation) == expected


def test_referenced_screened_field_closes_from_distributional_card(ctx: ToolContext) -> None:
    from minerva_api.agent.equations import Equation, EquationTable
    from minerva_api.agent.loop import TurnInfo

    rhs = r"\frac{a (1 + k r)\exp(-k r)}{r^2}\hat{r}"
    table = EquationTable(
        counter=8, items={8: Equation(8, rf"\mathbf{{E}}=-\nabla\phi={rhs}", "written_by_model")}
    )
    llm = ReplayLLM(
        [
            call(
                "vector_calculus",
                {
                    "action": "evaluate",
                    "coordinates": "spherical",
                    "expression": rf"\nabla\cdot\left({rhs}\right)",
                    "constants": ["a", "k"],
                },
            ),
            say("The charge density is positive everywhere."),
        ]
    )
    message = final(
        collect(
            llm,
            ctx,
            [{"role": "user", "content": "Can you take divergence of Equation (8)?"}],
            equations=table,
            info=TurnInfo(routing=True),
        )
    )
    cards = [b["card"]["data"]["result"] for b in message["blocks"] if b["kind"] == "card"]
    assert [r["action"] for r in cards] == ["evaluate", "distributional"]
    assert cards[0]["charge_density_latex"].startswith(r"\rho = \varepsilon_0 \left(-")
    assert cards[1]["charge_density_latex"] in message["text"]
    assert cards[1]["singular"]["distributional_latex"] in message["text"]
    assert "model-written" in message["text"] and "positive everywhere" not in message["text"]


def test_inverse_power_chat_reports_extension_and_checked_contact(ctx):
    args = {
        "expression": r"\nabla^2\left(\frac{1}{r^3}\right)",
        "coordinates": "spherical",
        "action": "distributional",
    }
    refused = execute("vector_calculus", args, ctx)
    assert refused.status == "unsupported", refused.for_model
    assert "Specify an extension" in refused.for_model
    output = execute(
        "vector_calculus", {**args, "inverse_power_extension": "analytic_finite_part"}, ctx
    )
    assert output.status == "ok"
    assert r"- \frac{10 \pi}{3}\Delta\delta" in output.for_model
    assert "constant Laurent coefficient" in output.for_model


def test_radial_weak_chat_keeps_conditions_and_reports_flux_sign(ctx):
    args = {
        "expression": r"\nabla^2\left(f/r^2\right)",
        "coordinates": "spherical",
        "action": "distributional",
        "fields": [{"name": "f", "kind": "scalar", "depends_on": ["r"]}],
    }
    unknown = execute("vector_calculus", args, ctx)
    assert unknown.status == "ok" and "point coefficient is undetermined" in unknown.for_model
    assert not unknown.known_latex
    output = execute(
        "vector_calculus",
        {
            **args,
            "fields": [],
            "expression": r"\nabla^2\left((1+ar)/r^2\right)",
            "constants": ["a"],
        },
        ctx,
    )
    assert output.status == "ok"
    assert r"- 4 \pi a\,\delta^{(3)}" in output.for_model
    assert r"\Phi_{\rm rem}'(r)=- 4 \pi a" in output.for_model


def test_a_restated_vector_result_is_the_tools_in_every_spelling_of_the_same_vectors() -> None:
    from minerva_api.agent.segments import normalize
    from minerva_api.agent.tools import _vector_restatements

    zero = {normalize(x) for x in _vector_restatements(r"\nabla \times \mathbf{P}", r"\mathbf{0}")}
    for same in (
        r"\nabla\times\mathbf{P} = 0",
        r"\nabla \times \vec{P} = \vec{0}",
        r"\nabla\times\mathbf P=\mathbf{0}",
    ):
        assert normalize(same) in zero, same
    for other in (r"\nabla\cdot\mathbf{P} = 0", r"\nabla\times\mathbf{Q} = 0", r"\mathbf{P} = 0"):
        assert normalize(other) not in zero, other
    spin = {
        normalize(x)
        for x in _vector_restatements(r"\mathbf{\omega} \times \mathbf{P}", r"k \rho w\,\hat{\phi}")
    }
    assert normalize(r"\boldsymbol{\omega}\times\mathbf{P} = k\rho w\,\hat{\phi}") in spin
    # another component, a wrong sign, the swapped product, and zero
    for other in (
        r"\boldsymbol{\omega}\times\mathbf{P} = k\rho w\,\hat{\rho}",
        r"\boldsymbol{\omega}\times\mathbf{P} = -k\rho w\,\hat{\phi}",
        r"\mathbf{P}\times\boldsymbol{\omega} = k\rho w\,\hat{\phi}",
        r"\boldsymbol{\omega}\times\mathbf{P} = 0",
    ):
        assert normalize(other) not in spin, other
