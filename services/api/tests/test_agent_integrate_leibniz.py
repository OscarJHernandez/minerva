"""The `integrate` tool with symbolic bounds and with `parameter` (differentiation under the integral sign)."""

import pytest
from minerva_api.agent.card_equations import result_formula
from minerva_api.agent.tools import IntegrateArgs, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


ROD = {
    "latex": r"B \omega r",
    "variable": "r",
    "lower": "0",
    "upper": "L",
    "assumptions": {"B": ["positive"], "L": ["positive"], "omega": ["positive"]},
}


def test_the_schema_offers_parameter_and_symbolic_bounds() -> None:
    schema = IntegrateArgs.model_json_schema()["properties"]
    assert "parameter" in schema
    assert "Leibniz" in schema["parameter"]["description"]
    assert "declared" in schema["upper"]["description"]


def test_a_symbolic_bound_gives_a_numbered_verified_value(ctx: ToolContext) -> None:
    out = execute("integrate", ROD, ctx)
    assert out.status == "ok"
    assert r"value=$\frac{B L^{2} \omega}{2}$" in out.for_model
    assert result_formula("integrate", out.card.data) == r"\frac{B L^{2} \omega}{2}"


def test_an_undecided_bound_order_names_the_condition(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {**ROD, "lower": "a", "assumptions": {"a": ["real"], "L": ["real"]}},
        ctx,
    )
    assert out.status == "conditions_not_satisfied"
    assert r"condition: $a \le L$" in out.for_model


def test_parameter_gives_the_leibniz_derivative(ctx: ToolContext) -> None:
    out = execute("integrate", {**ROD, "parameter": "L"}, ctx)
    assert out.status == "ok"
    assert r"derivative with respect to L=$B L \omega$" in out.for_model
    assert "Leibniz rule" in out.for_model
    assert "finite difference of quadrature of the original integral" in out.for_model
    assert "never 'proved'" in out.for_model
    notation = out.card.data["notation_latex"]
    assert notation.startswith(r"\frac{d}{d L}")
    assert f"{notation} = B L \\omega" in out.known_latex
    assert result_formula("integrate", out.card.data) == r"B L \omega"


def test_a_representation_is_labelled_and_gets_no_number(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {
            "latex": r"\exp(-x^2) \cos(t x)",
            "variable": "x",
            "lower": "0",
            "upper": "1",
            "parameter": "t",
            "assumptions": {"t": ["real"]},
        },
        ctx,
    )
    assert out.status == "ok"
    assert "REPRESENTATION ONLY" in out.for_model
    assert out.card.data["result_kind"] == "representation"
    assert out.card.data["result_latex"] is None
    assert result_formula("integrate", out.card.data) is None  # no number, no @rN
    assert not any(r"\int" in k for k in out.known_latex if k != out.card.data["notation_latex"])


def test_a_complex_parameter_is_a_named_condition(ctx: ToolContext) -> None:
    out = execute("integrate", {**ROD, "parameter": "L", "assumptions": {}}, ctx)
    assert out.status == "conditions_not_satisfied"
    assert out.card.data["result_latex"] is None
