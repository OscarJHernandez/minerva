"""Refusals found by the tutoring QA runs name the way out, so a model can recover in one call."""

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine, Limits
from minerva_engine.errors import ParseError
from minerva_engine.latexparse import parse_latex
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(Limits(timeout_seconds=60)), kb=KnowledgeBase.load())


@pytest.mark.parametrize("command", ["Re", "Im"])
def test_real_and_imaginary_part_commands_say_how_to_proceed(command: str) -> None:
    with pytest.raises(ParseError, match=r"real or imaginary part.*expand the expression"):
        parse_latex(rf"\{command}\left(x + y\right)")


def test_a_field_with_the_name_of_a_constant_is_told_to_rename_one(ctx: ToolContext) -> None:
    out = execute(
        "vector_calculus",
        {
            "action": "evaluate",
            "expression": r"\mathbf{v} \times \mathbf{B}",
            "coordinates": "cartesian",
            "fields": [
                {"name": "v", "kind": "vector", "components": ["0", "-omega*x", "0"]},
                {"name": "B", "kind": "vector", "components": ["0", "0", "-B"]},
            ],
            "constants": ["omega", "B"],
        },
        ctx,
    )
    assert out.status == "parse_error"
    assert "both a field and a constant" in out.for_model and "B0" in out.for_model


def test_a_symbolic_bound_points_to_the_antiderivative(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        {"latex": r"B \omega r", "variable": "r", "lower": "0", "upper": "L"},
        ctx,
    )
    assert out.status == "parse_error"
    assert "symbolic bound" in out.for_model and "substitute" in out.for_model


def test_a_sum_index_declared_in_assumptions_is_told_to_drop_it(ctx: ToolContext) -> None:
    out = execute(
        "sums",
        {"latex": r"\sum_{k=1}^{4}(8+2k)", "assumptions": {"k": ["integer", "positive"]}},
        ctx,
    )
    assert out.status == "parse_error"
    assert "declared in the assumptions" in out.for_model and "remove it" in out.for_model
    ok = execute("sums", {"latex": r"\sum_{k=1}^{4}(8+2k)"}, ctx)
    assert ok.status != "parse_error"


def test_a_relation_names_the_symbols_on_one_side_only(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": r"p f + q g + r h = f"}, ctx)
    assert out.status == "unsupported"
    assert "on one side only" in out.for_model
