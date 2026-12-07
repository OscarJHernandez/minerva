"""Refusals found by the tutoring QA runs name the way out, so a model can recover in one call."""

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(Limits(timeout_seconds=60)), kb=KnowledgeBase.load())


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


def test_a_symbolic_bound_is_integrated_when_its_parameters_are_declared(ctx: ToolContext) -> None:
    """The tutoring run's failing call (the rod's emf, 0 to L) now integrates; undeclared L is refused."""
    out = execute(
        "integrate",
        {
            "latex": r"B \omega r",
            "variable": "r",
            "lower": "0",
            "upper": "L",
            "assumptions": {"B": ["positive"], "L": ["positive"], "omega": ["positive"]},
        },
        ctx,
    )
    assert out.status == "ok"
    refused = execute(
        "integrate", {"latex": r"B \omega r", "variable": "r", "lower": "0", "upper": "L"}, ctx
    )
    assert refused.status in ("conditions_not_satisfied", "parse_error")


def test_a_sum_index_declared_as_more_than_an_integer_is_told_to_drop_it(ctx: ToolContext) -> None:
    out = execute(
        "sums",
        {"latex": r"\sum_{k=1}^{4}(8+2k)", "assumptions": {"k": ["real", "negative"]}},
        ctx,
    )
    assert out.status == "parse_error"
    assert "declared in the assumptions" in out.for_model and "remove it" in out.for_model
    # an index declared only as an integer says nothing the sum does not: accepted
    assert (
        execute(
            "sums",
            {"latex": r"\sum_{k=1}^{4}(8+2k)", "assumptions": {"k": ["integer", "positive"]}},
            ctx,
        ).status
        != "parse_error"
    )
    ok = execute("sums", {"latex": r"\sum_{k=1}^{4}(8+2k)"}, ctx)
    assert ok.status != "parse_error"


def test_a_relation_names_the_symbols_on_one_side_only(ctx: ToolContext) -> None:
    out = execute("check_identity", {"latex": r"p f + q g + r h = f"}, ctx)
    assert out.status == "unsupported"
    assert "on one side only" in out.for_model


def test_a_simplify_parse_error_says_the_input_could_not_be_read(ctx: ToolContext) -> None:
    """The "input is unchanged ... this is the answer" sentence is only right for `unchanged`."""
    out = execute("simplify", {"latex": r"\frac{x", "goal": "simplify"}, ctx)
    assert out.status == "parse_error"
    assert "could not be read" in out.for_model
    assert "is unchanged" not in out.for_model
    ok = execute("simplify", {"latex": r"\frac{x}{y}", "goal": "simplify"}, ctx)
    assert ok.status == "unchanged"
    assert "is unchanged" in ok.for_model


def test_declaring_a_prior_symbol_pi_c_does_not_break_simplify(ctx: ToolContext) -> None:
    out = execute(
        "simplify",
        {
            "latex": r"\frac{\theta_{jc}\pi_c}{\theta_j\pi_c}",
            "assumptions": {
                r"\pi_c": ["nonzero"],
                "theta_j": ["positive"],
                "theta_jc": ["nonnegative"],
            },
            "goal": "simplify",
        },
        ctx,
    )
    assert out.status in {"ok", "unchanged"}
