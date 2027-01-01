"""Plain-text Greek in `solve_conditions` is re-run once with the text parser, as in the other formula tools."""

import pytest
from minerva_api.agent.recovery import rerun_arguments
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


def test_plain_text_greek_is_rerun_as_text_and_the_wrong_root_stays_rejected() -> None:
    ctx = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    arguments = {
        "equations": ["tau^2 + 2*rho^2 = 11", "tau = 3"],
        "unknowns": ["tau", "rho"],
        "side_conditions": ["rho > 0"],
    }
    first = execute("solve_conditions", arguments, ctx)
    assert first.status == "parse_error" and first.reason_code == "text_syntax_in_latex"
    rerun = rerun_arguments("solve_conditions", arguments, first)
    assert rerun is not None and rerun[0]["format"] == "text"
    again = execute("solve_conditions", rerun[0], ctx)
    assert again.status == "ok", again.for_model
    assert r"\rho = 1" in again.for_model and "Rejected solution" in again.for_model
    # the model is not offered the switch
    assert "format" not in str(
        TOOLS["solve_conditions"].args_model.model_json_schema()["properties"]
    )


@pytest.mark.parametrize("equation", ["x = ab", "x = E tau", "x = I + tau"])
def test_a_text_that_means_something_else_in_the_other_syntax_is_not_rerun(equation: str) -> None:
    # In LaTeX `ab` is a times b and a bare E is a symbol; the text reader has one name `ab` and Euler's number.
    ctx = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    arguments = {
        "equations": ["tau = 2", "a = 3", "b = 4", equation],
        "unknowns": ["tau", "a", "b", "x"],
    }
    first = execute("solve_conditions", arguments, ctx)
    assert first.reason_code == "text_syntax_in_latex"
    assert rerun_arguments("solve_conditions", arguments, first) is None
