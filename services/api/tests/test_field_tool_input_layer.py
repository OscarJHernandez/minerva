"""Input-layer defects of the physics and probability tools found by live QA (transport cleaning, typed refusals,
number repair), through the same entry point as chat."""

import pytest
from minerva_api.agent.arguments import repair_arguments
from minerva_api.agent.mathinput import prepare_arguments
from minerva_api.agent.recovery import failure_signature
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


WKB = {
    "action": "quantization",
    "potential": "x^2/2",
    "mass": "1",
    "hbar": "1",
    "hard_walls": 0,
    "levels": [0],
}


def test_wkb_potential_and_hbar_are_cleaned() -> None:
    cleaned, notes = prepare_arguments(
        "wkb", {**WKB, "potential": r"\\frac{1}{2} x^2", "hbar": r"\hbar", "format": "latex"}
    )
    assert cleaned["potential"] == r"\frac{1}{2} x^2"
    assert cleaned["hbar"] == "hbar"
    assert notes
    kept, none = prepare_arguments("wkb", {**WKB, "hbar": "1.0546e-34"})
    assert kept["hbar"] == "1.0546e-34" and not none


def test_a_density_is_cleaned_as_text_syntax() -> None:
    cleaned, notes = prepare_arguments(
        "random_variable_transform",
        {"density": r"2\*x", "transform": [r"x\*x"], "variable": "x", "support": ["0", "1"]},
    )
    assert cleaned["density"] == "2*x" and cleaned["transform"] == ["x*x"]
    assert notes
    other, same = prepare_arguments("simplify", {"density": r"2\*x"})
    assert other["density"] == r"2\*x" and not same  # only the tools that have the field


def _as_the_loop_sends(tool: str, arguments: dict[str, object]) -> dict[str, object]:
    """Shape repair, then transport cleaning: what `loop.py` does before a call is validated and run."""
    shaped, _ = repair_arguments(TOOLS[tool].args_model, arguments)
    cleaned, _ = prepare_arguments(tool, shaped)
    return cleaned


def test_wkb_runs_with_a_doubled_backslash_and_latex_hbar(ctx: ToolContext) -> None:
    out = execute(
        "wkb",
        _as_the_loop_sends(
            "wkb", {**WKB, "potential": r"\\frac{1}{2} x^2", "hbar": r"\hbar", "format": "latex"}
        ),
        ctx,
    )
    assert out.status == "ok", out.for_model


def test_refusals_of_different_mistakes_have_different_signatures(ctx: ToolContext) -> None:
    signatures = set()
    for potential in ("q*x^2", "r*x^2", "s*x^2", "t*x^2"):
        out = execute("wkb", {**WKB, "potential": potential}, ctx)
        assert out.status == "parse_error"
        assert "diagnostic:" in out.for_model
        signature = failure_signature(out)
        assert signature is not None
        signatures.add(signature)
    assert (
        len(signatures) == 4
    )  # four different names are four different mistakes, not one repeated one


def test_a_bare_e_names_exactly_what_to_write(ctx: ToolContext) -> None:
    out = execute("wkb", {**WKB, "potential": "e^(-x^2)"}, ctx)
    assert out.reason_code == "bare_e_symbol"
    assert "exp(" in out.for_model and "mathrm{e}" in out.for_model
    density = execute(
        "random_variable_transform",
        {
            "action": "change_of_variables",
            "density": "e^(-x)",
            "variable": "x",
            "support": ["0", "oo"],
            "transform": ["x^2"],
            "outputs": ["y"],
        },
        ctx,
    )
    assert density.reason_code == "bare_e_symbol"
    assert "format" not in density.for_model.split("diagnostic:")[0]


def test_a_text_only_field_never_advises_a_format_argument(ctx: ToolContext) -> None:
    out = execute(
        "random_variable_transform",
        {
            "action": "change_of_variables",
            "density": r"\frac{1}{2} x",
            "variable": "x",
            "support": ["0", "1"],
            "transform": ["x^2"],
            "outputs": ["y"],
        },
        ctx,
    )
    assert "format" not in out.for_model.replace("diagnostic:", "").split("next:")[0].lower()
    assert "format" not in TOOLS["random_variable_transform"].args_model.model_fields


def test_numbers_in_markov_matrices_and_four_vectors_are_repaired() -> None:
    markov = TOOLS["markov_chain"].args_model
    fixed, notes = repair_arguments(
        markov,
        {
            "action": "stationary",
            "time": "discrete",
            "states": ["a", "b"],
            "matrix": [[0.5, 0.5], [1, 0]],
            "initial": [0.25, 0.75],
        },
    )
    assert fixed["matrix"] == [["0.5", "0.5"], [1, 0]]
    assert fixed["initial"] == ["0.25", "0.75"]
    assert {n.source.split(":")[0] for n in notes} == {"matrix", "initial"}
    four = TOOLS["four_vectors"].args_model
    fixed, notes = repair_arguments(
        four,
        {
            "action": "invariant_mass",
            "signature": "+---",
            "momenta": [[1, 0, 0, 0], [1e-05, 0, 0, 1]],
        },
    )
    assert fixed["momenta"] == [["1", "0", "0", "0"], ["0.00001", "0", "0", "1"]]
    assert notes


def test_markov_and_four_vectors_run_after_the_repair(ctx: ToolContext) -> None:
    out = execute(
        "markov_chain",
        _as_the_loop_sends(
            "markov_chain",
            {
                "action": "stationary",
                "time": "discrete",
                "states": ["a", "b"],
                "matrix": [[0.5, 0.5], [0.25, 0.75]],
            },
        ),
        ctx,
    )
    assert out.status == "ok", out.for_model
    boost = execute(
        "four_vectors",
        _as_the_loop_sends(
            "four_vectors",
            {
                "action": "boost",
                "signature": "+---",
                "velocity": [0, 0, 0.5],
                "vector": [1, 0, 0, 0],
            },
        ),
        ctx,
    )
    assert boost.status == "ok", boost.for_model


def test_statistical_model_refusals_carry_a_signature(ctx: ToolContext) -> None:
    seen = set()
    for family in ("zipf", "pareto", "gumbel"):
        out = execute("statistical_model", {"family": family, "action": "moments"}, ctx)
        assert "diagnostic:" in out.for_model, out.for_model
        signature = failure_signature(out)
        assert signature is not None
        seen.add(signature)
    assert len(seen) == 3
