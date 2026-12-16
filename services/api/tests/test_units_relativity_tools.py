"""convert_units, check_formula and four_vectors through the same validated agent-tool entry point as chat."""

import re

import pytest
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_groups_and_keywords() -> None:
    assert {"convert_units", "check_formula"} <= set(GROUP_TOOLS["units"])
    assert "four_vectors" in GROUP_TOOLS["relativity"]
    for text in (
        "convert 5 GeV to erg",
        "check this formula against its limiting cases",
        "natural units",
    ):
        assert re.search(GROUP_KEYWORDS["units"], text, re.IGNORECASE), text
    for text in (
        "Thomas precession of two boosts",
        "Mandelstam variables",
        "invariant mass of the pair",
    ):
        assert re.search(GROUP_KEYWORDS["relativity"], text, re.IGNORECASE), text


def test_convert_units_returns_a_generic_card_with_numeric_evidence(ctx: ToolContext) -> None:
    out = execute("convert_units", {"value": "1", "from_unit": "GeV", "to_unit": "erg"}, ctx)
    assert out.status == "ok" and out.card.type == "field_tool"
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.check != "symbolic_zero"
    assert "0.001602176634" in out.for_model


def test_convert_units_natural_units_need_the_users_constants(ctx: ToolContext) -> None:
    refused = execute("convert_units", {"value": "1", "from_unit": "GeV^-1", "to_unit": "m"}, ctx)
    assert refused.status == "unsupported"
    ok = execute(
        "convert_units",
        {"value": "1", "from_unit": "GeV^-1", "to_unit": "m", "natural_constants": ["hbar", "c"]},
        ctx,
    )
    assert ok.status == "ok" and "1.97326980459" in ok.for_model


def test_convert_units_temperature_is_asked_not_guessed(ctx: ToolContext) -> None:
    out = execute("convert_units", {"value": "20", "from_unit": "degC", "to_unit": "K"}, ctx)
    assert out.status == "unsupported" and "absolute" in out.for_model


def test_check_formula_names_the_failing_limit(ctx: ToolContext) -> None:
    args = {
        "formula": r"d = \frac{(m + \frac{1}{2}) \lambda}{n}",
        "quantities": [
            {"name": "d", "unit": "m"},
            {"name": "m", "unit": "1"},
            {"name": "lambda", "unit": "m"},
            {"name": "n", "unit": "1"},
        ],
        "limit_cases": [{"symbol": "m", "point": "0", "expected": r"\frac{\lambda}{4 n}"}],
        "assumptions": {"m": ["nonnegative"], "lambda": ["positive"], "n": ["positive"]},
    }
    out = execute("check_formula", args, ctx)
    assert out.status == "ok"
    assert "NOT consistent" in out.for_model and "limit 1" in out.for_model
    assert "does not show that the formula is correct" in out.for_model


def test_four_vectors_boost_and_signature_choice(ctx: ToolContext) -> None:
    required = TOOLS["four_vectors"].schema()["function"]["parameters"]["required"]
    assert required == ["action"]
    out = execute(
        "four_vectors",
        {
            "action": "boost",
            "signature": "+---",
            "velocity": ["3/5", "0", "0"],
            "vector": ["5", "3", "0", "0"],
        },
        ctx,
    )
    assert out.status == "ok" and out.evidence is not None and out.evidence.accepted
    no_sig = execute("four_vectors", {"action": "boost", "velocity": ["3/5", "0", "0"]}, ctx)
    assert no_sig.status == "parse_error"


def test_four_vectors_compose_reports_the_rotation(ctx: ToolContext) -> None:
    out = execute(
        "four_vectors",
        {
            "action": "compose",
            "signature": "-+++",
            "velocity": ["3/5", "0", "0"],
            "second_velocity": ["0", "4/5", "0"],
        },
        ctx,
    )
    assert out.status == "ok" and "35" in out.for_model and "Wigner" in out.for_model
