"""Checked equilibrium paths are available through the ordinary agent tool."""

import json

import pytest
from minerva_api.agent.evaluation.corruption import run_call
from minerva_api.agent.tools import ToolContext
from minerva_api.agent.toolsets import groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.mark.parametrize("serialized", [False, True])
def test_scale_entropy_includes_both_population_paths(serialized: bool) -> None:
    assert "statmech" in groups_in_text("Compare fixed-entropy and fixed-temperature paths.")
    system = {
        "kind": "levels",
        "levels": [{"energy": "2", "degeneracy": 2}, {"energy": "2 + W", "degeneracy": 1}],
    }
    context = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    out = run_call(
        "statistical_mechanics",
        {
            "action": "scale_entropy",
            "system": json.dumps(system) if serialized else system,
            "energy_scale": "W",
            "assumptions": {"W": ["positive"]},
            "temperature": "T",
        },
        context,
    )
    assert out.status == "ok" and out.evidence is not None and out.evidence.accepted
    report = out.card.data["result"]
    assert report["action"] == "scale_entropy"
    sources = {item["source"] for item in out.card.data["input_cleaned"]}
    assert "system: numbers" in sources
    assert ("system: a JSON string" in sources) == serialized
    assert [row["fixed_temperature_zero_scale_latex"] for row in report["level_probabilities"]] == [
        r"\frac{2}{3}",
        r"\frac{1}{3}",
    ]
    assert "T_f/T_i = W_f/W_i" in out.for_model
    assert "unchanged on the fixed-entropy path" in out.for_model
    assert "at fixed positive temperature" in out.for_model
