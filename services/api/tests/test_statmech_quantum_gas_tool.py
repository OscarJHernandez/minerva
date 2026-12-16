"""Quantum-gas expansions through the ordinary agent tool, with the real engine."""

from typing import Any

from minerva_api.agent.evaluation.corruption import run_call
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

DOS = {
    "kind": "density_of_states",
    "variable": "En",
    "density": "A*En**(1/2)",
    "lower": "0",
    "upper": "oo",
}
ASSUME = {"A": ["positive"], "n": ["positive"]}


def call(**extra: Any) -> Any:
    context = ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())
    args = {"action": "approximate", "system": DOS, "assumptions": ASSUME, **extra}
    return run_call("statistical_mechanics", args, context)


def test_bec_runs_through_the_tool_and_says_numerically_checked() -> None:
    out = call(method="bec", gas_statistics="bose", degeneracy="1", number_density="n")
    assert out.status == "ok" and out.evidence is not None and out.evidence.accepted
    assert "T_c" in out.for_model and "zeta" in out.for_model


def test_fugacity_without_statistics_is_a_refusal_not_a_default() -> None:
    out = call(method="fugacity", degeneracy="2", order=2)
    assert out.status != "ok"
    assert "assumptions_insufficient" in out.for_model


def test_sommerfeld_without_the_degeneracy_is_a_refusal() -> None:
    out = call(method="sommerfeld", number_density="n", order=2)
    assert out.status != "ok"
    assert "invalid_degeneracy" in out.for_model


def test_two_dimensional_condensation_is_declined_with_its_reason() -> None:
    flat = {**DOS, "density": "A"}
    out = call(system=flat, method="bec", gas_statistics="bose", degeneracy="1", number_density="n")
    assert out.status != "ok" and "divergent" in out.for_model
