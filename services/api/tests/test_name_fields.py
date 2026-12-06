"""Greek names written as LaTeX commands in the fields that hold bare names (`variable: "\\nu"`).

The tutoring benchmark's model sent `\\nu`, `\\theta`, `\\rho_0` where a tool wants the name `nu`, `theta`, `rho_0`,
and the tools refused with "invalid symbol name" or "invalid constant name". `mathinput.prepare_arguments` now
reads exactly those spellings (the closed reading of `notation.names.read_command_name`), shows each as a
`name_spelling` normalization, and never merges two names. The inverse is the corruption operator
`names:latex_greek`. Every formula here was written for this file.
"""

from __future__ import annotations

from typing import Any

import pytest
from minerva_api.agent.evaluation.corruption import OPERATORS, run_call
from minerva_api.agent.mathinput import map_names, prepare_arguments
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine
from minerva_engine.notation.models import NormalizationKind
from minerva_engine.notation.names import spell_as_command
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_a_command_in_a_name_field_is_read_as_the_name_and_shown() -> None:
    cleaned, notes = prepare_arguments(
        "integrate",
        {
            "latex": r"e^{-\nu^2}",
            "variable": r"\nu",
            "parameter": r"\theta_{1}",
            "assumptions": {r"\theta_1": ["positive"], "m": ["real"]},
        },
    )
    assert cleaned["variable"] == "nu"
    assert cleaned["parameter"] == "theta_1"
    assert cleaned["assumptions"] == {"theta_1": ["positive"], "m": ["real"]}
    assert cleaned["latex"] == r"e^{-\nu^2}"  # the formula is not touched by the name reading
    assert {n.kind for n in notes} == {NormalizationKind.NAME_SPELLING}
    assert {(n.source, n.target) for n in notes} == {
        (r"\nu", "nu"),
        (r"\theta_{1}", "theta_1"),
        (r"\theta_1", "theta_1"),
    }


def test_lists_and_objects_of_names_are_read_too() -> None:
    cleaned, _ = prepare_arguments(
        "vector_calculus",
        {
            "constants": [r"\rho", r"\epsilon_0", "k"],
            "fields": [{"name": "E", "kind": "vector"}, {"name": r"\Omega_1", "kind": "scalar"}],
        },
    )
    assert cleaned["constants"] == ["rho", "epsilon_0", "k"]
    assert [f["name"] for f in cleaned["fields"]] == ["E", "Omega_1"]
    differentiated, _ = prepare_arguments(
        "differentiate", {"latex": "x", "variables": [{"name": r"\theta_1", "order": 2}]}
    )
    assert differentiated["variables"] == [{"name": "theta_1", "order": 2}]


def test_two_spellings_of_one_name_are_never_merged() -> None:
    both = {r"\nu": ["positive"], "nu": ["negative"]}
    cleaned, notes = prepare_arguments("integrate", {"latex": "x", "assumptions": both})
    assert cleaned["assumptions"] == both  # left as sent: the engine refuses or reads each as it is
    assert notes == ()


def test_nothing_else_is_rewritten() -> None:
    arguments = {
        "variable": r"\Gamma",  # the function, not a letter
        "constants": [r"\dot{x}", "nu", r"\nu0"],
        "assumptions": {r"\frac{a}{b}": ["real"]},
    }
    cleaned, notes = prepare_arguments("integrate", arguments)
    assert cleaned == arguments and notes == ()


def test_a_call_with_command_names_gives_the_result_of_the_call_with_plain_names(
    ctx: ToolContext,
) -> None:
    formula = r"\exp\left(-\frac{(\nu-\nu_0)^2}{2 s^2}\right)"
    common = {"latex": formula, "lower": r"-\infty", "upper": r"\infty"}
    plain = run_call(
        "integrate",
        {**common, "variable": "nu", "assumptions": {"s": ["positive"], "nu_0": ["real"]}},
        ctx,
    )
    spelled = run_call(
        "integrate",
        {**common, "variable": r"\nu", "assumptions": {"s": ["positive"], r"\nu_0": ["real"]}},
        ctx,
    )
    assert plain.status == "ok", plain.for_model
    assert spelled.status == "ok", spelled.for_model
    assert spelled.known_latex == plain.known_latex
    assert "name_spelling" not in spelled.for_model  # the line says what was read, in words
    assert r"read `\nu` as `nu`" in spelled.for_model


def test_a_wrong_variable_is_still_a_wrong_variable(ctx: ToolContext) -> None:
    """The name reading never picks a variable: `\\rho` is `rho`, and a formula without `rho` is not about it."""
    out = run_call(
        "differentiate",
        {"latex": r"\nu^2 + 3", "variables": [{"name": r"\rho", "order": 1}]},
        ctx,
    )
    assert (
        out.status == "ok" and "0" in out.for_model
    )  # d/d rho of an expression free of rho is 0, not 2 nu
    assert "2 \\nu" not in out.for_model


def test_the_constants_of_a_vector_problem_may_be_greek_commands(ctx: ToolContext) -> None:
    arguments: dict[str, Any] = {
        "action": "evaluate",
        "expression": r"\nabla\cdot\mathbf{E}",
        "coordinates": "cartesian",
        "fields": [
            {
                "name": "E",
                "kind": "vector",
                "components": ["rho*x/(3*epsilon_0)", "rho*y/(3*epsilon_0)", "rho*z/(3*epsilon_0)"],
            }
        ],
        "constants": [r"\rho", r"\epsilon_0"],
        "assumptions": {r"\epsilon_0": ["positive"], r"\rho": ["positive"]},
    }
    out = run_call("vector_calculus", arguments, ctx)
    assert out.status == "ok", out.for_model
    assert r"\frac{\rho}{\epsilon_{0}}" in out.for_model
    wrong = run_call(
        "vector_calculus",
        {
            **arguments,
            "fields": [{**arguments["fields"][0], "components": ["rho*x/(3*epsilon_0)", "0", "0"]}],
        },
        ctx,
    )
    assert wrong.for_model != out.for_model


def test_the_unknown_of_isolate_variable_may_be_a_greek_command(ctx: ToolContext) -> None:
    out = run_call(
        "isolate_variable",
        {
            "equation": r"S = -\frac{A (\rho - \rho_0) g}{R T}",
            "variable": r"\rho",
            "assumptions": {"R": ["positive"], "T": ["positive"]},
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "rho_0" in out.for_model or r"\rho_{0}" in out.for_model


def test_the_corruption_operator_is_the_inverse_of_the_reading() -> None:
    operator = OPERATORS["names:latex_greek"]
    clean = {"latex": "x", "variable": "nu", "assumptions": {"theta_1": ["real"], "m": ["real"]}}
    damaged = operator("integrate", clean)
    assert damaged is not None
    assert damaged["variable"] == r"\nu"
    assert damaged["assumptions"] == {r"\theta_{1}": ["real"], "m": ["real"]}
    restored, _ = prepare_arguments("integrate", damaged)
    assert restored == clean
    assert operator("integrate", {"latex": "x", "variable": "x"}) is None


def test_map_names_reports_what_it_changed() -> None:
    out, changes = map_names({"variable": "nu", "constants": ["a", "rho"]}, spell_as_command)
    assert out == {"variable": r"\nu", "constants": ["a", r"\rho"]}
    assert changes == [("nu", r"\nu"), ("rho", r"\rho")]
