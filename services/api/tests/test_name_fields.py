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


def test_a_name_mangled_by_a_single_backslash_in_json_is_restored_and_read() -> None:
    # `"\\theta"` in JSON with one backslash arrives as TAB + `heta`.
    cleaned, notes = prepare_arguments(
        "integrate", {"latex": "x", "variable": "\theta", "constants": ["\tau_1", "m"]}
    )
    assert cleaned["variable"] == "theta" and cleaned["constants"] == ["tau_1", "m"]
    assert all(n.kind is NormalizationKind.NAME_SPELLING for n in notes)
    # a name that is not a command with a tab in it is left to be refused as before
    same, none = prepare_arguments("integrate", {"latex": "x", "variable": "a\tb"})
    assert same["variable"] == "a\tb" and none == ()


def test_the_control_escape_operator_is_the_inverse_of_the_restoration() -> None:
    operator = OPERATORS["names:control_escape"]
    clean = {"latex": "x", "variable": "theta", "constants": ["tau_1", "m"]}
    damaged = operator("integrate", clean)
    assert damaged is not None and damaged["variable"] == "\theta"
    restored, _ = prepare_arguments("integrate", damaged)
    assert restored == clean


def test_the_formula_field_of_a_call_is_restored_and_noted() -> None:
    cleaned, notes = prepare_arguments("differentiate", {"latex": "\theta^2 + \x0crac{1}{x}"})
    assert cleaned["latex"] == "\\theta^2 + \\frac{1}{x}"
    assert {n.target for n in notes} == {"\\theta", "\\frac"}


def test_map_names_reports_what_it_changed() -> None:
    out, changes = map_names({"variable": "nu", "constants": ["a", "rho"]}, spell_as_command)
    assert out == {"variable": r"\nu", "constants": ["a", r"\rho"]}
    assert changes == [("nu", r"\nu"), ("rho", r"\rho")]


# --- evaluate_numeric and ode_solve_numerical: the Greek name in every field that holds a name ---------------------
# A researcher's `\theta` / `θ` was refused as a column name, a response or predictor, and as the independent
# variable of an ODE, and an ODE condition written with the Unicode letter was not read. Each now reads as the
# symbol `theta`, shown as a `name_spelling` normalization; a wrong twin (a different Greek letter) stays different.


def test_numeric_column_response_and_predictor_names_are_read() -> None:
    cleaned, notes = prepare_arguments(
        "evaluate_numeric",
        {
            "action": "regression",
            "columns": {"θ": ["1", "2", "3"], "y": ["2", "4", "6"]},
            "response": "y",
            "predictors": [r"\theta"],
        },
    )
    assert list(cleaned["columns"]) == ["theta", "y"]
    assert cleaned["predictors"] == ["theta"]
    assert {n.kind for n in notes} == {NormalizationKind.NAME_SPELLING}
    assert {(n.source, n.target) for n in notes} == {("θ", "theta"), (r"\theta", "theta")}
    other, _ = prepare_arguments("evaluate_numeric", {"columns": {"φ": ["1"]}, "response": r"\phi"})
    assert list(other["columns"]) == ["phi"] and other["response"] == "phi"  # phi, never theta


@pytest.mark.parametrize("spelling", [r"\theta", "θ", "theta"])
def test_numeric_accepts_every_spelling_of_theta(ctx: ToolContext, spelling: str) -> None:
    value = {"action": "evaluate", "latex": r"\theta - \sin\theta", "values": {spelling: "1"}}
    rows = {"action": "evaluate_rows", "latex": r"\theta^2", "columns": {spelling: ["1", "2"]}}
    fit = {
        "action": "regression",
        "columns": {spelling: ["1", "2", "3"], "y": ["2", "4.1", "6"]},
        "response": "y",
        "predictors": [spelling],
    }
    results = [run_call("evaluate_numeric", a, ctx) for a in (value, rows, fit)]
    assert [r.status for r in results] == ["ok", "ok", "ok"], [r.for_model for r in results]
    assert "1 - \\sin{\\left(1 \\right)}" in results[0].for_model
    assert "row 2 = $4$" in results[1].for_model
    if spelling != "theta":
        assert "name_spelling" in results[0].for_model or "read `" in results[0].for_model


def test_numeric_theta_is_not_phi(ctx: ToolContext) -> None:
    out = run_call(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\theta", "values": {r"\phi": "1"}},
        ctx,
    )
    assert out.status == "parse_error" and "theta" in out.for_model  # no value for theta


@pytest.mark.parametrize("spelling", [r"\theta", "θ", "theta"])
def test_ode_numerical_accepts_every_spelling_of_theta(ctx: ToolContext, spelling: str) -> None:
    decay = {
        "equations": [r"\dot{\theta} = -k\,\theta"],
        "unknowns": [spelling],
        "conditions": [r"\theta(0) = 1"],
        "parameters": {"k": 1.0},
        "t_end": 1.0,
    }
    assert run_call("ode_solve_numerical", decay, ctx).status == "ok"
    pendulum = {
        "equations": [r"\ddot{x} = -\sin x"],
        "independent": "t",
        "unknowns": ["x"],
        "conditions": ["x(0) = 1", r"\dot{x}(0) = 0"],
        "t_end": 1.0,
    }
    assert run_call("ode_solve_numerical", pendulum, ctx).status == "ok"
    along = {
        "equations": ["y' = -y"],
        "independent": spelling,
        "unknowns": ["y"],
        "conditions": ["y(0) = 1"],
        "t_end": 1.0,
    }
    assert run_call("ode_solve_numerical", along, ctx).status == "ok"


def test_ode_text_conditions_and_comparison_may_use_the_unicode_letter(ctx: ToolContext) -> None:
    cleaned, notes = prepare_arguments(
        "ode_solve_numerical",
        {
            "equations": ["dθ/dt = -θ"],
            "format": "text",
            "unknowns": ["θ"],
            "conditions": ["θ(0) = 1"],
            "compare_with": ["exp(-t)"],
        },
    )
    assert cleaned["conditions"] == ["theta(0) = 1"]
    assert cleaned["compare_with"] == ["exp(-t)"]
    assert notes
    out = run_call(
        "ode_solve_numerical",
        {
            "equations": ["dθ/dt = -θ"],
            "format": "text",
            "unknowns": ["θ"],
            "independent": "t",
            "conditions": ["θ(0) = 1"],
            "t_end": 1.0,
        },
        ctx,
    )
    assert out.status == "ok", out.for_model
    # `conditions` of another tool are not formulas of this kind and are left alone
    same, _ = prepare_arguments("solve_recurrence", {"conditions": ["P_0 = θ"]})
    assert same["conditions"] == ["P_0 = θ"]


ENTROPY = r"\ln\left(1+\frac{g_2}{g_{1}}e^{-x}\right)"


def test_an_assumption_on_g1_is_read_as_the_g_1_of_the_formula() -> None:
    cleaned, notes = prepare_arguments(
        "limit",
        {"latex": ENTROPY, "variable": "x", "assumptions": {"g1": ["positive"], "g2": ["real"]}},
    )
    assert cleaned["assumptions"] == {"g_1": ["positive"], "g_2": ["real"]}
    assert {(n.source, n.target) for n in notes} == {("g1", "g_1"), ("g2", "g_2")}


@pytest.mark.parametrize(
    ("latex", "assumptions", "more"),
    [
        (r"g_1 + g1", {"g1": ["positive"]}, {}),  # both spellings stand in the formula
        (r"g_1", {"g1": ["positive"], "g_1": ["real"]}, {}),  # g_1 has its own assumption
        (r"g_{12}", {"g1": ["positive"]}, {}),  # another symbol
        (r"\log_1 x", {"g1": ["positive"]}, {}),  # part of a command
        ("g_1*x", {"g1": ["positive"]}, {"format": "text"}),  # g1 is a name of its own in text
        (r"h_1", {"g1": ["positive"]}, {}),
    ],
)
def test_an_assumption_is_never_moved_to_a_name_it_may_not_mean(
    latex: str, assumptions: dict[str, list[str]], more: dict[str, Any]
) -> None:
    cleaned, _ = prepare_arguments("limit", {"latex": latex, "assumptions": assumptions, **more})
    assert cleaned["assumptions"] == assumptions


def _by(name: str, latex: str, **extra: Any) -> dict[str, Any]:
    return {"latex": latex, "variables": [{"name": name, "order": 1}], **extra}


def test_the_python_spelling_of_lambda_is_the_lambda_of_the_formula(ctx: ToolContext) -> None:
    call = _by("lam", r"-m\ln\lambda - \frac{S}{\lambda}", assumptions={"lam": ["positive"]})
    cleaned, notes = prepare_arguments("differentiate", call)
    assert cleaned["variables"] == [{"name": "lambda", "order": 1}]
    assert cleaned["assumptions"] == {"lambda": ["positive"]}
    assert {(n.source, n.target) for n in notes} == {("lam", "lambda")}
    output = run_call("differentiate", call, ctx)
    assert output.card.data["status"] == "ok"
    assert output.card.data["result_latex"] != "0"  # it was a "verified" 0


@pytest.mark.parametrize(
    "call",
    [
        _by("lam", r"-m\ln\mu"),  # no lambda in the formula
        _by("lam", r"lam + \lambda"),  # the short spelling is in the formula as well
        _by("lam", r"\lambda_1 x"),  # another symbol
        _by("lam", r"\lambda x", assumptions={"lambda": ["positive"]}),  # both are declared
        _by("la", r"\lambda x"),
    ],
)
def test_a_short_name_is_left_alone_when_it_may_be_another_symbol(call: dict[str, Any]) -> None:
    cleaned, notes = prepare_arguments("differentiate", call)
    assert cleaned["variables"] == call["variables"]
    assert not notes
