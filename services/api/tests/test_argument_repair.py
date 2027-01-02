"""Argument shapes a model gets wrong are repaired from a closed list, and the repair is reported.

Regression: `coordinates: "X, Y, s"` and an `expression` field on a tool whose formula is `lagrangian` cost a model
call each. The schema decides the target in every case here; anything it does not decide stays an
`invalid_arguments` refusal.
"""

import pytest
from minerva_api.agent.arguments import repair_arguments
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import TOOLS, ToolContext, check_arguments
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import final, play

LAGRANGIAN = TOOLS["analyze_lagrangian"].args_model
ODE = TOOLS["ode_solve_symbolic"].args_model


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


def test_valid_arguments_are_returned_as_they_came() -> None:
    arguments = {"lagrangian": "1/2*m*x_dot^2", "coordinates": ["x"]}
    repaired, notes = repair_arguments(LAGRANGIAN, arguments)
    assert repaired is arguments and notes == ()


@pytest.mark.parametrize("given", ["X, Y, s", "[X, Y, s]", '["X", "Y", "s"]', "X,Y,s"])
def test_a_list_of_names_given_as_one_string_is_split(given: str) -> None:
    repaired, notes = repair_arguments(LAGRANGIAN, {"lagrangian": "x", "coordinates": given})
    assert repaired["coordinates"] == ["X", "Y", "s"]
    assert notes and notes[0].kind.value == "shape"


def test_a_string_that_is_not_a_list_of_names_is_not_split() -> None:
    repaired, notes = repair_arguments(LAGRANGIAN, {"lagrangian": "x", "coordinates": "x + y"})
    assert repaired["coordinates"] == "x + y" and notes == ()


def test_one_equation_where_a_list_is_wanted_becomes_a_list_of_one() -> None:
    repaired, _ = repair_arguments(ODE, {"equations": "y' = -2 y", "independent": "x"})
    assert repaired["equations"] == ["y' = -2 y"]


def test_a_json_object_given_as_text_is_parsed() -> None:
    repaired, notes = repair_arguments(
        LAGRANGIAN, {"lagrangian": "x", "coordinates": ["x"], "assumptions": '{"m": ["positive"]}'}
    )
    assert repaired["assumptions"] == {"m": ["positive"]} and len(notes) == 1


def test_broken_json_is_left_for_the_validator() -> None:
    arguments = {"lagrangian": "x", "coordinates": ["x"], "assumptions": '{"m": ["positive"'}
    repaired, notes = repair_arguments(LAGRANGIAN, arguments)
    assert repaired is arguments and notes == ()


def test_a_formula_under_another_name_is_moved_to_the_tools_formula_field() -> None:
    repaired, notes = repair_arguments(
        LAGRANGIAN, {"expression": "1/2*m*x_dot^2", "coordinates": ["x"]}
    )
    assert repaired == {"lagrangian": "1/2*m*x_dot^2", "coordinates": ["x"]}
    assert "lagrangian" in notes[0].target


def test_an_alias_is_not_used_when_the_tool_has_that_field_or_two_formula_fields() -> None:
    simplify = TOOLS["simplify"].args_model
    arguments = {"latex": "x", "expression": "y"}
    repaired, _ = repair_arguments(simplify, arguments)
    assert repaired["latex"] == "x"  # the real field wins; the stray one is left for the validator
    conserved = TOOLS["find_conserved_quantities"].args_model
    ambiguous, notes = repair_arguments(conserved, {"expression": "x", "coordinates": ["x"]})
    assert ambiguous["expression"] == "x" and notes == ()


def test_a_number_where_text_is_wanted_is_text() -> None:
    differentiate = TOOLS["series"].args_model
    repaired, _ = repair_arguments(differentiate, {"latex": "\\sin x", "point": 0})
    assert repaired["point"] == "0"
    assert check_arguments("series", {"latex": "\\sin x", "point": 0, "order": 5, "variable": "x"})


def test_a_repaired_call_runs_and_the_repair_is_in_the_trace(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call(
                "analyze_lagrangian",
                {"expression": "1/2*m*x_dot^2 - 1/2*k*x^2", "coordinates": "x"},
            ),
            say("It oscillates."),
        ]
    )
    message = final(play(llm, ctx, limits=AgentLimits(retry_delay_seconds=0)))
    (step,) = message["trace"]
    assert step["status"] == "ok" and step["arguments_valid"]
    assert step["arguments"]["lagrangian"] == "1/2*m*x_dot^2 - 1/2*k*x^2"
    assert step["arguments"]["coordinates"] == ["x"]
    assert "expression" in step["model_arguments"]
    assert "input cleaned:" in step["for_model"] or "shape" in step["for_model"]


VECTOR = TOOLS["vector_calculus"].args_model
SURFACE = {
    "q": ["u", "v", "u*v"],
    "u": {"name": "u", "lower": "0", "upper": "1"},
    "v": {"name": "v", "lower": "0", "upper": "1"},
}


def stokes(**over):  # type: ignore[no-untyped-def]
    base = {
        "action": "integrate",
        "integral": "stokes_theorem",
        "fields": [{"name": "F", "kind": "vector", "components": ["-y*z", "x*z", "x*y"]}],
        "surface": SURFACE,
    }
    return {**base, **over}


def test_a_theorem_without_an_expression_is_about_the_one_declared_field_of_its_kind() -> None:
    repaired, notes = repair_arguments(VECTOR, stokes())
    assert repaired["expression"] == "F"
    assert len(notes) == 1 and notes[0].kind.value == "shape" and "F" in notes[0].note


@pytest.mark.parametrize(
    "arguments",
    [
        stokes(expression="G"),  # an expression the model gave is never replaced
        stokes(
            fields=[
                {"name": "F", "kind": "vector", "components": ["x", "y", "z"]},
                {"name": "G", "kind": "vector", "components": ["y", "z", "x"]},
            ]
        ),  # two candidates: no single reading
        stokes(fields=[{"name": "f", "kind": "scalar", "components": ["x"]}]),  # wrong kind
        stokes(integral="flux"),  # not a theorem
        stokes(fields=[]),
    ],
)
def test_the_theorem_repair_never_guesses_between_fields_or_replaces_a_given_expression(
    arguments: dict,
) -> None:
    repaired, _ = repair_arguments(VECTOR, arguments)
    assert repaired.get("expression") == arguments.get("expression")


def test_a_blank_expression_counts_as_missing_and_the_gradient_theorem_takes_a_scalar() -> None:
    assert repair_arguments(VECTOR, stokes(expression="  "))[0]["expression"] == "F"
    grad = {
        "action": "integrate",
        "integral": "gradient_theorem",
        "fields": [{"name": "f", "kind": "scalar", "components": ["x*y"]}],
    }
    assert repair_arguments(VECTOR, grad)[0]["expression"] == "f"


# -- shapes seen in the 2026-11-18 live traces ---------------------------------------------------------------
MATRIX = TOOLS["matrix_calculus"].args_model
NUMERIC = TOOLS["ode_solve_numerical"].args_model
SIMPLIFY = TOOLS["simplify"].args_model


def test_a_matrix_keyed_by_symbol_is_named() -> None:
    given = {
        "latex": "(A+B)^2",
        "action": "simplify",
        "matrices": [{"symbol": "A", "rows": 2, "cols": 2}, {"name": "B", "rows": 2}],
    }
    repaired, notes = repair_arguments(MATRIX, given)
    assert repaired["matrices"] == [{"name": "A", "rows": 2, "cols": 2}, {"name": "B", "rows": 2}]
    assert notes and check_arguments("matrix_calculus", repaired)
    both = {"latex": "A", "matrices": [{"symbol": "A", "name": "Z", "rows": 2}]}
    assert repair_arguments(MATRIX, both)[0] is both  # never overwrites a name the model gave


def test_a_condition_without_its_unknown_takes_the_only_unknown() -> None:
    given = {
        "equations": ["x'' + x = 0"],
        "independent": "t",
        "unknowns": ["x"],
        "conditions": [{"at": "0", "order": 0, "value": 1}, {"at": "0", "order": 1, "value": 0}],
        "t_end": 10,
    }
    repaired, notes = repair_arguments(NUMERIC, given)
    assert [c["unknown"] for c in repaired["conditions"]] == ["x", "x"]
    assert notes


def test_a_condition_is_never_assigned_to_one_of_several_unknowns() -> None:
    given = {
        "equations": ["x' = y", "y' = -x"],
        "independent": "t",
        "unknowns": ["x", "y"],
        "conditions": [{"at": "0", "order": 0, "value": 1}],
    }
    assert repair_arguments(NUMERIC, given)[0] is given  # which unknown? Not decided here


def test_the_default_assumption_is_dropped_and_the_others_kept() -> None:
    given = {"latex": r"\sqrt{x^2}", "assumptions": {"x": ["complex"], "y": ["complex", "real"]}}
    repaired, notes = repair_arguments(SIMPLIFY, given)
    assert repaired["assumptions"] == {"y": ["real"]}
    assert notes and check_arguments("simplify", repaired)
    only = repair_arguments(SIMPLIFY, {"latex": "x", "assumptions": {"x": ["complex"]}})[0]
    assert only["assumptions"] == {}
    untouched = {"latex": "x", "assumptions": {"x": ["positive"]}}
    assert repair_arguments(SIMPLIFY, untouched)[0] is untouched


# -- shapes seen in the 2026-11-18 core-suite traces ---------------------------------------------------------
TELESCOPING = TOOLS["creative_telescoping"].args_model
VECTOR = TOOLS["vector_calculus"].args_model
DIFFERENTIATE = TOOLS["differentiate"].args_model


def test_an_integrand_sent_to_a_tool_whose_formula_is_latex_is_moved() -> None:
    given = {
        "integrand": r"\exp(-a x^2)",
        "variable": "x",
        "parameter": "a",
        "lower": "-oo",
        "upper": "oo",
        "assumptions": {"a": ["positive"]},
    }
    repaired, notes = repair_arguments(TELESCOPING, given)
    assert repaired["latex"] == r"\exp(-a x^2)" and "integrand" not in repaired
    assert notes and check_arguments("creative_telescoping", repaired)


def test_the_integrand_alias_never_overrides_a_formula_or_a_real_field() -> None:
    both = {"latex": "x", "integrand": "y", "variable": "x", "parameter": "a"}
    assert repair_arguments(TELESCOPING, both)[0] is both  # the formula was given
    variation = TOOLS["variation"].args_model  # `integrand` is its own field there
    given = {"integrand": r"\dot{x}^2", "functions": ["x"]}
    assert repair_arguments(variation, given)[0] is given


def test_numbers_in_a_list_of_objects_become_text_where_the_tool_takes_text() -> None:
    given = {
        "action": "evaluate",
        "expression": r"\nabla\cdot F",
        "coordinates": "spherical",
        "fields": [{"name": "F", "kind": "vector", "components": [1, 0, 0.5]}],
    }
    repaired, notes = repair_arguments(VECTOR, given)
    assert repaired["fields"][0]["components"] == ["1", "0", "0.5"]
    assert notes and notes[-1].target == "text"
    assert given["fields"][0]["components"] == [1, 0, 0.5]  # the model's own call is not mutated


def test_numbers_stay_numbers_where_the_tool_takes_a_number() -> None:
    given = {"latex": "x^3", "variables": [{"name": "x", "order": 2}]}
    assert repair_arguments(DIFFERENTIATE, given)[0] is given
    flags = {"latex": "x", "variables": [{"name": "x", "order": True}]}
    assert (
        repair_arguments(DIFFERENTIATE, flags)[0] is flags
    )  # a boolean is not a number to convert


# --- a tagged union sent nested under its own tag (statistical_mechanics `system`) ---------------------------
def test_a_system_nested_under_its_kind_is_unwrapped_and_shown() -> None:
    from minerva_api.agent.statmech_tools import StatMechArgs

    sent = {"action": "derive", "system": {"level_family": {"energy": "n", "index": "n"}}}
    fixed, notes = repair_arguments(StatMechArgs, sent)
    assert fixed["system"] == {"kind": "level_family", "energy": "n", "index": "n"}
    assert len(notes) == 1 and "system" in notes[0].source and "level_family" in notes[0].source
    StatMechArgs(**fixed)  # and it validates


def test_a_wrapper_that_is_not_exactly_one_known_tag_is_left_alone() -> None:
    from minerva_api.agent.statmech_tools import StatMechArgs

    for system in (
        {"level_family": {"energy": "n"}, "extra": 1},  # two keys
        {"nonsense": {"energy": "n"}},  # not a tag of the union
        {"level_family": {"kind": "chain", "energy": "n"}},  # tagged differently inside
        {"level_family": "n"},  # not an object
        {"kind": "levels", "levels": [{"energy": "0"}]},  # already right
    ):
        fixed, notes = repair_arguments(StatMechArgs, {"system": system})
        assert fixed["system"] == system and not notes, system


def test_a_list_encoded_twice_is_read_once_and_still_validated() -> None:
    # `coordinates` as `"[\"t\", \"r\", \"\theta\"]"`: the quotes escaped one time too many.
    model = TOOLS["geometry"].args_model
    twice = '[\\"t\\", \\"r\\", \\"\\theta\\"]'
    out, notes = repair_arguments(model, {"coordinates": twice})
    assert out["coordinates"] == ["t", "r", "\\theta"]
    assert notes and notes[0].target == "list"
    # not JSON even then: left as it was, for the schema to refuse
    out, notes = repair_arguments(model, {"coordinates": '[\\"t\\", \\"r'})
    assert out["coordinates"] == '[\\"t\\", \\"r' and notes == ()


# -- matrix shapes: a flat entries list, and a size next to entries ------------------------------------

MATRIX = TOOLS["matrix_calculus"].args_model
S4 = [
    ["4", "1", "0.5", "0.2"],
    ["1", "3", "0.1", "0"],
    ["0.5", "0.1", "2", "0.3"],
    ["0.2", "0", "0.3", "1"],
]


def _matrix_call(**decl):  # type: ignore[no-untyped-def]
    return {"latex": "S^2", "matrices": [{"name": "S", **decl}], "action": "evaluate"}


def _run(arguments, ctx):  # type: ignore[no-untyped-def]
    from minerva_api.agent.evaluation.corruption import _signature, run_call

    output = run_call("matrix_calculus", arguments, ctx)
    return _signature(output)


def _refusal(arguments, ctx):  # type: ignore[no-untyped-def]
    from minerva_api.agent.evaluation.corruption import run_call

    output = run_call("matrix_calculus", arguments, ctx)
    assert output.status != "ok"
    return output.for_model


@pytest.mark.parametrize(
    "size", [{}, {"rows": 4, "cols": 4}, {"rows": 4}], ids=["no_size", "rows_cols", "rows_only"]
)
def test_flat_entries_are_reshaped_row_major_and_give_the_same_result(
    ctx: ToolContext,
    size: dict,  # type: ignore[type-arg]
) -> None:
    flat = [e for row in S4 for e in row]
    repaired, notes = repair_arguments(MATRIX, _matrix_call(entries=flat, **size))
    assert repaired["matrices"][0] == {"name": "S", "entries": S4}
    assert notes[0].note == "entries reshaped to 4x4 row-major"
    assert all(n.kind.value == "shape" for n in notes)
    right = _run(_matrix_call(entries=S4), ctx)
    assert right[0] == "ok" and right[1]
    assert _run(_matrix_call(entries=flat, **size), ctx) == right


def test_a_size_next_to_entries_of_that_shape_is_dropped(ctx: ToolContext) -> None:
    for size in ({"rows": 4, "cols": 4}, {"rows": 4}, {"cols": 4}):
        repaired, notes = repair_arguments(MATRIX, _matrix_call(entries=S4, **size))
        assert repaired["matrices"][0] == {"name": "S", "entries": S4}
        assert len(notes) == 1 and "entries already give the size" in notes[0].note
    right = _run(_matrix_call(entries=S4), ctx)
    assert _run(_matrix_call(entries=S4, rows=4, cols=4), ctx) == right


def test_a_rectangular_size_next_to_matching_entries_is_dropped() -> None:
    entries = [["1", "2", "3"], ["4", "5", "6"]]
    repaired, _ = repair_arguments(MATRIX, _matrix_call(entries=entries, rows=2, cols=3))
    assert repaired["matrices"][0] == {"name": "S", "entries": entries}


@pytest.mark.parametrize(
    ("decl", "message"),
    [
        ({"entries": ["1"] * 15, "rows": 4, "cols": 4}, "got a flat list of 15"),
        ({"entries": ["1"] * 12, "rows": 4, "cols": 4}, "4x4 matrix (16 entries)"),
        ({"entries": ["1"] * 5}, "list of rows"),  # not a square, no size
        ({"entries": ["1"] * 8, "cols": 4}, "list of rows"),  # a column count alone
    ],
)
def test_flat_entries_of_the_wrong_length_are_refused_with_the_expected_shape(
    ctx: ToolContext,
    decl: dict,  # type: ignore[type-arg]
    message: str,
) -> None:
    repaired, notes = repair_arguments(MATRIX, _matrix_call(**decl))
    assert notes == () and repaired["matrices"][0]["entries"] == decl["entries"]
    assert not check_arguments("matrix_calculus", _matrix_call(**decl))
    assert message in _refusal(_matrix_call(**decl), ctx)


@pytest.mark.parametrize(
    ("size", "message"),
    [
        ({"rows": 3, "cols": 3}, "entries are 4x4 and the size says 3x3"),
        ({"rows": 4, "cols": 3}, "entries are 4x4 and the size says 4x3"),
        ({"rows": 3}, "entries are 4x4 and the size says 3x3"),
    ],
)
def test_a_size_that_contradicts_the_entries_is_refused_naming_both_shapes(
    ctx: ToolContext,
    size: dict,  # type: ignore[type-arg]
    message: str,
) -> None:
    repaired, notes = repair_arguments(MATRIX, _matrix_call(entries=S4, **size))
    assert notes == () and repaired["matrices"][0]["rows"] == size["rows"]
    assert not check_arguments("matrix_calculus", _matrix_call(entries=S4, **size))
    assert message in _refusal(_matrix_call(entries=S4, **size), ctx)


@pytest.mark.parametrize("brackets", [("[", "]"), (r"\left[", r"\right]")])
def test_unbraced_expectation_glyph_is_a_visible_transport_repair(
    ctx: ToolContext, brackets: tuple[str, str]
) -> None:
    opening, closing = brackets
    sent = {
        "latex": rf"\mathbb E{opening}(U-c)(V-d){closing}",
        "random": ["U", "V"],
        "constants": ["c", "d"],
        "action": "to_moments",
    }
    canonical = {**sent, "latex": sent["latex"].replace(r"\mathbb E", r"\mathbb{E}")}
    from minerva_api.agent.evaluation.corruption import run_call

    repaired = run_call("expectation", sent, ctx)
    direct = run_call("expectation", canonical, ctx)
    assert repaired.status == direct.status == "ok"
    assert {
        key: value for key, value in repaired.card.data["result"].items() if key != "duration_ms"
    } == {key: value for key, value in direct.card.data["result"].items() if key != "duration_ms"}
    assert repaired.card.data["request"]["constants"] == sent["constants"]
    assert repaired.card.data["request"]["independent"] == []
    assert repaired.card.data["input_cleaned"][0]["source"] == r"\mathbb E"
    assert repaired.card.data["input_cleaned"][0]["target"] == r"\mathbb{E}"


@pytest.mark.parametrize(
    ("tool", "latex"),
    [
        ("expectation", r"\mathbb E_0[U]"),
        ("expectation", r"\mathbb En[U]"),
        ("expectation", r"\mathbb E(U)"),
        ("expectation", r"\mathbb{E}[U]"),
        ("simplify", r"\mathbb E[U]"),
    ],
)
def test_expectation_glyph_rule_only_matches_the_one_bracketed_operator(
    tool: str, latex: str
) -> None:
    from minerva_api.agent.mathinput import prepare_arguments

    given = {"latex": latex}
    prepared, notes = prepare_arguments(tool, given)
    assert prepared is given
    assert not notes


# --- an interval sent as one string, and numbers inside a map of text (QA seed 1216) ----------------------------
RV_TRANSFORM = TOOLS["random_variable_transform"].args_model
WKB = TOOLS["wkb"].args_model


@pytest.mark.parametrize(
    ("given", "ends"),
    [("[0, oo]", ["0", "oo"]), ("(0, oo)", ["0", "oo"]), ("[-1, f(2, 3)]", ["-1", "f(2, 3)"])],
)
def test_an_interval_sent_as_one_string_becomes_the_pair(given: str, ends: list[str]) -> None:
    base = {"action": "sum_independent", "density": "1", "variable": "x"}
    repaired, notes = repair_arguments(RV_TRANSFORM, {**base, "support": given})
    assert repaired["support"] == ends
    assert notes and notes[0].kind.value == "shape" and notes[0].source.startswith("support:")


@pytest.mark.parametrize("given", ["0, oo", "[0, ]", "[,1]"])
def test_a_string_that_is_not_exactly_two_ends_is_not_guessed(given: str) -> None:
    base = {"action": "sum_independent", "density": "1", "variable": "x"}
    repaired, notes = repair_arguments(RV_TRANSFORM, {**base, "support": given})
    assert repaired["support"] == given and not notes


def test_numbers_in_a_map_of_text_become_text() -> None:
    arguments = {"action": "quantization", "values": {"L": 1, "hbar": 1.5, "m": "2"}}
    repaired, notes = repair_arguments(WKB, arguments)
    assert repaired["values"] == {"L": "1", "hbar": "1.5", "m": "2"}
    assert any(n.source.startswith("values:") for n in notes)
    # a boolean is not a number, and a value that is already text is left alone
    _, notes = repair_arguments(WKB, {"action": "quantization", "values": {"L": "1"}})
    assert notes == ()


@pytest.mark.parametrize("wrapped", [True, False])
def test_a_list_of_equations_sent_as_json_text_is_the_list(wrapped: bool) -> None:
    text = r"""["\frac{dz}{dt} = -z", "y' = z"]"""
    sent = {"equations": [text] if wrapped else text, "unknowns": ["z", "y"], "variable": "t"}
    out, notes = repair_arguments(ODE, sent)
    assert out["equations"] == [r"\frac{dz}{dt} = -z", "y' = z"]
    assert any("equations" in n.source for n in notes)


@pytest.mark.parametrize("text", ["[x] = 1", '["x" = 1]', "[1, 2]", "[]", '["y = 1", 2]'])
def test_brackets_that_are_not_a_json_list_of_text_stay_one_formula(text: str) -> None:
    sent = {"equations": [text], "unknowns": ["x"], "variable": "t"}
    out, _ = repair_arguments(ODE, sent)
    assert out["equations"] == [text]


def test_an_empty_argument_a_strict_tool_lacks_is_left_out() -> None:
    from minerva_engine.hypothesis.common import HypothesisInput

    call = {"action": "test", "test": "one_sample_z"}
    for empty in ("{}", "", {}, None):
        cleaned, notes = repair_arguments(HypothesisInput, {**call, "assumptions": empty})
        assert cleaned == call and len(notes) == 1
    # One that says something is not dropped: the tool refuses the call and names it.
    kept, _ = repair_arguments(HypothesisInput, {**call, "assumptions": {"n": ["positive"]}})
    assert "assumptions" in kept
