"""The `evaluate_numeric` tool: exact arithmetic on the user's numbers, never mental arithmetic.

Expected values are worked by hand. A value is a numerical fact about the given numbers: the evaluation is the card's
one result (numbered as a name), summary rows and metrics are not numbered, nothing has a result id, a refusal shows
no number, and a number no user message wrote is labelled on the card.
"""

from __future__ import annotations

import re

import pytest
from minerva_api.agent import toolsets
from minerva_api.agent.arguments import repair_arguments
from minerva_api.agent.card_equations import SINGLE_RESULT, result_formula
from minerva_api.agent.numeric_tools import NOT_FROM_USER
from minerva_api.agent.prompts import CORE_RULES, GROUP_KEYWORDS, GROUP_TOOLS
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import SCALAR_TOOLS, TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

CONE = {
    "action": "evaluate",
    "latex": r"\frac{\pi r^2}{h}",
    "values": {"r": "6/5", "h": "3/2"},
}
COUNTS = {"action": "classification", "counts": {"tp": 40, "fp": 10, "fn": 20}}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def with_messages(ctx: ToolContext, *messages: str) -> ToolContext:
    return ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=list(messages))


# ---------------------------------------------------------------------------------- placement and schema


def test_it_has_its_own_group_the_core_names_it_and_it_has_no_handle() -> None:
    assert GROUP_TOOLS["numeric"] == ("evaluate_numeric",)
    assert "evaluate_numeric" not in toolsets.CORE_TOOLS
    assert "evaluate_numeric" in CORE_RULES[0]  # the rule against mental arithmetic names the tool
    for phrase in (
        "assign each point to the nearest centroid (k-means)",
        "what is the mean and standard deviation of 2, 4, 9",
        "compute precision, recall and f1",
        "evaluate f at x = 2",
        "find the normalizing constant",
    ):
        assert re.search(GROUP_KEYWORDS["numeric"], phrase), phrase
    assert "numeric" in toolsets.groups_in_text("What is the median of 1, 2, 3?")
    assert "evaluate_numeric" not in REFERENCEABLE_TOOLS
    assert "evaluate_numeric" in SCALAR_TOOLS


def test_the_variance_kind_is_never_defaulted_and_every_field_is_typed() -> None:
    schema = TOOLS["evaluate_numeric"].schema()["function"]["parameters"]
    assert schema["required"] == ["action"]
    props = schema["properties"]
    assert (
        props["variance"]["default"] is None
        and "ONLY if the user said" in props["variance"]["description"]
    )
    assert "format" not in props  # hidden, LaTeX by default
    assert "LaTeX" in props["latex"]["description"]
    counts = schema["$defs"]["CountsArgs"]["properties"]
    assert counts["tn"]["default"] is None and "never guess" in counts["tn"]["description"]
    assert props["data"]["maxItems"] == 500 and props["points"]["maxItems"] == 50


# ---------------------------------------------------------------------------------- results


def test_exact_value_remains_attached_to_the_submitted_expression(ctx: ToolContext) -> None:
    expr = r"\sqrt{3}\left(\frac{8}{27}\right)^{1/3}"
    result = execute("evaluate_numeric", {"action": "evaluate", "latex": expr}, ctx)
    assert result.status == "ok"
    assert f"Expression submitted (latex): {expr!r}" in result.for_model
    assert "physical interpretation needs separate support" in result.for_model


def test_the_model_reads_the_sign_of_the_evaluated_expression(ctx: ToolContext) -> None:
    expression = r"2 - \sqrt{5}"
    out = execute("evaluate_numeric", {"action": "evaluate", "latex": expression}, ctx)
    assert out.status == "ok"
    assert out.card.data["result"]["sign"] == "negative"
    assert f"input_as_read=${expression}$" in out.for_model
    assert (
        r"value = $2 - \sqrt{5}$ ≈ -0.236067977499790 (the evaluated value is negative)"
        in out.for_model
    )


def test_an_evaluation_is_exact_with_a_decimal_and_one_numbered_result(ctx: ToolContext) -> None:
    out = execute("evaluate_numeric", CONE, ctx)
    assert out.status == "ok" and out.card.type == "numeric"
    assert r"\frac{24 \pi}{25}" in out.for_model and "3.01592894744620" in out.for_model
    assert "not an identity" in out.for_model
    assert out.evidence is not None and out.evidence.accepted and out.evidence.check == "numeric"
    assert r"\frac{24 \pi}{25}" in out.known_latex
    assert "numeric" in SINGLE_RESULT
    assert result_formula("numeric", out.card.data) == r"\frac{24 \pi}{25}"
    # the expression as read is the user's input: quoted, never verified
    assert all(r"\pi r^{2}" not in k for k in out.known_latex)


def test_two_body_decay_has_verified_lab_ranges_and_directions(ctx: ToolContext) -> None:
    assert "numeric" in toolsets.groups_in_text("Find the lab momentum for a two-body decay.")
    out = execute(
        "evaluate_numeric",
        {
            "action": "two_body_decay",
            "values": {
                "parent_mass": "5",
                "daughter_mass": "0",
                "other_mass": "3",
                "parent_momentum": "12",
            },
        },
        ctx,
    )
    assert out.status == "ok" and out.card.title == "Two-body decay"
    assert out.evidence is not None and out.evidence.accepted and out.evidence.check == "numeric"
    assert "daughter moves backward relative to the positive longitudinal lab axis" in out.for_model
    assert "daughter energy in the parent rest frame" in out.for_model
    assert "maximum transverse lab momentum magnitude" in out.for_model
    assert r"kinematic relation: $p_\perp=q\sin\theta^*$" in out.for_model
    assert out.card.data["result"]["directions"] == {
        "longitudinal_min": "backward",
        "longitudinal_max": "forward",
    }


def test_the_confusion_matrix_example(ctx: ToolContext) -> None:
    out = execute("evaluate_numeric", COUNTS, ctx)
    assert out.status == "ok"
    for expected in (r"\frac{4}{5}", r"\frac{2}{3}", r"\frac{8}{11}"):
        assert f"${expected}$" in out.for_model
    assert "true negatives was not given" in out.for_model
    # rows of a summary or of metrics are facts about the data, not numbered formulas
    assert result_formula("numeric", out.card.data) is None


def test_both_variances_when_the_user_did_not_say_which(ctx: ToolContext) -> None:
    out = execute("evaluate_numeric", {"action": "summary", "data": [2, 4, 4, 4, 5, 5, 7, 9]}, ctx)
    assert out.status == "ok"
    assert "population variance (divides by n) = $4$" in out.for_model
    assert r"sample variance (divides by n - 1) = $\frac{32}{7}$" in out.for_model
    assert "did not say which" in out.for_model
    out = execute(
        "evaluate_numeric",
        {
            "action": "summary",
            "data": ["2", "4", "4", "4", "5", "5", "7", "9"],
            "variance": "sample",
        },
        ctx,
    )
    assert "population variance" not in out.for_model and "did not say which" not in out.for_model


def test_nearest_centers_are_listed_with_ties(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "distances",
            "points": [[0, 0], [3, 4], [1, 1]],
            "centers": [[0, 0], [2, 2]],
        },
        ctx,
    )
    assert "nearest center of p3: c1, c2 (tie)" in out.for_model


# ---------------------------------------------------------------------------------- refusals


def test_division_by_zero_is_refused_with_no_number(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\frac{1}{x - 1}", "values": {"x": "1"}},
        ctx,
    )
    assert out.status == "unsupported" and "undefined_at_values" in out.for_model
    assert "nan" not in out.for_model.lower()
    assert out.known_latex == [] and "result_latex" not in out.card.data
    assert out.evidence is not None and not out.evidence.accepted


def test_a_missing_value_is_a_question(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric", {"action": "evaluate", "latex": "x + y", "values": {"x": "1"}}, ctx
    )
    assert out.status == "parse_error" and "Ask the user" in out.for_model


def test_a_declared_matrix_is_never_evaluated_as_a_number(ctx: ToolContext) -> None:
    matrix_ctx = ToolContext(engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}))
    out = execute(
        "evaluate_numeric",
        {"action": "evaluate", "latex": "A^2", "values": {"A": "2"}},
        matrix_ctx,
    )
    assert out.status != "ok" and out.known_latex == []


# ---------------------------------------------------------------------------------- provenance


def test_numbers_no_user_message_wrote_are_labelled(ctx: ToolContext) -> None:
    out = execute("evaluate_numeric", CONE, with_messages(ctx, "Evaluate pi r^2 / h for me."))
    assert out.card.data["provenance"]["not_from_user"] == ["6/5", "3/2"]
    assert NOT_FROM_USER in out.for_model
    out = execute(
        "evaluate_numeric", CONE, with_messages(ctx, "Evaluate pi r^2/h at r = 1.2 and h = 1.5")
    )
    assert out.card.data["provenance"]["not_from_user"] == []
    assert NOT_FROM_USER not in out.for_model


# ---------------------------------------------------------------------------------- the root action

CYCLOID_ROOT = {
    "action": "root",
    "latex": r"\theta - \sin\theta = 1 - \cos\theta",
    "variable": r"\theta",
    "lower": "1",
    "upper": "3",
}


def test_root_finds_the_cycloid_angle_and_says_numerically(ctx: ToolContext) -> None:
    out = execute("evaluate_numeric", CYCLOID_ROOT, with_messages(ctx, "solve it between 1 and 3"))
    assert out.status == "ok", out.for_model
    assert "≈ 2.41201114391353 (numerical, 15 significant digits)" in out.for_model
    assert out.card.title == "Numerical results"
    assert "found numerically" in out.for_model and "not an exact value" in out.for_model
    assert "computed exactly" not in out.for_model.lower()
    assert out.known_latex == []  # a numerical root is never a verified formula
    assert out.card.data["result"]["values"][0]["key"] == "root"
    assert "result_latex" not in out.card.data  # not numbered
    assert "evaluate_numeric" not in REFERENCEABLE_TOOLS


def test_root_bracket_and_unknown_are_never_defaulted_and_provenance_is_shown(
    ctx: ToolContext,
) -> None:
    for field in ("variable", "lower", "upper"):
        out = execute(
            "evaluate_numeric", {k: v for k, v in CYCLOID_ROOT.items() if k != field}, ctx
        )
        assert out.status == "parse_error" and "result=none" in out.for_model, field
    out = execute("evaluate_numeric", CYCLOID_ROOT, with_messages(ctx, "the angle for the cycloid"))
    assert out.card.data["provenance"]["not_from_user"] == ["1", "3"]  # labelled, not refused


def test_root_refusals_tell_the_model_what_to_ask(ctx: ToolContext) -> None:
    several = execute(
        "evaluate_numeric",
        {
            "action": "root",
            "latex": "sin(x)",
            "format": "text",
            "variable": "x",
            "lower": "1",
            "upper": "10",
        },
        ctx,
    )
    assert several.status == "not_verified" and "several_roots" in several.for_model
    assert "which root" in several.for_model and "result=none" in several.for_model
    none = execute("evaluate_numeric", {**CYCLOID_ROOT, "lower": "0.5", "upper": "1"}, ctx)
    assert "no_sign_change" in none.for_model and "does not show" in none.for_model
    pole = execute(
        "evaluate_numeric",
        {
            "action": "root",
            "latex": "1/x",
            "format": "text",
            "variable": "x",
            "lower": "-1",
            "upper": "2",
        },
        ctx,
    )
    assert pole.status == "unsupported" and "result=none" in pole.for_model


def test_root_schema_names_the_new_fields() -> None:
    schema = TOOLS["evaluate_numeric"].args_model.model_json_schema()["properties"]
    assert "root" in schema["action"]["enum"]
    for name in ("variable", "lower", "upper"):
        assert "root:" in schema[name]["description"]
    assert "\\theta" in schema["variable"]["description"]


def test_an_equation_sent_under_equation_is_the_formula(ctx: ToolContext) -> None:
    # A model wrote the root's equation under `equation`; the shape repair moves it to the one formula field and
    # says so (a closed alias list, never a guess about another field).
    sent = {k: v for k, v in CYCLOID_ROOT.items() if k != "latex"} | {
        "equation": CYCLOID_ROOT["latex"]
    }
    repaired, notes = repair_arguments(TOOLS["evaluate_numeric"].args_model, sent)
    assert repaired["latex"] == CYCLOID_ROOT["latex"] and "equation" not in repaired
    assert [n.source for n in notes] == ["equation: the formula"] and notes[0].target == "latex"
    out = execute("evaluate_numeric", repaired, with_messages(ctx, "solve it between 1 and 3"))
    assert out.status == "ok" and "2.41201114391353" in out.for_model


def test_rounded_root_is_not_labelled_as_exact(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric", {"action": "evaluate", "latex": r"\sqrt{2}", "digits": 12}, ctx
    )
    assert out.status == "ok" and out.evidence and out.evidence.accepted
    assert r"value = $\sqrt{2}$ ≈ 1.41421356237" in out.for_model
    assert "rounded decimal" in out.for_model and "computed exactly" not in out.for_model
    assert out.card.data["result_latex"] == r"\sqrt{2}"


def test_evaluate_of_a_finite_sum_is_run_as_the_sums_tool(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\sum_{j=1}^{M} j^2", "values": {"M": "30"}},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "action=evaluate_constant" in out.for_model and "9455" in out.for_model


def test_a_sum_with_a_symbol_without_a_value_has_no_number(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\sum_{j=1}^{M} j q", "values": {"M": "30"}},
        ctx,
    )
    assert out.status == "unsupported", out.for_model
    assert "no value was given for q" in out.for_model


def test_a_missing_action_is_evaluate_only_when_nothing_else_could_be_meant() -> None:
    model = TOOLS["evaluate_numeric"].args_model
    for sent in ({"latex": "a+b", "values": {"a": "1", "b": "2"}}, {"expression": "2/3 + 5"}):
        repaired, notes = repair_arguments(model, sent)
        assert repaired["action"] == "evaluate", repaired
        assert any("evaluate" in n.describe() for n in notes)
    for ambiguous in (
        {"latex": "x^2 = 2"},
        {"latex": "x^2 - 2", "lower": "0", "upper": "2"},
        {"latex": "x", "columns": {"x": ["1"]}},
        {"values": {"a": "1"}},
    ):
        repaired, _ = repair_arguments(model, ambiguous)
        assert "action" not in repaired, repaired


def _sum(ctx: ToolContext, latex: str, **more: object) -> str:
    return execute(
        "evaluate_numeric", {"action": "evaluate", "latex": latex, **more}, ctx
    ).for_model


def test_a_sum_needs_every_value_and_reads_the_same_numbers(ctx: ToolContext) -> None:
    formula = r"\sum_{j=1}^{3} j x"
    missing = _sum(ctx, formula)
    assert "x" in missing and "6 x" not in missing and "no value was given" in missing
    assert r"6 \sqrt{3}" in _sum(ctx, formula, values={"x": r"\sqrt{3}"})
    forty = _sum(ctx, r"\sum_{k=1}^{5} \frac{1}{\sqrt{k}}", digits=40)
    assert "3.231670645876131228191827876353061742021" in forty  # mpmath at 60 digits
    assert "undefined" in _sum(ctx, r"\sum_{j=1}^{3} \frac{x}{x}", values={"x": "0"})
