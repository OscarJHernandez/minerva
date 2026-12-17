"""Notation Minerva does not read in an operation is refused with a typed code that names the form or tool that does.

Through the tools a model calls: the refusal reaches the model as one `diagnostic: {...}` line with a closed code
(and only the code is logged), so the loop and the model act on it without parsing prose. Accepted everyday
notation (`\\hbar`, binomials, factorials) is covered with the engine in `test_everyday_notation.py`; here is what
the tool layer adds. Every formula was written for this file.
"""

from __future__ import annotations

import json

import pytest
from minerva_api.agent.evaluation.corruption import run_call
from minerva_api.agent.tools import ToolContext, ToolOutput
from minerva_api.agent.tracing import REASON_CODES
from minerva_engine import Engine
from minerva_engine.notation.models import InputCode
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def diagnostic(out: ToolOutput) -> dict[str, object]:
    line = next(ln for ln in out.for_model.splitlines() if ln.startswith("diagnostic: "))
    return json.loads(line.removeprefix("diagnostic: "))  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("simplify", {"latex": r"\sum_{i=1}^{4} i x", "goal": "simplify"}),
        ("evaluate_numeric", {"action": "evaluate", "latex": r"3 + \prod_{i=1}^{3} i"}),
        ("series", {"latex": r"\sum_{i=1}^{3} x^i", "variable": "x", "point": "0", "order": 2}),
    ],
)
def test_a_sum_in_a_scalar_tool_names_the_sums_tool(
    ctx: ToolContext, tool: str, arguments: dict[str, object]
) -> None:
    out = run_call(tool, arguments, ctx)
    assert out.status == "parse_error"
    assert out.reason_code == "sum_not_read_here"
    info = diagnostic(out)
    assert info["code"] == "sum_not_read_here" and info["suggestions"] == ["sums"]
    assert "sums" in out.for_model


def test_check_identity_checks_a_sum_on_explicit_instances(ctx: ToolContext) -> None:
    right = run_call("check_identity", {"latex": r"\sum_{i=1}^{4} i = 10"}, ctx)
    assert right.status == "ok", right.for_model
    assert "verdict=numerically_equal" in right.for_model
    wrong = run_call("check_identity", {"latex": r"\sum_{i=1}^{4} i = 11"}, ctx)
    assert "verdict=not_identity" in wrong.for_model


def test_the_sums_tool_itself_reads_the_same_sum(ctx: ToolContext) -> None:
    out = run_call(
        "sums",
        {"action": "evaluate_constant", "latex": r"\sum_{i=1}^{4} i"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "$10$" in out.for_model
    wrong = run_call(
        "sums",
        {"action": "check", "latex": r"\sum_{i=1}^{4} i", "candidate": {"result": "11"}},
        ctx,
    )
    assert wrong.status != "ok" or "10" in wrong.for_model


def test_a_prime_names_the_spelling_that_is_read(ctx: ToolContext) -> None:
    out = run_call(
        "substitute",
        {"latex": r"A x'^2 + B y'", "relations": [r"y' = 2 x'"]},
        ctx,
    )
    assert out.status == "parse_error" and out.reason_code == "prime_notation"
    info = diagnostic(out)
    assert info["recoverable"] is True
    assert info["symbols"] == ["x'", "y'"]
    assert info["suggestions"] == ["x_{p}", "y_{p}"]
    renamed = run_call(
        "substitute",
        {"latex": r"A x_{p}^2 + B y_{p}", "relations": [r"y_{p} = 2 x_{p}"]},
        ctx,
    )
    assert renamed.status == "ok", renamed.for_model


def test_a_leibniz_fraction_is_refused_and_a_declared_d_is_not(ctx: ToolContext) -> None:
    out = run_call("simplify", {"latex": r"\frac{dn}{dy} \cdot y", "goal": "simplify"}, ctx)
    assert out.status == "parse_error" and out.reason_code == "derivative_notation_not_read"
    assert "differentiate" in diagnostic(out)["suggestions"]  # type: ignore[operator]
    declared = run_call(
        "simplify",
        {"latex": r"\frac{dn}{dy} \cdot y", "goal": "simplify", "assumptions": {"d": ["positive"]}},
        ctx,
    )
    # the user's own symbol d: an ordinary fraction, read as written (d n y / (d y) is n)
    assert declared.status != "parse_error" and "input_as_read=$n$" in declared.for_model


def test_an_index_declared_as_more_than_an_integer_is_a_typed_recoverable_refusal(
    ctx: ToolContext,
) -> None:
    out = run_call(
        "sums",
        {
            "action": "evaluate_constant",
            "latex": r"\sum_{k=0}^{3} k",
            "assumptions": {"k": ["real", "negative"]},
        },
        ctx,
    )
    assert out.reason_code == "bound_index_declared"
    assert diagnostic(out)["recoverable"] is True


def test_the_new_codes_are_in_the_logged_vocabulary() -> None:
    for code in (
        InputCode.SUM_NOT_READ_HERE,
        InputCode.PRIME_NOTATION,
        InputCode.DERIVATIVE_NOTATION_NOT_READ,
        InputCode.BOUND_INDEX_DECLARED,
    ):
        assert code.value in REASON_CODES


def test_a_product_of_numbers_is_multiplied_and_a_unit_is_refused(ctx: ToolContext) -> None:
    ok = run_call(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\frac{P}{T}", "values": {"P": "10*133.3", "T": "2"}},
        ctx,
    )
    assert ok.status == "ok", ok.for_model
    assert "666.5" in ok.for_model  # 10 * 133.3 / 2, by hand
    unit = run_call(
        "evaluate_numeric",
        {"action": "evaluate", "latex": r"\frac{P}{T}", "values": {"P": "10 Pa", "T": "2"}},
        ctx,
    )
    assert unit.status == "parse_error" and "unit" in unit.for_model
    assert "check_units" in unit.for_model


def test_hbar_is_a_symbol_in_a_tool_call_and_a_wrong_twin_is_rejected(ctx: ToolContext) -> None:
    good = run_call(
        "check_identity",
        {
            "latex": r"\frac{\hbar^2 k^2}{2m} \cdot \frac{2m}{\hbar k} = \hbar k",
            "assumptions": {"hbar": ["positive"], "k": ["positive"], "m": ["positive"]},
        },
        ctx,
    )
    assert good.status == "ok" and "proved_equal" in good.for_model, good.for_model
    bad = run_call(
        "check_identity",
        {
            "latex": r"\frac{\hbar^2 k^2}{2m} \cdot \frac{2m}{\hbar k} = \hbar^2 k",
            "assumptions": {"hbar": ["positive"], "k": ["positive"], "m": ["positive"]},
        },
        ctx,
    )
    assert "not_identity" in bad.for_model


def test_differentiate_takes_the_derivative_of_a_sum_term_by_term(ctx: ToolContext) -> None:
    arguments = {
        "latex": r"\sum_{i=1}^{N} \frac{(x_i-\mu)^2}{2}",
        "variables": [{"name": "mu"}],
        "assumptions": {"N": ["integer", "positive"], "x": ["real"], "mu": ["real"]},
    }
    out = run_call("differentiate", arguments, ctx)
    assert out.status == "ok", out.for_model
    assert "checked for" in out.for_model and "NOT a proof" in out.for_model


def test_differentiate_of_a_sum_refuses_a_second_order_and_the_index(ctx: ToolContext) -> None:
    base = {
        "latex": r"\sum_{i=1}^{N} x_i \mu",
        "assumptions": {"N": ["integer", "positive"], "x": ["real"], "mu": ["real"]},
    }
    second = run_call("differentiate", {**base, "variables": [{"name": "mu", "order": 2}]}, ctx)
    assert second.status == "unsupported" and "FIRST order" in second.for_model
    index = run_call("differentiate", {**base, "variables": [{"name": "i"}]}, ctx)
    assert index.status != "ok"


def test_check_identity_reads_sample_means_only_when_declared(ctx: ToolContext) -> None:
    arguments = {
        "latex": r"\sum_{i=1}^{N}(x_i-\bar x) = 0",
        "assumptions": {"N": ["integer", "positive"], "x": ["real"]},
    }
    assert "verdict=not_identity" in run_call("check_identity", arguments, ctx).for_model
    declared = run_call("check_identity", {**arguments, "sample_means": ["x"]}, ctx)
    assert "verdict=numerically_equal" in declared.for_model


def test_leibniz_notation_in_differentiate_asks_for_the_operand_and_may_be_retried(
    ctx: ToolContext,
) -> None:
    """QA 2026-12-16: \\frac{d}{dx} sent to `differentiate` was refused three times as unrecoverable."""
    out = run_call(
        "differentiate",
        {"latex": r"\frac{d}{dx}\left(x^2 \sin x\right)", "variables": [{"name": "x"}]},
        ctx,
    )
    assert out.status == "parse_error"
    assert out.reason_code == "derivative_notation_not_read"
    assert diagnostic(out)["recoverable"] is True
    assert "without \\frac{d}{dx}" in out.for_model and "`variables`" in out.for_model
    # elsewhere the refusal stays as it was: the operand is not the fix there
    other = run_call("simplify", {"latex": r"\frac{d}{dx} x^2", "goal": "simplify"}, ctx)
    assert other.reason_code == "derivative_notation_not_read"
    assert diagnostic(other)["recoverable"] is False
    # the operand alone is differentiated as usual
    fixed = run_call("differentiate", {"latex": r"x^2 \sin x", "variables": [{"name": "x"}]}, ctx)
    assert fixed.status == "ok", fixed.for_model


def test_a_finite_numeric_sum_also_gives_its_decimal(ctx: ToolContext) -> None:
    """QA 2026-12-16: no tool turned a long exact rational from `sums` into a decimal."""
    from minerva_api.agent.stat_tools import rational_decimal

    out = run_call(
        "sums",
        {"action": "evaluate_constant", "latex": r"\sum_{n=1}^{40} \frac{(-1)^{n+1}}{n^{3}}"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    # 0.901535157534067: the partial sum in exact fractions (Python Fraction), eta(3) = 0.901543 less ~1/(2*41^3)
    assert "decimal=0.901535157534067 " in out.for_model
    assert rational_decimal(r"\frac{1}{3}") == "0.333333333333333"
    assert rational_decimal(r"-\frac{22}{7}") == "-3.14285714285714"
    assert rational_decimal("12") is None and rational_decimal(r"\frac{x}{3}") is None
    assert rational_decimal(r"\frac{1}{3} + \pi") is None
