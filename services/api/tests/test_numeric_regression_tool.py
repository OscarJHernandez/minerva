"""`evaluate_numeric` regression and evaluate_rows: the benchmark case where a student needed the least-squares line,
RSS and sigma^2 = RSS / (N - 2) for 11 points, and the model tried one number at a time. Expected values are worked
by hand (see the engine tests) and the 11-point case is cross-checked by NumPy here."""

from __future__ import annotations

import numpy as np
import pytest
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

XS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
YS = ["1.2", "2.9", "5.1", "7.2", "8.8", "11.1", "13.0", "14.8", "17.2", "19.1", "20.9"]
SMALL = {"x": [1, 2, 3, 4], "y": [2, 3, 5, 6]}  # slope 7/5, intercept 1/2, RSS 1/5, sigma^2 1/10


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_schema_has_typed_fields_and_intercept_defaults_to_true() -> None:
    schema = TOOLS["evaluate_numeric"].schema()["function"]["parameters"]
    props = schema["properties"]
    assert schema["required"] == ["action"]
    assert (
        props["intercept"]["default"] is True
        and "constant term" in props["intercept"]["description"]
    )
    assert props["predictors"]["maxItems"] == 8
    assert "regression" in props["action"]["enum"] and "evaluate_rows" in props["action"]["enum"]


def test_the_eleven_point_regression_in_one_call(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "regression",
            "columns": {"x": XS, "y": YS},
            "response": "y",
            "predictors": ["x"],
        },
        ctx,
    )
    assert out.status == "ok" and out.card.type == "numeric"
    x = np.array(XS, dtype=float)
    y = np.array([float(t) for t in YS])
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss = float(np.sum((y - design @ coef) ** 2))
    values = {v["key"]: v for v in out.card.data["result"]["values"]}
    assert float(values["sigma2"]["decimal"]) == pytest.approx(rss / 9, rel=1e-10)
    assert float(values["coef:x"]["decimal"]) == pytest.approx(coef[1], rel=1e-10)
    for expected in ("N - p", "p (fitted parameters, including the intercept)", "sigma^2"):
        assert expected in out.for_model
    assert "intercept was included" in out.for_model
    assert "result_latex" not in out.card.data  # nothing here is a numbered formula


def test_the_hand_checked_line_and_the_optional_lists(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "regression",
            "columns": SMALL,
            "response": "y",
            "predictors": ["x"],
            "show": ["residuals", "xtx_inverse"],
        },
        ctx,
    )
    assert out.status == "ok"
    for expected in (r"\frac{7}{5}", r"\frac{1}{5}", r"\frac{1}{10}", r"\frac{49}{50}"):
        assert f"${expected}$" in out.for_model
    assert "residual 2" in out.for_model and "(X^T X)^-1" in out.for_model
    no_lists = execute(
        "evaluate_numeric",
        {"action": "regression", "columns": SMALL, "response": "y", "predictors": ["x"]},
        ctx,
    )
    assert "residual 2" not in no_lists.for_model and "fitted value" not in no_lists.for_model


def test_no_intercept_is_only_what_the_user_asked_for(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "regression",
            "columns": {"x": [1, 2, 3], "y": [2, 4, 6]},
            "response": "y",
            "predictors": ["x"],
            "intercept": False,
        },
        ctx,
    )
    assert out.status == "ok" and "NO intercept" in out.for_model


def test_a_rank_deficient_design_is_refused_with_a_question(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "regression",
            "columns": {"x": [1, 2, 3, 4], "z": [2, 4, 6, 8], "y": [1, 2, 2, 5]},
            "response": "y",
            "predictors": ["x", "z"],
        },
        ctx,
    )
    assert out.status == "unsupported" and "rank_deficient" in out.for_model
    assert "linearly dependent" in out.for_model and out.known_latex == []


def test_the_sum_of_squared_residuals_is_one_call(ctx: ToolContext) -> None:
    out = execute(
        "evaluate_numeric",
        {
            "action": "evaluate_rows",
            "latex": r"y - (a + b x)",
            "columns": SMALL,
            "values": {"a": "1/2", "b": "7/5"},
            "show": ["sum", "sum_of_squares"],
        },
        ctx,
    )
    assert out.status == "ok"
    assert r"sum of squares over the 4 rows = $\frac{1}{5}$" in out.for_model
    assert "result_latex" not in out.card.data


def test_numbers_in_columns_are_checked_against_the_users_messages(ctx: ToolContext) -> None:
    args = {"action": "regression", "columns": SMALL, "response": "y", "predictors": ["x"]}
    said = ToolContext(
        engine=ctx.engine,
        kb=ctx.kb,
        user_messages=["x = 1, 2, 3, 4 and y = 2, 3, 5, 6; fit a line"],
    )
    assert execute("evaluate_numeric", args, said).card.data["provenance"]["not_from_user"] == []
    invented = ToolContext(engine=ctx.engine, kb=ctx.kb, user_messages=["fit a line to x = 1, 2"])
    outside = execute("evaluate_numeric", args, invented).card.data["provenance"]["not_from_user"]
    assert "5" in outside and "6" in outside


def test_inference_needs_the_level_and_lists_it(ctx: ToolContext) -> None:
    args = {
        "action": "regression",
        "columns": SMALL,
        "response": "y",
        "predictors": ["x"],
        "show": ["inference"],
    }
    asked = execute("evaluate_numeric", args, ctx)
    assert asked.status == "parse_error" and "confidence level" in asked.for_model
    out = execute("evaluate_numeric", {**args, "level": "0.95"}, ctx)
    assert out.status == "ok"
    for expected in (
        "standard error of x",
        "two-sided p-value of x",
        "overall F statistic",
        "0.95",
    ):
        assert expected in out.for_model
    assert "$None$" not in out.for_model and "normal-error assumptions" in out.for_model
    assert "level" in TOOLS["evaluate_numeric"].schema()["function"]["parameters"]["properties"]
