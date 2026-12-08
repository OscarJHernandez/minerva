"""`integrate` with improper integrals in the chat: what the model reads, the question it must put to the user,
the principal value that is never the integral, and the direct route."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.card_equations import result_formula
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def call(**kw: Any) -> dict[str, Any]:
    return {"latex": r"\frac{1}{x}", "variable": "x", "lower": "0", "upper": "1", **kw}


def test_a_divergence_is_a_verified_answer_not_a_failure_to_retry(ctx: ToolContext) -> None:
    out = execute("integrate", call(), ctx)
    assert "convergence verdict=diverges" in out.for_model
    assert "VERIFIED DIVERGENCE" in out.for_model and "not a failure" in out.for_model
    assert out.card.data["improper"]["verdict"] == "diverges"
    assert out.operation is None  # nothing is registered as a verified integral


def test_an_interior_pole_is_a_question_to_the_user(ctx: ToolContext) -> None:
    out = execute("integrate", call(lower="-1", upper="2"), ctx)
    assert out.status == "not_verified" and out.reason_code == "improper_kind_missing"
    assert "ASK THE USER" in out.for_model and '"code":"improper_kind_missing"' in out.for_model
    assert "value=" not in out.for_model


def test_a_principal_value_is_worded_as_one_and_has_no_number_or_handle(ctx: ToolContext) -> None:
    out = execute("integrate", call(lower="-1", upper="2", kind="principal_value"), ctx)
    assert out.status == "ok"
    assert "CAUCHY PRINCIPAL VALUE" in out.for_model and "never the integral" in out.for_model
    assert "verdict=pv_only" in out.for_model
    assert out.card.data["integral_kind"] == "principal_value"
    assert result_formula("integrate", out.card.data) is None  # unnumbered, no @rN
    assert out.operation is None
    assert out.card.data["result_latex"] not in out.known_latex  # quoted, never a verified formula


def test_a_convergence_question_withholds_the_value(ctx: ToolContext) -> None:
    out = execute(
        "integrate",
        call(latex=r"\exp(-x^2)", lower="0", upper=r"\infty", convergence_only=True),
        ctx,
    )
    assert "convergence verdict=converges_absolutely" in out.for_model
    assert "no value is shown" in out.for_model and "value=" not in out.for_model
    assert out.card.data["result_latex"] is None


def test_a_claimed_value_is_checked_and_the_true_value_is_not_revealed(ctx: ToolContext) -> None:
    right = execute(
        "integrate", call(latex=r"\exp(-x^2)", upper=r"\infty", target=r"\frac{\sqrt{\pi}}{2}"), ctx
    )
    assert "the user's value: confirmed" in right.for_model
    wrong = execute(
        "integrate", call(latex=r"\exp(-x^2)", upper=r"\infty", target=r"\frac{\sqrt{\pi}}{3}"), ctx
    )
    assert "the user's value: differs" in wrong.for_model
    assert "value=" not in wrong.for_model and wrong.card.data["result_latex"] is None


def test_an_ordinary_definite_integral_is_as_before(ctx: ToolContext) -> None:
    out = execute("integrate", call(latex="x^2", lower="0", upper="3"), ctx)
    assert (
        out.status == "ok" and "value=$9$" in out.for_model and "convergence" not in out.for_model
    )
    assert out.operation is not None


def test_a_convergent_improper_value_is_a_verified_integral_record(ctx: ToolContext) -> None:
    out = execute("integrate", call(latex=r"\frac{1}{x^2}", lower="1", upper=r"\infty"), ctx)
    assert out.status == "ok" and "value=$1$" in out.for_model
    assert out.operation is not None and out.operation["kind"] == "integral"


def test_the_direct_route(authed: TestClient) -> None:
    body = {"input": "1/x", "format": "text", "variable": "x", "lower": "-1", "upper": "2"}
    question = authed.post("/v1/compute/integrate", json=body).json()
    assert question["diagnostic"]["code"] == "improper_kind_missing"
    pv = authed.post("/v1/compute/integrate", json={**body, "kind": "principal_value"}).json()
    assert pv["integral_kind"] == "principal_value" and pv["improper"]["verdict"] == "pv_only"
    bad = authed.post("/v1/compute/integrate", json={**body, "kind": "nonsense"})
    assert bad.status_code == 422


def test_reversed_bounds_keep_the_orientation_sign_in_the_chat(ctx: ToolContext) -> None:
    # int_1^oo x^-2 dx = 1, so with the bounds swapped the value is -1 (hand-derived).
    right = execute(
        "integrate", call(latex=r"\frac{1}{x^2}", lower=r"\infty", upper="1", target="-1"), ctx
    )
    assert "the user's value: confirmed" in right.for_model
    wrong = execute(
        "integrate", call(latex=r"\frac{1}{x^2}", lower=r"\infty", upper="1", target="1"), ctx
    )
    assert "the user's value: differs" in wrong.for_model
    # PV int_-1^2 dx/x = ln 2, so from 2 to -1 it is -ln 2.
    pv = execute(
        "integrate",
        call(lower="2", upper="-1", kind="principal_value", target=r"-\ln 2"),
        ctx,
    )
    assert "the user's value: confirmed" in pv.for_model
