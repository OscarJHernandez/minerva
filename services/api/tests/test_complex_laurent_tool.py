"""`complex_plane` action `laurent` through the chat tool: the user's annulus, exact rows, refusals."""

from __future__ import annotations

from typing import Any

import pytest
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

BASE: dict[str, Any] = {
    "action": "laurent",
    "expression": "1/((z-1)*(z-2))",
    "center": "0",
    "r_inner": "1",
    "r_outer": "2",
    "n_min": -2,
    "n_max": 2,
}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_annulus_between_the_poles(ctx: ToolContext) -> None:
    out = execute("complex_plane", BASE, ctx)
    assert out.status == "ok"
    assert "- a_-1 = " in out.for_model and "- a_0 = " in out.for_model
    assert "FAILED" not in out.for_model
    assert any(k.startswith("a_{-2} = ") for k in out.known_latex)
    assert out.card.data["result"]["laurent"][0]["kind"] == "exact"


def test_other_regions_give_other_rows(ctx: ToolContext) -> None:
    inside = execute("complex_plane", BASE | {"r_inner": "0", "r_outer": "1"}, ctx)
    between = execute("complex_plane", BASE, ctx)
    assert inside.status == "ok" and inside.for_model != between.for_model
    assert (
        not any(k.startswith("a_{-1}") for k in inside.known_latex)
        or "a_{-1} = 0" in inside.known_latex
    )


def test_singularity_in_annulus_is_a_refusal(ctx: ToolContext) -> None:
    out = execute("complex_plane", BASE | {"r_inner": "0.5", "r_outer": "1.5"}, ctx)
    assert out.status != "ok" and "singularity_in_annulus" in out.for_model
    assert out.known_latex == []


def test_missing_annulus_is_asked(ctx: ToolContext) -> None:
    out = execute("complex_plane", {k: v for k, v in BASE.items() if k != "r_outer"}, ctx)
    assert "annulus_missing" in out.for_model and "do not choose" in out.for_model


def test_numerical_rows_are_not_named_verified(ctx: ToolContext) -> None:
    out = execute(
        "complex_plane",
        BASE | {"expression": "exp(1/z)", "r_inner": "0", "r_outer": "oo", "n_min": -2, "n_max": 0},
        ctx,
    )
    assert out.status == "ok" and "(numerical)" in out.for_model
    assert not any(k.startswith("a_{") for k in out.known_latex)
