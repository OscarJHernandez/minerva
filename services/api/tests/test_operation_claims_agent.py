"""A derivative or integral a tool verified, restated in the notation of the operation, is linked to it.

The traces of the tutoring evaluation showed the model writing `\\frac{d}{dT}\\left(\\frac{nRT}{P}\\right) =
\\frac{nR}{P}` right after `differentiate` verified exactly that, and the reply marked it "not checked by Minerva". The
claim check reads that notation only against a verified call (`minerva_engine.operation_evidence`). The whole turn runs
through the real loop with a replayed model; a call that was not verified, another expression, variable, order or
bounds, and a wrong value stay unchecked, never contradicted.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from minerva_api.agent.loop import operation_evidence, run_agent
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_api.agent.turn_context import _prior_evidence
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

GAS = {"P": ["positive"], "R": ["positive"], "T": ["positive"], "n": ["positive"]}
DIFFERENTIATE = {"latex": r"\frac{nRT}{P}", "variables": [{"name": "T"}], "assumptions": GAS}
INTEGRATE = {"latex": r"x\cos x", "variable": "x"}
GAUSS = {"latex": r"\exp(-y^2/2)", "variable": "y", "lower": r"-\infty", "upper": r"\infty"}
USER = "Differentiate it, please."


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


def run(
    ctx: ToolContext, tool: str, args: dict[str, Any], formula: str, **prior: Any
) -> dict[str, Any]:
    llm = ReplayLLM([call(tool, args), say(f"The tool confirms it:\n\n$${formula}$$\n")])

    async def go() -> list[dict[str, Any]]:
        history = [{"role": "user", "content": USER}]
        return [e async for e in run_agent(llm, history, ctx, **prior)]

    return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")


def mark_of(message: dict[str, Any]) -> dict[str, Any]:
    (found,) = [
        s
        for b in message["blocks"]
        if b["kind"] == "text"
        for s in b["segments"]
        if s["type"] != "text"
    ]
    return found


D_OK = r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \frac{nR}{P}"


def test_the_restated_derivative_is_linked_to_the_verified_call(ctx: ToolContext) -> None:
    message = run(ctx, "differentiate", DIFFERENTIATE, D_OK)
    assert message["trace"][0]["status"] == "ok"
    mark = mark_of(message)
    assert mark["status"] == "from_tool"
    assert "partial derivative the tool computed" in mark["note"]
    assert (
        "equivalent when sampled" in mark["note"]
    )  # never "proved": the derivative check is numerical
    (claim,) = message["debug"]["claims"]
    assert claim["evidence_rule"] == "operation" and claim["evidence_source"] == "r1"
    assert claim["evidence_basis"] == "numeric"


@pytest.mark.parametrize(
    "formula",
    [
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = -\frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P}\right) = \left(1+10^{-6}\right)\frac{nR}{P}",
        r"\frac{d}{dP}\left(\frac{nRT}{P}\right) = \frac{nR}{P}",
        r"\frac{d}{dT}\left(\frac{nRT}{P^2}\right) = \frac{nR}{P}",
        r"\frac{d^{2}}{dT^{2}}\left(\frac{nRT}{P}\right) = \frac{nR}{P}",
        r"\frac{dT}{dP} = \frac{nR}{P}",
    ],
    ids=["sign", "1e-6", "variable", "expression", "order", "fraction of letters"],
)
def test_a_wrong_derivative_stays_unchecked_never_contradicted(
    ctx: ToolContext, formula: str
) -> None:
    mark = mark_of(run(ctx, "differentiate", DIFFERENTIATE, formula))
    assert mark["status"] == "unchecked"


def test_a_call_that_was_not_verified_links_nothing(ctx: ToolContext) -> None:
    # `differentiate` is a partial derivative: an expression with a velocity is unsupported, not a formula
    args = {
        "latex": r"\dot{x}^2 t",
        "variables": [{"name": "t"}],
    }
    message = run(ctx, "differentiate", args, r"\frac{d}{dt}\left(\dot{x}^2 t\right) = \dot{x}^2")
    step = message["trace"][0]
    assert step["status"] != "ok"
    assert "operation" not in step
    assert mark_of(message)["status"] == "unchecked"
    parse_error = run(
        ctx,
        "differentiate",
        {"latex": r"\sum_i x_i^2", "variables": [{"name": "x_i"}]},
        r"\frac{d}{dx_i}\left(\sum_i x_i^2\right) = 2x_i",
    )
    assert "operation" not in parse_error["trace"][0]
    assert mark_of(parse_error)["status"] == "unchecked"


def test_a_mixed_partial_is_not_linked(ctx: ToolContext) -> None:
    args = {"latex": r"x^2 y^3", "variables": [{"name": "x"}, {"name": "y"}]}
    message = run(
        ctx,
        "differentiate",
        args,
        r"\frac{\partial^{2}}{\partial x\,\partial y}\left(x^2y^3\right) = 6xy^2",
    )
    assert message["trace"][0]["status"] == "ok"
    assert "operation" not in message["trace"][0]  # one variable only
    assert mark_of(message)["status"] == "unchecked"


def test_the_restated_antiderivative_and_definite_integral_are_linked(ctx: ToolContext) -> None:
    anti = run(ctx, "integrate", INTEGRATE, r"\int x\cos x\,dx = x\sin x + \cos x + C")
    mark = mark_of(anti)
    assert mark["status"] == "from_tool"
    assert "an antiderivative the tool computed" in mark["note"]
    (claim,) = anti["debug"]["claims"]
    assert claim["evidence_rule"] == "operation"
    gauss = run(
        ctx,
        "integrate",
        GAUSS,
        r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = \sqrt{2\pi}",
    )
    assert gauss["trace"][0]["status"] == "ok"
    assert mark_of(gauss)["status"] == "from_tool"
    (definite,) = gauss["debug"]["claims"]
    assert definite["evidence_basis"] == "numeric"  # a definite value is never "proved"


@pytest.mark.parametrize(
    ("args", "formula"),
    [
        (INTEGRATE, r"\int x\cos x\,dx = x\sin x - \cos x"),
        (INTEGRATE, r"\int x\cos x\,dx = x\sin x + \cos x + 5"),
        (INTEGRATE, r"\int_0^1 x\cos x\,dx = x\sin x + \cos x"),
        (GAUSS, r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = \sqrt{\pi}"),
        (GAUSS, r"\int_{0}^{\infty} \exp(-y^2/2)\,dy = \sqrt{2\pi}"),
        (GAUSS, r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = \sqrt{2\pi} + C"),
    ],
)
def test_a_wrong_integral_stays_unchecked_never_contradicted(
    ctx: ToolContext, args: dict[str, Any], formula: str
) -> None:
    tool_message = run(ctx, "integrate", args, formula)
    assert mark_of(tool_message)["status"] in ("unchecked",)


def test_a_numerical_estimate_or_a_leibniz_result_leaves_no_record(ctx: ToolContext) -> None:
    args = {
        "latex": r"\exp(-t x^2)",
        "variable": "x",
        "lower": "0",
        "upper": r"\infty",
        "parameter": "t",
        "assumptions": {"t": ["positive"]},
    }
    message = run(ctx, "integrate", args, r"\frac{d}{dt}\int_0^\infty e^{-tx^2}\,dx = 1")
    assert "operation" not in message["trace"][0]


def test_the_record_is_typed_and_comes_from_the_tool(ctx: ToolContext) -> None:
    message = run(ctx, "differentiate", DIFFERENTIATE, D_OK)
    record = message["trace"][0]["operation"]
    assert record["kind"] == "derivative" and record["variable"] == "T" and record["order"] == 1
    assert record["basis"] == "numeric"
    assert "operation" not in message["trace"][0]["arguments"]
    gauss = run(ctx, "integrate", GAUSS, r"\int_{-\infty}^{\infty} \exp(-y^2/2)\,dy = 2")
    definite = gauss["trace"][0]["operation"]
    assert definite["definite"] is True
    assert (definite["lower_latex"], definite["upper_latex"]) == (r"-\infty", r"\infty")


def test_a_later_turn_links_the_restatement_to_the_stored_result(ctx: ToolContext) -> None:
    first = run(ctx, "differentiate", DIFFERENTIATE, "ok")
    stored = [SimpleNamespace(role="assistant", content={"trace": first["trace"]})]
    prior = _prior_evidence(stored)  # type: ignore[arg-type]
    assert operation_evidence([], prior)[0].source == "r1"

    def turn_two(formula: str) -> dict[str, Any]:
        llm = ReplayLLM([say(f"Again:\n\n$${formula}$$\n")])

        async def go() -> list[dict[str, Any]]:
            history = [{"role": "user", "content": "Restate it."}]
            return [e async for e in run_agent(llm, history, ctx, prior_evidence=prior)]

        return next(e["data"] for e in asyncio.run(go()) if e["event"] == "message")

    assert mark_of(turn_two(D_OK))["status"] == "from_tool"
    assert mark_of(turn_two(D_OK.replace("nR}{P}", "2nR}{P}")))["status"] == "unchecked"


def test_a_step_that_was_not_ok_never_contributes_a_record() -> None:
    row = {
        "status": "unsupported",
        "result_id": "r1",
        "operation": {
            "kind": "derivative",
            "expression_latex": "x",
            "variable": "x",
            "result_latex": "1",
        },
    }
    assert operation_evidence([], [row]) == []
    assert len(operation_evidence([], [{**row, "status": "ok"}])) == 1
