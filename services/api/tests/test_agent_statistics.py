"""The statistics tools: cards, evidence, and what the model may and may not claim."""

from typing import Any

import pytest
from minerva_api.agent.tools import TOOLS, ToolContext, execute, schemas
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

DATA = {"n": ["integer", "positive"], "x": ["real"], "v": ["positive"]}


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def mle(**kw: Any) -> dict[str, Any]:
    return {
        "family": "normal",
        "parametrization": "variance",
        "parameters": {"v": "v"},
        "observation": "x",
        "sample_size": "n",
        "estimate": ["mu"],
        "action": "mle",
        "assumptions": DATA,
        **kw,
    }


def test_the_schemas_tell_the_model_never_to_assume_independence_or_invent_inputs() -> None:
    by_name = {s["function"]["name"]: s["function"] for s in schemas()}
    for name in ("sums", "expectation", "statistical_model"):
        assert name in by_name
    stat = by_name["statistical_model"]
    props = stat["parameters"]["properties"]
    assert "never assume" in props["iid"]["description"].lower()
    assert "never choose a prior" in props["prior"]["description"].lower()
    assert (
        "NEVER add a group"
        in by_name["expectation"]["parameters"]["properties"]["independent"]["description"]
    )
    assert "candidate" not in props  # the model derives; it does not check its own answers


def test_a_maximum_likelihood_card_has_evidence_and_holds_given_independence(ctx) -> None:
    out = execute("statistical_model", mle(iid=True), ctx)
    assert out.status == "ok" and out.card.type == "statistics"
    assert out.evidence is not None and out.evidence.accepted and out.evidence.points_checked
    assert "HOLDS GIVEN" in out.for_model and "never 'proved'" in out.for_model
    # a conditional result is quoted, never marked verified
    assert not out.known_latex and out.quoted_latex
    assert out.card.data["request"]["family"] == "normal"


def test_without_a_statement_of_independence_the_model_is_told_to_ask(ctx) -> None:
    out = execute("statistical_model", mle(), ctx)
    assert out.status == "conditions_not_satisfied"
    assert "independent" in out.for_model and "Ask the user" in out.for_model
    assert out.evidence is not None and not out.evidence.accepted
    assert out.known_latex == []


def test_an_inadmissible_estimate_is_not_invented(ctx) -> None:
    out = execute(
        "statistical_model",
        {
            "family": "bernoulli",
            "observation": "x",
            "sample_size": "3",
            "iid": True,
            "estimate": ["p"],
            "action": "mle",
            "data": ["0", "0", "0"],
        },
        ctx,
    )
    assert out.status == "conditions_not_satisfied"
    assert "no maximum-likelihood estimate exists" in out.for_model


@pytest.mark.parametrize(
    "request_",
    [
        {"family": "bernoulli", "estimate": ["p"], "iid": True, "data": ["1/5", "4/5"]},
        {"family": "poisson", "estimate": ["lam"], "iid": True, "data": ["1/2", "3/2"]},
        {"family": "bernoulli", "estimate": ["p"], "iid": True, "data": ["2", "1"]},
        {"family": "beta", "estimate": ["alpha"], "parameters": {"beta": "2"}, "iid": True, "data": ["0", "1/2"]},
        {"family": "binomial", "estimate": ["p"], "parameters": {"n": "5"}, "iid": True, "data": ["6", "1"]},
    ],
)  # fmt: skip
def test_observations_outside_the_support_give_no_estimate_and_no_formula(ctx, request_) -> None:
    out = execute("statistical_model", {"observation": "x", "action": "mle", **request_}, ctx)
    assert out.status == "conditions_not_satisfied"
    assert "observation_outside_support" in out.for_model
    assert out.known_latex == [] and out.quoted_latex == []
    assert "result=none" in out.for_model


def test_fisher_information_of_the_data_is_conditional_and_counts_them(ctx) -> None:
    args = {
        "family": "normal",
        "parameters": {"sigma": "1"},
        "estimate": ["mu"],
        "action": "fisher_information",
        "data": ["1", "2", "3", "4"],
    }
    refused = execute("statistical_model", args, ctx)
    assert refused.status == "conditions_not_satisfied" and "independent" in refused.for_model
    out = execute("statistical_model", {**args, "iid": True}, ctx)
    assert out.status == "ok" and "HOLDS GIVEN" in out.for_model
    assert not out.known_latex  # a conditional result is quoted, never marked verified


def test_moments_are_verified_results_not_conditional(ctx) -> None:
    out = execute(
        "statistical_model",
        {"family": "gamma", "parameters": {"alpha": "alpha", "beta": "beta"}, "action": "moments",
         "assumptions": {"alpha": ["positive"], "beta": ["positive"]}},
        ctx,
    )  # fmt: skip
    assert out.status == "ok" and out.known_latex and not out.quoted_latex
    assert any("\\frac{\\alpha}{\\beta}" in f.replace(" ", "") for f in out.known_latex)


def test_the_expectation_tool_keeps_covariance_unless_independence_is_given(ctx) -> None:
    free = execute("expectation", {"latex": r"\operatorname{Var}(X+Y)", "random": ["X", "Y"]}, ctx)
    assert free.status == "ok" and "no independence was used" in free.for_model
    assert free.known_latex  # an identity: the result is verified
    assert [why for _, why in free.quoted_latex] == ["your input, as read by Minerva"]
    given = execute(
        "expectation",
        {"latex": r"\operatorname{Var}(X+Y)", "random": ["X", "Y"], "independent": [["X", "Y"]]},
        ctx,
    )
    assert given.status == "ok" and "HOLDS GIVEN" in given.for_model
    assert any("independent" in why for _, why in given.quoted_latex)
    assert not any(
        "Cov" in f for f in given.known_latex
    )  # the conditional result is not marked verified


def test_the_sums_tool_says_checked_for_these_sizes_not_proved(ctx) -> None:
    out = execute(
        "sums",
        {"latex": r"\sum_{i=1}^{n}(x_i-\mu)^2", "assumptions": {"n": ["integer", "positive"], "x": ["real"], "mu": ["real"]}},
        ctx,
    )  # fmt: skip
    assert out.status == "ok" and out.card.type == "sums"
    assert "NOT a proof for every n" in out.for_model
    assert (
        out.evidence is not None
        and out.evidence.points_checked
        and out.evidence.symbolic_zero is None
    )
    bad = execute("sums", {"latex": r"\sum_{i=1}^{m} x_i"}, ctx)
    assert bad.status == "conditions_not_satisfied" and "range_not_provable" in bad.for_model


def test_an_infinite_series_is_known_only_where_it_is_shown_to_converge(ctx) -> None:
    series = r"\sum_{n=1}^{\infty} n e^{-\lambda t}(1-e^{-\lambda t})^{n-1}"
    shown = execute(
        "sums", {"latex": series, "assumptions": {"lambda": ["positive"], "t": ["positive"]}}, ctx
    )
    assert shown.status == "ok" and "checked numerically" in shown.for_model
    assert "explicit instances" not in shown.for_model and "every n" not in shown.for_model
    assert any("= \\mathrm{e}^{\\lambda t}" in f for f in shown.known_latex)
    open_ = execute("sums", {"latex": r"\sum_{n=1}^{\infty} n x^{n-1}"}, ctx)
    assert open_.status == "ok" and "< 1" in open_.for_model
    assert open_.known_latex == [] and all("converges" in why for _, why in open_.quoted_latex)
    harmonic = execute("sums", {"latex": r"\sum_{n=1}^{\infty} \frac{1}{n}"}, ctx)
    assert harmonic.status == "unsupported" and "does not converge" in harmonic.for_model


def test_the_matrix_tool_takes_plain_text_for_gradients(ctx) -> None:
    out = execute(
        "matrix_calculus",
        {
            "latex": "-1/2*logdet(S) - 1/2*transpose(x - mu)*inv(S)*(x - mu)",
            "matrices": [
                {"name": "x", "rows": 3, "cols": 1},
                {"name": "mu", "rows": 3, "cols": 1},
                {"name": "S", "rows": 3, "positive_definite": True},
            ],
            "action": "gradient",
            "variable": "S",
        },
        ctx,
    )
    assert out.status == "ok"
    assert (
        "convention=symmetric_frobenius" in out.for_model
        and "alternative (symmetric_entrywise" in out.for_model
    )
    assert "real field" in out.for_model
    undeclared = execute(
        "matrix_calculus",
        {
            "latex": "logdet(X)",
            "matrices": [{"name": "X", "rows": 3}],
            "action": "gradient",
            "variable": "X",
        },
        ctx,
    )
    assert undeclared.status == "conditions_not_satisfied"


def test_the_matrix_tool_reads_the_spellings_a_tutoring_session_used(ctx) -> None:
    """The Bayesian-evidence session: `^T`, a 1x1 `beta`, LaTeX and a definition list (all refused before)."""

    def gradient(expression, matrices, variable, **extra):
        return execute(
            "matrix_calculus",
            {
                "latex": expression,
                "matrices": matrices,
                "action": "gradient",
                "variable": variable,
                **extra,
            },
            ctx,
        )

    vec = [{"name": "m", "rows": 3, "cols": 1}, {"name": "A", "rows": 3}]
    quad = gradient("m^T*A*m", vec, "m")
    assert quad.status == "ok" and "read `m^T` as `transpose(m)`" in quad.for_model
    assert quad.card.data["result"]["result_text"] == "A*m + transpose(A)*m"
    centred = gradient("(x - m)^T*A*(x - m)", [*vec, {"name": "x", "rows": 3, "cols": 1}], "m")
    assert centred.status == "ok" and "transpose(x - m)" in centred.for_model
    gram = gradient("tr(X^T*X)", [{"name": "X", "rows": 3, "cols": 2}], "X")
    assert gram.status == "ok"

    evidence = [{"name": "A", "rows": 3}, {"name": "X", "rows": 2, "cols": 3}]
    with_beta = gradient(
        "-logdet(A + beta*transpose(X)*X)",
        [*evidence, {"name": "beta", "rows": 1}],
        "A",
        invertible=["A"],
    )
    assert with_beta.status == "ok"
    scalar_beta = gradient(
        "logdet(inv(A + beta*transpose(X)*X))",
        evidence,
        "A",
        invertible=["A"],
        assumptions={"beta": ["positive"]},
    )
    assert scalar_beta.status == "ok"
    matrix_beta = gradient(
        "-logdet(A + beta*transpose(X)*X)",
        [*evidence, {"name": "beta", "rows": 1}],
        "A",
        invertible=["A"],
        assumptions={"beta": ["positive"]},
    )
    assert (
        matrix_beta.status == "parse_error" and "remove it from `matrices`" in matrix_beta.for_model
    )
    mismatch = gradient("beta*X*X", [evidence[1], {"name": "beta", "rows": 1}], "beta")
    assert mismatch.status == "parse_error" and "shapes" in mismatch.for_model

    sigma = [{"name": "Sigma", "rows": 3}]
    latex = gradient(r"\log\det(\Sigma)", sigma, "Sigma", invertible=["Sigma"])
    assert latex.status == "ok"  # a closed LaTeX reading for a declared name, shown to the model
    assert "read `\\log\\det(\\Sigma)` as `logdet(Sigma)`" in latex.for_model
    half = gradient(r"\frac{1}{2}\log\det(\Sigma)", sigma, "Sigma", invertible=["Sigma"])
    assert half.status == "ok"  # \frac is one of the closed LaTeX readings (tutor QA 2026-12-07)
    other = gradient(
        r"\frac{1}{2}\log\det(\Sigma) + \mathbf{y}", sigma, "Sigma", invertible=["Sigma"]
    )
    assert other.status == "parse_error" and "logdet(Sigma)" in other.for_model
    definitions = gradient(r"\Sigma = A^{-1}, m = x", sigma, "Sigma")
    assert "send one expression" in definitions.for_model


def test_the_tools_are_registered_with_the_card_types_the_ui_renders() -> None:
    assert {"sums", "expectation", "statistical_model"} <= set(TOOLS)


# ---------------------------------------------------------------------------------- the scripted stand-in


async def _chunks(user: str) -> list:  # type: ignore[type-arg]
    from minerva_api.agent.scripted import ScriptedLLM

    return [c async for c in ScriptedLLM().chat([{"role": "user", "content": user}], [])]


def test_the_scripted_model_asks_about_independence_and_does_not_assume_it() -> None:
    import asyncio

    asked = asyncio.run(
        _chunks("Find the maximum likelihood estimator of the mean of n Gaussian observations.")
    )
    assert not any(c.tool_calls for c in asked)
    assert "independent" in "".join(c.text or "" for c in asked)
    called = asyncio.run(
        _chunks(
            "Observations are independent and Gaussian with known variance; find the maximum likelihood estimator."
        )
    )
    (call,) = [t for c in called for t in c.tool_calls]
    assert call.name == "statistical_model" and call.arguments["iid"] is True


def test_the_scripted_model_only_declares_independence_when_the_user_says_so() -> None:
    import asyncio

    free = asyncio.run(_chunks(r"Expand $\operatorname{Var}(X+Y)$."))
    (call,) = [t for c in free for t in c.tool_calls]
    assert call.name == "expectation" and "independent" not in call.arguments
    stated = asyncio.run(_chunks(r"Expand $\operatorname{Var}(X+Y)$ for independent X and Y."))
    (call,) = [t for c in stated for t in c.tool_calls]
    assert call.arguments["independent"] == [["X", "Y"]]


# ---------------------------------------------------------------------------------- a whole chat turn


def test_a_chat_turn_asks_then_derives_with_a_statistics_card() -> None:
    """The scripted model through the real loop, storage and card pipeline."""
    from fastapi.testclient import TestClient

    from .conftest import build_app, register
    from .test_chat import cards_of, sse

    with TestClient(build_app(llm_mode="scripted")) as client:
        register(client)
        cid = client.post("/v1/chat/conversations", json={}).json()["id"]

        asked = sse(
            client,
            cid,
            "Find the maximum likelihood estimator of the mean of n Gaussian observations.",
        )
        assert not any(e == "tool_started" for e, _ in asked)
        messages = client.get(f"/v1/chat/conversations/{cid}").json()["messages"]
        assert cards_of(messages[-1]["content"]) == []  # no card: it asked first

        sse(
            client,
            cid,
            "They are independent, with known variance: find the maximum likelihood estimator.",
        )
        last = client.get(f"/v1/chat/conversations/{cid}").json()["messages"][-1]
        (card,) = cards_of(last["content"])
        assert card["type"] == "statistics" and card["tool"] == "statistical_model"
        result = card["data"]["result"]
        assert result["status"] == "ok" and result["evidence"] == "conditional"
        assert result["estimates"][0]["optimum"] == "global"
        assert card["data"]["request"]["iid"] is True

        sse(client, cid, r"Expand $\operatorname{Var}(X+Y)$.")
        last = client.get(f"/v1/chat/conversations/{cid}").json()["messages"][-1]
        (card,) = cards_of(last["content"])
        assert card["type"] == "expectation" and card["data"]["request"]["independent"] == []
        assert card["data"]["result"]["evidence"] == "identity"


def test_a_gamma_result_says_that_beta_is_the_rate(ctx: ToolContext) -> None:
    moments = execute(
        "statistical_model",
        {"action": "moments", "family": "gamma", "parameters": {"alpha": "3", "beta": "5"}},
        ctx,
    )
    assert moments.status == "ok", moments.for_model
    assert "beta is the RATE" in moments.for_model
    normal = execute(
        "statistical_model",
        {"action": "moments", "family": "normal", "parameters": {"mu": "0", "sigma": "1"}},
        ctx,
    )
    assert "RATE" not in normal.for_model
