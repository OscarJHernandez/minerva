"""The `integral_transform` tool: schema, results as the model is shown them, candidate mode, wiring and numbering.

The engine proposes and checks (`packages/engine/tests/test_integral_transform.py` holds the wrong twins); here:
what the model is told (checked numerically, never proved), that the order, terminal and kind are never defaulted,
that a candidate check never exposes the correct result (not in the model's text, the card or `known_latex`), and
that only a verified closed form is numbered and nothing is referenceable.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from minerva_api.agent.card_equations import EXCLUDED_WITH_REASON, SINGLE_RESULT, result_formula
from minerva_api.agent.prompts import GROUP_KEYWORDS, GROUP_RULES, GROUP_TOOLS
from minerva_api.agent.reference_types import policy_of
from minerva_api.agent.refs import REFERENCEABLE_TOOLS
from minerva_api.agent.tools import TOOLS, ToolContext, execute
from minerva_api.agent.toolsets import CORE_TOOLS, group_of, groups_in_text
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits(max_concurrency=2)), kb=KnowledgeBase.load())


def test_it_has_its_own_group_and_is_numbered_but_not_referenceable() -> None:
    assert GROUP_TOOLS["transforms"] == ("integral_transform",)
    assert "integral_transform" not in CORE_TOOLS and group_of("integral_transform") == "transforms"
    assert "transforms" in GROUP_RULES and "transforms" in GROUP_KEYWORDS
    assert "integral_transform" not in REFERENCEABLE_TOOLS
    assert (
        "integral_transform" in SINGLE_RESULT and "integral_transform" not in EXCLUDED_WITH_REASON
    )
    rule = " ".join(GROUP_RULES["transforms"])
    assert "candidate" in rule and "never supply one yourself" in rule
    assert "never proved" in rule and "USER's" in rule


@pytest.mark.parametrize(
    "text",
    [
        "Solve the Abel integral equation for f",
        "Compute the Riemann-Liouville half-integral of 1",
        "What is the Caputo derivative of t^2 of order 1/2?",
        "Take the Laplace transform of e^{-2t}",
        "Find the inverse Laplace transform of 1/(s+1)",
        "Convolution of two exponentials",
        "Is this a fractional integral?",
        "Take the Fourier transform of a Gaussian",
        "What is the inverse Fourier transform of 1/(1+k^2)?",
    ],
)
def test_the_keywords_load_the_group(text: str) -> None:
    assert "transforms" in groups_in_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Differentiate $x^2$ with respect to x",
        "Give the Laplacian of $x^2+y^2$",
        "Use Laplace's method for this asymptotic integral",
        "Explain convolutional neural networks",
        "State Abelian group axioms",
    ],
)
def test_ordinary_requests_do_not_load_it(text: str) -> None:
    assert "transforms" not in groups_in_text(text)


def test_the_schema_leaves_every_convention_to_the_user() -> None:
    parameters = TOOLS["integral_transform"].schema()["function"]["parameters"]
    props = parameters["properties"]
    assert set(props) == {
        "action",
        "latex",
        "second",
        "variable",
        "result_variable",
        "order",
        "lower",
        "kind",
        "convention",
        "candidate",
        "assumptions",
    }  # `format` is hidden, like the other formula tools
    assert parameters["required"] == [
        "action",
        "latex",
    ]  # no order, terminal or kind is ever required by default
    for name in ("order", "lower", "kind"):
        assert "USER" in props[name]["description"], name
        assert "never" in props[name]["description"].lower(), name
    assert props["kind"]["anyOf"][0]["enum"] == ["riemann_liouville", "caputo"]
    assert "Never write, guess" in props["candidate"]["description"]
    assert "default" not in json.dumps(
        {k: props[k].get("default") for k in ("order", "lower", "kind")}
    ).replace("null", "")


def test_a_verified_closed_form_is_checked_numerically_never_proved_and_is_numbered(
    ctx: ToolContext,
) -> None:
    out = execute(
        "integral_transform",
        {"action": "fractional_integral", "latex": "1", "order": "1/2", "lower": "0"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert out.card.type == "integral_transform" and out.card.tool == "integral_transform"
    assert "checked numerically" in out.for_model and "not a proof" in out.for_model
    assert "proved" not in out.for_model.replace("not a proof", "")
    result = out.card.data["result_latex"]
    assert result and result in out.known_latex and result in out.for_model
    assert result_formula("integral_transform", out.card.data) == result  # a name for the formula
    assert out.evidence is not None and out.evidence.accepted
    assert out.evidence.symbolic_zero is not True
    assert out.evidence.points_checked and out.evidence.points_checked == out.evidence.points_agreed


def test_a_missing_order_or_kind_is_asked_for_never_defaulted(ctx: ToolContext) -> None:
    no_order = execute(
        "integral_transform", {"action": "fractional_integral", "latex": "1", "lower": "0"}, ctx
    )
    assert no_order.status != "ok" and no_order.card.data["result_latex"] is None
    assert "do not state a result yourself" in no_order.for_model
    no_kind = execute(
        "integral_transform",
        {"action": "fractional_derivative", "latex": "t", "order": "1/2", "lower": "0"},
        ctx,
    )
    assert no_kind.status == "conditions_not_satisfied"
    assert "fractional_kind_missing" in no_kind.card.data["reason"]
    assert "Riemann-Liouville or Caputo" in no_kind.for_model or "caputo" in no_kind.for_model


ABEL = {
    "action": "abel_invert",
    "latex": "c",
    "order": "1/2",
    "lower": "0",
    "assumptions": {"c": ["positive"]},
}


def _correct_form(ctx: ToolContext) -> str:
    """What the tool would show with no candidate: the answer a candidate check must never reveal."""
    out = execute("integral_transform", ABEL, ctx)
    assert out.status == "ok" and out.card.data["result_latex"], out.for_model
    return str(out.card.data["result_latex"])


def test_a_disagreeing_candidate_never_exposes_the_correct_result(ctx: ToolContext) -> None:
    correct = _correct_form(ctx)
    out = execute("integral_transform", {**ABEL, "candidate": r"\frac{c}{\sqrt{u}}"}, ctx)
    assert out.status == "not_verified"
    assert "DISAGREES" in out.for_model and "must not be given or hinted at" in out.for_model
    assert out.card.data["verdict"] == "disagrees" and out.card.data["result_latex"] is None
    assert result_formula("integral_transform", out.card.data) is None  # nothing numbered
    for leak in (correct, "\\pi", "sqrt{\\pi}"):
        assert leak not in out.for_model, leak
        assert leak not in json.dumps(
            {k: v for k, v in out.card.data.items() if k != "original_request"}
        )
    assert correct not in out.known_latex  # nothing of the correct result is marked verified


def test_an_agreeing_candidate_is_the_users_check_not_a_result(ctx: ToolContext) -> None:
    # a fractional integral the engine itself proposes, used as the candidate of its own defining relation
    shown = execute(
        "integral_transform",
        {"action": "fractional_integral", "latex": "1", "order": "1/2", "lower": "0"},
        ctx,
    )
    candidate = shown.card.data["result_latex"]
    out = execute(
        "integral_transform",
        {
            "action": "fractional_integral",
            "latex": "1",
            "order": "1/2",
            "lower": "0",
            "candidate": candidate,
        },
        ctx,
    )
    assert out.status == "ok" and out.card.data["verdict"] == "agrees"
    assert "AGREES" in out.for_model and "evidence, not a proof" in out.for_model
    assert (
        out.card.data["result_latex"] is None
        and result_formula("integral_transform", out.card.data) is None
    )
    assert candidate not in out.known_latex  # the user's formula is quoted, never marked verified


def test_an_unreadable_candidate_is_a_typed_refusal_not_a_guess(ctx: ToolContext) -> None:
    out = execute("integral_transform", {**ABEL, "candidate": r"\frac{c}{"}, ctx)
    assert out.status != "ok" and out.card.data["result_latex"] is None
    assert (
        out.card.data["reason"] == "candidate_unreadable"
        or out.card.data["status"] == "parse_error"
    )


def test_a_declared_matrix_is_refused_by_the_scalar_guard(ctx: ToolContext) -> None:
    guarded = ToolContext(
        engine=ctx.engine, kb=ctx.kb, matrices=frozenset({"A"}), matrix_sources={"A": "test"}
    )
    out = execute(
        "integral_transform",
        {"action": "fractional_integral", "latex": "A", "order": "1/2", "lower": "0"},
        guarded,
    )
    assert out.status != "ok" and out.card.data.get("result_latex") is None


def test_an_equation_reference_is_refused_not_split() -> None:
    assert policy_of("integral_transform", "latex") == "expression_only"


# --- the direct route
BODY = {"action": "fractional_integral", "expression": "1", "order": "1/2", "lower": "0"}


def test_the_direct_route(authed: TestClient) -> None:
    response = authed.post("/v1/compute/integral-transform", json=BODY)
    assert response.status_code == 200, response.text
    data = response.json()
    assert (
        data["status"] == "ok"
        and data["result_latex"]
        and data["verification"]["symbolic_zero"] is None
    )
    with_candidate = authed.post(
        "/v1/compute/integral-transform", json={**BODY, "candidate": data["result_latex"]}
    ).json()
    assert with_candidate["verdict"] == "agrees" and with_candidate["result_latex"] is None
    refused = authed.post("/v1/compute/integral-transform", json={**BODY, "order": None})
    assert refused.status_code == 200 and refused.json()["result_latex"] is None


def test_the_direct_route_requires_authentication(client: TestClient) -> None:
    assert client.post("/v1/compute/integral-transform", json=BODY).status_code == 401


def test_the_fourier_convention_is_the_users_never_defaulted(ctx: ToolContext) -> None:
    props = TOOLS["integral_transform"].schema()["function"]["parameters"]["properties"]
    assert (
        "USER" in props["convention"]["description"]
        and "never" in props["convention"]["description"]
    )
    assert props["convention"]["anyOf"][0]["enum"] == [
        "unitary_angular",
        "non_unitary_angular",
        "ordinary_frequency",
    ]
    out = execute("integral_transform", {"action": "fourier", "latex": r"\exp(-x^2)"}, ctx)
    assert out.status == "conditions_not_satisfied" and out.card.data["result_latex"] is None
    assert out.card.data["reason"] == "convention_missing"
    assert "do not state a result yourself" in out.for_model


def test_a_fourier_transform_is_checked_numerically_and_a_distribution_is_refused(
    ctx: ToolContext,
) -> None:
    out = execute(
        "integral_transform",
        {"action": "fourier", "latex": r"\exp(-x^2)", "convention": "non_unitary_angular"},
        ctx,
    )
    assert out.status == "ok", out.for_model
    assert "checked numerically" in out.for_model and "not a proof" in out.for_model
    assert out.card.data["verification"]["parseval_checked"] is True
    assert out.card.data["result_latex"] in out.known_latex
    for bad in (r"\sin(x)", "1"):
        refused = execute(
            "integral_transform",
            {"action": "fourier", "latex": bad, "convention": "unitary_angular"},
            ctx,
        )
        assert refused.status == "unsupported" and refused.card.data["result_latex"] is None
        assert "distribution" in refused.for_model


def test_a_fourier_candidate_is_checked_never_completed(ctx: ToolContext) -> None:
    args = {"action": "fourier", "latex": r"x\exp(-x^2)", "convention": "non_unitary_angular"}
    wrong = execute(
        "integral_transform",
        {**args, "candidate": r"\frac{\mathrm{i}\sqrt{\pi}}{2} k \exp(-k^2/4)"},
        ctx,
    )  # the conjugate transform: the sign of the exponent
    assert wrong.status == "not_verified" and wrong.card.data["verdict"] == "disagrees"
    assert wrong.card.data["result_latex"] is None and "must not be given" in wrong.for_model
    assert "sqrt{\\pi}" not in " ".join(wrong.known_latex[:-1])
