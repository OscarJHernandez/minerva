"""Four guards from the QA of 2026-12-22: a hint-only request, an unchecked replacement of the user's formula, a
numerical product and two roots that `simplify` leaves alone. Each has a twin where the guard must stay silent."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from minerva_api.agent import verification_claims as vc
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.scope import HINT_ONLY_NOTE, asks_hint_only
from minerva_api.agent.segments import split_segments
from minerva_api.agent.tools import ToolContext, execute
from minerva_engine import Engine
from minerva_engine.testing import budget_limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import final, play

LIMITS = AgentLimits(max_steps=4)
USER = r"I claim $\mathrm{Var}(X) = n/6 + s/12$. Is that right?"


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(engine=Engine(budget_limits()), kb=KnowledgeBase.load())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Just point at the flaw.", True),
        ("Where is my error? No final formula please.", True),
        ("Check this, but don't give me the answer.", True),
        ("Explain it without giving the final result", True),
        ("Point out the flaw and give me the corrected formula.", False),
        ("There is no closed formula for this, right?", False),
        ("I just computed the value 3.", False),
    ],
)
def test_the_user_limits_the_help_in_words(text: str, expected: bool) -> None:
    assert asks_hint_only(text) is expected


def test_the_note_reaches_the_model_without_a_tool_call(ctx: ToolContext) -> None:
    llm = ReplayLLM([say("Look at the lower limit again.")])
    final(play(llm, ctx, text="Just point at the flaw in my integral.", limits=LIMITS))
    assert HINT_ONLY_NOTE in str(llm.seen[0][-1]["content"])
    llm = ReplayLLM([say("The lower limit is wrong.")])
    final(play(llm, ctx, text="Is my integral right?", limits=LIMITS))
    assert HINT_ONLY_NOTE not in str(llm.seen[0][-1]["content"])


def test_an_unchecked_replacement_of_the_users_formula_is_named(ctx: ToolContext) -> None:
    reply = r"Your formula is incorrect. The variance is $\mathrm{Var}(X) = \frac{s+n}{12}$."
    text = final(play(ReplayLLM([say(reply)]), ctx, text=USER, limits=LIMITS))["text"]
    assert reply in text
    assert "Your own formula may still be right" in text
    assert r"no tool checked $\mathrm{Var}(X) = \frac{s+n}{12}$" in text


@pytest.mark.parametrize(
    "reply",
    [
        r"Yes. You have $\mathrm{Var}(X) = n/6 + s/12$, and it holds.",  # no wrong verdict
        r"That is incorrect: $\mathrm{Var}(X) = n/6 + s/12$ drops a term.",  # only the user's own formula
        r"That is incorrect, because $\mathrm{Var}(Y) = s/12$.",  # about another quantity
    ],
)
def test_no_replacement_no_note(ctx: ToolContext, reply: str) -> None:
    text = final(play(ReplayLLM([say(reply)]), ctx, text=USER, limits=LIMITS))["text"]
    assert "Your own formula may still be right" not in text


@pytest.mark.parametrize(
    ("reply", "noted"),
    [
        (r"Your formula is wrong. Look at the case $q = 2$: nothing is left there.", False),
        (r"Your formula is wrong. The right value is $q = 2$.", True),
        (r"Your formula is wrong. For all $n$, $q = n/2$ holds.", True),
    ],
)
def test_a_value_chosen_for_a_special_case_is_no_replacement(
    ctx: ToolContext, reply: str, noted: bool
) -> None:
    llm = ReplayLLM([say(reply)])
    text = final(play(llm, ctx, text="I found $q = n/(n-1)$. Is it right?", limits=LIMITS))["text"]
    assert ("Your own formula may still be right" in text) is noted


def test_a_symbolic_product_says_to_put_the_numbers_in(ctx: ToolContext) -> None:
    product = r"\prod_{r=1}^{n} \left(1 - \frac{r}{N^2}\right)"
    given = {"N": ["positive", "integer"], "n": ["positive", "integer"]}
    out = execute(
        "sums", {"action": "evaluate_constant", "latex": product, "assumptions": given}, ctx
    )
    assert out.status == "unchanged"
    assert "with a number written in place of N, n" in out.for_model
    number = product.replace("{n}", "{20}").replace("N^2", "10^2")
    out = execute("sums", {"action": "evaluate_constant", "latex": number}, ctx)
    assert "in place of" not in out.for_model
    assert out.status == "ok" or "decimal=" in out.for_model


def test_unchanged_roots_point_to_the_identity_check(ctx: ToolContext) -> None:
    out = execute("simplify", {"latex": r"\sqrt{h^2 - R^2} + h"}, ctx)
    assert out.status == "unchanged" and "check_identity" in out.for_model
    out = execute("simplify", {"latex": r"x + y"}, ctx)
    assert out.status == "unchanged" and "h = R + d" not in out.for_model


def test_the_step_from_h_to_r_plus_d_decides_it(ctx: ToolContext) -> None:
    """What the hint promises: with h = R + d the engine confirms it; its wrong twin (an extra R) is refuted."""
    left, given = r"\sqrt{(R+d)^2 - 2R(R+d) + R^2}", {"R": ["positive"], "d": ["positive"]}
    good = execute("check_identity", {"latex": rf"{left} = d", "assumptions": given}, ctx)
    bad = execute("check_identity", {"latex": rf"{left} = d + R", "assumptions": given}, ctx)
    assert good.card.data["verdict"] in ("proved_equal", "numerically_equal")
    assert bad.card.data["verdict"] == "not_identity"


def test_the_note_is_still_there_after_a_tool_result(ctx: ToolContext) -> None:
    """The note is on the user's message, so it is still there after a tool result."""
    llm = ReplayLLM([call("simplify", {"latex": "x+x"}), say("Look at the sum.")])
    final(play(llm, ctx, text="Only point to the mistake in x+x = 3x.", limits=LIMITS))
    assert any(HINT_ONLY_NOTE in str(m.get("content")) for m in llm.seen[-1])


def _named(reply: str, user: str = "") -> list[list[str]]:
    segments = split_segments(reply, set())
    for segment in segments:
        if segment.type != "text":
            segment.status = "unchecked"
    evidence = SimpleNamespace(accepted=True)
    step = SimpleNamespace(name="simplify", status="ok", arguments={}, evidence=evidence)
    return vc.unchecked_claimed_formulas(
        [SimpleNamespace(kind="text", segments=segments)], [step], (), [split_segments(user, set())]
    )


@pytest.mark.parametrize(
    ("reply", "user", "named"),
    [
        (r"The tool verified it in the reparametrization $a=1/\lambda$, $b=1/\mu$.", "", []),
        (r"The tool verified the value at the point $\tau=0.1$.", r"Check it at $\tau=0.1$", []),
        (
            r"For $f=1+z$, $r=1$ it is $V=3$ (verified).",
            r"What is it for $f(z)=1+z$, $r=1$?",
            ["V=3"],
        ),
        (r"For $f=1-z$ it is $V=3$ (verified).", r"What is it for $f(z)=1+z$?", ["f=1-z", "V=3"]),
        # the same formulas as results, and another value than the user's
        (r"The tool verified $a=1/\lambda$, $b=1/\mu$.", "", [r"a=1/\lambda", r"b=1/\mu"]),
        (r"The tool verified $\tau=0.2$.", r"Check it at $\tau=0.1$", [r"\tau=0.2"]),
        (r"Let $a=1/\lambda$; the tool verified $b=S/k$.", "", ["b=S/k"]),
    ],
)
def test_a_definition_or_a_value_of_the_user_is_not_named_as_unchecked(
    reply: str, user: str, named: list[str]
) -> None:
    assert [f for sentence in _named(reply, user) for f in sentence] == named


def _step(name: str, arguments: dict[str, Any], operation: dict[str, Any] | None = None) -> Any:
    evidence = SimpleNamespace(accepted=True)
    return SimpleNamespace(
        name=name, status="ok", arguments=arguments, evidence=evidence, operation=operation
    )


def _noted(reply: str, trace: list[Any], user: str) -> list[str]:
    segments = split_segments(reply, set())
    for segment in segments:
        if segment.type != "text":
            segment.status = "unchecked"
    found = vc.unchecked_claimed_formulas(
        [SimpleNamespace(kind="text", segments=segments)], trace, (), [split_segments(user, set())]
    )
    return [f for sentence in found for f in sentence]


SLIDE = _step(
    "curve_motion",
    {"potential": "g*y", "curve": {"x": "u", "y": "-u**2"}, "values": {"g": "9.81"}},
)


@pytest.mark.parametrize(
    "formula",
    [r"V = 9.81\,y", "V(y) = g y", "U = 9.81 y", "y = -u^2"],
)
def test_an_input_of_an_accepted_call_is_not_named_as_unchecked(formula: str) -> None:
    assert _noted(f"The time was checked numerically with ${formula}$.", [SLIDE], "") == []


@pytest.mark.parametrize(
    "formula",
    ["V = 9.8 y^2", r"V = 9.81\,y^2", "V = 9.810001 y", "V = -9.81 y", "T = 9.81 y", "y = -u^3"],
)
def test_another_formula_than_the_input_still_is(formula: str) -> None:
    said = f"The time was checked numerically with ${formula}$."
    assert _noted(said, [SLIDE], "") == [formula]
    refused = SimpleNamespace(**{**vars(SLIDE), "status": "parse_error"})
    other = _step("simplify", {})
    assert _noted(said.replace(formula, "V = 9.81 y"), [refused, other], "") == ["V = 9.81 y"]


def _derivative(expression: str, result: str, order: int = 1, variable: str = "t") -> Any:
    record = {
        "kind": "derivative",
        "expression_latex": expression,
        "variable": variable,
        "order": order,
        "result_latex": result,
    }
    return _step("differentiate", {"latex": expression, "variable": variable}, record)


PATH = r"My path is $x(t) = \frac{g}{2} t(1-t)$."
FIRST = _derivative(r"\frac{g t \left(1 - t\right)}{2}", r"\frac{g \left(1 - 2 t\right)}{2}")
SECOND = _derivative(r"\frac{g}{2} - g t", "- g")


@pytest.mark.parametrize(
    ("trace", "formula"),
    [
        ([FIRST, SECOND], r"\ddot{x} = -g"),
        ([FIRST, SECOND], r"\ddot x(t) = -g"),
        ([FIRST, SECOND], "x'' = -g"),
        ([FIRST], r"\dot{x} = \frac{g}{2} - g t"),
        ([_derivative(r"\frac{g t (1-t)}{2}", "- g", 2)], r"\ddot{x}=-g"),
    ],
)
def test_the_verified_derivative_of_the_users_path_is_not_named_as_unchecked(
    trace: list[Any], formula: str
) -> None:
    said = f"The path has ${formula}$ (checked symbolically and numerically)."
    assert _noted(said, trace, PATH) == []


@pytest.mark.parametrize(
    ("trace", "formula", "user"),
    [
        ([FIRST, SECOND], r"\ddot{x} = +g", PATH),
        ([FIRST, SECOND], r"\ddot{x} = -1.000001 g", PATH),
        ([FIRST, SECOND], r"\dot{x} = -g", PATH),  # the second derivative, not the first
        ([FIRST, SECOND], r"\ddot{y} = -g", PATH),  # another name
        ([SECOND], r"\ddot{x} = -g", PATH),  # the chain does not start at the path
        ([FIRST, SECOND], r"\ddot{x} = -g", r"My path is $x(t) = \frac{g}{3} t(1-t)$."),
        ([FIRST, SECOND], r"\ddot{x} = -g", ""),  # nothing says what x is
    ],
)
def test_another_derivative_still_is(trace: list[Any], formula: str, user: str) -> None:
    said = f"The path has ${formula}$ (checked symbolically and numerically)."
    assert _noted(said, trace, user) == [formula]


def test_the_records_of_real_calls_are_read(ctx: ToolContext) -> None:
    trace = []
    for latex in (r"\frac{9.81}{2} t(1-t)", r"\frac{9.81}{2} - 9.81 t"):
        arguments = {"latex": latex, "variables": [{"name": "t"}]}
        out = execute("differentiate", arguments, ctx)
        assert out.status == "ok"
        trace.append(_step("differentiate", arguments, out.operation))
    user = r"$x(t) = \frac{9.81}{2} t(1-t)$ is my path"
    assert _noted(r"It has $\ddot{x} = -9.81$ (checked numerically).", trace, user) == []
    wrong = _noted(r"It has $\ddot{x} = 9.81$ (checked numerically).", trace, user)
    assert wrong == [r"\ddot{x} = 9.81"]
