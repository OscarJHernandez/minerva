"""A reply that says a result was verified, cross-checked or computed independently when no tool result in the
conversation was: counted and flagged alongside the original text (`agent/verification_claims.py`)."""

from typing import Any

import pytest
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.problem_scope import formulation_issue
from minerva_api.agent.replay import ReplayLLM, call, say
from minerva_api.agent.tools import ToolContext
from minerva_api.agent.verification_claims import count_affirmations, count_claims, unchecked_note
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from .test_agent_reliability import cards, final, play

CLAIMS = [
    "An independent second computation confirms the value.",
    "The result was cross-checked against the closed form.",
    "I double-checked it and it holds.",
    "This is verified.",
    "It was confirmed numerically.",
    "The identity was checked symbolically.",
    "It was independently verified.",
]
NEGATED = [
    "This is not verified.",
    "It could not be cross-checked.",
    "I have not independently verified this.",
    "The result is unverified.",
    "Nothing here was double-checked.",
    "This was not confirmed numerically by any tool.",
    "No tool has checked it symbolically.",
    "The tool did not verify the claim.",
    "We remain unable to confirm it independently verified",
]


@pytest.mark.parametrize("text", CLAIMS)
def test_claims_of_a_check_are_counted(text: str) -> None:
    assert count_claims(text) == 1


@pytest.mark.parametrize("text", NEGATED)
def test_negated_or_unrelated_wording_is_not_counted(text: str) -> None:
    assert count_claims(text) == 0


def test_a_sentence_counts_once_and_prose_without_claims_is_zero() -> None:
    assert count_claims("Verified and cross-checked. Also double-checked.") == 2
    assert count_claims("The series starts $x - x^3/6$. Expand further if you like.") == 0


@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


LIMITS = AgentLimits(max_steps=6)
REPLY = "An independent second computation confirms this."


def test_a_claim_with_no_verified_result_is_counted_and_the_reply_is_unchanged(
    ctx: ToolContext,
) -> None:
    msg = final(play(ReplayLLM([say(REPLY)]), ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 1
    assert REPLY in msg["text"]
    done = next(e for e in msg["debug"]["events"] if e["event"] == "agent.completed")
    assert done["unbacked_verification_claims"] == 1


def test_a_claim_after_a_verified_tool_result_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\frac{x^2-1}{x-1}"}), say(REPLY)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == 0


def test_a_claim_after_only_a_failed_tool_call_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("simplify", {"latex": r"\foo{a}"}), say(REPLY)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] != "ok"
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_negation_is_not_counted_through_the_loop(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say("This is not verified by any tool.")]), ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 0


# QA after PR 310: `integrate` said the user's value could NOT be compared (an unreadable target) and the reply said
# "The claim holds", backed by other verified results (convergence, quadrature of the integral's own value).
BETA = {
    "latex": r"p^{a}(1-p)^{b}",
    "variable": "p",
    "lower": "0",
    "upper": "1",
    "assumptions": {"a": ["positive"], "b": ["positive"]},
}
AFFIRM = "The claim holds: the value equals the Beta function."


@pytest.mark.parametrize(
    "text",
    [
        "The claim holds.",
        "Your value is correct.",
        "The identity checks out.",
        "So the claimed value is confirmed.",
    ],
)
def test_affirmations_of_a_claim_are_counted(text: str) -> None:
    assert count_affirmations(text) == 1


@pytest.mark.parametrize(
    "text",
    [
        "The claim could not be confirmed.",
        "Your value is not correct.",
        "The series converges for x > 0.",  # names nothing claimed
        "I cannot say whether the identity holds.",
    ],
)
def test_negated_or_unrelated_affirmations_are_not_counted(text: str) -> None:
    assert count_affirmations(text) == 0


def _verdict(msg: dict[str, Any]) -> str | None:
    """The comparison's verdict as the stored card shows it (the trace field is turn-only, never stored)."""
    verdict: str | None = cards(msg)[0]["data"]["claim_verdict"]
    return verdict


def test_calling_an_uncompared_claim_true_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("integrate", {**BETA, "target": "B(a+1,b+1)"}), say(AFFIRM)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "not_confirmed"
    assert r"\operatorname{B}" in msg["trace"][0]["for_model"]  # the tool says how to spell it
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_wrong_claim_called_true_is_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM([call("integrate", {**BETA, "target": r"\operatorname{B}(a, b)"}), say(AFFIRM)])
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "differs"
    assert msg["debug"]["unbacked_verification_claims"] == 1


def test_a_confirmed_claim_called_true_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [call("integrate", {**BETA, "target": r"\operatorname{B}(a+1, b+1)"}), say(AFFIRM)]
    )
    msg = final(play(llm, ctx, limits=LIMITS))
    assert _verdict(msg) == "confirmed"
    assert msg["debug"]["unbacked_verification_claims"] == 0


def test_an_honest_reply_after_a_failed_comparison_is_not_counted(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("integrate", {**BETA, "target": "B(a+1,b+1)"}),
            say(
                "Your value could not be compared; please write it as \\operatorname{B}(a+1, b+1)."
            ),
        ]
    )
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["debug"]["unbacked_verification_claims"] == 0


# -- a verification sentence around a formula the claim check left unchecked (QA 2026-12-16) ----------------

SENTENCE_TEXT = (
    "**Result.** The integral (checked numerically against quadrature at 8/8 sample points) simplifies, "
    "with symbolic confirmation, to "
)
NEGATIVE_F = (
    r"f_Z(z) = \frac{\lambda\mu}{\lambda-\mu}\left(e^{-\lambda z}-e^{-\mu z}\right),\qquad z\ge 0,"
)


def _block(formula_status: str, formula: str = NEGATIVE_F) -> Any:
    from minerva_api.agent.events import Block, Segment

    return Block(
        kind="text",
        segments=[
            Segment(type="text", value=SENTENCE_TEXT),
            Segment(type="display_math", value=formula, status=formula_status),  # type: ignore[arg-type]
        ],
    )


EVIDENCE = [{"latex": "f", "source": "tool"}]


def test_symbolic_confirmation_is_a_claim() -> None:
    assert count_claims("The integral simplifies, with symbolic confirmation, to the form.") == 1


def test_a_verification_sentence_around_an_unchecked_formula_is_counted() -> None:
    from minerva_api.agent.verification_claims import unchecked_formula_claims

    assert unchecked_formula_claims([_block("unchecked")], [], EVIDENCE) == 1
    assert unchecked_formula_claims([_block("contradicted")], [], EVIDENCE) == 1


def test_the_same_sentence_around_the_tools_own_formula_is_not_counted() -> None:
    from minerva_api.agent.verification_claims import unchecked_formula_claims

    assert unchecked_formula_claims([_block("from_tool")], [], EVIDENCE) == 0
    assert unchecked_formula_claims([_block("checked")], [], EVIDENCE) == 0


def test_a_negated_sentence_a_lone_symbol_and_no_verified_result_are_not_counted_here() -> None:
    from minerva_api.agent.events import Block, Segment
    from minerva_api.agent.verification_claims import unchecked_formula_claims

    negated = Block(
        kind="text",
        segments=[
            Segment(type="text", value="This was not verified symbolically: "),
            Segment(type="math", value="x = 1", status="unchecked"),
        ],
    )
    lone = Block(
        kind="text",
        segments=[
            Segment(type="text", value="It was verified for "),
            Segment(type="math", value=r"\lambda", status="unchecked"),
        ],
    )
    assert unchecked_formula_claims([negated, lone], [], EVIDENCE) == 0
    # without any verified result `unbacked_claims` already counts the sentence: no double count
    assert unchecked_formula_claims([_block("unchecked")], [], []) == 0


def test_a_formula_in_the_next_sentence_is_not_attributed_to_the_claim() -> None:
    from minerva_api.agent.events import Block, Segment
    from minerva_api.agent.verification_claims import unchecked_formula_claims

    block = Block(
        kind="text",
        segments=[
            Segment(type="text", value="The tool verified the integral. Next, I guess that "),
            Segment(type="math", value="y = 2 x", status="unchecked"),
        ],
    )
    assert unchecked_formula_claims([block], [], EVIDENCE) == 0


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("get_entry", {"id": "em.coulomb"}), ("electromagnetism", {"action": "setup"})],
)
def test_lookup_or_setup_does_not_establish_a_computation(
    ctx: ToolContext, tool: str, arguments: dict[str, Any]
) -> None:
    msg = final(play(ReplayLLM([call(tool, arguments), say(REPLY)]), ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == 1
    assert msg["text"].startswith(REPLY + "\n\n**Verification note**")


def test_proposed_follow_up_is_not_a_completed_check() -> None:
    assert count_claims("Use a second tool to independently derive the kernel.") == 0
    assert count_claims("To cross-check, run the integral again.") == 0
    assert count_claims("Use a tool to independently derive it, as I already verified it.") == 1
    assert count_claims("I independently derived the kernel.") == 1


def test_evidence_warning_is_streamed_and_stored(ctx: ToolContext) -> None:
    events = play(ReplayLLM([say(REPLY)]), ctx, limits=LIMITS)
    msg = final(events)
    stream = "".join(e["data"]["delta"] for e in events if e["event"] == "text")
    assert stream == msg["text"] and "Verification note" in stream
    assert "unconfirmed" in msg["blocks"][-1]["segments"][0]["value"]
    negated = final(play(ReplayLLM([say("This is not verified.")]), ctx, limits=LIMITS))
    assert "Verification note" not in negated["text"]


def test_unsupported_conversion_is_rejected_before_computation(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("convert_units", {"value": "15", "from_unit": "m", "to_unit": "cm"}),
            say("Please clarify the decimal separator."),
        ]
    )
    msg = final(play(llm, ctx, "Convert 1,5 m to cm.", limits=LIMITS))
    assert msg["trace"][0]["status"] == "error"
    assert "original value" in msg["trace"][0]["for_model"]
    assert "1500" not in msg["text"]


def test_conversion_ends_at_the_checked_quantity(ctx: ToolContext) -> None:
    llm = ReplayLLM(
        [
            call("convert_units", {"value": "1.5", "from_unit": "m", "to_unit": "cm"}),
            say("This verifies 1500 cm."),
        ]
    )
    msg = final(play(llm, ctx, "Convert 1.5 m to cm.", limits=LIMITS))
    assert "150 cm" in msg["text"] and "1500" not in msg["text"]
    assert msg["debug"]["closing"] == "server_summary"


ADVICE = [
    "A second method is to differentiate the result.",
    "**Second method:** use quadrature.",
    "Here is how to cross-check an antiderivative.",
    "You can cross-check it numerically.",
    "- **Cross-check numerically**: pick a point.",
    "Then double-check the endpoints.",
    "A verified result is one where a tool agreed.",
    "Once verified, you can use it.",
    "If the derivative matches, your antiderivative is verified.",
    "It should be double-checked before use.",
    "A good cross-check is to evaluate both sides.",
    "Would you like me to run an independent check?",
]
STILL_CLAIMS = [
    "This is a verified result.",
    "A cross-check against quadrature agrees.",
    "An independent check gives the same number.",
    "I used a second method and got the same.",
    "You can trust this verified result.",
    "As you can see, the value was independently verified.",
    "To summarise, the integral was cross-checked.",
    "Once I independently verified the value, I simplified it.",
    "A second calculation is consistent with it.",
]


@pytest.mark.parametrize("text", ADVICE)
def test_general_advice_is_not_a_claim(text: str) -> None:
    assert count_claims(text) == 0


@pytest.mark.parametrize("text", STILL_CLAIMS)
def test_a_claim_about_this_result_still_counts(text: str) -> None:
    assert count_claims(text) == 1


def test_general_advice_gets_no_verification_note(ctx: ToolContext) -> None:
    msg = final(play(ReplayLLM([say("\n".join(ADVICE))]), ctx, limits=LIMITS))
    assert "Verification note" not in msg["text"]


@pytest.mark.parametrize(
    ("question", "arguments", "expected"),
    [
        ("Convert 3 hours to minutes", ("3", "hour", "min"), "180 min"),
        ("Convert 3 hours to minutes", ("3", "hours", "minutes"), "180 minutes"),
        ("Convert 5 kilometers to meters", ("5.0", "km", "m"), "5000 m"),
        ("Convert 1,5 m to cm.", ("1.5", "m", "cm"), "150 cm"),
        ("Convert 25 °C to K", ("25", "degC", "K", "absolute"), "298.15 K"),
    ],
)
def test_an_equivalent_spelling_is_accepted(
    ctx: ToolContext, question: str, arguments: tuple[str, ...], expected: str
) -> None:
    sent = dict(zip(("value", "from_unit", "to_unit", "temperature_kind"), arguments, strict=False))
    llm = ReplayLLM([call("convert_units", sent), say("unused")])
    msg = final(play(llm, ctx, question, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok" and expected in msg["text"]


@pytest.mark.parametrize(
    ("question", "arguments", "reason"),
    [
        ("Convert 3 meV to J", ("3", "MeV", "J"), "Capital letters"),
        ("Convert 3 m to cm", ("3", "cm", "m"), "must be the unit"),
        ("Convert 3 hours to minutes", ("3", "h", "s"), "must be the unit"),
        ("Convert 1,000 m to km", ("1000", "m", "km"), "more than one way"),
        ("Convert 1,000 m to km", ("1", "m", "km"), "more than one way"),
        ("Convert 1,000,000 m to km", ("1000", "m", "km"), "original value"),
        ("Convert 25 °C to K", ("25", "degC", "K", "difference"), "plain temperature"),
    ],
)
def test_a_changed_conversion_is_refused(
    question: str, arguments: tuple[str, ...], reason: str
) -> None:
    sent = dict(zip(("value", "from_unit", "to_unit", "temperature_kind"), arguments, strict=False))
    assert reason in formulation_issue(question, "convert_units", sent)


# -- the inputs of a checked call named in the sentence about it (QA 2026-12-22) ----------------------------

SERIES_CALL = call(
    "series", {"latex": r"\sin\theta", "variable": "theta", "point": "0", "order": 5}
)


@pytest.mark.parametrize(
    ("place", "flagged"),
    [
        (r"\theta = 0", 0),  # where the call expanded
        (r"\theta = 0.5", 0),  # where the call measured its error
        (r"\theta = 5", 1),  # wrong twins: a value, a name or a relation the call was not given
        (r"\phi = 0", 1),
        (r"\theta = \phi", 1),
        (r"\theta \ge 0", 1),
    ],
)
def test_naming_the_expansion_point_of_a_checked_series_is_not_an_unsupported_claim(
    ctx: ToolContext, place: str, flagged: int
) -> None:
    reply = f"The tool verified the expansion of the sine at ${place}$."
    msg = final(play(ReplayLLM([SERIES_CALL, say(reply)]), ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == flagged


def test_an_integral_bound_is_an_input_and_a_wrong_value_is_not(ctx: ToolContext) -> None:
    arguments = {"latex": "x^2", "variable": "x", "lower": "0", "upper": "1"}
    for place, flagged in (("x = 1", 0), ("x = 2", 1), ("I = 1", 1)):
        reply = f"This was verified numerically up to ${place}$."
        msg = final(play(ReplayLLM([call("integrate", arguments), say(reply)]), ctx, limits=LIMITS))
        assert msg["trace"][0]["status"] == "ok"
        assert msg["debug"]["unbacked_verification_claims"] == flagged, place


@pytest.mark.parametrize(
    ("before", "formula", "flagged"),
    [
        ("As a check, the area is found; at ", "R = 1", 0),
        ("This was verified numerically for ", r"\lambda_{1} = 2.5", 0),
        # wrong twins: a result, a value that is not a number, a longer left side
        ("This was verified numerically: the minimum is at ", "x = 5", 1),
        ("This was verified numerically, giving ", "x = 5", 1),
        ("This was verified numerically for ", "x = 2 y", 1),
        ("This was verified numerically for ", "x + y = 2", 1),
    ],
)
def test_a_relation_that_says_where_the_check_was_made_is_not_the_claim(
    before: str, formula: str, flagged: int
) -> None:
    from minerva_api.agent.events import Block, Segment
    from minerva_api.agent.verification_claims import unchecked_formula_claims

    block = Block(
        kind="text",
        segments=[
            Segment(type="text", value=before),
            Segment(type="math", value=formula, status="unchecked"),
            Segment(type="text", value=", confirmed symbolically."),
        ],
    )
    assert unchecked_formula_claims([block], [], EVIDENCE) == flagged


@pytest.mark.parametrize(
    ("target", "formula", "flagged"),
    [
        (r"\frac{1}{12}", r"\int_0^1 \frac{b^2}{4}\,db=\frac1{12}", 0),
        # wrong twins: another value, other bounds, a value the tool rejected
        (r"\frac{1}{12}", r"\int_0^1 \frac{b^2}{4}\,db=\frac{11}{2}", 1),
        (r"\frac{1}{12}", r"\int_0^2 \frac{b^2}{4}\,db=\frac{1}{12}", 1),
        (r"\frac{1}{10}", r"\int_0^1 \frac{b^2}{4}\,db=\frac{1}{10}", 1),
    ],
)
def test_restating_the_users_confirmed_integral_is_not_flagged(
    ctx: ToolContext, target: str, formula: str, flagged: int
) -> None:
    arguments = {"latex": r"\frac{b^2}{4}", "variable": "b", "lower": "0", "upper": "1"}
    llm = ReplayLLM(
        [
            call("integrate", {**arguments, "target": target}),
            say(f"Your ${formula}$ was checked numerically."),
        ]
    )
    msg = final(play(llm, ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == flagged


def test_the_note_names_the_formula_no_tool_checked(ctx: ToolContext) -> None:
    """QA 2026-12-22: a vague note under a right answer put all of it in doubt."""
    arguments = {"latex": "x^2", "variable": "x", "lower": "0", "upper": "1"}
    reply = r"The value $\frac{1}{3}$ was checked numerically, and so $r = a(1 + b)$."
    msg = final(play(ReplayLLM([call("integrate", arguments), say(reply)]), ctx, limits=LIMITS))
    note = msg["text"].removeprefix(reply)
    assert "next to $r = a(1 + b)$, which no tool checked" in note
    assert "Treat those claims" not in note and "frac" not in note
    assert msg["debug"]["unbacked_verification_claims"] == 1
    assert msg["debug"]["formulas"] == 2  # the formula repeated in the note is not counted again


def test_many_or_long_formulas_are_not_listed_in_the_note() -> None:
    from minerva_api.agent.verification_claims import unchecked_note

    assert unchecked_note([["a = b"], ["a = b", "c = d"]]).count("$") == 4
    assert "$" not in unchecked_note([["a = b", "c = d", "e = f", "g = h"]])
    assert "$" not in unchecked_note([["a = b\n+ c"]])


@pytest.mark.parametrize(("value", "flagged"), [("1", 0), ("2", 1)])
def test_a_density_the_tool_normalised_may_be_said_to_integrate_to_one(
    ctx: ToolContext, value: str, flagged: int
) -> None:
    """QA 2026-12-22: the call used to be refused for its positive rate, so a true sentence got the note."""
    arguments = {
        "latex": r"\lambda^2 x e^{-\lambda x}",
        "variable": "x",
        "lower": "0",
        "upper": r"\infty",
        "assumptions": {"lambda": ["positive"]},
    }
    reply = (
        r"The density integrates to one: $\int_0^\infty \lambda^2 x e^{-\lambda x}\,dx = "
        + value
        + "$, verified by independent numerical quadrature."
    )
    msg = final(play(ReplayLLM([call("integrate", arguments), say(reply)]), ctx, limits=LIMITS))
    assert msg["trace"][0]["status"] == "ok"
    assert msg["debug"]["unbacked_verification_claims"] == flagged


# -- a definition or a sign the call was made with is no unchecked result (Apollo b04, 2026-12-22) --------------


@pytest.mark.parametrize(
    ("formula", "counted"),
    [
        (r"\lambda > 0", 0),
        (r"f(x) = \lambda e^{-\lambda x}", 0),
        (r"f(x) = \lambda\,e^{-\lambda x}", 0),
        (r"\lambda < 0", 1),  # not the declared sign
        (r"\mu > 0", 1),  # never declared
        (r"f(x) = \lambda e^{\lambda x}", 1),  # not what the call was given
        (r"f(x) = x", 1),  # too short to say it was the input
        (r"I = \lambda e^{-\lambda x}", 1),  # a value, not a function defined
    ],
)
def test_only_what_the_call_was_given_is_left_out_of_the_note(formula: str, counted: int) -> None:
    from types import SimpleNamespace

    from minerva_api.agent.verification_claims import unchecked_formula_claims

    def step(accepted: bool) -> SimpleNamespace:
        return SimpleNamespace(
            name="integrate",
            status="ok",
            evidence=SimpleNamespace(accepted=accepted, verified=accepted),
            arguments={
                "latex": r"\lambda e^{-\lambda x} \cdot \lambda x",
                "variable": "x",
                "assumptions": {"lambda": ["positive"]},
            },
        )

    assert (
        unchecked_formula_claims([_block("unchecked", formula)], [step(True)], EVIDENCE) == counted
    )
    # a call that was not accepted excuses nothing
    assert unchecked_formula_claims([_block("unchecked", formula)], [step(False)], EVIDENCE) == 1


@pytest.mark.parametrize(
    ("formula", "counted"),
    [
        (r"\det M = -a", 0),  # the equation the check was given, `\det(M) = -a`
        (r"\det(M) = -a", 0),
        (r"a \neq 0", 0),  # the declared assumption
        (r"\det M = a", 1),  # the other sign
        (r"\det N = -a", 1),
        (r"b \neq 0", 1),  # never declared
        (r"MN = NM", 1),
    ],
)
def test_a_matrix_equation_that_was_checked_is_left_out_of_the_note(
    formula: str, counted: int
) -> None:
    """Tutoring QA 2026-12-22 (m08): the reply said that det M = -a was checked, it was, and a note said it was not."""
    from types import SimpleNamespace

    from minerva_api.agent.verification_claims import unchecked_formula_claims

    def step(accepted: bool, action: str = "identity") -> SimpleNamespace:
        return SimpleNamespace(
            name="matrix_calculus",
            status="ok",
            evidence=SimpleNamespace(accepted=accepted, verified=accepted),
            arguments={
                "latex": r"\det(M) = -a",
                "action": action,
                "assumptions": {"a": ["nonzero"]},
            },
        )

    block = _block("unchecked", formula)
    assert unchecked_formula_claims([block], [step(True)]) == counted
    if counted == 0 and "det" in formula:
        assert unchecked_formula_claims([block], [step(True, "gradient")]) == 1


def test_a_lagrangian_written_as_a_formula_loads_the_mechanics_tools() -> None:
    from minerva_api.agent.toolsets import groups_in_text

    rope = r"A rope slides off a table. I wrote $L=\frac12\mu\ell\dot x^2+\mu g x^2$. Is the potential term right?"
    assert "mechanics" in groups_in_text(rope)
    for other in (
        r"The length is $L = 3$ and the speed is $\dot x$.",
        r"Take $L = \mu x$ and integrate it.",
    ):
        assert "mechanics" not in groups_in_text(other)


def test_an_offer_to_verify_claims_nothing() -> None:
    offer = "I haven't run a tool on this: it is a counting argument; say the word if you want it verified numerically."
    assert count_claims(offer) == 0
    assert count_claims("You wanted a result, and it was verified numerically.") == 1


def test_an_equation_beside_a_typeset_operator_does_not_lose_a_term() -> None:
    from minerva_api.agent.segments import formula_spans

    def read(text: str) -> list[str]:
        return [text[a:b] for a, b in formula_spans(text)]

    assert read("Use n \u2212 1 = 7 only then.") == []
    assert read("so 6 \u00d7 7 = 42 here") == []
    assert read("and x = 3 \u00d7 14 here") == []
    assert read("Use n - 1 = 7 only then.") == ["n - 1 = 7"]
    assert read("Result \u2014 x = 3 holds") == ["x = 3"]
    # The operator that joined the lost term is left at an end of the run.
    assert read("Coins: 2\u00b77 + 6 = 20, so ten") == []
    assert read("so x = 2 + 3\u00b7y here") == []
    assert read("so that + 6 = 20 here") == []
    assert read("so x = 2\nand -3 = y here") == ["x = 2", "-3 = y"]


def test_spinor_questions_load_the_dirac_tools() -> None:
    from minerva_api.agent.toolsets import groups_in_text

    gordon = r"With on-shell spinors show $\bar u(p')\sigma_{\mu\nu}(p+p')^\nu u(p)=i\,\bar u(p')(p'-p)_\mu u(p)$."
    assert "qft" in groups_in_text(gordon)
    assert "qft" in groups_in_text(r"the bilinear $\bar{u}\gamma^\mu u$")
    for other in (r"$\sigma^2 = \mu$ for the sample mean $\bar x$", r"$\sigma_\mu = 2$"):
        assert "qft" not in groups_in_text(other)


@pytest.mark.parametrize(
    ("formula", "counted"),
    [
        (r"\propto r^D", 0),  # half a relation: "a mass $\propto r^D$"
        (r"M \propto r^D", 1),
        (r"M = r^D", 1),
    ],
)
def test_half_a_relation_is_not_named_in_the_note(formula: str, counted: int) -> None:
    from types import SimpleNamespace

    from minerva_api.agent.verification_claims import unchecked_formula_claims

    step = SimpleNamespace(
        name="integrate",
        status="ok",
        evidence=SimpleNamespace(accepted=True, verified=True),
        arguments={"latex": "x", "variable": "x"},
    )
    assert unchecked_formula_claims([_block("unchecked", formula)], [step], EVIDENCE) == counted


NUMBER = r"0.9 \cdot 0.6 + 0.7 \cdot 0.4"


@pytest.mark.parametrize(
    ("reply", "claims"),
    [
        ("The value is 0.82 (verified by the tool).", 0),
        (r"The tool result $\frac{41}{50}$ was verified.", 0),
        ("The value is 41/50. It was verified.", 0),
        ("The value is 0.83 (verified by the tool).", 1),  # not the number the tool gave
        ("The value is 10.82 (verified by the tool).", 1),
        ("The value is 0.821 (verified by the tool).", 1),
        ("The factorisation was verified by the tool.", 1),
    ],
)
def test_a_number_the_tool_evaluated_backs_a_claim_only_when_it_is_quoted(
    ctx: ToolContext, reply: str, claims: int
) -> None:
    """QA 2026-12-22 (n50): a correct probability, evaluated by `simplify`, was followed by a note to distrust it."""
    msg = final(play(ReplayLLM([call("simplify", {"latex": NUMBER}), say(reply)]), ctx))
    assert msg["trace"][0]["status"] == "unchanged"
    assert "computed_number" not in msg["trace"][0]
    assert msg["debug"]["unbacked_verification_claims"] == claims
    assert ("Verification note" in msg["text"]) is bool(claims)


def test_a_note_the_model_copied_is_dropped_and_the_servers_own_is_kept(ctx: ToolContext) -> None:
    copied = "**Verification note** — The available checks do not support every claim."
    clean = final(play(ReplayLLM([say(f"The area is 3.\n\n{copied}")]), ctx, limits=LIMITS))
    assert clean["text"].strip() == "The area is 3."
    doubted = final(play(ReplayLLM([say(f"{REPLY}\n\n{copied}")]), ctx, limits=LIMITS))
    assert doubted["text"].count("Verification note") == 1


def test_the_note_names_a_formula_once_however_it_is_spaced() -> None:
    note = unchecked_note([["c = 6/5"], ["c=6/5"], ["d = 2"]])
    assert note.count("6/5") == 1 and "d = 2" in note
    assert unchecked_note([["c = 6/5"], ["c = 5/6"]]).count("/") == 2


@pytest.mark.parametrize(
    ("claim", "noted"),
    [
        (r"dz/dr = ω²r/g", False),
        (r"$\frac{dz}{dr} = \frac{\omega^2 r}{g}$", False),
        (r"$\frac{dz}{dr} = \frac{\omega^2 r}{2 g}$", True),  # a wrong factor
        (r"$\frac{dz}{dg} = \frac{\omega^2 r}{g}$", True),  # another variable
    ],
)
def test_a_named_quantity_may_carry_the_derivative_the_tool_found(
    ctx: ToolContext, claim: str, noted: bool
) -> None:
    arguments = {
        "latex": r"\frac{\omega^2 r^2}{2 g}",
        "variables": [{"name": "r"}],
        "assumptions": {"g": ["positive"], "omega": ["real"], "r": ["real"]},
    }
    reply = f"The tool confirmed the slope {claim} (checked numerically)."
    message = final(play(ReplayLLM([call("differentiate", arguments), say(reply)]), ctx))
    assert ("Verification note" in message["text"]) is noted


@pytest.mark.parametrize(
    ("value", "noted"), [(r"\frac{\sqrt{\pi}}{2}", False), (r"\sqrt{\pi}", True)]
)
def test_kbt_is_read_as_the_product_it_is_printed_as(
    ctx: ToolContext, value: str, noted: bool
) -> None:
    arguments = {
        "latex": r"\sqrt{u}\, e^{-u/(k_B T)}",
        "variable": "u",
        "lower": "0",
        "upper": r"\infty",
        "assumptions": {"T": ["positive"], "k_B": ["positive"]},
    }
    formula = rf"\int_0^\infty \sqrt{{u}}\,e^{{-u/(k_BT)}}\,du = {value}(k_BT)^{{3/2}}"
    reply = f"The tool confirmed ${formula}$ (checked numerically)."
    message = final(play(ReplayLLM([call("integrate", arguments), say(reply)]), ctx))
    assert ("Verification note" in message["text"]) is noted
