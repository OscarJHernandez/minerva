"""A time-limited closing keeps its words and marks the equations no tool checked (QA after PR 313)."""

from minerva_api.agent.segments import (
    formula_spans,
    leave_out_formulas,
    mark_formulas,
    split_segments,
)
from minerva_api.agent.verification_claims import stated_inputs


def _formulas(text: str) -> list[str]:
    return [s.value for s in split_segments(text, set()) if s.type != "text"]


def test_spans_follow_the_order_of_the_segments() -> None:
    text = "Start with $a = b$, then $$c = d$$. So x^2 + 1 = y. Also \\(e\\)."
    spans = formula_spans(text)
    formulas = _formulas(text)
    assert len(spans) == len(formulas) == 4
    for (a, b), formula in zip(spans, formulas, strict=True):
        assert formula in text[a:b]
    assert [text[a:b] for a, b in spans][:2] == ["$a = b$", "$$c = d$$"]


def test_only_the_chosen_formulas_are_replaced() -> None:
    text = "Use $$E = T + V$$ and then $$\\omega^2 = g/l$$ for the frequency."
    kept = leave_out_formulas(text, {1}, "[left out]")
    assert kept == "Use $$E = T + V$$ and then [left out] for the frequency."
    assert leave_out_formulas(text, set(), "[left out]") == text


def test_a_bare_equation_is_replaced_without_its_sentence_punctuation() -> None:
    text = "So x^2 + 1 = y. Next, think about the sign."
    assert (
        leave_out_formulas(text, {0}, "[left out]") == "So [left out]. Next, think about the sign."
    )


def test_a_marked_formula_keeps_its_delimiters_and_still_parses() -> None:
    text = "Use $$E = T + V$$ and then $\\omega^2 = g/l$ for the frequency, so x^2 + 1 = y."
    marked = mark_formulas(text, {1, 2}, " (not checked by a tool)")
    assert "$\\omega^2 = g/l$ (not checked by a tool) for" in marked
    assert "$$E = T + V$$ and" in marked
    assert marked.endswith("x^2 + 1 = y (not checked by a tool).")
    assert _formulas(marked) == _formulas(text)
    assert mark_formulas(text, set(), "!") == text


# -- a value the user gave is an input, not an unchecked equation (QA 2026-12-22) -------------------------------


def _inputs(reply: str, *messages: str, trace: tuple[object, ...] = ()) -> list[str]:
    segments = split_segments(reply, set())
    kept = stated_inputs(segments, [split_segments(m, set()) for m in messages], trace)
    return [segments[i].value for i in sorted(kept)]


def test_values_the_user_gave_are_inputs() -> None:
    user = "A test has $c = 1.96$, $\\sigma = 1$. What is its power at $n = 7$?"
    reply = "With $n = 7$ and $c = 1.96$, $\\sigma=1$, the power is $P = 0.75$ and $n^2 = 49$."
    assert _inputs(reply, user) == ["n = 7", "c = 1.96", "\\sigma=1"]


def test_another_value_or_another_name_is_still_a_claim() -> None:
    user = "Take $n = 7$."
    assert _inputs("So $n = 8$, $m = 7$ and $7 = n + 0$.", user) == []
    assert _inputs("So $n = 7$.", "Take $n = m$.") == []


def test_the_users_own_result_is_still_a_claim() -> None:
    for message in (
        "I get $E = 42$.",
        "Is $E = 42$?",
        "So $E = 42$, right?",
        "My answer: $E = 42$ gives it",
    ):
        assert _inputs("Yes, $E = 42$.", message) == [], message
