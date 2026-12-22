"""A time-limited closing keeps its words and marks the equations no tool checked (QA after PR 313)."""

from types import SimpleNamespace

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


# -- an equation ends with its line, and a list marker is not a minus (QA 2026-12-22) ---------------------------


def test_a_list_item_does_not_continue_the_equation_above() -> None:
    text = "Prior p = 0 : 1/5 = 0.2\n- p = 1/2\n* q = 1/4\n1. r = 3\n2) s = 4"
    assert _formulas(text)[-4:] == ["p = 1/2", "q = 1/4", "r = 3", "s = 4"]
    assert not any("0.2" in f and "1/2" in f for f in _formulas(text))


def test_a_minus_inside_a_line_stays_part_of_the_equation() -> None:
    assert _formulas("So y = 3 - 1/2 here.") == ["y = 3 - 1/2"]
    assert _formulas("-x = 3") == ["-x = 3"]
    assert _formulas("a = 0.1 - p = 1/2") == ["a = 0.1 - p = 1/2"]


def test_the_equations_of_two_plain_lines_are_two_formulas() -> None:
    assert _formulas("x = 1\ny = 2") == ["x = 1", "y = 2"]


# -- the problem a differential-equation call was given is not a result (QA 2026-12-22) -------------------------


def _ode_call(status: str = "ok", accepted: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        name="ode_solve_symbolic",
        status=status,
        evidence=SimpleNamespace(accepted=accepted),
        arguments={
            "equations": [r"\ddot s = g\sin\theta", r"\ddot n = -g\cos\theta"],
            "conditions": [
                {"unknown": "s", "order": 0, "at": "0", "value": "0"},
                {"unknown": "s", "order": 1, "at": "0", "value": "0"},
                {"unknown": "n", "order": 0, "at": "0", "value": "0"},
                {"unknown": "n", "order": 1, "at": "0", "value": "v_0"},
            ],
        },
    )


def test_the_equations_and_conditions_of_a_solved_problem_are_inputs() -> None:
    reply = (
        r"Solving $\ddot{s} = g \sin\theta$ and $\ddot n = -g\cos\theta$ with $s(0)=n(0)=0$, "
        r"$\dot s(0)=0$ and $\dot{n}(0) = v_{0}$ gives $s(t) = \frac{1}{2} g t^2 \sin\theta$."
    )
    kept = _inputs(reply, trace=(_ode_call(),))
    assert len(kept) == 5 and not any("frac" in k for k in kept)
    assert _inputs(reply, trace=(_ode_call(status="unsupported"),)) == []
    assert _inputs(reply, trace=(_ode_call(accepted=False),)) == []


def test_a_changed_equation_or_condition_is_still_a_claim() -> None:
    reply = (
        r"With $\ddot n = g\cos\theta$, $n(0) = 1$, $s(1) = 0$, $\ddot s(0) = 0$, $\dot n(0) = -v_0$, "
        r"$s(0) = \dot n(0) = 0$ and $x(0) = 0$."
    )
    assert _inputs(reply, trace=(_ode_call(),)) == []


def test_a_condition_is_not_an_unchecked_equation() -> None:
    reply = "Given $N=n$, the sum is Gamma. The density is $f = g$ for $t > 0$, and so $N = n$ and $t>0$."
    assert _inputs(reply) == ["N=n", "t > 0"]
    assert _inputs("It holds for $t > 1$ and with $f = 2g$.") == []


def test_the_rows_of_a_table_call_are_inputs() -> None:
    accepted = SimpleNamespace(accepted=True)
    step = SimpleNamespace(
        name="evaluate_numeric",
        status="ok",
        evidence=accepted,
        arguments={"action": "evaluate_rows", "columns": {"y": ["0.01", "1"]}},
    )
    assert _inputs("It is 4.57 at $y=0.01$ and $y=3$.", trace=(step,)) == ["y=0.01"]


def test_the_bracket_of_an_aside_is_not_part_of_a_bare_equation() -> None:
    assert _formulas("The log-likelihood (with S = a + b) falls.") == ["S = a + b"]
    assert _formulas("Then f(x) = g(x) holds.") == ["f(x) = g(x)"]
