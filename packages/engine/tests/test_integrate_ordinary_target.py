"""A claimed value (`target`) of an ORDINARY definite integral (QA after PR 308).

Before this, `integrate` dropped the target unless the integral was improper: it returned the value with no verdict, and
the model then told the user their identity was "confirmed" although no tool had compared it. The user's value is now
compared with quadrature of the original integrand, and, as on the improper path, the verified value is not shown.

References are by hand: int_0^1 p^2 dp = 1/3; int_0^1 p^a (1-p)^(b-1) dp = B(a+1, b) (the Beta integral), so B(a, b)
is a wrong twin; int_0^c p^2 dp = c^3/3.
"""

import pytest
from minerva_engine import Engine, ExpressionInput

pytestmark = pytest.mark.filterwarnings("ignore")

POS = {"a": ["positive"], "b": ["positive"], "c": ["positive"]}


def run(engine: Engine, src: str, lo: str, hi: str, target: str | None):
    return engine.integrate(
        ExpressionInput(input=src, format="latex", assumptions=POS), "p", lo, hi, target=target
    )


@pytest.mark.parametrize(
    ("src", "lo", "hi", "target", "expected"),
    [
        ("p^2", "0", "1", r"\frac{1}{3}", "confirmed"),
        ("p^2", "0", "1", "0.333333", "confirmed"),  # six stated digits, correct to those digits
        ("p^2", "0", "c", r"\frac{c^3}{3}", "confirmed"),
        (r"p^{a}(1-p)^{b-1}", "0", "1", r"\operatorname{B}(a+1, b)", "confirmed"),
        # wrong twins
        ("p^2", "0", "1", r"\frac{1}{2}", "differs"),
        ("p^2", "0", "1", r"\frac{1}{3} + 10^{-6}", "differs"),
        ("p^2", "0", "c", r"\frac{c^3}{2}", "differs"),
        (r"p^{a}(1-p)^{b-1}", "0", "1", r"\operatorname{B}(a, b)", "differs"),
        # too few digits, or a symbol the integral does not have: never judged either way
        ("p^2", "0", "1", "0.3333", "not_confirmed"),
        ("p^2", "0", "1", "k", "not_confirmed"),
    ],
)
def test_the_users_value_is_compared(engine: Engine, src, lo, hi, target, expected) -> None:
    r = run(engine, src, lo, hi, target)
    assert r.claim_verdict == expected
    # the verified value never travels with a claim check, whatever the verdict
    assert r.result_latex is None and r.numeric is None


def test_without_a_target_the_value_is_shown(engine: Engine) -> None:
    r = run(engine, "p^2", "0", "1", None)
    assert r.claim_verdict is None and r.result_latex == r"\frac{1}{3}"


def test_an_unreadable_target_says_how_to_spell_it(engine: Engine) -> None:
    """QA after PR 310: a bare `B(a+1,b+1)` came back `not_confirmed` with no reason, and the model then told the user
    the claim held. The reason now carries the reader's refusal, which names `\\operatorname{B}`."""
    out = run(engine, r"p^{a}(1-p)^{b}", "0", "1", "B(a+1,b+1)")
    assert out.claim_verdict == "not_confirmed"
    assert out.claim_note is not None and r"\operatorname{B}" in out.claim_note
    assert out.result_latex is None  # still withheld
    fixed = run(engine, r"p^{a}(1-p)^{b}", "0", "1", r"\operatorname{B}(a+1, b+1)")
    assert fixed.claim_verdict == "confirmed" and fixed.claim_note is None


def test_a_target_with_a_foreign_symbol_names_it(engine: Engine) -> None:
    out = run(engine, "p^2", "0", "1", "k")
    assert out.claim_verdict == "not_confirmed"
    assert out.claim_note is not None and "k" in out.claim_note


def test_a_decided_verdict_has_no_note(engine: Engine) -> None:
    assert run(engine, "p^2", "0", "1", r"\frac{1}{2}").claim_note is None


def test_an_unreadable_target_of_an_improper_integral_says_why(engine: Engine) -> None:
    out = engine.integrate(
        ExpressionInput(input=r"\exp(-p^2)", format="latex"),
        "p",
        "0",
        r"\infty",
        target="sqrt(pi)/2",
    )
    assert out.claim_verdict == "not_confirmed"
    assert out.claim_note is not None and "could not be read" in out.claim_note
