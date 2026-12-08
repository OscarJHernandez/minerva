"""Integral transforms: true twins accepted, wrong twins rejected, a candidate is checked and never completed.

Every expected value is a textbook closed form written by hand (Abel inversion of a constant, the half-integral
of 1, the Laplace transform of a sine, a convolution of t with e^-t). The wrong twins are the mistakes the
quadrature check exists for: a dropped 1/pi, cos in place of sin, a factor 2, a wrong sign, an error of 1e-6."""

import json

import pytest
from minerva_engine import Engine, IntegralTransformInput, Status
from minerva_engine.integral_transform import integral_transform
from minerva_engine.testing import budget_limits

L = budget_limits()
C = {"c": ["positive"]}
W = {"omega": ["positive"]}


def run(**kw):  # type: ignore[no-untyped-def]
    return integral_transform(IntegralTransformInput(**kw), L)


# --- proposals verified by the independent check (true twins) ----------------------------------------
def test_abel_inversion_of_a_constant() -> None:
    r = run(action="abel_invert", expression="c", order="1/2", lower="0", assumptions=C)
    assert r.status is Status.OK
    assert r.result_latex == r"\frac{c}{\pi \sqrt{u}}"
    assert r.verification and r.verification.passed and r.verification.symbolic_zero is None
    assert r.verification.numeric_points >= 4
    assert any("integrable" in n for n in r.notes)


def test_abel_inversion_of_sqrt() -> None:
    r = run(action="abel_invert", expression=r"\sqrt{y}", order="1/2", lower="0")
    assert r.status is Status.OK and r.result_latex == r"\frac{1}{2}"


def test_abel_forward() -> None:
    r = run(action="abel_forward", expression="u", order="1/2", lower="0")
    assert r.status is Status.OK and r.result_latex == r"\frac{4 y^{\frac{3}{2}}}{3}"


def test_half_integral_of_one() -> None:
    r = run(action="fractional_integral", expression="1", order="1/2", lower="0")
    assert r.status is Status.OK and r.result_latex == r"\frac{2 \sqrt{x}}{\sqrt{\pi}}"


def test_riemann_liouville_half_derivative_of_x_and_caputo_of_a_constant() -> None:
    r = run(
        action="fractional_derivative",
        expression="t",
        order="1/2",
        lower="0",
        kind="riemann_liouville",
    )
    assert r.status is Status.OK and r.result_latex == r"\frac{2 \sqrt{x}}{\sqrt{\pi}}"
    assert r.verification and r.verification.method == "quadrature_and_finite_differences"
    # the RL half-derivative of a constant is not zero, the Caputo one is
    rl = run(
        action="fractional_derivative",
        expression="1",
        order="1/2",
        lower="0",
        kind="riemann_liouville",
    )
    assert rl.status is Status.OK and rl.result_latex != "0"
    cap = run(action="fractional_derivative", expression="1", order="1/2", lower="0", kind="caputo")
    assert cap.status is Status.OK and cap.result_latex == "0"


def test_laplace_of_sine_with_its_region_of_convergence() -> None:
    r = run(action="laplace", expression=r"\sin(\omega t)", assumptions=W)
    assert r.status is Status.OK
    assert r.result_latex == r"\frac{\omega}{\omega^{2} + s^{2}}"
    assert r.conditions_latex == [r"\operatorname{Re}(s) > 0"]


def test_inverse_laplace_and_convolution() -> None:
    r = run(action="inverse_laplace", expression=r"\frac{1}{s^2+1}")
    assert r.status is Status.OK and r.result_latex == r"\sin{\left(t \right)}"
    r = run(action="convolution", expression="t", second=r"\exp(-t)")
    assert r.status is Status.OK and r.result_latex == r"t - 1 + \mathrm{e}^{- t}"


# --- candidates: agreement of the true twin, rejection of every wrong twin -------------------------------
ABEL = {"action": "abel_invert", "expression": "c", "order": "1/2", "lower": "0", "assumptions": C}
CASES: list[tuple[dict[str, object], str, bool]] = [
    (ABEL, r"\frac{c}{\pi\sqrt{u}}", True),
    (ABEL, r"\frac{c}{\sqrt{u}}", False),  # 1/pi dropped
    (ABEL, r"\frac{c\cos(\pi/2)}{\pi\sqrt{u}}", False),  # cos in place of sin
    (ABEL, r"\frac{1.000001 c}{\pi\sqrt{u}}", False),  # 1e-6 off
    (ABEL, r"\frac{c}{\pi\sqrt{u}}\left(1 + 10^{-6}\right)", False),
    (
        {"action": "laplace", "expression": r"t\exp(-t)"},
        r"\frac{1}{(s+1)^2}",
        True,
    ),
    ({"action": "laplace", "expression": r"t\exp(-t)"}, r"\frac{1}{s+1}", False),
    ({"action": "inverse_laplace", "expression": r"\frac{1}{s^2+1}"}, r"\sin(t)", True),
    ({"action": "inverse_laplace", "expression": r"\frac{1}{s^2+1}"}, r"-\sin(t)", False),
    (
        {
            "action": "fractional_derivative",
            "expression": "t",
            "order": "1/2",
            "lower": "0",
            "kind": "riemann_liouville",
        },
        r"\frac{2\sqrt{x}}{\sqrt{\pi}}",
        True,
    ),
    (
        {
            "action": "fractional_derivative",
            "expression": "t",
            "order": "1/2",
            "lower": "0",
            "kind": "riemann_liouville",
        },
        r"\frac{\sqrt{x}}{\sqrt{\pi}}",
        False,  # the Gamma factor wrong
    ),
    (
        {
            "action": "fractional_derivative",
            "expression": "t",
            "order": "1/2",
            "lower": "0",
            "kind": "riemann_liouville",
        },
        r"\frac{2\sqrt{x}}{\pi}",
        False,
    ),
    ({"action": "convolution", "expression": "t", "second": r"\exp(-t)"}, r"t-1+\exp(-t)", True),
    (
        {"action": "convolution", "expression": "t", "second": r"\exp(-t)"},
        r"2(t-1+\exp(-t))",
        False,
    ),
]


@pytest.mark.parametrize(("base", "candidate", "good"), CASES)
def test_candidate_verdicts(base: dict[str, object], candidate: str, good: bool) -> None:
    r = run(**base, candidate=candidate)  # type: ignore[arg-type]
    assert r.result_latex is None
    if good:
        assert r.status is Status.OK and r.verdict == "agrees"
    else:
        assert r.status is Status.NOT_VERIFIED and r.verdict == "disagrees"
        assert r.disagreements and r.disagreements[0].point


def test_a_wrong_candidate_does_not_reveal_the_answer() -> None:
    r = run(**ABEL, candidate=r"\frac{c}{\sqrt{u}}")  # type: ignore[arg-type]
    dumped = json.dumps(r.model_dump(mode="json"))
    assert r.verdict == "disagrees" and r.result_latex is None
    for leak in ("pi", "sqrt", "frac"):
        assert leak not in dumped.replace("numeric_disagrees", "")
    # nor in the Laplace and RL cases
    for base, wrong in (
        ({"action": "laplace", "expression": r"t\exp(-t)"}, r"\frac{1}{s+1}"),
        (
            {
                "action": "fractional_derivative",
                "expression": "t",
                "order": "1/2",
                "lower": "0",
                "kind": "caputo",
            },
            r"\frac{x}{3}",
        ),
    ):
        out = run(**base, candidate=wrong)  # type: ignore[arg-type]
        text = json.dumps(out.model_dump(mode="json")).replace(
            base["expression"].replace("\\", "\\\\"), ""
        )  # type: ignore[attr-defined]
        assert out.result_latex is None and "(s + 1)^{2}" not in text and "sqrt" not in text


# --- refusals ----------------------------------------------------------------------------------------------
def test_the_kind_of_a_fractional_derivative_is_required() -> None:
    r = run(action="fractional_derivative", expression="t", order="1/2", lower="0")
    assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "fractional_kind_missing"
    ok = run(action="fractional_derivative", expression="t^2", order="2", lower="0")
    assert ok.status is Status.OK  # an integer order needs no kind


def test_missing_or_invalid_user_inputs_are_refused_never_defaulted() -> None:
    assert run(action="abel_forward", expression="u", lower="0").reason == "order_missing"
    assert run(action="abel_forward", expression="u", order="1/2").reason == "lower_missing"
    assert (
        run(action="abel_forward", expression="u", order="3/2", lower="0").reason
        == "order_out_of_range"
    )
    assert (
        run(action="abel_forward", expression="u", order="q", lower="0").reason
        == "order_not_numeric"
    )
    assert (
        run(action="abel_forward", expression="u", order="1/2", lower="a").reason
        == "lower_not_real"
    )
    assert run(action="convolution", expression="t").reason == "second_missing"
    assert (
        run(action="laplace", expression="t", variable="t", result_variable="t").reason
        == "variable_clash"
    )


def test_unreadable_candidate_and_no_closed_form() -> None:
    r = run(action="laplace", expression="t", candidate=r"\frac{1}{")
    assert r.status is Status.PARSE_ERROR and r.reason == "candidate_unreadable"


def test_a_nonintegrable_singularity_is_not_accepted() -> None:
    # u^(-3/2) is not integrable at 0: no forward transform can reproduce F
    r = run(action="abel_invert", expression="y", order="1/2", lower="0", candidate=r"u^{-3/2}")
    assert r.status is Status.NOT_VERIFIED and r.verdict in {"disagrees", "undecided"}
    assert r.result_latex is None


def test_a_symbolic_lower_terminal_declared_real() -> None:
    r = run(
        action="fractional_integral",
        expression="1",
        order="1/2",
        lower="a",
        assumptions={"a": ["real"]},
        candidate=r"\frac{2\sqrt{x-a}}{\sqrt{\pi}}",
    )
    assert r.verdict == "agrees"


def test_through_the_sandboxed_engine() -> None:
    engine = Engine(L)
    r = engine.integral_transform(
        IntegralTransformInput(action="fractional_integral", expression="1", order="1/2", lower="0")
    )
    assert r.status is Status.OK and r.result_latex == r"\frac{2 \sqrt{x}}{\sqrt{\pi}}"
