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


# --- Fourier transforms: the convention is the user's; closed forms written by hand --------------------------
GAUSS = r"\exp(-x^2)"
ODD = r"x\exp(-x^2)"
F_UNITARY = r"\frac{1}{\sqrt{2}}\exp(-k^2/4)"
F_NON_UNITARY = r"\sqrt{\pi}\exp(-k^2/4)"
F_ORDINARY = r"\sqrt{\pi}\exp(-\pi^2 k^2)"


def test_fourier_needs_a_convention_and_never_defaults_one() -> None:
    for action in ("fourier", "inverse_fourier", "fourier_sine", "fourier_cosine"):
        r = run(action=action, expression=GAUSS)
        assert r.status is Status.CONDITIONS_NOT_SATISFIED and r.reason == "convention_missing"
        assert r.result_latex is None and "no default" in r.message


@pytest.mark.parametrize(
    ("convention", "expected"),
    [
        ("unitary_angular", F_UNITARY),
        ("non_unitary_angular", F_NON_UNITARY),
        ("ordinary_frequency", F_ORDINARY),
    ],
)
def test_the_gaussian_in_each_convention(convention: str, expected: str) -> None:
    # the textbook values of the transform of exp(-x^2) in the three conventions
    r = run(action="fourier", expression=GAUSS, convention=convention)
    assert r.status is Status.OK and r.verification and r.verification.passed
    assert r.verification.parseval_checked is True and r.verification.symbolic_zero is None
    agrees = run(action="fourier", expression=GAUSS, convention=convention, candidate=expected)
    assert agrees.status is Status.OK and agrees.verdict == "agrees" and agrees.result_latex is None


def test_the_lorentzian_and_the_two_sided_exponential() -> None:
    r = run(action="fourier", expression=r"\frac{1}{1+x^2}", convention="non_unitary_angular")
    assert r.status is Status.OK  # pi e^{-|k|}
    assert (
        run(
            action="fourier",
            expression=r"\frac{1}{1+x^2}",
            convention="non_unitary_angular",
            candidate=r"\pi\exp(-|k|)",
        ).verdict
        == "agrees"
    )
    a = run(
        action="fourier",
        expression=r"\exp(-a|x|)",
        convention="non_unitary_angular",
        assumptions={"a": ["positive"]},
    )
    assert a.status is Status.OK and a.result_latex == r"\frac{2 a}{a^{2} + k^{2}}"


def test_inverse_fourier_returns_the_gaussian() -> None:
    r = run(action="inverse_fourier", expression=F_NON_UNITARY, convention="non_unitary_angular")
    assert r.status is Status.OK and r.result_latex == r"\mathrm{e}^{- x^{2}}"
    # the same function of k read in the unitary convention is another function of x
    u = run(action="inverse_fourier", expression=F_UNITARY, convention="unitary_angular")
    assert u.status is Status.OK and u.result_latex == r"\mathrm{e}^{- x^{2}}"


def test_one_sided_sine_and_cosine_transforms() -> None:
    c = run(action="fourier_cosine", expression=r"\exp(-x)", convention="unitary_angular")
    assert c.status is Status.OK  # sqrt(2/pi)/(1+k^2)
    s = run(
        action="fourier_sine",
        expression=r"\exp(-x)",
        convention="non_unitary_angular",
        candidate=r"\frac{2k}{1+k^2}",
    )
    assert s.verdict == "agrees"
    o = run(
        action="fourier_cosine",
        expression=r"\exp(-x)",
        convention="ordinary_frequency",
        candidate=r"\frac{2}{1+4\pi^2 k^2}",
    )
    assert o.verdict == "agrees"


@pytest.mark.parametrize(
    "bad_candidate",
    [
        F_NON_UNITARY + r"*(1+10^{-6})",  # 1e-6 relative error
        r"\exp(-k^2/4)",  # a dropped sqrt(pi)
        r"\sqrt{\pi}\exp(-k^2/2)",  # a wrong width
        F_UNITARY,  # the unitary result under the non-unitary convention
    ],
)
def test_wrong_twins_of_the_gaussian_are_rejected(bad_candidate: str) -> None:
    r = run(
        action="fourier",
        expression=GAUSS,
        convention="non_unitary_angular",
        candidate=bad_candidate,
    )
    assert r.status is Status.NOT_VERIFIED and r.verdict == "disagrees" and r.result_latex is None


def test_the_conjugate_transform_is_rejected_for_an_odd_function() -> None:
    # F{x e^{-x^2}} = -i (sqrt(pi)/2) k e^{-k^2/4}; the opposite sign of the exponent gives its conjugate
    right = r"-\mathrm{i}\frac{\sqrt{\pi}}{2}k\exp(-k^2/4)"
    wrong = r"\mathrm{i}\frac{\sqrt{\pi}}{2}k\exp(-k^2/4)"
    assert (
        run(
            action="fourier", expression=ODD, convention="non_unitary_angular", candidate=right
        ).verdict
        == "agrees"
    )
    r = run(action="fourier", expression=ODD, convention="non_unitary_angular", candidate=wrong)
    assert r.verdict == "disagrees"


def test_a_shift_error_is_rejected() -> None:
    # F{e^{-(x-1)^2}} = sqrt(pi) e^{-k^2/4} e^{-ik}
    f = r"\exp(-(x-1)^2)"
    good = F_NON_UNITARY + r"\exp(-\mathrm{i}k)"
    bad = F_NON_UNITARY + r"\exp(\mathrm{i}k)"
    assert (
        run(
            action="fourier", expression=f, convention="non_unitary_angular", candidate=good
        ).verdict
        == "agrees"
    )
    assert (
        run(action="fourier", expression=f, convention="non_unitary_angular", candidate=bad).verdict
        == "disagrees"
    )


def test_distributions_and_non_decaying_inputs_are_refused_not_transformed() -> None:
    for expr in ("1", r"\sin(x)", r"\cos(3x)", r"\exp(x)", r"\operatorname{DiracDelta}(x)"):
        r = run(action="fourier", expression=expr, convention="unitary_angular")
        assert r.status is Status.UNSUPPORTED and r.result_latex is None, expr
        assert r.reason in {
            "distribution_input",
            "not_absolutely_integrable",
            "unsupported_form",
        }, expr
        assert "istribution" in r.message or "absolutely integrable" in r.message, expr


def test_a_parameter_without_a_declared_sign_is_not_integrable() -> None:
    r = run(action="fourier", expression=r"\exp(-a x^2)", convention="non_unitary_angular")
    assert r.status is not Status.OK and r.result_latex is None
    ok = run(
        action="fourier",
        expression=r"\exp(-a x^2)",
        convention="non_unitary_angular",
        assumptions={"a": ["positive"]},
    )
    assert ok.status is Status.OK


def test_plancherel_alone_catches_a_wrong_prefactor_of_a_matching_shape() -> None:
    # the unitary and non-unitary results differ by sqrt(2 pi): both sides of Plancherel's identity say so
    r = run(
        action="fourier",
        expression=GAUSS,
        convention="unitary_angular",
        candidate=F_NON_UNITARY,
    )
    assert r.verdict == "disagrees"
    assert any(d.point == "Plancherel identity" for d in r.disagreements)


def test_fractional_integral_rejects_captured_output_parameter() -> None:
    r = run(action="fractional_integral", expression="x", order="1/2", lower="0")
    assert r.status is Status.PARSE_ERROR and r.reason == "variable_clash"
    assert "result_variable" in r.message and r.result_latex is None
    # The same expression is valid when x is explicitly the input variable.
    ok = run(
        action="fractional_integral",
        expression="x",
        variable="x",
        result_variable="y",
        order="1/2",
        lower="0",
    )
    assert ok.status is Status.OK and ok.verification and ok.verification.passed


def test_fractional_integral_preserves_unrelated_parameters() -> None:
    r = run(
        action="fractional_integral",
        expression="c*t",
        order="1/2",
        lower="0",
        assumptions={"c": ["positive"]},
    )
    assert r.status is Status.OK and r.verification and r.verification.passed
    assert r.result_latex and "c" in r.result_latex


def test_lower_terminal_cannot_capture_transform_variable() -> None:
    r = run(
        action="fractional_integral",
        expression="t",
        order="1/2",
        lower="x",
        assumptions={"x": ["real"]},
    )
    assert r.status is Status.PARSE_ERROR and r.reason == "variable_clash"
