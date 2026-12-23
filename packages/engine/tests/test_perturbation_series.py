"""Perturbation series of equations of motion, order by order, against textbook formulas and with wrong twins.

The references are written by hand: Duffing omega = 1 + 3 l A^2/8 - 21 l^2 A^4/256 and the van der Pol limit cycle of
amplitude 2 with omega = 1 - l^2/16 (Nayfeh, Introduction to Perturbation Techniques, ch. 4), the Taylor
coefficients of the exact solutions of a damped oscillator, of a projectile with linear drag and of two coupled
oscillators.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.field_report import FieldToolReport
from minerva_engine.latexparse import parse_latex
from minerva_engine.perturbation_series import (
    PerturbationSeriesInput,
    lindstedt,
    perturbation_series,
)
from minerva_engine.perturbation_series import hierarchy as hierarchy_module
from minerva_engine.perturbation_series import run as run_module
from minerva_engine.testing import budget_limits
from pydantic import ValidationError

DUFFING = r"\ddot{x} + x + \lambda x^3 = 0"
FROM_REST = ["x(0) = A", r"\dot{x}(0) = 0"]
POSITIVE = {"A": ["positive"]}
VAN_DER_POL = r"\ddot{x} + x = \lambda (1 - x^2) \dot{x}"
t, tau, A = sp.symbols("t tau A")


def run(**request: Any) -> FieldToolReport:
    request.setdefault("small_parameter", "lambda")
    return perturbation_series(PerturbationSeriesInput(**request), budget_limits())


def row(report: FieldToolReport, label: str) -> str:
    found = [r.latex for r in report.rows if r.label == label]
    assert len(found) == 1, (label, [r.label for r in report.rows])
    return found[0]


def value(report: FieldToolReport, label: str) -> sp.Expr:
    """The right side of a row, with plain symbols."""
    parsed = parse_latex(row(report, label).rsplit("=", 1)[1])
    return parsed.xreplace({s: sp.Symbol(s.name) for s in parsed.free_symbols})


def same(left: sp.Expr, right: sp.Expr) -> bool:
    """Equal at several points, to 30 digits."""
    names = sorted(left.free_symbols | right.free_symbols, key=lambda s: s.name)
    for k in range(1, 5):
        point = {s: sp.Rational(7 * k + 3 * i + 2, 11 + 2 * i) for i, s in enumerate(names)}
        a, b = (sp.N(e.subs(point), 40) for e in (left, right))
        if abs(a - b) > sp.Float("1e-30", 40) * (1 + abs(b)):
            return False
    return True


def accepted(report: FieldToolReport) -> None:
    assert report.status is Status.OK, report.message
    verdicts = [c.passed for c in report.checks if not isinstance(c, str)]
    assert verdicts and all(verdicts)


# --- equations: the hierarchy, unsolved --------------------------------------------------------------
def test_the_hierarchy_of_the_duffing_oscillator() -> None:
    report = run(action="equations", equations=[DUFFING], order=2)
    accepted(report)
    assert row(report, "Order 0 equation").replace(" ", "") == r"x_{0}+\ddot{x}_{0}=0"
    assert row(report, "Order 1 equation").replace(" ", "") == r"x_{1}+\ddot{x}_{1}=-x_{0}^{3}"
    second = row(report, "Order 2 equation").replace(" ", "")
    assert second == r"x_{2}+\ddot{x}_{2}=-3x_{0}^{2}x_{1}"
    assert not any("solution" in r.label for r in report.rows)


def test_a_nonlinear_zeroth_order_still_gives_the_hierarchy() -> None:
    report = run(action="solve", equations=[r"\ddot{x} + \sin(x) = \lambda \cos(t)"], order=2)
    assert report.status is Status.UNSUPPORTED
    assert "Order 2 equation" in [r.label for r in report.rows]
    assert not any("solution" in r.label for r in report.rows)


def test_a_parameter_inside_a_function_is_expanded() -> None:
    report = run(action="equations", equations=[r"\ddot{x} + x \exp(\lambda x) = 0"], order=2)
    accepted(report)
    assert r"\frac{x_{0}^{3}}{2}" in row(report, "Order 2 equation")


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("factor", [sp.Integer(-1), 1 + sp.Rational(1, 10**6), sp.Integer(0)])
def test_a_wrong_order_equation_is_rejected(order: int, factor: sp.Expr) -> None:
    data = PerturbationSeriesInput(
        action="equations", equations=[DUFFING], small_parameter="lambda", order=2
    )
    s = hierarchy_module.setup(data, budget_limits())
    h = hierarchy_module.expand(s.problem, s.eps, 2)
    assert hierarchy_module.check_hierarchy(s.problem, s.eps, h)
    h.right[order][0] = h.right[order][0] * factor
    assert not hierarchy_module.check_hierarchy(s.problem, s.eps, h)


# --- solve: regular expansion ------------------------------------------------------------------------
def test_duffing_from_rest_and_its_secular_term() -> None:
    report = run(
        action="solve", equations=[DUFFING], order=2, conditions=FROM_REST, assumptions=POSITIVE
    )
    accepted(report)
    assert same(value(report, "Order 0 solution"), A * sp.cos(t))
    first = A**3 * (sp.cos(3 * t) - sp.cos(t)) / 32 - 3 * A**3 * t * sp.sin(t) / 8
    assert same(value(report, "Order 1 solution"), first)
    text = report.message + " ".join(report.conditions)
    assert "Secular" in text and "lindstedt" in text


def test_the_damped_oscillator_against_the_exact_solution() -> None:
    report = run(
        action="solve",
        equations=[r"\ddot{x} + 2 \lambda \dot{x} + x = 0"],
        order=2,
        conditions=["x(0) = 1", r"\dot{x}(0) = 0"],
    )
    accepted(report)
    e = sp.Symbol("e")
    w = sp.sqrt(1 - e**2)
    exact = sp.exp(-e * t) * (sp.cos(w * t) + e * sp.sin(w * t) / w)
    for k in range(3):
        want = (sp.diff(exact, e, k) / sp.factorial(k)).subs(e, 0)
        assert same(value(report, f"Order {k} solution"), want)


def test_a_projectile_with_linear_drag_is_not_called_secular() -> None:
    report = run(
        action="solve",
        equations=[r"\ddot{x} = -\lambda \dot{x}", r"\ddot{z} = -g - \lambda \dot{z}"],
        order=2,
        conditions=["x(0) = 0", r"\dot{x}(0) = u", "z(0) = 0", r"\dot{z}(0) = v"],
    )
    accepted(report)
    e, g, u, v = sp.symbols("e g u v")
    exact = {
        1: u * (1 - sp.exp(-e * t)) / e,
        2: (v + g / e) * (1 - sp.exp(-e * t)) / e - g * t / e,
    }
    for i, whole in exact.items():
        series = sp.expand(sp.series(sp.expand(whole), e, 0, 3).removeO())
        for k in range(3):
            assert same(value(report, f"Order {k} solution {i}"), series.coeff(e, k))
    assert "secular" not in report.message.lower().replace("not secular", "")


def test_coupled_oscillators_against_the_exact_normal_modes() -> None:
    report = run(
        action="solve",
        equations=[
            r"\ddot{x} + x + \lambda (x - y) = 0",
            r"\ddot{y} + 4 y + \lambda (y - x) = 0",
        ],
        order=2,
        conditions=["x(0) = 1", r"\dot{x}(0) = 0", "y(0) = 0", r"\dot{y}(0) = 0"],
    )
    accepted(report)
    e = sp.Symbol("e")
    root = sp.sqrt(9 + 4 * e**2)
    slow, fast = (5 + 2 * e - root) / 2, (5 + 2 * e + root) / 2  # squared frequencies
    first = (fast - 1 - e) / (fast - slow)
    x = first * sp.cos(sp.sqrt(slow) * t) + (1 - first) * sp.cos(sp.sqrt(fast) * t)
    y = e * (sp.cos(sp.sqrt(slow) * t) - sp.cos(sp.sqrt(fast) * t)) / (fast - slow)
    for i, whole in ((1, x), (2, y)):
        for k in range(3):
            want = (sp.diff(whole, e, k) / sp.factorial(k)).subs(e, 0)
            got = value(report, f"Order {k} solution {i}")
            assert same(got, want), (i, k)


def test_conditions_that_contain_the_parameter_are_expanded() -> None:
    report = run(
        action="solve",
        equations=[r"\ddot{x} + x = \lambda x^2"],
        order=1,
        conditions=["x(0) = 0", r"\dot{x}(0) = 1 + \lambda"],
    )
    accepted(report)
    first = value(report, "Order 1 solution")
    assert sp.N(first.subs(t, 0)) == 0 and sp.simplify(sp.diff(first, t).subs(t, 0) - 1) == 0


def test_without_conditions_the_constants_stay_general() -> None:
    report = run(action="solve", equations=[DUFFING], order=1)
    accepted(report)
    zeroth = value(report, "Order 0 solution")
    assert len(zeroth.free_symbols - {t}) == 2
    assert "No initial conditions were given" in report.message


def test_a_lagrangian_gives_the_same_motion() -> None:
    report = run(
        action="solve",
        lagrangian=r"\frac{1}{2}\dot{x}^2 - \frac{1}{2}x^2 - \frac{1}{4}\lambda x^4",
        coordinates=["x"],
        order=1,
        conditions=FROM_REST,
        assumptions=POSITIVE,
    )
    accepted(report)
    first = A**3 * (sp.cos(3 * t) - sp.cos(t)) / 32 - 3 * A**3 * t * sp.sin(t) / 8
    assert same(value(report, "Order 1 solution"), first)


def test_the_comparison_is_a_measurement_with_the_users_numbers() -> None:
    request: dict[str, Any] = {
        "action": "solve",
        "equations": [DUFFING],
        "order": 1,
        "conditions": FROM_REST,
        "assumptions": POSITIVE,
    }
    report = run(**request, compare={"parameters": {"A": 1, "lambda": 0.01}, "t_end": 5})
    accepted(report)
    measured = [r for r in report.rows if r.label.startswith("Largest difference")]
    assert (
        len(measured) == 2
    )  # at the user's value and at half of it: an error of order 2 falls fourfold
    big, small = (parse_latex(r.latex.split("=", 1)[1]) for r in measured)
    assert 3.6 < float(big / small) < 4.4
    missing = run(**request, compare={"parameters": {"lambda": 0.01}, "t_end": 5})
    assert missing.status is not Status.OK or not any(
        r.label.startswith("Largest difference") for r in missing.rows
    )
    assert "A" in missing.message + " ".join(missing.conditions)


# --- solve: the frequency is expanded too --------------------------------------------------------------
def test_duffing_frequency() -> None:
    report = run(
        action="solve",
        method="lindstedt",
        equations=[DUFFING],
        order=2,
        conditions=FROM_REST,
        assumptions=POSITIVE,
    )
    accepted(report)
    e = sp.Symbol("lambda")
    text = row(report, "Frequency").split("=", 1)[1].split("+ O")[0].split(r"+ \mathcal")[0]
    got = parse_latex(text)
    got = got.xreplace({s: sp.Symbol(s.name) for s in got.free_symbols})
    assert same(got, 1 + 3 * e * A**2 / 8 - 21 * e**2 * A**4 / 256)
    labels = [r.label for r in report.rows]
    assert any(label.startswith("Order 1 solvability") for label in labels)
    assert any(label.startswith("Order 2 solvability") for label in labels)
    assert same(value(report, "Order 1 solution"), A**3 * (sp.cos(3 * tau) - sp.cos(tau)) / 32)


def test_the_van_der_pol_limit_cycle() -> None:
    report = run(action="solve", method="lindstedt", equations=[VAN_DER_POL], order=2)
    accepted(report)
    assert same(value(report, "Order 0 solution"), 2 * sp.cos(tau))
    e = sp.Symbol("lambda")
    text = row(report, "Frequency").split("=", 1)[1].split("+ O")[0]
    got = parse_latex(text)
    got = got.xreplace({s: sp.Symbol(s.name) for s in got.free_symbols})
    assert same(got, 1 - e**2 / 16)


def test_a_damped_oscillator_has_no_periodic_motion() -> None:
    report = run(
        action="solve",
        method="lindstedt",
        equations=[r"\ddot{x} + 2 \lambda \dot{x} + x = 0"],
        order=1,
    )
    assert report.status is Status.UNSUPPORTED and "periodic" in report.message
    assert not any(r.label.startswith("Frequency") for r in report.rows)


@pytest.mark.parametrize("equation", [DUFFING, VAN_DER_POL])
def test_a_wrong_solvability_condition_is_rejected(equation: str) -> None:
    data = PerturbationSeriesInput(
        action="solve", method="lindstedt", equations=[equation], small_parameter="lambda", order=1
    )
    s = hierarchy_module.setup(data, budget_limits())
    p = lindstedt.solve(s, None, 1)
    assert lindstedt.check_conditions(s, p)
    for change in (sp.Integer(-1), 1 + sp.Rational(1, 10**6)):
        wrong = dataclasses.replace(p.conditions[0], expression=p.conditions[0].expression * change)
        assert not lindstedt.check_conditions(
            s, dataclasses.replace(p, conditions=[wrong, *p.conditions[1:]])
        )


# --- wrong twins of a solution -----------------------------------------------------------------------------
GOOD_1 = r"\frac{A^3}{32}(\cos(3t) - \cos(t)) - \frac{3 A^3}{8} t \sin(t)"


def duffing_check(*terms: str, **more: Any) -> FieldToolReport:
    return run(
        action="check",
        equations=[DUFFING],
        conditions=FROM_REST,
        assumptions=POSITIVE,
        proposed=list(terms),
        **more,
    )


def test_the_users_own_terms_pass() -> None:
    accepted(duffing_check(r"A \cos(t)"))
    accepted(duffing_check(r"x_0 = A \cos(t)", GOOD_1))


@pytest.mark.parametrize(
    "wrong",
    [
        GOOD_1.replace("- \\frac{3", "+ \\frac{3"),  # sign of the secular term
        r"\frac{A^3}{32}(\cos(3t) - \cos(t))",  # the secular term dropped
        GOOD_1.replace(r"\frac{3 A^3}{8}", r"\frac{3000003 A^3}{8000000}"),  # 1e-6
    ],
)
def test_a_wrong_first_order_is_named_and_the_right_one_is_not_given(wrong: str) -> None:
    report = duffing_check(r"A \cos(t)", wrong)
    assert any(not isinstance(c, str) and not c.passed for c in report.checks)
    shown = report.message + " ".join([*report.conditions, *(r.latex for r in report.rows)])
    assert "first order that fails is 1" in shown
    assert r"\frac{3 A^{3}" not in shown and "3 A^3}{8}" not in shown.replace(wrong, "")


def test_a_wrong_initial_condition_is_named() -> None:
    report = duffing_check(r"A \cos(t)", GOOD_1 + r" + A \cos(t)")
    assert any(not isinstance(c, str) and not c.passed for c in report.checks)
    assert "condition" in report.message


@pytest.mark.parametrize(
    ("first", "right"),
    [
        (r"\frac{3 A^2}{8}", True),
        (r"-\frac{3 A^2}{8}", False),
        (r"\frac{3 A^2}{4}", False),
        (r"\frac{3000003 A^2}{8000000}", False),
    ],
)
def test_the_users_own_frequency(first: str, right: bool) -> None:
    report = duffing_check(
        r"A \cos(\tau)",
        r"\frac{A^3}{32}(\cos(3\tau) - \cos(\tau))",
        method="lindstedt",
        frequencies=["1", first],
    )
    passed = all(not isinstance(c, str) and c.passed for c in report.checks)
    assert passed is right


X1 = r"\frac{A^3}{32}(\cos(3\tau) - \cos(\tau))"


@pytest.mark.parametrize(
    ("first", "secular"),
    [
        ("5", r"(5 A - \frac{3 A^3}{8}) \tau \sin(\tau)"),
        ("0", r"-\frac{3 A^3}{8} \tau \sin(\tau)"),
        # The right frequency times 1 + 1e-6, with the small secular term that solves the equation with it.
        (r"\frac{3000003 A^2}{8000000}", r"\frac{3 A^3}{8000000} \tau \sin(\tau)"),
    ],
)
def test_a_wrong_frequency_balanced_by_a_secular_term(first: str, secular: str) -> None:
    """Every order equation and condition holds; only the periodicity fails."""
    report = duffing_check(
        r"A \cos(\tau)", f"{X1} + {secular}", method="lindstedt", frequencies=["1", first]
    )
    failed = [c.name for c in report.checks if not isinstance(c, str) and not c.passed]
    assert len(failed) == 1 and "periodic" in failed[0]
    assert "a secular term remains" in report.message
    shown = report.model_dump_json().replace(first.replace("\\", "\\\\"), "")
    assert "3 A^{2}" not in shown


@pytest.mark.parametrize("right", [True, False])
def test_the_strained_time_may_keep_the_zeroth_frequency(right: bool) -> None:
    """tau = t (1 + eps w1): the period of cos(k tau) is 2 pi / k."""
    x1 = r"\frac{A^3}{32 k^2}(\cos(3 k\tau) - \cos(k\tau))"
    report = run(
        action="check",
        method="lindstedt",
        equations=[r"\ddot{x} + k^2 x + \lambda x^3 = 0"],
        conditions=FROM_REST,
        assumptions={"A": ["positive"], "k": ["positive"]},
        proposed=[r"A \cos(k\tau)", x1 if right else x1 + r" - \frac{3 A^3}{8k} \tau \sin(k\tau)"],
        frequencies=["1", r"\frac{3 A^2}{8 k^2}" if right else "0"],
    )
    assert all(not isinstance(c, str) and c.passed for c in report.checks) is right


def test_a_constant_named_like_a_term_keeps_its_own_name() -> None:
    report = run(
        action="solve",
        equations=[r"\ddot{y} = -g - k \dot{y}"],
        small_parameter="k",
        conditions=["y(0) = y_0", r"\dot{y}(0) = v_0"],
        order=1,
    )
    accepted(report)
    g, y0, v0 = sp.symbols("g y_0 v_0")
    assert same(value(report, "Order 0 solution"), y0 + v0 * t - g * t**2 / 2)
    assert same(value(report, "Order 1 solution"), -v0 * t**2 / 2 + g * t**3 / 6)
    text = " ".join([report.message, *(r.latex for r in report.rows)])
    assert "y^{(0)}" in text and "y_{0}(t)" not in text and "y_{1}" not in text


def test_a_driven_duffing_oscillator_without_conditions() -> None:
    report = run(
        action="solve",
        equations=[r"\ddot{x} + \omega_0^2 x + \lambda x^3 = F \cos(\omega t)"],
        assumptions={"omega": ["positive"], "omega_0": ["positive"]},
        order=1,
    )
    accepted(report)
    F, w, w0, c1, c2 = sp.symbols("F omega omega_0 C_1 C_2")
    driven = F / (w0**2 - w**2)
    want = driven * sp.cos(w * t) + (c1 - driven) * sp.cos(w0 * t) + c2 * sp.sin(w0 * t) / w0
    assert same(value(report, "Order 0 solution"), want)
    text = report.model_dump_json()
    assert "minerva" not in text


def test_a_wrong_start_of_a_driven_motion_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    original = run_module._named_gaps

    def near(*args: Any) -> list[sp.Expr]:
        out = original(*args)
        written = args[-1]
        for name in written:
            written[name] = written[name] * (1 + sp.Rational(1, 10**6))
        return out

    monkeypatch.setattr(run_module, "_named_gaps", near)
    report = run(
        action="solve",
        equations=[r"\ddot{x} + 4 x + \lambda x^3 = F \cos(t)"],
        order=1,
    )
    assert report.status is Status.NOT_VERIFIED
    assert not any("solution" in r.label for r in report.rows)


def test_running_out_of_time_says_what_is_cheaper() -> None:
    def words(**request: Any) -> str:
        base = dict(action="solve", equations=[DUFFING], small_parameter="lambda")
        return run_module._cheaper(PerturbationSeriesInput(**(base | request)))

    assert "lower order" not in words(order=1) and "none were given" in words(order=1)
    assert "lower order" in words(order=2, conditions=FROM_REST)


# --- refusals -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("small", [None, "mu"])
def test_the_small_parameter_is_the_users(small: str | None) -> None:
    report = run(action="equations", equations=[DUFFING], order=1, small_parameter=small)
    assert report.status is Status.PARSE_ERROR and not report.rows
    assert report.diagnostic is not None and report.diagnostic.field == "small_parameter"


def test_the_order_is_the_users() -> None:
    report = run(action="solve", equations=[DUFFING])
    assert report.status is Status.PARSE_ERROR and not report.rows
    assert report.diagnostic is not None and report.diagnostic.field == "order"


@pytest.mark.parametrize(
    ("equation", "words"),
    [
        (r"\lambda \ddot{x} + \dot{x} + x = 0", "singular"),
        (r"\ddot{x} + \sqrt{\lambda} \dot{x} + x = 0", "Taylor"),
        (r"\ddot{x} + \lambda \lvert \dot{x} \rvert \dot{x} + x = 0", "Taylor"),
    ],
)
def test_what_has_no_power_series_is_refused(equation: str, words: str) -> None:
    report = run(action="solve", equations=[equation], order=1)
    assert report.status is Status.UNSUPPORTED and words in report.message
    assert not any("solution" in r.label for r in report.rows)


def test_an_oscillation_about_a_shifted_centre_says_how_to_shift() -> None:
    report = run(
        action="solve",
        method="lindstedt",
        equations=[r"\ddot{u} + u = k + \lambda u^2"],
        order=1,
    )
    assert report.status is Status.UNSUPPORTED
    assert "Shift the unknown" in report.message and "k + v" in report.message


def test_an_incomplete_set_of_conditions_is_refused() -> None:
    report = run(action="solve", equations=[DUFFING], order=1, conditions=["x(0) = A"])
    assert report.status is Status.PARSE_ERROR


def test_the_schema_has_no_default_for_what_the_user_chooses() -> None:
    schema = PerturbationSeriesInput.model_json_schema()["properties"]
    assert schema["small_parameter"]["default"] is None and schema["order"]["default"] is None
    with pytest.raises(ValidationError):
        PerturbationSeriesInput(action="solve", equations=[DUFFING], order=7)
