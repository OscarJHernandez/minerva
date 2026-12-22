"""`check_trajectory`: the user's paths in the equations of motion. Expected values are worked out by hand."""

from __future__ import annotations

import math
import re
from typing import Any

import pytest
import sympy as sp
from minerva_engine import Engine
from minerva_engine.field_report import FieldToolReport
from minerva_engine.latexparse import parse_latex
from minerva_engine.models import Limits, Status
from minerva_engine.notation.models import InputCode
from minerva_engine.testing import budget_limits
from minerva_engine.trajectory import TrajectoryInput, check_trajectory
from minerva_engine.trajectory import action as action_module
from minerva_engine.trajectory import residuals as residuals_module
from minerva_engine.trajectory import run as run_module

OSC = r"\frac{1}{2} m \dot{x}^2 - \frac{1}{2} k x^2"
OSC_H = r"\frac{p^2}{2m} + \frac{1}{2} k x^2"
UNIT = "x_dot^2/2 - x^2/2"  # m = k = 1


def path(q: dict[str, str] | str, p: dict[str, str] | str | None = None, label: str = "") -> Any:
    q = {"x": q} if isinstance(q, str) else q
    p = {"p": p} if isinstance(p, str) else p or {}
    return {"label": label, "q": q, "p": p}


def check(*paths: Any, **system: Any) -> FieldToolReport:
    data = {"coordinates": ["x"], **system}
    return check_trajectory(TrajectoryInput(paths=list(paths), **data), budget_limits())


def row(report: FieldToolReport, label: str) -> Any:
    found = [r for r in report.rows if r.label == label]
    assert len(found) == 1, (label, [r.label for r in report.rows], report.message)
    return found[0]


def right_side(latex: str) -> sp.Expr:
    return parse_latex(latex.rsplit("=", 1)[1], {}, Limits())


def equal(latex: str, expected: str) -> bool:
    return sp.simplify(right_side(latex) - parse_latex(expected, {}, Limits())) == 0


def number(latex: str, name: str) -> float:
    match = re.search(
        re.escape(name) + r" (?:\\approx|=) (-?[\d.]+)(?: \\times 10\^\{(-?\d+)\})?", latex
    )
    assert match, latex
    return float(f"{match.group(1)}e{match.group(2) or 0}")


def el(name: str = "x", label: str = "The path") -> str:
    return f"{label}: the Euler-Lagrange equation of {name}"


def notes(report: FieldToolReport) -> str:
    return " ".join(report.conditions)


# --- the equations of motion ------------------------------------------------------------------------
def test_the_oscillator_with_any_frequency_leaves_a_remainder_and_its_condition() -> None:
    r = check(path(r"A \cos(\omega t)"), lagrangian=OSC)
    assert r.status is Status.OK and "does not solve the equations of motion" in r.message
    assert equal(row(r, el()).latex, r"A (k - m \omega^2) \cos(\omega t)")
    assert row(r, el()).condition == "not satisfied"
    condition = row(r, f"{el()} would hold if").latex.split("=")[0]
    k, m, w = sp.symbols("k m omega")
    found = parse_latex(condition, {}, Limits())
    assert sp.simplify(found / (k - m * w**2)).is_number


def test_the_oscillator_with_the_right_frequency_solves_it_and_keeps_its_energy() -> None:
    r = check(path(r"A \cos(\sqrt{k/m}\, t)"), lagrangian=OSC)
    assert r.message == "The path solves the equations of motion."
    assert row(r, el()).condition == "satisfied: exactly zero"
    energy = row(r, "The path: energy along it")
    assert energy.condition == "constant" and equal(energy.latex, r"\frac{k A^2}{2}")
    assert all(c.passed for c in r.checks) and "proved" not in str(r.model_dump())


@pytest.mark.parametrize("wrong", ["1.000001", "0.999999"])
def test_a_frequency_off_by_a_millionth_fails(wrong: str) -> None:
    good = check(path("cos(t)"), lagrangian=UNIT)
    assert good.message == "The path solves the equations of motion."
    r = check(path(f"cos({wrong}*t)"), lagrangian=UNIT)
    assert "is not satisfied" in r.message and row(r, el()).condition == "not satisfied"


def test_a_path_right_only_at_the_given_numbers_says_so() -> None:
    r = check(path(r"\cos(2t)"), lagrangian=OSC, values={"m": "1", "k": "4"})
    assert "at the given numbers (not for general parameters)" in r.message
    assert "at the given numbers" in row(r, el()).condition
    assert "constant at the given numbers" in row(r, "The path: energy along it").condition
    off = check(path(r"\cos(2t)"), lagrangian=OSC, values={"m": "1", "k": "4.000001"})
    assert "does not solve" in off.message


def test_small_angle_pendulum_fails_at_third_order_in_the_amplitude() -> None:
    r = check(
        path({r"\theta": r"A \cos(\sqrt{g/l}\, t)"}),
        lagrangian=r"\frac12 m l^2 \dot\theta^2 + m g l \cos\theta",
        coordinates=[r"\theta"],
    )
    assert "Euler-Lagrange equation of theta is not satisfied" in r.message
    left = right_side(row(r, el("theta")).latex)
    A = sp.Symbol("A")
    start = left.subs({sp.Symbol("t"): 0})
    series = sp.series(sp.simplify(start), A, 0, 5).removeO()
    g, length, m = sp.symbols("g l m")
    assert sp.simplify(series + m * g * length * A**3 / 6) == 0  # mgl (sin A - A)


ORBIT = {
    "lagrangian": r"\frac12 m(\dot r^2 + r^2 \dot\phi^2) + \frac{K}{r}",
    "coordinates": ["r", r"\phi"],
}


def test_a_circular_orbit_needs_the_right_rate() -> None:
    right = path({"r": "R", r"\phi": r"\sqrt{\frac{K}{m R^3}}\, t"}, label="right")
    free = path({"r": "R", r"\phi": r"\Omega t"}, label="free")
    r = check(right, free, assumptions={"R": ["positive"]}, **ORBIT)
    assert "right solves the equations of motion." in r.message
    assert row(r, "free: the Euler-Lagrange equation of phi").condition.startswith("satisfied")
    assert equal(row(r, el("r", "free")).latex, r"\frac{K}{R^2} - m R \Omega^2")
    assert equal(row(r, "right: energy along it").latex, r"-\frac{K}{2R}")
    assert "free: r is constant in t as written." in r.conditions


def test_a_charge_in_a_magnetic_field_turns_one_way_only() -> None:
    system = {
        "lagrangian": r"\frac12 m(\dot x^2+\dot y^2) + \frac{q B}{2}(x\dot y - y\dot x)",
        "coordinates": ["x", "y"],
    }
    turn = r"\frac{q B}{m} t"
    r = check(
        path({"x": rf"R\cos({turn})", "y": rf"-R\sin({turn})"}),
        path({"x": rf"R\cos({turn})", "y": rf"R\sin({turn})"}),
        **system,
    )
    assert "Path 1 solves the equations of motion. Path 2 does not" in r.message
    assert (
        equal(row(r, el("x", "Path 2")).latex, rf"-\frac{{2 B^2 q^2 R}}{{m}} \cos({turn})") is True
    )


def test_a_normal_mode_of_two_coupled_oscillators() -> None:
    L = "m*(x1_dot^2+x2_dot^2)/2 - k*(x1^2+x2^2)/2 - c*(x1-x2)^2/2"
    fast = "cos(sqrt((k+2*c)/m)*t)"
    r = check(
        path({"x1": f"A*{fast}", "x2": f"-A*{fast}"}),
        path({"x1": f"A*{fast}", "x2": f"A*{fast}"}),
        lagrangian=L,
        coordinates=["x1", "x2"],
    )
    assert "Path 1 solves" in r.message and "Path 2 does not solve" in r.message


def test_four_coordinates_fit_the_default_time() -> None:
    names = [f"x{i}" for i in range(1, 5)]
    H = "(p1^2+p2^2+p3^2+p4^2)/(2*m) + k*((x1-x2)^2+(x2-x3)^2+(x3-x4)^2+(x4-x1)^2)/2"
    q = {n: f"{'-' if i % 2 else ''}A*cos(sqrt(4*k/m)*t)" for i, n in enumerate(names)}
    r = check(path(q), hamiltonian=H, coordinates=names, momenta=["p1", "p2", "p3", "p4"])
    assert r.message == "The path solves the equations of motion."


def test_a_relativistic_free_particle() -> None:
    r = check(
        path("v t"),
        path(r"\frac12 a t^2"),
        lagrangian=r"-m c^2 \sqrt{1 - \frac{\dot x^2}{c^2}}",
    )
    assert "Path 1 solves" in r.message and "Path 2 does not solve" in r.message
    c, m, v = (sp.Rational(5), sp.Rational(2), sp.Rational(3))
    energy = right_side(row(r, "Path 1: energy along it").latex)
    at = {sp.Symbol("c"): c, sp.Symbol("m"): m, sp.Symbol("v"): v}
    assert energy.subs(at) == sp.Rational(125, 2)  # gamma m c^2 with gamma = 5/4


# --- Hamilton's equations ---------------------------------------------------------------------------
def test_momentum_that_forgets_the_mass_fails_both_equations() -> None:
    x = r"A \cos(\sqrt{k/m}\, t)"
    r = check(
        path(x, r"\dot x", "p = velocity"),
        path(x, r"m \dot x", "p = m v"),
        path(x, label="p left out"),
        hamiltonian=OSC_H,
        momenta=["p"],
    )
    assert "p = velocity does not solve" in r.message
    assert "x' = dH/dp is not satisfied, p' = -dH/dx is not satisfied" in r.message
    assert "p = m v solves" in r.message and "p left out solves" in r.message
    assert "solved from q' = dH/dp" in row(r, "p left out, as read").condition
    assert row(r, "p = m v, as read").condition is None
    assert equal(row(r, "p = m v: H along it").latex, r"\frac{k A^2}{2}")


def test_momentum_off_by_a_millionth_fails() -> None:
    r = check(
        path("cos(t)", "-sin(t)"),
        path("cos(t)", "-1.000001*sin(t)"),
        hamiltonian="p^2/2 + x^2/2",
        momenta=["p"],
    )
    assert "Path 1 solves" in r.message and "Path 2 does not solve" in r.message


def test_a_driven_oscillator_has_no_constant_hamiltonian() -> None:
    H = "p^2/(2*m) + m*w^2*x^2/2 - F*x*cos(v*t)"
    r = check(path("F*cos(v*t)/(m*(w^2-v^2))"), hamiltonian=H, momenta=["p"])
    assert r.message == "The path solves the equations of motion."
    assert row(r, "The path: H along it").condition == "changes with t"


def test_roots_that_need_positive_parameters_say_so() -> None:
    r = check(
        path("v t", r"\frac{m v}{\sqrt{1 - v^2/c^2}}"),
        path("v t", r"m v"),
        hamiltonian=r"\sqrt{p^2 c^2 + m^2 c^4}",
        momenta=["p"],
    )
    assert "Path 1 solves" in r.message and "Path 2 does not solve" in r.message
    assert "for positive c, m, v (not declared)" in row(r, "Path 1: x' = dH/dp").condition


# --- the action -------------------------------------------------------------------------------------
def test_free_fall_and_the_straight_line_between_the_same_ends() -> None:
    r = check(
        path({"y": r"h - \frac12 g t^2"}, label="fall"),
        path({"y": r"h - \frac12 g T t"}, label="line"),
        lagrangian=r"\frac12 m \dot y^2 - m g y",
        coordinates=["y"],
        lower="0",
        upper="T",
    )
    assert "fall solves" in r.message and "line does not solve" in r.message
    assert equal(row(r, "fall: action").latex, r"\frac{m g^2 T^3}{3} - m g h T")
    line = row(r, "Comparison: line").latex
    assert equal(line, r"\frac{m g^2 T^3}{24}") and r"\Delta S" in line
    assert "need not be its smallest value" in notes(r) and "minimum" not in notes(r)


def test_the_phase_space_action_is_that_of_the_lagrangian() -> None:
    ends = {"lower": "0", "upper": "1", "values": {"m": "2", "k": "8", "A": "1"}}
    x = r"A \cos(\sqrt{k/m}\, t)"
    of_h = check(path(x, r"m \dot x"), hamiltonian=OSC_H, momenta=["p"], **ends)
    of_l = check(path(x), lagrangian=OSC, **ends)
    label = "The path: action at the given numbers"
    a, b = (number(row(r, label).latex, r",dt") for r in (of_h, of_l))
    assert a == pytest.approx(b, abs=1e-13) and a == pytest.approx(-math.sin(4), abs=1e-13)


def test_the_phase_space_action_with_a_momentum_that_jumps() -> None:
    step = r"\begin{cases} -1 & t<0 \\ 1 & t\ge 0 \end{cases}"
    r = check(path("|t|", step), hamiltonian=r"\frac{p^2}{2}", momenta=["p"], lower="-1", upper="1")
    latex = row(r, "The path: action at the given numbers").latex
    assert number(latex, r",dt") == pytest.approx(1, abs=1e-12)
    assert "the momentum of x jumps" in r.message  # an action, and still no motion
    late = r"\begin{cases} 0 & t<1 \\ 2 & t\ge 1 \end{cases}"
    r = check(path("0", late), hamiltonian=r"\frac{p^2}{2}", momenta=["p"], lower="0", upper="2")
    latex = row(r, "The path: action at the given numbers").latex
    assert number(latex, r",dt") == pytest.approx(-2, abs=1e-12)


def test_past_the_conjugate_time_another_path_has_less_action_than_the_motion() -> None:
    # x = 0 solves x'' = -x; sin(pi t/4) has the same ends and S = (pi^2 - 16)/16 < 0 (T = 4 > pi)
    r = check(
        path("0", label="rest"),
        path("sin(pi*t/4)", label="bump"),
        lagrangian=UNIT,
        lower="0",
        upper="4",
        reference=True,
    )
    assert "rest solves" in r.message and "bump does not solve" in r.message
    bump = number(row(r, "Comparison: bump").latex, r"\Delta S")
    assert bump == pytest.approx((math.pi**2 - 16) / 16, abs=1e-12)
    assert "conjugate point near t = 3.14159" in notes(r)
    assert "nearby paths with the same ends have a smaller one" in notes(r)
    # before the conjugate time the same comparison goes the other way
    early = check(
        path("0", label="rest"),
        path("sin(pi*t/3)", label="bump"),
        lagrangian=UNIT,
        lower="0",
        upper="3",
        reference=True,
    )
    assert number(row(early, "Comparison: bump").latex, r"\Delta S") > 0
    assert "conjugate" not in notes(early)


def test_conjugate_ends_have_no_one_motion_to_compare_with() -> None:
    r = check(path("sin(t)"), path("0"), lagrangian=UNIT, lower="0", upper=r"\pi", reference=True)
    assert "Path 1 solves" in r.message and "Path 2 solves" in r.message
    assert "the ends are conjugate points" in notes(r)
    assert not [x for x in r.rows if "numerically" in x.label]
    assert r"\Delta S \approx 0" in row(r, "Comparison: Path 2").latex


def test_paths_with_different_ends_are_not_compared() -> None:
    r = check(path("t"), path("2*t"), lagrangian="x_dot^2/2", lower="0", upper="1", reference=True)
    assert "do not share both ends" in notes(r)
    assert not [x for x in r.rows if r"\Delta S" in x.latex or "against it" in x.label]


def test_a_path_with_a_corner_is_checked_piece_by_piece() -> None:
    r = check(
        path("Piecewise((t, t < 1), (1, True))", label="bent"),
        path("t/2", label="straight"),
        lagrangian="x_dot^2/2",
        lower="0",
        upper="2",
    )
    assert "bent does not solve" in r.message and "jumps from 1.0 to 0.0" in r.message
    assert row(r, "bent, t from 0 to 1: the Euler-Lagrange equation of x").condition.startswith(
        "satisfied"
    )
    assert number(row(r, "Comparison: bent").latex, "S") == pytest.approx(0.5)
    assert number(row(r, "Comparison: bent").latex, r"\Delta S") == pytest.approx(0.25)


def test_a_path_with_a_corner_and_no_numbers_asks_for_them() -> None:
    r = check(path("a|t-1|"), lagrangian=UNIT, lower="0", upper="2")
    assert r.status is not Status.OK and "a" in notes(r) and "piece by piece" in notes(r)


def test_a_jump_is_not_a_motion_and_a_singular_end_has_no_action() -> None:
    jump = check(path("Piecewise((t, t < 1), (5, True))"), lagrangian=UNIT, lower="0", upper="2")
    assert "x is not continuous at t = 1" in jump.message
    assert "no action is shown" in notes(jump) and not jump.checks
    end = check(path("1/t"), lagrangian="x_dot^2/2 - x^4/4", lower="0", upper="1")
    assert "The action is infinite" in notes(end) and not [
        x for x in end.rows if ": action" in x.label
    ]


def test_the_action_names_the_numbers_it_needs() -> None:
    r = check(path("exp(-b*t^2)"), lagrangian=OSC, lower="0", upper="1", reference=True)
    assert "needs a number for b, k, m" in notes(r)


# --- a motion found numerically ---------------------------------------------------------------------
def test_the_reference_motion_is_found_from_a_path_that_fails() -> None:
    r = check(path("t*sin(1)", label="line"), lagrangian=UNIT, lower="0", upper="1", reference=True)
    assert "line does not solve" in r.message
    exact = math.sin(2) / 4  # the action of sin t
    assert number(
        row(r, "Motion found numerically: action").latex, r"S_{\mathrm{num}}"
    ) == pytest.approx(exact, abs=1e-9)
    gap = number(row(r, "line against it").latex, r"\max|x - x_{\mathrm{num}}|")
    assert gap == pytest.approx(
        math.sin(math.acos(math.sin(1))) - math.acos(math.sin(1)) * math.sin(1), abs=1e-3
    )
    assert "there may be others between the same ends" in notes(r)
    assert not [x for x in r.rows if r"\sin{\left(t \right)}" in x.latex]  # never written out


def test_the_reference_is_only_made_when_asked() -> None:
    r = check(path("t"), lagrangian=UNIT, lower="0", upper="1")
    assert not [x for x in r.rows if "numerically" in x.label]


# --- refusals ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("system", "paths", "code", "words"),
    [
        ({}, [path("t")], InputCode.MISSING_ARGUMENT, "either its lagrangian or its hamiltonian"),
        (
            {"lagrangian": OSC, "hamiltonian": OSC_H},
            [path("t")],
            InputCode.INPUT_NOT_ACCEPTED,
            "once",
        ),
        ({"hamiltonian": OSC_H}, [path("t")], InputCode.MISSING_ARGUMENT, "H contains p"),
        (
            {"lagrangian": OSC, "coordinates": ["x"], "time": "x"},
            [path("t")],
            InputCode.TIME_SYMBOL_IS_COORDINATE,
            "time symbol",
        ),
        (
            {"lagrangian": "x_dot^2+y_dot^2", "coordinates": ["x", "y"]},
            [path("t")],
            InputCode.MISSING_ARGUMENT,
            "does not say what y does",
        ),
        (
            {"lagrangian": "x_dot^2+y_dot^2", "coordinates": ["x", "y"]},
            [path({"x": "t", "y": "x^2"})],
            InputCode.INPUT_NOT_ACCEPTED,
            "itself unknown along the path",
        ),
        ({"lagrangian": OSC}, [path("t", "m")], InputCode.INPUT_NOT_ACCEPTED, "gives momenta"),
        (
            {"lagrangian": OSC},
            [path({"x": "t", "z": "t"})],
            InputCode.INPUT_NOT_ACCEPTED,
            "z is not one",
        ),
        (
            {"lagrangian": OSC, "lower": "0"},
            [path("t")],
            InputCode.MISSING_ARGUMENT,
            "both ends",
        ),
        (
            {"lagrangian": OSC, "lower": "0", "upper": r"\infty"},
            [path("t")],
            InputCode.INPUT_NOT_ACCEPTED,
            "finite",
        ),
        (
            {"lagrangian": OSC, "lower": "1", "upper": "0"},
            [path("t")],
            InputCode.INPUT_NOT_ACCEPTED,
            "smaller than",
        ),
        (
            {"lagrangian": OSC, "values": {"m": "-1"}, "assumptions": {"m": ["positive"]}},
            [path("t")],
            InputCode.INPUT_NOT_ACCEPTED,
            "contradicts",
        ),
        (
            {"lagrangian": OSC, "values": {"w": "1"}},
            [path("t")],
            InputCode.INPUT_NOT_ACCEPTED,
            "neither the system nor a path",
        ),
        (
            {"hamiltonian": "p*x", "momenta": ["p"]},
            [path("exp(t)")],
            InputCode.MISSING_ARGUMENT,
            "do not fix them",
        ),
    ],
)
def test_refusals_are_typed_and_say_what_to_send(
    system: dict[str, Any], paths: list[Any], code: InputCode, words: str
) -> None:
    r = check(*paths, **system)
    assert r.status in (Status.PARSE_ERROR, Status.UNSUPPORTED) and not r.rows
    assert words in r.message
    assert r.diagnostic is not None and r.diagnostic.code is code and r.diagnostic.recoverable


def test_a_function_label_on_the_left_is_read_and_bare_pi_is_the_constant() -> None:
    a = check(path("x(t) = cos(t)"), lagrangian=UNIT, lower="0", upper="pi/2")
    assert a.message == "The path solves the equations of motion."
    assert r"\frac{\pi}{2}" in row(a, "The path: ends").latex


# --- wrong twins: the second route must refuse --------------------------------------------------------
def _nothing_shown(r: FieldToolReport) -> None:
    assert r.status is Status.NOT_VERIFIED and not r.rows
    assert "did not agree, so nothing is shown" in r.message


@pytest.mark.parametrize("factor", [-1, 1 + sp.Rational(1, 10**6)])
def test_a_wrong_equation_is_caught(monkeypatch: pytest.MonkeyPatch, factor: Any) -> None:
    right = residuals_module.equations

    def wrong(s: Any, p: Any) -> Any:
        out = right(s, p)
        out[0].terms[0] *= factor
        out[0].residual = sp.Add(*out[0].terms)
        return out

    monkeypatch.setattr(run_module, "equations", wrong)
    _nothing_shown(check(path(r"A \cos(\omega t)"), lagrangian=OSC))
    _nothing_shown(check(path(r"A \cos(\omega t)", "p_0"), hamiltonian=OSC_H, momenta=["p"]))


def test_a_wrong_energy_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    right = residuals_module.energy
    monkeypatch.setattr(
        run_module, "energy", lambda s, p: right(s, p) * (1 + sp.Rational(1, 10**6))
    )
    _nothing_shown(check(path(r"A \cos(\omega t)"), lagrangian=OSC))


def test_a_solution_is_not_claimed_when_the_equation_drops_a_term(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    right = residuals_module.equations

    def without_force(s: Any, p: Any) -> Any:
        out = right(s, p)
        out[0].terms = [e for e in out[0].terms if not e.has(sp.Symbol("k"))]
        out[0].residual = sp.Add(*out[0].terms)
        return out

    monkeypatch.setattr(run_module, "equations", without_force)
    _nothing_shown(check(path("x_0 + v t"), lagrangian=OSC))  # "solves" m x'' = 0


def test_a_wrong_closed_action_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    right = action_module.definite_value

    def wrong(*args: Any, **kwargs: Any) -> Any:
        value, rest = right(*args, **kwargs)
        return value * (1 + sp.Rational(1, 10**6)), rest

    monkeypatch.setattr(action_module, "definite_value", wrong)
    r = check(path("cos(t)"), lagrangian=UNIT, lower="0", upper="1")
    assert not [x for x in r.rows if x.label == "The path: action"]
    assert number(row(r, "The path: action at the given numbers").latex, ",dt") == pytest.approx(
        -math.sin(2) / 4
    )


def test_the_service_runs_it_in_the_sandbox() -> None:
    request = TrajectoryInput(lagrangian=UNIT, coordinates=["x"], paths=[path("cos(t)")])
    r = Engine(budget_limits()).check_trajectory(request)
    assert r.status is Status.OK and "solves the equations" in r.message


# --- the user's numbers, and any units ----------------------------------------------------------------
FORCED = r"\frac{1}{2} m \dot{x}^2 + F x"
FREE = r"\frac{1}{2} m \dot{x}^2"


@pytest.mark.parametrize("ends", [{}, {"lower": "0", "upper": "1"}])
def test_a_given_number_comes_before_the_assumption_that_it_is_positive(ends: Any) -> None:
    root = path(r"\frac{\sqrt{F^2}}{2 m} t^2")  # the motion for F > 0 only
    down = check(root, lagrangian=FORCED, values={"F": "-1", "m": "1"}, **ends)
    assert "does not solve" in down.message
    up = check(root, lagrangian=FORCED, values={"F": "1", "m": "1"}, **ends)
    assert up.message == "The path solves the equations of motion for positive F."
    unknown = check(root, lagrangian=FORCED, **ends)
    assert unknown.message.startswith("The path solves the equations of motion for positive F")


def test_an_amplitude_without_a_number_stays_general() -> None:
    given = {"lagrangian": OSC, "values": {"m": "1", "k": "4"}}
    r = check(path(r"A \cos(2 t)"), **given)
    assert "solves the equations of motion at the given numbers" in r.message
    assert "does not solve" in check(path(r"A \cos(2.000001 t)"), **given).message


def test_a_corner_is_no_motion_however_light_the_particle() -> None:
    ends = {"lower": "-1", "upper": "1", "values": {"m": "9.11e-31"}}
    r = check(path("|t|"), lagrangian=FREE, **ends)
    assert "the momentum of x jumps" in r.message and "does not solve" in r.message
    energy = row(r, "The path, t from 0 to 1: energy along it").latex
    assert number(energy, "E") == pytest.approx(4.555e-31, rel=1e-12)
    whole = row(r, "The path: action at the given numbers").latex.rsplit(r"\,dt", 1)[1]
    assert number(whole, "") == pytest.approx(9.11e-31, rel=1e-9)
    # The same motion in two pieces has no jump of momentum, at any size.
    same = r"\begin{cases} v t & t < 0 \\ v t & t \ge 0 \end{cases}"
    ends["values"] = {"m": "9.11e-31", "v": "1e-9"}
    assert "solves the equations" in check(path(same), lagrangian=FREE, **ends).message


def test_a_corner_at_a_short_time_is_placed_in_the_users_own_time() -> None:
    r = check(
        path(r"\min(v t, v T/2)"),
        lagrangian=FREE,
        lower="0",
        upper="T",
        values={"m": "9.11e-31", "v": "2.2e6", "T": "1e-16"},
    )
    assert "does not solve" in r.message
    assert "x has a corner at t = 5.0000000e-17" in notes(r)
    whole = row(r, "The path: action at the given numbers").latex.rsplit(r"\,dt", 1)[1]
    assert number(whole, "") == pytest.approx(9.11e-31 * 2.2e6**2 / 2 * 5e-17, rel=1e-9)


@pytest.mark.parametrize(("m", "k", "size", "T"), [(1, 1, 1, 1), (1e-27, 1.0, 1e-10, 3e-14)])
def test_the_reference_is_compared_at_the_size_of_the_paths(
    m: float, k: float, size: float, T: float
) -> None:
    w = math.sqrt(k / m)
    r = check(
        path(r"\frac{X t}{T}", label="line"),
        path(r"X \frac{\sin(\sqrt{k/m}\, t)}{\sin(\sqrt{k/m}\, T)}", label="motion"),
        lagrangian=OSC,
        lower="0",
        upper="T",
        values={"m": repr(m), "k": repr(k), "X": repr(size), "T": repr(T)},
        reference=True,
    )
    exact = m * w * size**2 / math.tan(w * T) / 2
    found = number(row(r, "Motion found numerically: action").latex, r"S_{\mathrm{num}}")
    assert found == pytest.approx(exact, rel=1e-6)
    line, motion = (row(r, f"{x} against it").latex for x in ("line", "motion"))
    gap = max(
        abs(size * math.sin(w * T * u / 200) / math.sin(w * T) - size * u / 200) for u in range(200)
    )
    assert number(line, r"x_{\mathrm{num}}|") == pytest.approx(gap, rel=0.02)
    more = m * size**2 / T / 2 - k * size**2 * T / 6 - exact
    assert number(line, r"S_{\mathrm{num}}") == pytest.approx(more, rel=0.02)
    assert "< 10^{" in motion and motion.endswith(r"\approx 0")


PENDULUM_2 = (
    "(l1**2*a_dot**2*(m1+m2) + m2*l2**2*b_dot**2)/2 + m2*l1*l2*a_dot*b_dot*cos(a-b)"
    " + (m1+m2)*g*l1*cos(a) + m2*g*l2*cos(b)"
)


def test_a_double_pendulum_is_decided_past_samples_too_large_to_compare() -> None:
    r = check(
        path({"a": "c*cos(w*t)", "b": "sqrt(2)*c*cos(w*t)"}),
        lagrangian=PENDULUM_2,
        coordinates=["a", "b"],
    )
    assert r.status is Status.OK and "does not solve" in r.message


def test_a_wrong_double_pendulum_equation_is_still_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    right = run_module.equations

    def wrong(*args: Any) -> Any:
        eqs = right(*args)
        eqs[0].residual *= 1 + sp.Rational(1, 10**12)
        return eqs

    monkeypatch.setattr(run_module, "equations", wrong)
    r = check(
        path({"a": "c*cos(w*t)", "b": "sqrt(2)*c*cos(w*t)"}),
        lagrangian=PENDULUM_2,
        coordinates=["a", "b"],
    )
    assert r.status is Status.NOT_VERIFIED and not r.rows


def test_what_only_makes_sense_for_the_numbers_is_checked_there() -> None:
    system = {"hamiltonian": "c |p|", "momenta": ["p"], "values": {"c": "1", "p_0": "-2"}}
    r = check(path("c t", "p_0"), **system)
    assert r.status is Status.OK and "x' = dH/dp is not satisfied" in r.message
    good = check(path("-c t", "p_0"), **system)
    assert "solves the equations of motion at the given numbers" in good.message


# --- spellings of a function of time --------------------------------------------------------------------
def test_a_coordinate_written_as_a_function_of_the_time_is_that_coordinate() -> None:
    q = {r"\theta(t)": r"\theta(t) = \Omega t", r"r\left(t\right)": "R"}
    r = check(
        path(q),
        lagrangian=r"\frac{m}{2}(\dot{r}(t)^2 + r(t)^2 \dot\theta(t)^2)",
        coordinates=["r", r"\theta"],
    )
    assert "equation of r is not satisfied" in r.message and "of theta is" not in r.message
    assert r"\dot{r}(t), r(t), \dot\theta(t) in the Lagrangian" in notes(r)
    h = check(
        path({"x(t)": r"A \cos(t)"}, {"p(t)": r"-A \sin(t)"}),
        hamiltonian="(p(t)^2 + x(t)^2)/2",
        momenta=["p"],
    )
    assert "solves the equations of motion" in h.message


@pytest.mark.parametrize("term", ["x(s)", "f(t)", r"A_\theta(t)"])
def test_another_function_is_not_taken_for_the_coordinate(term: str) -> None:
    r = check(
        path({"x": "t", r"\theta": "t"}),
        lagrangian=rf"\frac12 \dot{{x}}^2 + \frac12 \dot\theta^2 + {term}",
        coordinates=["x", r"\theta"],
    )
    assert r.status is Status.PARSE_ERROR


def test_one_coordinate_given_twice_is_refused() -> None:
    r = check(path({"x": "t", "x(t)": "2 t"}), lagrangian=OSC)
    assert r.status is Status.PARSE_ERROR and "twice" in r.message


@pytest.mark.parametrize(
    ("velocity", "code", "meant"),
    [
        (r"\left(\frac{dx}{dt}\right)^2", InputCode.DERIVATIVE_NOTATION_NOT_READ, r"\dot{x}"),
        ("x'^2", InputCode.PRIME_NOTATION, r"\dot{x}"),
        (r"x \frac{d^2x}{dt^2}", InputCode.DERIVATIVE_NOTATION_NOT_READ, r"\ddot{x}"),
    ],
)
def test_other_spellings_of_a_velocity_say_which_one_is_read(
    velocity: str, code: InputCode, meant: str
) -> None:
    r = check(path("t"), lagrangian=rf"\frac{{m}}{{2}} {velocity} - \frac{{k}}{{2}} x^2")
    assert r.status is Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.code is code and r.diagnostic.suggestions == [meant]
    assert r.diagnostic.recoverable


def test_a_bare_i_in_an_exponent_is_asked_about() -> None:
    system = {"lagrangian": r"\frac{m}{2}(\dot x^2-\omega^2x^2)"}
    r = check(path(r"A e^{i\omega t}"), **system)
    assert r.status is Status.PARSE_ERROR and r.diagnostic is not None
    assert r.diagnostic.suggestions == [r"\mathrm{i}"]
    good = check(path(r"A e^{\mathrm{i}\omega t}"), **system)
    assert "solves the equations of motion" in good.message
    declared = check(path(r"A e^{i\omega t}"), assumptions={"i": ["real"]}, **system)
    assert "does not solve" in declared.message
    assert check(path(r"i t"), lagrangian=FREE).status is Status.OK


# --- several solutions for p, and a charge called e -----------------------------------------------
QUARTIC = {"hamiltonian": r"\frac{p^4}{4}", "momenta": ["p"]}


def test_the_one_real_momentum_is_used_and_said() -> None:
    r = check(path("t"), **QUARTIC)  # p^3 = 1 has one real root
    assert r.status is Status.OK and r.message == "The path solves the equations of motion."
    assert any("one is real, p = 1" in c for c in r.conditions)
    r = check(path("t^2"), lower="0", upper="1", **QUARTIC)  # p = (2t)^{1/3} is not constant
    assert r.status is Status.OK and "does not solve" in r.message
    r = check(path("v t"), hamiltonian=r"\frac{A p^4}{4}", momenta=["p"])
    assert r.status is Status.OK and "does not solve" not in r.message


@pytest.mark.parametrize(
    ("hamiltonian", "q"),
    [
        (r"\frac{p^4}{4}-\frac{p^2}{2}", "t/10"),  # three real roots
        (r"\frac{p^4}{4}-\frac{p^2}{2}", "t^2"),  # one or three, depending on the time
        (r"\frac{p^3}{3}", "t"),  # p = 1 and p = -1
        (r"\frac{p^4}{4}", "t^2"),  # the root changes its form at t = 0
    ],
)
def test_a_momentum_that_is_not_unique_is_still_asked_for(hamiltonian: str, q: str) -> None:
    r = check(path(q), hamiltonian=hamiltonian, momenta=["p"])
    assert r.status is Status.PARSE_ERROR and "give p" in r.message
    assert r.diagnostic is not None and r.diagnostic.symbols == ["p"]


def test_a_value_for_e_is_refused_with_a_name_for_the_charge() -> None:
    system = {"lagrangian": r"\frac{m}{2}\dot{x}^2 + e E_0 x", "values": {"m": "1", "e": "2"}}
    r = check(path("t"), **system)
    assert r.status is Status.PARSE_ERROR and "Euler's number" in r.message
    assert r.diagnostic is not None and r.diagnostic.code is InputCode.RESERVED_NAME
    assert r.diagnostic.suggestions == ["q_e"]
    r = check(path("e^{-t}"), lagrangian=r"\dot{x}^2+x^2", values={})  # e itself stays usable
    assert r.message == "The path solves the equations of motion."
