"""The action along plugged-in paths: corners, pieces, singular ends, oscillation, divergence.

Every reference is a hand calculation or an mpmath special function; none uses the module under test.
"""

from __future__ import annotations

from typing import Any

import mpmath as mp
import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine import nonsmooth as ns
from minerva_engine.testing import budget_limits
from minerva_engine.variational import VariationInput, pathvalue, variation

KINETIC = "x_dot**2/2"
OSCILLATOR = "x_dot**2/2 - x**2/2"
FALL_TIME = "sqrt((1 + y_dot**2)/(-2*g*y))"  # g = 1 below
G = {"g": "1"}


def run(integrand: str, *paths: dict[str, str], **kw: Any) -> Any:
    data = {
        "format": "text",
        "functions": list(paths[0]),
        "lower": "0",
        "upper": "1",
        "paths": [{"analytic": p} for p in paths],
        **kw,
    }
    return variation(
        VariationInput(action="evaluate", integrand=integrand, **data), budget_limits()
    )


def damped() -> Any:
    """int_0^10 (x'^2 - x^2)/2 for x = sin(40 t) e^-t, from the primitive of e^(-2t) times cos/sin(80 t)."""
    # x' = e^-t (40 cos - sin): (x'^2 - x^2)/2 = e^-2t (400 + 400 cos 80t - 20 sin 80t)
    z = mp.mpc(-2, 80)
    e = (mp.exp(10 * z) - 1) / z  # int e^(zt) = C + i S
    return 400 * (1 - mp.exp(-20)) / 2 + 400 * e.real - 20 * e.imag


CASES: list[tuple[str, str, dict[str, str], dict[str, Any], Any]] = [
    ("free particle", KINETIC, {"x": "3*t"}, {}, mp.mpf(9) / 2),
    # S = (x_b^2 + x_a^2) cos T / (2 sin T) - x_a x_b / sin T, with x = cos t on [0, 2]
    (
        "oscillator",
        OSCILLATOR,
        {"x": "cos(t)"},
        {"upper": "2"},
        ((1 + mp.cos(2) ** 2) * mp.cos(2) - 2 * mp.cos(2)) / (2 * mp.sin(2)),
    ),
    ("corner", OSCILLATOR, {"x": "abs(t-1/3)"}, {}, mp.mpf(4) / 9),
    ("min", OSCILLATOR, {"x": "Min(t, 1/2)"}, {}, mp.mpf(1) / 6),
    ("pieces", KINETIC, {"x": "Piecewise((t, t<1/4), (1/2-t, t<1/2), (0, True))"}, {}, 0.25),
    ("t^(3/4)", KINETIC, {"x": "t**(3/4)"}, {}, mp.mpf(9) / 16),
    ("line fall", FALL_TIME, {"y": "-x"}, {"variable": "x", "values": G}, mp.mpf(2)),
    ("quarter circle", "sqrt(1+y_dot**2)", {"y": "sqrt(1-x**2)"}, {"variable": "x"}, mp.pi / 2),
    (
        "quarter circle fall",
        FALL_TIME,
        {"y": "-sqrt(1-(x-1)**2)"},
        {"variable": "x", "values": G},
        mp.ellipk(0.5),
    ),
    (
        "cycloid fall",
        "sqrt((x_dot**2 + y_dot**2)/(-2*g*y))",
        {"x": "s - sin(s)", "y": "cos(s) - 1"},
        {"variable": "s", "upper": "2*pi", "values": G},
        2 * mp.pi,
    ),
    (
        "ellipse",
        "sqrt(x_dot**2+y_dot**2)",
        {"x": "2*cos(t)", "y": "sin(t)"},
        {"upper": "2*pi"},
        8 * mp.ellipe(mp.mpf(3) / 4),
    ),
    (
        "helix",
        "(x_dot**2+y_dot**2+z_dot**2)/2 - z",
        {"x": "cos(t)", "y": "sin(t)", "z": "t"},
        {"upper": "2*pi"},
        2 * mp.pi - 2 * mp.pi**2,
    ),
    ("oscillating", OSCILLATOR, {"x": "sin(40*t)*exp(-t)"}, {"upper": "10"}, damped()),
    (
        "own parameter",
        KINETIC,
        {"x": "A*sin(pi*t)"},
        {"values": {"A": "3"}},
        9 * mp.pi**2 / 4,
    ),
    (
        "inner singular point",
        "1/sqrt(x)",
        {"x": "abs(t-1/3)"},
        {},
        2 * (mp.sqrt(mp.mpf(1) / 3) + mp.sqrt(mp.mpf(2) / 3)),
    ),
    ("second derivative", "x_ddot", {"x": "abs(t-1/2)**(3/2)"}, {}, 3 * mp.sqrt(0.5)),
]


@pytest.mark.parametrize(("name", "integrand", "path", "kw", "expected"), CASES, ids=lambda v: None)
def test_actions_with_known_values(
    name: str, integrand: str, path: dict[str, str], kw: dict[str, Any], expected: Any
) -> None:
    r = run(integrand, path, **kw)
    assert r.status is Status.OK, (name, r.message)
    trial = r.evaluation.trials[0]
    assert abs(mp.mpf(trial.action) - expected) < 1e-9 * (1 + abs(expected)), (name, trial.action)
    assert trial.quadrature_error < 1e-8 * (1 + abs(expected))


def test_latex_cases() -> None:
    path = {"x": r"\begin{cases} t & t<\frac12 \\ 1-t & \text{otherwise}\end{cases}"}
    r = run(r"\frac{\dot{x}^2}{2}", path, format="latex")
    assert r.evaluation.trials[0].action == "0.5"
    assert any("x has a corner at t = 1/2" in n for n in r.evaluation.notes)


@pytest.mark.parametrize(
    ("integrand", "path", "words"),
    [
        (KINETIC, "sqrt(t)", "The action is infinite along this path: near t = 0"),
        ("-x_dot**2", "sqrt(t)", "minus infinite"),
        ("x**2", "1/(t-1/3)", "infinite along this path: near t = 0.3333"),
        ("x", "1/(t-1/3)", "both signs"),
        ("x**2/t", "1/log(t/3)", "could not be decided"),  # converges, but no power shows it
    ],
)
def test_divergence_is_said_only_with_evidence(integrand: str, path: str, words: str) -> None:
    r = run(integrand, {"x": path})
    assert r.status is Status.NOT_VERIFIED
    assert words in r.message
    assert r.evaluation is None


@pytest.mark.parametrize(
    ("integrand", "path", "status", "words"),
    [
        ("x_ddot**2", {"x": "abs(t-1/3)"}, "unsupported", "x' jumps at t = 1/3 (from -1.0 to 1.0)"),
        (KINETIC, {"x": "Piecewise((t, t<1/2), (2*t, True))"}, "unsupported", "x jumps at t = 1/2"),
        (KINETIC, {"x": "Piecewise((t, t<1/2), (t, t>3/4))"}, "unsupported", "no piece"),
        (KINETIC, {"x": "Piecewise((t, t<c), (c, True))"}, "conditions_not_satisfied", "for: c"),
        (KINETIC, {"x": "A*t"}, "conditions_not_satisfied", "for: A"),
        ("1/sqrt(-x)", {"x": "t"}, "unsupported", "not real along this path"),
        ("1/x", {"x": "0"}, "unsupported", "divides by zero"),
        ("(x_dot**2+y_dot**2)/2", {"x": "t", "y": "x**2"}, "parse_error", "written in t, not in x"),
    ],
)
def test_refusals(integrand: str, path: dict[str, str], status: str, words: str) -> None:
    r = run(integrand, path)
    assert r.status.value == status, r.message
    assert words in r.message


def test_an_incomplete_path_names_what_is_missing() -> None:
    r = run("(x_dot**2+y_dot**2)/2", {"x": "t"}, functions=["x", "y"])
    assert r.status is Status.PARSE_ERROR
    assert "does not give y" in r.message


def test_paths_side_by_side_and_an_infinite_one_left_out() -> None:
    ends = [
        {"function": "x", "end": e, "order": 0, "kind": "fixed", "value": v}
        for e, v in (("lower", "0"), ("upper", "1"))
    ]
    r = run(KINETIC, {"x": "t"}, {"x": "sqrt(t)"}, {"x": "t**(3/4)"}, {"x": "t/2"}, conditions=ends)
    assert [t.label for t in r.evaluation.trials] == ["path 1", "path 3", "path 4"]
    assert r.evaluation.ordering == ["path 4", "path 1", "path 3"]
    notes = " ".join(r.evaluation.notes)
    assert "path 2: The action is infinite" in notes
    assert "do not compare like with like" in notes
    assert "not claimed to be a minimum" in r.evaluation.statement


def test_a_path_without_a_value_does_not_hide_the_others() -> None:
    r = run("-sqrt(1-x_dot**2)", {"x": "t/2"}, {"x": "2*t"}, {"x": "0"})
    assert r.status is Status.OK
    assert [t.label for t in r.evaluation.trials] == ["path 1", "path 3"]
    assert float(r.evaluation.trials[0].action) == pytest.approx(-(3**0.5) / 2, abs=1e-12)
    assert r.message.startswith("Action evaluated for 2 of 3 paths")
    note = next(n for n in r.evaluation.notes if n.startswith("path 2: "))
    assert "not real along this path" in note and "not in the comparison" in note


def test_when_no_path_has_a_value_every_reason_is_said() -> None:
    r = run("-sqrt(1-x_dot**2)", {"x": "3*t"}, {"x": "2*t"})
    assert r.status is Status.UNSUPPORTED and r.evaluation is None
    assert "path 1: " in r.message and "path 2: " in r.message
    # one refused and one infinite: neither is a value
    r = run("1/x", {"x": "0"}, {"x": "t"})
    assert r.status is Status.NOT_VERIFIED and r.evaluation is None
    assert "path 1: " in r.message and "path 2: The action is infinite" in r.message


STEP = "Piecewise((-1, t<0), (1, True))"
PHASE = "p*q_dot - p**2/2"


def test_the_momentum_of_a_phase_space_action_may_jump() -> None:
    r = run(PHASE, {"q": "abs(t)", "p": STEP}, functions=["q", "p"], lower="-1")
    assert r.status is Status.OK, r.message
    assert float(r.evaluation.trials[0].action) == pytest.approx(1, abs=1e-12)
    assert any("p jumps at t = 0" in n for n in r.evaluation.notes)
    assert not any("p has a corner" in n for n in r.evaluation.notes)


@pytest.mark.parametrize(
    ("integrand", "path"),
    [
        (PHASE, {"q": STEP, "p": "1"}),  # the function that is differentiated
        (PHASE, {"q": "Piecewise((0, t<1/2), (1, True))", "p": STEP}),  # after a harmless jump of p
        ("-q*p_dot - p**2/2", {"q": "abs(t)", "p": STEP}),  # the same action by parts
    ],
)
def test_a_jump_of_a_differentiated_function_is_still_refused(
    integrand: str, path: dict[str, str]
) -> None:
    r = run(integrand, path, functions=["q", "p"], lower="-1")
    assert r.status is Status.UNSUPPORTED
    assert "jumps at t = " in r.message and "not continuous" in r.message


def test_scientific_notation_in_values_and_bounds() -> None:
    r = run(
        r"\frac{m}{2}\dot x^2", {"x": "2 t"}, values={"m": "1e-3"}, upper="1e-3", format="latex"
    )
    assert float(r.evaluation.trials[0].action) == pytest.approx(2e-6, rel=1e-9)


def test_a_path_key_is_the_name_the_integrand_reads() -> None:
    integrand = r"\frac{1}{2}(\dot r^2 + r^2\dot\varphi^2)"
    path = {"r": "2", r"\varphi": "3 t"}
    r = run(integrand, path, functions=["r", "phi"], format="latex")
    assert r.status is Status.OK, r.message
    assert float(r.evaluation.trials[0].action) == pytest.approx(18)
    twice = {"r": "2", r"\varphi": "3 t", "phi": "t"}
    with pytest.raises(ValueError, match="twice"):
        run(integrand, twice, functions=["r", "phi"], format="latex")


def test_an_infinite_slope_at_an_end_never_meets_a_condition_on_it() -> None:
    slope = {"function": "x", "end": "lower", "order": 1, "kind": "fixed", "value": "0"}
    r = run("x_ddot*0 + x_dot", {"x": "t**(1/3)"}, conditions=[slope])
    if r.status is Status.OK:
        assert all(not c.met for c in r.evaluation.trials[0].conditions)


# -- wrong twins ----------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["abs(t-1/3)", "t**(3/4)"])
def test_a_route_off_by_one_in_a_million_is_not_shown(monkeypatch: Any, path: str) -> None:
    real = pathvalue.adaptive_gauss

    def wrong(*args: Any, **kw: Any) -> Any:
        got = real(*args, **kw)
        return type(got)(got.value * (1 + mp.mpf("1e-6")), got.error)

    monkeypatch.setattr(pathvalue, "adaptive_gauss", wrong)
    r = run(KINETIC, {"x": path})
    assert r.status is Status.NOT_VERIFIED
    assert r.evaluation is None


def test_a_derivative_off_by_one_in_a_million_is_not_used(monkeypatch: Any) -> None:
    real = pathvalue._table

    def wrong(*args: Any) -> Any:
        table = real(*args)
        table[0][1] *= 1 + sp.Rational(1, 10**6)
        return table

    monkeypatch.setattr(pathvalue, "_table", wrong)
    r = run(KINETIC, {"x": "abs(t-1/3)"})
    assert r.status is Status.NOT_VERIFIED
    assert "derivative" in r.message


def test_a_missed_corner_is_caught(monkeypatch: Any) -> None:
    monkeypatch.setattr(ns, "corners", lambda expr, p: ([], []))
    r = run(KINETIC, {"x": "abs(t-1/3)"})
    assert r.status is Status.NOT_VERIFIED
    assert "smooth pieces" in r.message


# -- the reader is opt-in ---------------------------------------------------------------------------
@pytest.mark.parametrize("action", ["analyze", "first", "evaluate"])
def test_pieces_are_read_in_paths_only(action: str) -> None:
    data = VariationInput(
        action=action,  # type: ignore[arg-type]
        integrand="Piecewise((x_dot**2, x < 1), (0, True))",
        format="text",
        functions=["x"],
        lower="0",
        upper="1",
        paths=[{"analytic": {"x": "t"}}],  # type: ignore[list-item]
    )
    assert variation(data, budget_limits()).status in {Status.PARSE_ERROR, Status.UNSUPPORTED}


def test_other_tools_still_refuse_pieces() -> None:
    from minerva_engine.errors import MinervaMathError
    from minerva_engine.models import ExpressionInput
    from minerva_engine.ops import parse_expression

    for text, fmt in (
        ("Piecewise((x, x < 1), (1, True))", "text"),
        (r"\begin{cases} x & x<1 \\ 1 & \text{otherwise}\end{cases}", "latex"),
    ):
        with pytest.raises(MinervaMathError):
            parse_expression(ExpressionInput(input=text, format=fmt), budget_limits())


def test_break_points_of_nested_corners() -> None:
    t = sp.Symbol("t", real=True)
    expr = sp.Abs(sp.Abs(t) - 1) + sp.Max(t, sp.Rational(1, 2))
    pieces = ns.split([expr], t, sp.Integer(-2), sp.Integer(2))
    assert [float(p.lower) for p in pieces] == [-2, -1, 0, 0.5, 1]
    assert ns.agrees_with_original([expr], pieces, t)
    assert ns.jumps(pieces, t) is None
    wrong = [
        *pieces[:-1],
        ns.Piece(
            pieces[-1].lower, pieces[-1].upper, (pieces[-1].exprs[0] + sp.Rational(1, 10**6),)
        ),
    ]
    assert not ns.agrees_with_original([expr], wrong, t)
    assert ns.jumps(wrong, t) is not None


# --- features narrower than the first panels, and what cannot be resolved -----------------------
def narrow(width: str) -> dict[str, str]:
    return {"x": f"exp(-((t-0.317)*{width})**2)"}


@pytest.mark.parametrize("width", ["1000", "100000"])
def test_a_narrow_bump_is_found(width: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # int x'^2/2 of exp(-(w s)^2) over the line is w sqrt(pi/2)/2; the ends are far outside it
    expected = mp.mpf(width) * mp.sqrt(mp.pi / 2) / 2
    trial = run(KINETIC, narrow(width)).evaluation.trials[0]
    assert abs(mp.mpf(trial.action) / expected - 1) < 1e-8
    monkeypatch.setattr(pathvalue, "panels", lambda *a, **k: [])  # wrong twin: nothing looks for it
    evaluation = run(KINETIC, narrow(width)).evaluation
    missed = evaluation.trials[0].action if evaluation else None
    if width == "100000":
        assert missed is None or abs(mp.mpf(missed) / expected - 1) > 1e-3


def test_an_oscillation_too_fast_to_resolve_has_no_value() -> None:
    report = run(KINETIC, {"x": "sin(10**7*t)/10**7"})
    assert report.evaluation is None or report.evaluation.trials[0].action is None


def test_a_long_interval_keeps_the_decaying_start() -> None:
    trial = run("x**2", {"x": "exp(-t)"}, upper="100000").evaluation.trials[0]
    assert abs(float(trial.action) - 0.5) < 1e-10


def test_an_integrable_singular_point_of_the_path_is_not_a_jump() -> None:
    # int_0^1 |t - 1/3|^(-1/2) dt = 2 (sqrt(1/3) + sqrt(2/3))
    trial = run("x", {"x": "1/sqrt(abs(t-1/3))"}).evaluation.trials[0]
    assert abs(mp.mpf(trial.action) - 2 * (mp.sqrt(mp.mpf(1) / 3) + mp.sqrt(mp.mpf(2) / 3))) < 1e-8
    jump = run("x_dot**2", {"x": "Piecewise((0, t<1/3), (1, True))"})  # twin: a jump stays refused
    assert jump.evaluation is None or jump.evaluation.trials[0].action is None


@pytest.mark.parametrize("text", ["abs(t-1/3)", "Min(t,1/2)", "Piecewise((t,t<1),(1,True))"])
def test_text_functions_in_latex_are_read_as_text_and_never_a_product(text: str) -> None:
    report = run(r"\dot{x}^2", {"x": text}, format="latex")
    same = run("x_dot^2", {"x": text})
    assert report.evaluation.trials[0].action == same.evaluation.trials[0].action
    assert any("was read as plain text" in line for line in report.analysis.reading)
    report = run(r"\dot{x}^2", {"x": text + "\\cdot"}, format="latex")  # neither syntax
    assert report.status is Status.PARSE_ERROR and "in LaTeX" in report.message


@pytest.mark.parametrize(
    ("bounds", "words"),
    [
        ({"lower": None, "upper": None}, "give lower and upper"),
        ({"upper": None}, "give upper"),
        ({"upper": "oo"}, "infinite interval"),
        ({"upper": r"\infty", "format": "latex"}, "infinite interval"),
        ({"upper": "T"}, "needed for: T"),
    ],
)
def test_missing_and_infinite_bounds_say_what_to_give(bounds: dict[str, Any], words: str) -> None:
    integrand = r"\dot{x}^2" if bounds.get("format") == "latex" else KINETIC
    report = run(integrand, {"x": "t"}, **bounds)
    assert report.evaluation is None and words in report.message


@pytest.mark.parametrize("upper", ["1", "1.9", "2"])
def test_a_slope_that_cancels_two_singular_terms(upper: str) -> None:
    """The cycloid as x(y): its slope sqrt(y/(2 - y)) is a difference of terms singular at both ends."""
    path = {"x": "acos(1-y)-sqrt(2*y-y**2)"}
    r = run("sqrt((1+x_dot**2)/(2*g*y))", path, variable="y", upper=upper, values={"g": "9.81"})
    assert r.status is Status.OK, r.message
    expected = mp.acos(1 - mp.mpf(upper)) / mp.sqrt(mp.mpf("9.81"))
    assert abs(mp.mpf(r.evaluation.trials[0].action) - expected) < mp.mpf("1e-10")


def test_cancelling_never_hides_a_pole_inside() -> None:
    r = run("x_dot**2", {"x": "acos(1-y)-sqrt(2*y-y**2)+1/(y-1/3)"}, variable="y", upper="1")
    assert r.status is not Status.OK


def test_a_point_no_piece_covers_uses_the_limits_and_says_so() -> None:
    r = run("x_dot**2", {"x": "Piecewise((t, t < 1/2), (1 - t, t > 1/2))"})
    assert r.status is Status.OK, r.message
    assert abs(mp.mpf(r.evaluation.trials[0].action) - 1) < mp.mpf("1e-12")
    assert any("no piece covers" in n for n in [*r.evaluation.notes, *r.notes])
