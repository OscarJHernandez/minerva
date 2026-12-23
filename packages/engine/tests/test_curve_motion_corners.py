"""Curves with corners, pieces, cusps, vertical starts and whole arches; references derived here, g = 1.

- corners: energy gives the speed, so a path of straight parts is timed part by part with
  `s = v0 t + a t^2 / 2`; a corner keeps the speed (the premise the result must state);
- a whole cycloid arch: 2 pi sqrt(a / g); its arc length 8 a; the astroid's length 6 a;
- a quarter circle from the horizontal: K(sin^2 45 degrees) sqrt(R / g), the pendulum's quarter period;
- y = -x^(1/3): the time integral with x = z^6, which removes the singular start by hand.
"""

import mpmath
import pytest
from minerva_engine import CurveMotionInput, CurveSpec, Status
from minerva_engine import curve_motion as module
from minerva_engine.testing import budget_limits

L = budget_limits()
FALL = dict(coordinates=["x", "y"], potential="g*y", values={"g": 1}, start="0", end="1")
CYCLOID = {"x": "t-sin(t)", "y": "cos(t)"}
CORNER = {"x": "Piecewise((0, s <= 1), (s - 1, True))", "y": "Piecewise((-s, s <= 1), (-1, True))"}


def run(action, curve=None, **kw):  # type: ignore[no-untyped-def]
    kw = {"format": "text", **FALL, **kw}
    return module.curve_motion(CurveMotionInput(action=action, curve=curve, **kw), L)


def close(result, expected):  # type: ignore[no-untyped-def]
    assert result.status is Status.OK, (result.reason, result.message)
    return abs(mpmath.mpf(result.times[0].value) / expected - 1) < 1e-9


ROOT2 = mpmath.sqrt(2)


@pytest.mark.parametrize(
    ("curve", "kw", "expected"),
    [
        (CORNER, {"end": "2"}, ROOT2 + 1 / ROOT2),
        ({"x": "Max(0, s-1)", "y": "-Min(s, 1)"}, {"end": "2"}, ROOT2 + 1 / ROOT2),
        ({"y": "abs(x) - 1"}, {"start": "-1"}, mpmath.mpf(4)),  # 2 down, 2 up, at rest at both ends
        (CYCLOID, {"parameter": "t", "end": "2*pi"}, 2 * mpmath.pi),
        (CYCLOID, {"parameter": "t", "end": "pi"}, mpmath.pi),
        ({"y": "-sqrt(1-(x-1)^2)"}, {}, mpmath.ellipk(mpmath.mpf(1) / 2)),
        (
            {"y": "-x^(1/3)"},
            {},
            mpmath.quad(
                lambda z: mpmath.sqrt((z**8 + mpmath.mpf(1) / 9) / 2) * 6 * z**5 / z**5, [0, 1]
            ),
        ),
    ],
)
def test_times_with_corners_and_singular_ends(curve, kw, expected):  # type: ignore[no-untyped-def]
    assert close(run("time", curve, **kw), expected)


def test_the_premise_at_a_corner_is_stated():
    r = run("time", CORNER, end="2")
    assert any("the speed is kept through the corner" in c for c in r.conditions)
    assert not any("corner" in c for c in run("time", {"y": "-x"}).conditions)


def test_the_cycloid_takes_the_same_time_from_every_start():
    r = run("isochrony", CYCLOID, parameter="t", end="pi", starts=["0", "1/2", "1", "2", "3"])
    assert r.status is Status.OK
    assert all(abs(mpmath.mpf(t.value) / mpmath.pi - 1) < 1e-9 for t in r.times)


def test_corners_and_curves_are_ranked_together():
    curves = [
        CurveSpec(label="corner", parameter="s", curve=CORNER, start="0", end="2"),
        CurveSpec(label="line", curve={"y": "-x"}, start="0", end="1"),
        CurveSpec(label="root", curve={"y": "-sqrt(x)"}, start="0", end="1"),
    ]
    r = run("compare", curves=curves, start=None, end=None)
    assert r.status is Status.OK
    times = {t.label: mpmath.mpf(t.value) for t in r.times}
    assert times["root"] < times["line"] < times["corner"]
    assert abs(times["line"] - 2) < 1e-9


@pytest.mark.parametrize(
    ("curve", "kw", "expected"),
    [
        ({"x": "cos(t)^3", "y": "sin(t)^3"}, {"parameter": "t", "end": "2*pi"}, 6),
        (CYCLOID, {"parameter": "t", "end": "2*pi"}, 8),
        ({"y": "sqrt(1-x^2)"}, {"start": "-1"}, mpmath.pi),
        ({"y": "abs(x-1/3)"}, {"end": "3/2"}, 1.5 * ROOT2),
    ],
)
def test_arc_lengths(curve, kw, expected):  # type: ignore[no-untyped-def]
    r = run("arc_length", curve, **kw)
    assert r.status is Status.OK, r.message
    assert abs(mpmath.mpf(r.length) / expected - 1) < 1e-9


def test_latex_cases_are_read_in_a_curve():
    curve = {"y": r"\begin{cases} -x & x < 1/2 \\ -\frac{1}{2} & \text{otherwise} \end{cases}"}
    r = run("time", curve, format="latex")
    # down L = 1/sqrt 2 at a = 1/sqrt 2, then speed 1 along 1/2
    assert close(r, mpmath.sqrt(2) + mpmath.mpf(1) / 2)


@pytest.mark.parametrize(
    ("action", "curve", "kw", "reason", "word"),
    [
        ("time", {"y": "Piecewise((-x, x<1/2), (-2*x, True))"}, {}, "path_not_continuous", "1/2"),
        ("time", {"y": "Piecewise((-x, x<1/2), (-x, x>3/4))"}, {}, "path_not_defined", "x ="),
        ("arc_length", {"y": "log(x)"}, {}, "length_infinite", "infinite"),
        ("time", {"y": "-x^2"}, {}, "start_is_equilibrium", ""),
        ("time", {"y": "-x^3"}, {}, "start_is_equilibrium", ""),
        # the mass climbs to a hill top at its own starting height
        ("time", {"y": "-(x*(1-x))^2 - x*(1-x)^2"}, {}, "time_diverges", ""),
    ],
)
def test_refusals_name_the_reason(action, curve, kw, reason, word):  # type: ignore[no-untyped-def]
    r = run(action, curve, **kw)
    assert r.status is not Status.OK
    assert r.reason == reason, r.message
    assert word in r.message
    assert not r.times and r.length is None


@pytest.mark.parametrize("factor", ["1.000001", "0.999999"])
def test_a_quadrature_off_by_one_in_a_million_is_not_shown(monkeypatch, factor):  # type: ignore[no-untyped-def]
    real = module._quadrature

    def wrong(*args):  # type: ignore[no-untyped-def]
        value, error = real(*args)
        return value * mpmath.mpf(factor), error

    monkeypatch.setattr(module, "_quadrature", wrong)
    for r in (
        run("time", CORNER, end="2"),
        run("time", CYCLOID, parameter="t", end="2*pi"),
        run("arc_length", {"y": "abs(x-1/3)"}),
    ):
        assert r.status is Status.NOT_VERIFIED
        assert not r.times and r.length is None


# --- features narrower than the first panels -----------------------------------------------------
BUMP = "exp(-((x-0.317)*10000)^2)"  # width 1e-4: the length is 3 less the parts of slope below 1


def bump_length():  # type: ignore[no-untyped-def]
    """The length of BUMP with x = 0.317 + z/10^4, broken where the slope changes."""
    slope = lambda z: -2 * z * 10**4 * mpmath.exp(-z * z)  # noqa: E731
    cuts = [-3170, -40, -8, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 8, 40, 6830]
    return mpmath.quad(lambda z: mpmath.sqrt(1 + slope(z) ** 2), cuts, maxdegree=9) / 10**4


def test_the_length_of_a_narrow_bump(monkeypatch):  # type: ignore[no-untyped-def]
    r = run("arc_length", {"y": BUMP})
    assert r.status is Status.OK and abs(mpmath.mpf(r.length) / bump_length() - 1) < 1e-9
    monkeypatch.setattr(
        module, "panels", lambda *a, **k: []
    )  # wrong twin: the bump is not looked for
    missed = run("arc_length", {"y": BUMP})
    assert missed.length is None or abs(mpmath.mpf(missed.length) / bump_length() - 1) > 1e-3


def test_a_narrow_barrier_above_the_start_is_found():
    r = run("time", {"y": f"-x + 0.5*{BUMP}"})
    assert (r.status, r.reason) == (Status.CONDITIONS_NOT_SATISFIED, "energy_not_sufficient")


@pytest.mark.parametrize(
    ("expr", "kw", "slope"),
    [
        ("x^3", {}, lambda x: 3 * x**2),
        ("x^4", {}, lambda x: 4 * x**3),
        ("x^(5/2)", {}, lambda x: 5 * x**1.5 / 2),
        ("1/x", {"start": "1", "end": "2"}, lambda x: -1 / x**2),
    ],
)
def test_lengths_whose_closed_form_does_not_evaluate(expr, kw, slope):  # type: ignore[no-untyped-def]
    lo, hi = mpmath.mpf(kw.get("start", "0")), mpmath.mpf(kw.get("end", "1"))
    expected = mpmath.quad(lambda x: mpmath.sqrt(1 + slope(x) ** 2), [lo, hi])
    r = run("arc_length", {"y": expr}, **kw)
    assert r.status is Status.OK and abs(mpmath.mpf(r.length) / expected - 1) < 1e-9


@pytest.mark.parametrize("n", [5, 8, 20])
def test_lengths_from_a_steep_vertical_start(n):  # type: ignore[no-untyped-def]
    """y = x^(1/n) has the length of its inverse x = y^n."""
    expected = mpmath.quad(lambda y: mpmath.sqrt(1 + (n * y ** (n - 1)) ** 2), [0, 0.5, 1])
    r = run("arc_length", {"y": f"x^(1/{n})"})
    assert r.status is Status.OK and abs(mpmath.mpf(r.length) / expected - 1) < 1e-9


@pytest.mark.parametrize(
    ("curve", "kw", "words"),
    [
        ({"y": "-floor(x)-x"}, {"end": "2"}, "jumps at"),
        ({"y": "-1/(x-1/2)"}, {}, "no finite value there, as at a pole"),
    ],
)
def test_jumps_and_poles_are_named(curve, kw, words):  # type: ignore[no-untyped-def]
    r = run("time", curve, **kw)
    assert r.reason == "path_not_continuous" and words in r.message


def test_a_level_start_that_can_also_stay_at_rest_is_said_to():
    r = run("time", {"y": "-x^(3/2)"})
    assert r.status is not Status.OK and "unique" in r.message


def test_compare_names_the_candidate_that_was_refused():
    line = CurveSpec(label="line", curve={"y": "-x"}, start="0", end="1")
    for expr, reason in (("1/(x-1/2)", None), ("-x)", "unreadable_input")):
        bad = CurveSpec(label="second", curve={"y": expr}, start="0", end="1")
        r = run("compare", curves=[line, bad])
        assert r.status is not Status.OK and "'second'" in r.message
        assert reason is None or r.reason == reason
