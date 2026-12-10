"""Lagrangian analysis: equations of motion and verified constants of motion on classic systems."""

import pytest
import sympy as sp
from minerva_engine import Engine, Limits, Status
from minerva_engine.lagrangian import analyze_lagrangian, derive
from minerva_engine.testing import budget_limits

L = budget_limits()


def analyze(lag: str, coords: list[str]):  # type: ignore[no-untyped-def]
    return analyze_lagrangian(lag, coords, "t", {}, L)


def kinds(report) -> list[str]:  # type: ignore[no-untyped-def]
    return [c.kind for c in report.conserved if c.verified]


def test_free_particle_momentum_and_energy() -> None:
    r = analyze(r"\frac12 m\dot{x}^2", ["x"])
    assert r.equations[0].latex == r"m \ddot{x} = 0"
    assert r.accelerations[0].latex == r"\ddot{x} = 0"
    assert kinds(r) == ["cyclic", "energy"]
    assert "lagrangian:cyclic" in r.features and "lagrangian:time-independent" in r.features


def test_harmonic_oscillator_has_energy_only() -> None:
    r = analyze(r"\frac12 m\dot{x}^2 - \frac12 k x^2", ["x"])
    assert r.accelerations[0].latex == r"\ddot{x} = - \frac{k x}{m}"
    assert kinds(r) == ["energy"]
    assert any("cyclic" in t for t in r.tested)
    assert r.conserved[0].verification and r.conserved[0].verification.passed


def test_kepler_in_polar_coordinates_finds_angular_momentum_and_energy() -> None:
    r = analyze(r"\frac12 m(\dot{r}^2 + r^2\dot{\theta}^2) + \frac{k}{r}", ["r", "theta"])
    assert kinds(r) == ["cyclic", "energy"]
    cyclic = r.conserved[0]
    assert cyclic.expression_latex == r"p_{\theta} = m r^{2} \dot{\theta}"
    assert r.accelerations[1].latex == r"\ddot{\theta} = - \frac{2 \dot{r} \dot{\theta}}{r}"
    assert any("rotations" in t for t in r.tested)  # polar coordinates are not Cartesian


def test_kepler_in_cartesian_coordinates_finds_angular_momentum_by_rotation() -> None:
    r = analyze(r"\frac12 m(\dot{x}^2 + \dot{y}^2) + \frac{k}{\sqrt{x^2+y^2}}", ["x", "y"])
    assert sorted(kinds(r)) == ["energy", "rotation"]
    rotation = next(c for c in r.conserved if c.kind == "rotation")
    assert rotation.expression_latex == r"Q = m \left(x \dot{y} - \dot{x} y\right)"
    assert rotation.verification and rotation.verification.symbolic_zero


def test_explicit_time_dependence_removes_energy() -> None:
    r = analyze(r"\frac12 m\dot{x}^2 - \frac12 k x^2 t", ["x"])
    assert r.time_dependent and kinds(r) == []
    assert any("energy function: not conserved" in t for t in r.tested)
    assert "lagrangian:no-symmetry-found" in r.features


def test_symmetry_breaking_potential_does_not_report_rotation() -> None:
    r = analyze(r"\frac12 m(\dot{x}^2 + \dot{y}^2) + x", ["x", "y"])
    assert "rotation" not in kinds(r)
    assert "cyclic" in kinds(r)  # y is cyclic
    assert "energy" in kinds(r)


def test_double_pendulum_has_energy_and_dotted_subscripts_parse() -> None:
    lag = (
        r"\frac12 (m_1+m_2) l_1^2\dot{\theta}_1^2 + \frac12 m_2 l_2^2\dot{\theta}_2^2 "
        r"+ m_2 l_1 l_2 \dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2) "
        r"+ (m_1+m_2) g l_1\cos\theta_1 + m_2 g l_2\cos\theta_2"
    )
    r = analyze(lag, ["theta_1", "theta_2"])
    assert r.status is Status.OK and len(r.equations) == 2 and len(r.accelerations) == 2
    assert kinds(r) == ["energy"]


def test_singular_mass_matrix_is_reported_not_guessed() -> None:
    r = analyze(r"\frac12(\dot{x}+\dot{y})^2 - x^2", ["x", "y"])
    assert r.status is Status.OK and r.accelerations == []
    assert any("singular" in n for n in r.notes)
    assert all(not c.verified for c in r.conserved)  # cannot verify without the accelerations


@pytest.mark.parametrize(
    ("lag", "coords", "status"),
    [
        (r"x y", ["x"], Status.UNSUPPORTED),  # no velocities
        (r"\ddot{x}^2", ["x"], Status.UNSUPPORTED),  # higher derivatives
        (r"\foo", ["x"], Status.PARSE_ERROR),
        (r"\frac12\dot{x}^2", [], Status.UNSUPPORTED),
        (r"\frac12\dot{x}^2", ["x", "x"], Status.PARSE_ERROR),
    ],
)
def test_unsupported_inputs_are_explicit(lag: str, coords: list[str], status: Status) -> None:
    assert analyze(lag, coords).status is status


def test_engine_runs_the_analysis_in_the_sandbox() -> None:
    engine = Engine(Limits(timeout_seconds=60))
    r = engine.analyze_lagrangian(r"\frac12 m\dot{x}^2 - \frac12 k x^2", ["x"])
    assert r.status is Status.OK and r.duration_ms >= 0 and kinds(r) == ["energy"]


def test_every_equation_is_confirmed_by_numerical_differentiation() -> None:
    r = analyze(r"\frac12 m(\dot{r}^2 + r^2\dot{\theta}^2) + \frac{k}{r}", ["r", "theta"])
    assert r.status is Status.OK and len(r.equations) == 2
    for e in r.equations:
        assert e.verification and e.verification.passed
        assert e.verification.numeric_points_checked >= 4
        assert e.verification.numeric_points_agreed == e.verification.numeric_points_checked


def test_a_wrong_equation_is_rejected_by_the_independent_check() -> None:
    from minerva_engine.lagrangian import check_equations, derive
    from minerva_engine.verify import euler_lagrange_check

    d = derive(r"\frac12 m\dot{x}^2 - \frac12 k x^2", ["x"], "t", {}, L)
    assert all(v.passed for v in check_equations(d))
    wrong = [d.euler[0] + d.q[0]]  # m x'' + k x + x = 0
    assert not euler_lagrange_check(d.lagrangian, d.q, d.qd, d.qdd, d.t, wrong)[0].passed
    sign = [d.euler[0].subs(d.qdd[0], -d.qdd[0])]
    assert not euler_lagrange_check(d.lagrangian, d.q, d.qd, d.qdd, d.t, sign)[0].passed


def test_time_dependent_lagrangian_check_covers_explicit_time() -> None:
    from minerva_engine.lagrangian import check_equations, derive

    d = derive(r"\frac12 m\dot{x}^2 - \frac12 k x^2 t", ["x"], "t", {}, L)
    assert all(v.passed for v in check_equations(d))


def test_unconfirmed_equations_are_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    from minerva_engine import lagrangian
    from minerva_engine.models import Verification

    monkeypatch.setattr(
        lagrangian, "check_equations", lambda d: [Verification(passed=False) for _ in d.q]
    )
    r = analyze(r"\frac12 m\dot{x}^2 - \frac12 k x^2", ["x"])
    assert r.status is Status.NOT_VERIFIED
    assert r.equations == [] and r.accelerations == [] and r.conserved == []


def test_derive_expr_takes_explicit_symbols_and_matches_the_latex_route() -> None:
    from minerva_engine.lagrangian import derive_expr

    # Free particle on the plane in polar coordinates: L = (rdot^2 + r^2 thetadot^2) / 2.
    r = sp.Symbol("r", positive=True)
    th = sp.Symbol("theta", real=True)
    rd, thd = sp.symbols("r_dot theta_dot", real=True)
    lam = sp.Symbol("lam", real=True)  # the curve parameter is not a coordinate
    L = (rd**2 + r**2 * thd**2) / 2
    d = derive_expr(L, ["r", "theta"], "lam", q=[r, th], qd=[rd, thd], t=lam)
    assert d.q == [r, th] and d.t == lam
    assert sp.simplify(d.solution[d.qdd[0]] - r * thd**2) == 0
    assert sp.simplify(d.solution[d.qdd[1]] + 2 * rd * thd / r) == 0
    via_latex = derive(
        r"\frac{1}{2}(\dot{r}^2 + r^2\dot{\theta}^2)", ["r", "theta"], "t", {}, budget_limits()
    )
    # Same formulas; the symbols differ only in their assumptions, so compare the printed form.
    assert [str(sp.simplify(via_latex.solution[a])) for a in via_latex.qdd] == [
        str(sp.simplify(d.solution[a])) for a in d.qdd
    ]


# --- plain-text input: velocities are written q_dot -------------------------------------------
def analyze_text(lag: str, coords: list[str]):  # type: ignore[no-untyped-def]
    return analyze_lagrangian(lag, coords, "t", {}, L, "text")


def _same_report(a, b) -> None:  # type: ignore[no-untyped-def]
    """Two reports agree in everything but the timing and how the input was read."""
    da, db = a.model_dump(mode="json"), b.model_dump(mode="json")
    for key in ("duration_ms", "stages", "reading"):
        da.pop(key, None)
        db.pop(key, None)
    assert da == db


@pytest.mark.parametrize(
    ("latex", "text", "coordinates"),
    [
        (
            r"\frac12 m(\dot{r}^2 + r^2\dot{\theta}^2) + \frac{k}{r}",
            "m*(r_dot^2 + r^2*theta_dot^2)/2 + k/r",
            ["r", "theta"],
        ),
        (
            r"\frac12 m(\dot{x}^2 + \dot{y}^2) + \frac{k}{\sqrt{x^2+y^2}}",
            "m*(x_dot**2 + y_dot**2)/2 + k/sqrt(x**2 + y**2)",
            ["x", "y"],
        ),
        (r"\frac12 m\dot{x}^2 - \frac12 k x^2 t", "m*x_dot^2/2 - k*x^2*t/2", ["x"]),
    ],
)
def test_text_and_latex_give_the_same_verified_report(
    latex: str, text: str, coordinates: list[str]
) -> None:
    from_text = analyze_text(text, coordinates)
    assert from_text.status is Status.OK
    _same_report(from_text, analyze(latex, coordinates))


def test_text_lagrangian_is_still_verified_through_the_sandbox() -> None:
    r = Engine().analyze_lagrangian(
        "m*(r_dot^2 + r^2*theta_dot^2)/2 + k/r", ["r", "theta"], format="text"
    )
    assert r.status is Status.OK and kinds(r) == ["cyclic", "energy"]
    assert r.conserved[0].expression_latex == r"p_{\theta} = m r^{2} \dot{\theta}"


def test_text_without_a_velocity_is_unsupported_and_names_both_spellings() -> None:
    r = analyze_text("k*x^2/2", ["x"])
    assert r.status is Status.UNSUPPORTED
    assert "q_dot in text" in (r.message or "")


def test_text_acceleration_is_refused_not_guessed() -> None:
    r = analyze_text("m*x_dot^2/2 + x_ddot*x", ["x"])
    assert r.status is Status.UNSUPPORTED
    assert r.equations == []


@pytest.mark.parametrize(
    "bad", ["m*x_dot^2/2 +", "m*x_dot^2/2 + __import__('os')", r"\frac12 x_dot^2"]
)
def test_bad_text_is_a_parse_error(bad: str) -> None:
    r = analyze_text(bad, ["x"])
    assert r.status in {Status.PARSE_ERROR, Status.UNSUPPORTED}
    assert r.equations == [] and r.conserved == []


def test_latex_stays_the_default_and_text_syntax_is_not_read_as_latex() -> None:
    # `m*x_dot^2/2` is not LaTeX (the star and the bare subscript word); the default must still be LaTeX.
    assert analyze("m*x_dot^2/2", ["x"]).status is not Status.OK


def test_the_note_names_the_capability_not_a_source_file() -> None:
    r = analyze(r"\frac12 m\dot{x}^2", ["x"])
    note = " ".join(r.notes)
    assert "constants of motion" in note and "invariants.py" not in note


@pytest.mark.parametrize("source", [r"L = \frac12 m\dot{x}^2", r"L = T = \frac12 m\dot{x}^2"])
def test_an_equation_is_refused_with_advice_not_misread(source: str) -> None:
    r = analyze(source, ["x"])
    assert r.status == Status.PARSE_ERROR
    assert "after the last" in r.message


def test_bracketed_kinetic_energy_reads_like_the_parenthesised_one() -> None:
    bracketed = r"\frac12 \left[ I_1 \dot{\theta}^2 + I_2 \dot{\phi}^2 \sin^2\theta \right]"
    plain = bracketed.replace(r"\left[", r"\left(").replace(r"\right]", r"\right)")
    assert (
        derive(bracketed, ["theta", "phi"], "t", {}, L).lagrangian
        == derive(plain, ["theta", "phi"], "t", {}, L).lagrangian
    )


def test_the_spherical_pendulum_reports_where_the_accelerations_are_undefined() -> None:
    report = analyze_text(
        "1/2*m*R^2*(theta_dot^2 + sin(theta)^2*phi_dot^2) - m*g*R*cos(theta)", ["theta", "phi"]
    )
    assert report.status.value == "ok"
    assert report.restrictions_complete
    joined = " ".join(report.restrictions_latex)
    assert "\\sin" in joined and "\\theta" in joined and "m \\neq 0" in joined
    assert set(report.stages) == {"parse", "derive", "solve", "check", "conserved"}
    assert all(v >= 0 for v in report.stages.values())


def test_a_lagrangian_with_a_constant_mass_matrix_has_no_restrictions() -> None:
    report = analyze_text("x_dot^2/2 - x^2/2", ["x"])
    assert report.restrictions_latex == []


def test_unknown_potential_call_does_not_become_a_constant_product() -> None:
    kinetic = r"\frac{1}{2}m(\dot{x}^2+\dot{y}^2+\dot{z}^2)"
    report = analyze_lagrangian(
        kinetic + "- V(r)", ["x", "y", "z"], "t", {"V": ["real"], "m": ["positive"]}, L
    )
    assert report.status is Status.PARSE_ERROR
    assert report.diagnostic and report.diagnostic.code.value == "ambiguous_notation"
    assert report.diagnostic.field == "lagrangian"
    assert report.diagnostic.symbols == ["V"]
    assert report.equations == report.conserved == []

    product = analyze(kinetic + r"- V\cdot(r)", ["x", "y", "z"])
    assert product.status is Status.OK
    assert product.equations[0].latex == r"m \ddot{x} = 0"

    radial = analyze(kinetic + r"- \frac{k}{2}(x^2+y^2+z^2)", ["x", "y", "z"])
    assert radial.status is Status.OK
    assert radial.equations[0].latex == r"k x + m \ddot{x} = 0"
    rotation = next(c for c in radial.conserved if c.kind == "rotation")
    assert rotation.expression_latex == r"Q = m \left(x \dot{y} - \dot{x} y\right)"
    assert rotation.verification and rotation.verification.symbolic_zero


def test_incomplete_potential_argument_is_a_parse_error() -> None:
    report = analyze(r"\dot{x}^2-V(x_", ["x"])
    assert report.status is Status.PARSE_ERROR
    assert report.equations == []
