"""The user's own path against the Euler-Lagrange equations (`first`, `first_integrals` with `paths`).

The curves are textbook ones (a cycloid through the origin, straight lines, cos 3t) with wrong twins, among them
errors of one in a million. The answers are known by hand; none is computed by the module under test.
"""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.notation.models import InputCode
from minerva_engine.testing import budget_limits
from minerva_engine.variational import VariationInput, along, variation
from minerva_engine.variational.firstvar import FirstVariationData, first_variation
from minerva_engine.variational.setup import read_problem
from minerva_engine.variational.verify import VariationForm, check_first_variation

GRAPH = r"\sqrt{\frac{1+\dot{x}^2}{2 g y}}"  # x(y), y measured downwards
PARAMETRIC = r"\sqrt{\frac{\dot{x}^2+\dot{y}^2}{2 g y}}"
LENGTH = r"\sqrt{1+\dot{y}^2}"
CORNER = r"\begin{cases} x & x<1/2 \\ 1-x & x>1/2\end{cases}"


def run(integrand: str, variable: str, *paths: dict[str, str], **kw: Any) -> Any:
    kw = {"action": "first_integrals", "lower": "0", "upper": "2", **kw}
    return variation(
        VariationInput(
            integrand=integrand,
            variable=variable,
            functions=list(paths[0]),
            paths=[{"analytic": p} for p in paths],
            **kw,
        ),
        budget_limits(),
    )


def verdicts(report: Any) -> list[str]:
    assert report.status is Status.OK, report.message
    return [p.verdict for p in report.along]


def test_the_cycloid_as_a_graph_and_its_wrong_twins() -> None:
    r = run(
        GRAPH, "y",
        {"x": r"\arccos(1-y)-\sqrt{2y-y^2}"},
        {"x": r"\arccos(1-y)-1.000001\sqrt{2y-y^2}"},
        {"x": "y"},
        values={"g": "9.81"},
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary", "not_stationary"]
    momentum = r.along[0].quantities[1]
    # p_x = sqrt(1/(2 g D)) with D = 2 the diameter of the rolling circle
    assert momentum.verdict == "constant" and momentum.largest.startswith("0.159637")
    assert r.along[1].quantities[1].verdict == "not_constant"
    # nothing gives the curve away, and nothing calls the path a minimum
    text = " ".join([r.message, *r.notes])
    assert "cycloid" not in text and "it does not say minimum" in text


def test_a_parametric_path_and_an_energy_that_says_nothing() -> None:
    r = run(
        PARAMETRIC, "t",
        {"x": r"R(t-\sin t)", "y": r"R(1-\cos t)"},
        {"x": "t", "y": "t"},
        {"x": r"t-\sin t", "y": r"1.000001(1-\cos t)"},
        upper=r"\pi", values={"g": "9.81", "R": "0.3"},
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary", "not_stationary"]
    assert [i.name_latex for i in r.first_integrals] and all(
        i.kind != "beltrami" for i in r.first_integrals
    )
    assert any("identically zero for every path" in n for n in r.notes)


@pytest.mark.parametrize(
    ("path", "verdict", "words"),
    [
        ("2x+1", "stationary", ""),
        (r"\begin{cases} x & x<1/2 \\ x & x>1/2\end{cases}", "stationary", ""),
        ("|x-1/2|", "not_stationary", "corner x = 1/2"),
        (CORNER, "not_stationary", "corner x = 1/2"),
        (r"\begin{cases} x & x<1/2 \\ x+1 & x>1/2\end{cases}", "undecided", "jumps"),
        (r"x+10^{-6}x^2", "not_stationary", ""),
        ("1/(x-1/2)", "undecided", ""),
    ],
)
def test_straight_lines_corners_and_jumps(path: str, verdict: str, words: str) -> None:
    r = run(LENGTH, "x", {"y": path}, upper="1")
    assert verdicts(r) == [verdict], r.along
    assert words in r.along[0].reason


def test_a_rounded_number_is_undecided_and_never_stationary() -> None:
    r = run(
        r"\dot{x}^2-9x^2", "t",
        {"x": r"\cos(3t)"}, {"x": r"\cos(w t)"}, {"x": r"\cos(3.0000000000001t)"}, {"x": r"\cos(3.000001t)"},
        values={"w": "3"},
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "stationary", "undecided", "not_stationary"]
    assert "rounded numbers" in r.along[2].reason
    assert all(q.symbolic_zero for q in r.along[0].quantities)


def test_first_takes_paths_of_a_higher_order_integrand() -> None:
    r = run(r"\ddot{y}^2", "x", {"y": "x^3"}, {"y": "x^4"}, {"y": "|x-1|^3"}, action="first")
    assert verdicts(r) == ["stationary", "not_stationary", "not_stationary"]


def test_missing_numbers_and_conditions_are_said() -> None:
    r = run(r"f(y)\dot{x}^2", "y", {"x": "y"}, given_functions=[{"name": "f", "args": ["y"]}])
    assert r.status is Status.OK and r.along is None
    assert any("not tested" in n and "a definition of f(y)" in n for n in r.notes)
    end = {"function": "x", "order": 0, "end": "upper", "kind": "fixed", "value": "1"}
    r = run(r"\dot{x}^2", "t", {"x": "t"}, {"x": "t/2"}, conditions=[end])
    assert [any("does not meet" in n for n in p.notes) for p in r.along] == [True, False]


CYCLOID = r"\arccos(1-y)-\sqrt{2y-y^2}"
OPEN = {"lower": None, "upper": None}


@pytest.mark.parametrize("action", ["first", "first_integrals"])
def test_without_an_interval_the_equations_are_judged_on_the_paths_own_domain(action: str) -> None:
    r = run(
        GRAPH, "y", {"x": CYCLOID}, {"x": CYCLOID.replace(r"-\sqrt", r"-1.000001\sqrt")}, {"x": "y"},
        action=action, values={"g": "9.81"}, **OPEN,
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary", "not_stationary"]
    assert all(q.symbolic_zero for q in r.along[0].quantities)
    text = " ".join(r.notes)
    assert "End conditions not checked, no interval given" in text
    assert "it does not say minimum" in text and "is a minimum" not in text
    assert any("52 sample points" in n for n in r.along[0].notes)


@pytest.mark.parametrize(
    "bounds", [OPEN, {"lower": "0", "upper": "1"}, {"lower": "0", "upper": None}]
)
def test_constants_without_a_number_are_generic_and_said(bounds: dict[str, Any]) -> None:
    catenary = r"y\sqrt{1+\dot{y}^2}"
    r = run(
        catenary, "x",
        {"y": r"c\cosh(x/c)"}, {"y": r"1.000001c\cosh(x/c)"}, {"y": r"c\cosh(x)"},
        **bounds,
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary", "not_stationary"]
    assert r.along[1].reason == "for generic values of c"
    assert any("c has no value" in n for n in r.along[0].notes)
    assert all(q.largest is None for p in r.along for q in p.quantities)
    assert any("H is constant" in n for n in r.notes)


def test_a_path_with_a_constant_named_like_a_default_end_and_a_partly_given_problem() -> None:
    oscillator = r"\frac{1}{2} m \dot{x}^2 - \frac{1}{2} k x^2"
    r = run(
        oscillator, "t", {"x": r"A \cos(3(t-a))"}, {"x": r"A \cos(w t)"},
        values={"m": "2", "k": "18"}, **OPEN,
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary"]
    end = {"function": "x", "order": 0, "end": "lower", "kind": "fixed", "value": "0"}
    r = run(oscillator, "t", {"x": r"A \cos(3t)"}, values={"m": "2", "k": "18"}, conditions=[end])
    assert verdicts(r) == ["stationary"]
    assert any("end conditions not checked" in n for n in r.along[0].notes)


def test_what_cannot_be_judged_without_numbers_gets_no_verdict() -> None:
    r = run(LENGTH, "x", {"y": "|x|"}, {"y": r"\sqrt{-1-x^2}"}, {"y": "2x"}, **OPEN)
    assert verdicts(r) == ["undecided", "undecided", "stationary"]
    assert "give the interval" in r.along[0].reason and "give the interval" in r.along[1].reason


def test_a_wrong_residual_gets_no_verdict_without_an_interval_either(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    honest = along._Path.judge

    def forged(
        self: Any, label: str, derived: FirstVariationData, integrals: Any, **kw: Any
    ) -> Any:
        extra = self.problem.jets.partial(self.problem.lagrangian, 0, 0) / 10**6
        wrong = type("Wrong", (), {"euler": [derived.euler[0] + extra], "pi": derived.pi})()
        return honest(self, label, wrong, integrals, **kw)

    monkeypatch.setattr(along._Path, "judge", forged)
    r = run(r"\dot{x}^2-9x^2", "t", {"x": r"A\cos(3t)"}, **OPEN)
    assert verdicts(r) == ["undecided"] and "do not agree" in r.along[0].reason


@pytest.mark.parametrize("bounds", [("0.1", "1.9"), ("0.1", "1.5"), ("0.01", "1.9")])
def test_an_interval_close_to_a_singular_point_is_resolved(bounds: tuple[str, str]) -> None:
    r = run(
        GRAPH, "y", {"x": CYCLOID}, {"x": "y"},
        action="first", lower=bounds[0], upper=bounds[1], values={"g": "9.81"},
    )  # fmt: skip
    assert verdicts(r) == ["stationary", "not_stationary"]
    assert r.first.checks.deciding == "passed"


def test_a_wrong_variation_is_failed_close_to_a_singular_point() -> None:
    data = VariationInput(
        action="first", integrand=GRAPH, variable="y", functions=["x"], lower="0.1", upper="1.9"
    )
    problem = read_problem(data, budget_limits())
    form = VariationForm.of(first_variation(problem))
    assert check_first_variation(problem, form).verdict == "passed"
    off = sp.Rational(1000001, 1000000)
    wrong = VariationForm(tuple(e * off for e in form.interior), form.boundary)
    assert check_first_variation(problem, wrong).verdict == "failed"
    wrong = VariationForm(form.interior, {k: c * off for k, c in form.boundary.items()})
    assert check_first_variation(problem, wrong).verdict == "failed"


FIXED = [
    {"function": "x", "order": 0, "end": "lower", "kind": "fixed", "value": "0"},
    {"function": "x", "order": 0, "end": "upper", "kind": "fixed", "value": "pi"},
]


def test_a_singular_end_where_the_path_is_fixed_has_no_boundary_term() -> None:
    wrong = {"x": r"\pi y/2"}
    r = run(
        GRAPH, "y", {"x": CYCLOID}, wrong, action="first", values={"g": "9.81"}, conditions=FIXED
    )
    assert verdicts(r) == ["stationary", "not_stationary"]
    lower, _ = r.first.boundary
    assert (lower.coefficient_latex, lower.effect) == (r"\text{not finite}", "removed_by_fixed")
    assert "infty" not in r.first.first_variation_latex and "y=2" in r.first.first_variation_latex
    assert any("vanish near that end" in n for n in r.notes)
    # the end that is singular must be the fixed one
    for conditions in ([], FIXED[1:], [{**FIXED[0], "kind": "free", "value": None}]):
        r = run(GRAPH, "y", {"x": CYCLOID}, action="first", conditions=conditions)
        assert r.status is Status.UNSUPPORTED and "not finite" in r.message


def test_a_path_written_as_text_is_read_as_text() -> None:
    text = "acos(1-y)-sqrt(2*y-y^2)"
    for action in ("first", "first_integrals"):
        r = run(
            GRAPH, "y", {"x": text}, {"x": text.replace("-sqrt", "-1.000001*sqrt")},
            action=action, lower="0.2", upper="1.8", values={"g": "9.81"},
        )  # fmt: skip
        assert verdicts(r) == ["stationary", "not_stationary"]
        assert any("was read as plain text" in line for line in r.analysis.reading)
    r = run(GRAPH, "y", {"x": "acos(1-y"}, lower="0.2", upper="1.8", values={"g": "9.81"})
    assert verdicts(r) == ["undecided"]  # neither syntax reads it


def test_a_value_for_e_is_refused_with_a_name_for_the_charge() -> None:
    r = run(r"\frac{m}{2}\dot{x}^2 - e x", "t", {"x": "t"}, values={"m": "1", "e": "2"})
    assert r.status is Status.PARSE_ERROR and "Euler's number" in r.message
    assert r.diagnostic.code is InputCode.RESERVED_NAME and r.diagnostic.suggestions == ["q_e"]
    r = run(r"\frac{m}{2}\dot{x}^2 - q_e x", "t", {"x": "-t^2"}, values={"m": "1", "q_e": "2"})
    assert verdicts(r) == ["stationary"]


def test_a_constraint_is_judged_for_the_multiplier_given() -> None:
    hanging = {
        "integral_constraints": [{"integrand": LENGTH, "multiplier": "lambda", "value": "2"}]
    }
    paths = ({"y": r"\cosh(x)+2"}, {"y": r"\cosh(x)"})
    r = run(r"y\sqrt{1+\dot{y}^2}", "x", *paths, upper="1", values={"lambda": "-2"}, **hanging)
    assert verdicts(r) == ["stationary", "not_stationary"]
    assert any("satisfies the constraint itself is not checked" in n for n in r.notes)
    r = run(r"y\sqrt{1+\dot{y}^2}", "x", *paths, upper="1", **hanging)
    assert r.along is None and any("lambda" in n for n in r.notes)


def test_a_wrong_residual_never_gets_a_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    """The derived expression off by one in a million of a term, or with a sign: the second leg objects."""
    honest = along._Path.judge

    def forged(factor: sp.Expr) -> Any:
        def judge(self: Any, label: str, derived: FirstVariationData, integrals: Any) -> Any:
            jets = self.problem.jets
            extra = (factor - 1) * jets.partial(self.problem.lagrangian, 0, 0)
            wrong = type("Wrong", (), {"euler": [derived.euler[0] + extra], "pi": derived.pi})()
            return honest(self, label, wrong, integrals)

        return judge

    for factor in (1 + sp.Rational(1, 10**6), sp.Integer(-1)):
        monkeypatch.setattr(along._Path, "judge", forged(factor))
        r = run(r"\dot{x}^2-9x^2", "t", {"x": r"\cos(3t)"}, {"x": "t"})
        assert verdicts(r) == ["undecided", "undecided"]
        assert "do not agree" in r.along[0].reason


def test_first_says_why_an_integrand_singular_at_a_bound_has_no_boundary_term() -> None:
    r = run(GRAPH, "y", {"x": "y"}, action="first", values={"g": "1"})
    assert r.status is Status.UNSUPPORTED and "not finite" in r.message
