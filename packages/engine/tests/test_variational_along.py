"""The user's own path against the Euler-Lagrange equations (`first`, `first_integrals` with `paths`).

The curves are textbook ones (a cycloid through the origin, straight lines, cos 3t) with wrong twins, among them
errors of one in a million. The answers are known by hand; none is computed by the module under test.
"""

from __future__ import annotations

from typing import Any

import pytest
import sympy as sp
from minerva_engine import Status
from minerva_engine.testing import budget_limits
from minerva_engine.variational import VariationInput, along, variation
from minerva_engine.variational.firstvar import FirstVariationData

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
    r = run(GRAPH, "y", {"x": "y"})
    assert r.status is Status.OK and r.along is None
    assert any("not tested" in n and "g" in n for n in r.notes)
    end = {"function": "x", "order": 0, "end": "upper", "kind": "fixed", "value": "1"}
    r = run(r"\dot{x}^2", "t", {"x": "t"}, {"x": "t/2"}, conditions=[end])
    assert [any("does not meet" in n for n in p.notes) for p in r.along] == [True, False]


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
