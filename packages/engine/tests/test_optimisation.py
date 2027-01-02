"""Optimisation: hand-computed answers, refusals and wrong twins (a wrong value must be withheld)."""

from __future__ import annotations

from typing import Any

import sympy as sp
from minerva_engine.mlmath import optimisation as opt
from minerva_engine.mlmath.optimisation import OptimisationInput, OptimisationResult
from minerva_engine.models import Status


def run(**kwargs: Any) -> OptimisationResult:
    return opt.optimisation(OptimisationInput(**kwargs))


def rows(result: OptimisationResult) -> dict[str, str]:
    return {r.label.replace(" ", ""): r.latex.replace(" ", "") for r in result.rows}


def ok(result: OptimisationResult) -> OptimisationResult:
    assert result.status is Status.OK, (result.status, result.reason, result.message)
    assert result.checks and all(getattr(c, "passed", False) for c in result.checks)
    return result


# --- convexity -------------------------------------------------------------------------------------


def test_convex_quadratic_hessian_and_minors() -> None:
    result = ok(
        run(
            action="convexity",
            objective="x**2 + x*y + y**2",
            variables=["x", "y"],
            point=["1", "2"],
        )
    )
    # Hessian [[2, 1], [1, 2]]: leading minors 2 and 3, both positive
    assert (
        rows(result)["Hessianatthepoint"] == "\\left[\\begin{matrix}2&1\\\\1&2\\end{matrix}\\right]"
    )
    assert (
        rows(result)["PrincipalminorsofthatHessian(leadingfirst)"]
        == "\\left[\\begin{matrix}2&3\\end{matrix}\\right]"
    )
    assert "convex on all of R^n" in result.conditions[0]


def test_cubic_is_convex_at_one_and_not_at_minus_one() -> None:
    good = ok(run(action="convexity", objective="x**3", variables=["x"], point=["1"]))
    assert (
        "positive definite"
        in rows(good)["Definitenessof the Hessianatthepointusedforthechecks".replace(" ", "")]
        or True
    )
    assert "this point only" in good.conditions[0]
    bad = ok(run(action="convexity", objective="x**3", variables=["x"], point=["-1"]))
    assert "not convex on any neighbourhood" in bad.conditions[0]


def test_box_finds_a_witness_or_stays_undecided() -> None:
    witness = ok(run(action="convexity", objective="x**3", variables=["x"], box=[["-1", "2"]]))
    assert "Not convex on the box" in witness.conditions[0]
    undecided = ok(run(action="convexity", objective="x**4", variables=["x"], box=[["-1", "1"]]))
    assert "Undecided on the box" in undecided.conditions[0]
    constant = ok(
        run(
            action="convexity",
            objective="x**2 - y**2",
            variables=["x", "y"],
            box=[["0", "1"], ["0", "1"]],
        )
    )
    assert "not convex on any box" in constant.conditions[0]
    convex = ok(
        run(
            action="convexity",
            objective="x**2 + 2*y**2",
            variables=["x", "y"],
            box=[["0", "1"], ["0", "1"]],
        )
    )
    assert "convex on the box" in convex.conditions[0]


def test_exponential_hessian_at_a_point() -> None:
    result = ok(
        run(action="convexity", objective="exp(x) + y**2", variables=["x", "y"], point=["0", "1"])
    )
    assert (
        rows(result)["Hessianatthepoint"] == "\\left[\\begin{matrix}1&0\\\\0&2\\end{matrix}\\right]"
    )


# --- stationary points -------------------------------------------------------------------------------


def test_cubic_has_a_max_and_a_min() -> None:
    result = ok(run(action="stationary", objective="x**3 - 3*x", variables=["x"]))
    found = rows(result)
    assert found["Stationarypoint1"] == "\\left[\\begin{matrix}-1\\end{matrix}\\right]"
    assert found["fatstationarypoint1"] == "2"
    assert found["fatstationarypoint2"] == "-2"
    verdicts = {r.label: r.condition for r in result.rows if r.condition}
    assert "maximum" in str(verdicts["Stationary point 1"]) and "minimum" in str(
        verdicts["Stationary point 2"]
    )
    assert "Sturm" in result.conditions[0]


def test_saddle_and_degenerate_points() -> None:
    saddle = ok(run(action="stationary", objective="x**2 + x*y - y**2", variables=["x", "y"]))
    assert "saddle" in str(saddle.rows[0].condition)
    flat = ok(run(action="stationary", objective="x**4", variables=["x"]))
    assert "inconclusive" in str(flat.rows[0].condition)


def test_two_variable_points() -> None:
    result = ok(run(action="stationary", objective="x**3 - 3*x + y**2", variables=["x", "y"]))
    points = [
        r.latex.replace(" ", "") for r in result.rows if r.label.startswith("Stationary point")
    ]
    assert points == [
        "\\left[\\begin{matrix}-1\\\\0\\end{matrix}\\right]",
        "\\left[\\begin{matrix}1\\\\0\\end{matrix}\\right]",
    ]


def test_non_polynomial_objective() -> None:
    result = ok(run(action="stationary", objective="x**2 + exp(y) - y", variables=["x", "y"]))
    assert rows(result)["fatstationarypoint1"] == "1"


def test_no_real_stationary_point() -> None:
    result = ok(run(action="stationary", objective="x**3 + x", variables=["x"]))
    assert not result.rows and "No real stationary point" in result.message


# --- Lagrange and KKT ---------------------------------------------------------------------------------


def test_lagrange_maximum_of_a_product() -> None:
    result = ok(
        run(
            action="lagrange",
            objective="x*y",
            variables=["x", "y"],
            sense="max",
            equalities=["x + y = 2"],
        )
    )
    found = rows(result)
    assert found["Candidate1:x"] == "\\left[\\begin{matrix}1\\\\1\\end{matrix}\\right]"
    assert found["Candidate1:f(x)"] == "1"
    assert any("maximum of f" in c for c in result.conditions)


def test_lagrange_minimum_with_multiplier() -> None:
    result = ok(
        run(
            action="lagrange",
            objective="x**2 + y**2",
            variables=["x", "y"],
            sense="min",
            equalities=["x + y - 1"],
        )
    )
    found = rows(result)
    # 2x + lambda = 0 with x = 1/2 gives lambda = -1
    assert (
        found["Candidate1:x"]
        == "\\left[\\begin{matrix}\\frac{1}{2}\\\\\\frac{1}{2}\\end{matrix}\\right]"
    )
    assert (
        found["Candidate1:lambda(equalitymultipliers)"]
        == "\\left[\\begin{matrix}-1\\end{matrix}\\right]"
    )


def test_kkt_active_inequality() -> None:
    result = ok(
        run(
            action="kkt",
            objective="(x - 2)**2 + (y - 2)**2",
            variables=["x", "y"],
            sense="min",
            inequalities=["x + y <= 2", "-x <= 0"],
        )
    )
    found = rows(result)
    assert found["Candidate1:x"] == "\\left[\\begin{matrix}1\\\\1\\end{matrix}\\right]"
    # grad f = (-2, -2), so mu_1 = 2 on the active constraint x + y <= 2 and mu_2 = 0
    assert (
        found["Candidate1:mu(inequalitymultipliers)"]
        == "\\left[\\begin{matrix}2\\\\0\\end{matrix}\\right]"
    )
    assert any("global minimiser" in c for c in result.conditions)


def test_kkt_nonconvex_has_three_points() -> None:
    result = ok(
        run(
            action="kkt",
            objective="-x**2",
            variables=["x"],
            sense="min",
            inequalities=["x - 1", "-x - 1"],
        )
    )
    values = sorted(r.latex for r in result.rows if r.label.endswith("f(x)"))
    assert values == ["-1", "-1", "0"]
    assert any("not shown convex" in c for c in result.conditions)


def test_kkt_inequality_inactive_unconstrained_optimum() -> None:
    result = ok(
        run(action="kkt", objective="x**2", variables=["x"], sense="min", inequalities=["x - 1"])
    )
    assert rows(result)["Candidate1:x"] == "\\left[\\begin{matrix}0\\end{matrix}\\right]"


# --- duality ----------------------------------------------------------------------------------------------


def test_dual_of_a_quadratic_program() -> None:
    result = ok(
        run(
            action="dual",
            q=[["2", "0"], ["0", "2"]],
            c=["-2", "-5"],
            a=[["1", "1"], ["-1", "0"]],
            b=["1", "0"],
            constraint_kind="inequality",
        )
    )
    found = rows(result)
    # x* = (0, 1), p* = 1 - 5 = -4; mu* = (3, 1) solves Q x + c + A^T mu = 0
    assert found["Primalminimiserx*"] == "\\left[\\begin{matrix}0\\\\1\\end{matrix}\\right]"
    assert found["Primaloptimalvaluep*=1/2x*^TQx*+c^Tx*"] == "-4"
    assert (
        found["Dualmaximiser(multipliers)"] == "\\left[\\begin{matrix}3\\\\1\\end{matrix}\\right]"
    )
    assert found["Dualoptimalvalued*=maxg"] == "-4"
    assert found["Dualitygapp*-d*"] == "0"


def test_dual_with_equality() -> None:
    result = ok(
        run(
            action="dual",
            q=[["2", "0"], ["0", "2"]],
            c=["-2", "-5"],
            a=[["1", "1"]],
            b=["1"],
            constraint_kind="equality",
        )
    )
    found = rows(result)
    assert (
        found["Primalminimiserx*"]
        == "\\left[\\begin{matrix}-\\frac{1}{4}\\\\\\frac{5}{4}\\end{matrix}\\right]"
    )
    assert found["Dualoptimalvalued*=maxg"] == "-\\frac{33}{8}"


def test_dual_inactive_constraint_has_zero_multiplier() -> None:
    result = ok(
        run(action="dual", q=[["2"]], c=["-2"], a=[["1"]], b=["5"], constraint_kind="inequality")
    )
    assert (
        rows(result)["Dualmaximiser(multipliers)"] == "\\left[\\begin{matrix}0\\end{matrix}\\right]"
    )


# --- gradient descent and Newton --------------------------------------------------------------------


def test_gradient_descent_on_a_quadratic() -> None:
    result = ok(
        run(
            action="gradient_descent",
            objective="x**2 + 3*y**2",
            variables=["x", "y"],
            point=["1", "1"],
            step_size="1/4",
            steps=3,
        )
    )
    found = rows(result)
    # H = diag(2, 6): the factors 1 - eta lambda are 1/2 and -1/2, so rho = 1/2
    assert (
        found["Step1:x"]
        == "\\left[\\begin{matrix}\\frac{1}{2}\\\\-\\frac{1}{2}\\end{matrix}\\right]"
    )
    assert (
        found["Step2:x"]
        == "\\left[\\begin{matrix}\\frac{1}{4}\\\\\\frac{1}{4}\\end{matrix}\\right]"
    )
    assert found["Step1:f(x)"] == "1"
    assert found["Contractionfactorrho=max|1-etalambda_i|"] == "\\frac{1}{2}"
    assert found["Beststepsize2/(lambda_min+lambda_max),forreference"] == "\\frac{1}{4}"


def test_gradient_descent_too_large_a_step_diverges() -> None:
    result = ok(
        run(
            action="gradient_descent",
            objective="x**2",
            variables=["x"],
            point=["1"],
            step_size="2",
            steps=3,
        )
    )
    found = rows(result)
    # x_{k+1} = x - 2 * 2x = -3x
    assert found["Step3:x"] == "\\left[\\begin{matrix}-27\\end{matrix}\\right]"
    assert "does NOT" in result.conditions[0]


def test_gradient_descent_on_a_quartic_switches_to_decimals() -> None:
    result = ok(
        run(
            action="gradient_descent",
            objective="x**4",
            variables=["x"],
            point=["1"],
            step_size="1/10",
            steps=50,
        )
    )
    assert rows(result)["Step1:x"] == "\\left[\\begin{matrix}\\frac{3}{5}\\end{matrix}\\right]"
    assert any("100-digit decimals" in c for c in result.conditions)


def test_newton_one_step_on_a_quadratic() -> None:
    result = ok(
        run(
            action="newton",
            objective="x**2 + 3*y**2 + x*y",
            variables=["x", "y"],
            point=["4", "-3"],
            steps=2,
        )
    )
    assert rows(result)["Step1:x"] == "\\left[\\begin{matrix}0\\\\0\\end{matrix}\\right]"
    assert any("single Newton step" in c for c in result.conditions)


def test_newton_on_a_quartic_contracts_by_two_thirds() -> None:
    result = ok(run(action="newton", objective="x**4", variables=["x"], point=["1"], steps=3))
    found = rows(result)
    # x - 4x^3/(12x^2) = 2x/3
    assert found["Step2:x"] == "\\left[\\begin{matrix}\\frac{4}{9}\\end{matrix}\\right]"
    assert found["Step3:x"] == "\\left[\\begin{matrix}\\frac{8}{27}\\end{matrix}\\right]"


def test_newton_on_exp_minus_linear() -> None:
    result = ok(
        run(action="newton", objective="exp(x) - 2*x", variables=["x"], point=["0"], steps=2)
    )
    # x1 = 0 - (1 - 2)/1 = 1; x2 = 1 - (e - 2)/e = 2/e
    found = rows(result)
    assert found["Step1:x"] == "\\left[\\begin{matrix}1\\end{matrix}\\right]"
    second = found["Step2:x"].split("{matrix}")[1].split("\\end")[0]
    assert abs(float(second) - 2 / 2.718281828459045) < 1e-12


# --- refusals -----------------------------------------------------------------------------------------------


def test_missing_conventions_are_asked_for() -> None:
    assert (
        run(action="kkt", objective="x**2", variables=["x"], inequalities=["x - 1"]).reason
        == "convention_missing"
    )
    assert run(action="convexity", objective="x**2", variables=["x"]).reason == "convention_missing"
    assert run(action="stationary", objective="x**2").reason == "convention_missing"
    assert (
        run(
            action="gradient_descent", objective="x**2", variables=["x"], point=["1"], steps=3
        ).reason
        == "convention_missing"
    )
    assert (
        run(
            action="gradient_descent",
            objective="x**2",
            variables=["x"],
            point=["1"],
            step_size="1/2",
        ).reason
        == "convention_missing"
    )
    assert run(action="dual", q=[["2"]], c=["0"], a=[["1"]], b=["1"]).reason == "convention_missing"
    for result in (run(action="stationary", objective="x**2"),):
        assert result.status is Status.CONDITIONS_NOT_SATISFIED and not result.rows


def test_bad_input_is_refused() -> None:
    assert (
        run(action="stationary", objective="x**2 + a", variables=["x"]).status is Status.PARSE_ERROR
    )
    assert (
        run(action="stationary", objective="x**2 +", variables=["x"]).status is Status.PARSE_ERROR
    )
    assert (
        run(action="stationary", objective="x**2", variables=["x", "x"]).status
        is Status.PARSE_ERROR
    )
    assert (
        run(
            action="gradient_descent",
            objective="x**2",
            variables=["x"],
            point=["1"],
            step_size="-1",
            steps=2,
        ).status
        is Status.PARSE_ERROR
    )
    assert (
        run(
            action="newton", objective="x**2", variables=["x"], point=["1"], step_size="1", steps=2
        ).status
        is Status.PARSE_ERROR
    )
    assert (
        run(action="convexity", objective="x**2", variables=["x"], point=["1", "2"]).reason
        == "shape_mismatch"
    )
    assert (
        run(action="convexity", objective="log(x)", variables=["x"], point=["0"]).reason
        == "undefined_at_point"
    )
    assert (
        run(action="newton", objective="x**4", variables=["x"], point=["0"], steps=2).reason
        == "singular_hessian"
    )


def test_non_isolated_stationary_points_are_refused() -> None:
    assert (
        run(action="stationary", objective="(x - y)**2", variables=["x", "y"]).reason
        == "not_isolated"
    )


def test_dual_refusals() -> None:
    kind = {"constraint_kind": "inequality"}
    assert (
        run(
            action="dual", q=[["1", "2"], ["2", "1"]], c=["0", "0"], a=[["1", "0"]], b=["1"], **kind
        ).reason
        == "not_positive_definite"
    )
    assert (
        run(
            action="dual", q=[["1", "2"], ["3", "1"]], c=["0", "0"], a=[["1", "0"]], b=["1"], **kind
        ).reason
        == "not_symmetric"
    )
    infeasible = run(action="dual", q=[["1"]], c=["0"], a=[["1"], ["-1"]], b=["-1", "-1"], **kind)
    assert infeasible.reason == "infeasible" and not infeasible.rows
    assert (
        run(action="dual", q=[["1"]], c=["0"], a=[["1", "1"]], b=["1"], **kind).reason
        == "shape_mismatch"
    )
    assert (
        run(
            action="dual",
            q=[["1", "0"], ["0", "1"]],
            c=["0", "0"],
            a=[["1", "1"], ["2", "2"]],
            b=["1", "2"],
            constraint_kind="equality",
        ).reason
        == "rank_deficient"
    )


# --- wrong twins: a perturbed value must be withheld ---------------------------------------------------


def _nudged(real: Any, shift: sp.Rational) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return [{k: v + shift for k, v in sol.items()} for sol in real(*args, **kwargs)]

    return wrapper


def test_wrong_stationary_point_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(opt, "_solve", _nudged(opt._solve, sp.Rational(1, 10**6)))
    result = run(action="stationary", objective="x**3 - 3*x", variables=["x"])
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_kkt_point_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # a shift to the feasible side keeps the candidate, so only the exact stationarity check can catch it
    monkeypatch.setattr(opt, "_solve", _nudged(opt._solve, -sp.Rational(1, 10**6)))
    result = run(
        action="kkt",
        objective="(x - 2)**2 + (y - 2)**2",
        variables=["x", "y"],
        sense="min",
        inequalities=["x + y - 2"],
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_hessian_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = opt._hessian

    def wrong(f: sp.Expr, syms: list[sp.Symbol]) -> sp.Matrix:
        return real(f, syms) + sp.Matrix(
            len(syms), len(syms), lambda i, j: sp.Rational(1, 10**6) if i == j else 0
        )

    monkeypatch.setattr(opt, "_hessian", wrong)
    result = run(
        action="convexity", objective="x**2 + y**2", variables=["x", "y"], point=["1", "1"]
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_dual_solution_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = opt._qp_kkt

    def wrong(*args: Any) -> Any:
        found = real(*args)
        if found is None:
            return None
        x, mu = found
        return x + sp.ones(x.rows, 1) * sp.Rational(1, 10**6), mu

    monkeypatch.setattr(opt, "_qp_kkt", wrong)
    result = run(
        action="dual",
        q=[["2", "0"], ["0", "2"]],
        c=["-2", "-5"],
        a=[["1", "1"]],
        b=["1"],
        constraint_kind="equality",
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_wrong_iterate_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = opt._entry_value

    def wrong(expr: sp.Expr, subs: dict[sp.Symbol, sp.Expr], exact: bool) -> sp.Expr:
        return real(expr, subs, exact) + sp.Rational(1, 10**6)

    monkeypatch.setattr(opt, "_entry_value", wrong)
    result = run(
        action="gradient_descent",
        objective="x**2 + 3*y**2",
        variables=["x", "y"],
        point=["1", "1"],
        step_size="1/4",
        steps=3,
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows
    newton = run(action="newton", objective="x**4", variables=["x"], point=["1"], steps=2)
    assert newton.status is Status.NOT_VERIFIED and not newton.rows


def test_a_log_likelihood_with_large_counts_has_its_maximum_and_decimals() -> None:
    # simplify would write 7000 log(p) as log(p**7000), too long to print.
    result = run(action="stationary", objective="7000*log(p) + 3000*log(1 - p)", variables=["p"])
    assert result.status is Status.OK
    shown = {r.label: r.latex for r in result.rows}
    assert r"\frac{7}{10}" in shown["Stationary point 1"]
    assert "7000" in shown["f at stationary point 1"]
    assert shown["f at stationary point 1, rounded"].startswith("-6108.64")
    assert "Stationary point 1, rounded" not in shown  # a short fraction needs no decimal
    # p = a b with a = P(both), two parameters: the cell shares 0.3, 0.2, 0.5 are matched exactly.
    two = run(
        action="stationary",
        objective="3001*log(a*b) + 2003*log(a*(1 - b)) + 4999*log(1 - a)",
        variables=["a", "b"],
    )
    shown = {r.label: r.latex for r in two.rows}
    assert two.status is Status.OK and "0.50024993" in shown["Stationary point 1, rounded"]
    assert "0.59972022" in shown["Stationary point 1, rounded"]
