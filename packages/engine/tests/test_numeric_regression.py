"""Least squares and row-wise evaluation on the user's data columns (operation `numeric`, actions `regression` and
`evaluate_rows`). Expected values are worked out by hand or by NumPy inside the test, never read from the code under
test; each wrong twin injects a mistake into the exact route and must be rejected by the independent one."""

from fractions import Fraction

import numpy as np
import pytest
from minerva_engine import NumericInput, Status
from minerva_engine.numeric import compute
from minerva_engine.numeric import regression as reg
from minerva_engine.numeric.compute import numeric
from minerva_engine.testing import budget_limits
from pydantic import ValidationError

L = budget_limits()

# Hand-checkable: x = 1..4, y = 2, 3, 5, 6. xbar = 5/2, ybar = 4, Sxy = 7, Sxx = 5 -> slope 7/5, intercept 1/2.
# Fitted 1.9, 3.3, 4.7, 6.1 -> residuals 0.1, -0.3, 0.3, -0.1 -> RSS = 1/5; sigma^2 = (1/5)/2 = 1/10.
# TSS = 4 + 1 + 1 + 4 = 10 -> R^2 = 49/50. (X^T X)^-1 = [[3/2, -1/2], [-1/2, 1/5]].
SMALL = {"x": ["1", "2", "3", "4"], "y": ["2", "3", "5", "6"]}


def run(**kwargs):
    return numeric(NumericInput(**kwargs), L)


def regress(**kwargs):
    return run(action="regression", **kwargs)


def by_key(result):
    return {v.key: v for v in result.values}


def test_hand_checked_line_with_rss_sigma2_and_r2() -> None:
    r = regress(columns=SMALL, response="y", predictors=["x"], show=["residuals", "xtx_inverse"])
    assert r.status is Status.OK, r.message
    v = by_key(r)
    assert v["coef:intercept"].exact_latex == r"\frac{1}{2}"
    assert v["coef:x"].exact_latex == r"\frac{7}{5}"
    assert v["rss"].exact_latex == r"\frac{1}{5}"
    assert v["sigma2"].exact_latex == r"\frac{1}{10}" and "N - p" in v["sigma2"].label
    assert v["r2"].exact_latex == r"\frac{49}{50}"
    assert (v["n"].decimal, v["p"].decimal, v["df"].decimal) == ("4", "2", "2")
    assert [v[f"resid:{i}"].decimal for i in (1, 2, 3, 4)] == ["0.1", "-0.3", "0.3", "-0.1"]
    assert v["xtxinv:1:1"].exact_latex == r"\frac{3}{2}"
    assert v["xtxinv:1:2"].exact_latex == r"- \frac{1}{2}"
    assert v["xtxinv:2:2"].exact_latex == r"\frac{1}{5}"
    assert any("with an intercept (the default" in n and "p = 2" in n for n in r.notes)
    assert r.check is not None and r.check.passed and "QR" in r.check.route


def test_without_intercept_is_stated_and_r2_is_not_reported() -> None:
    r = regress(
        columns={"x": ["1", "2", "3"], "y": ["2", "4", "6"]},
        response="y",
        predictors=["x"],
        intercept=False,
    )
    v = by_key(r)
    assert r.status is Status.OK and v["coef:x"].exact_latex == "2" and v["rss"].exact_latex == "0"
    assert v["p"].decimal == "1" and v["r2"].undefined and "no intercept" in v["r2"].undefined
    assert any("NO intercept" in n for n in r.notes)


def test_the_eleven_point_benchmark_case_against_numpy() -> None:
    xs = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    ys = ["1.2", "2.9", "5.1", "7.2", "8.8", "11.1", "13.0", "14.8", "17.2", "19.1", "20.9"]
    r = regress(columns={"x": xs, "y": ys}, response="y", predictors=["x"], show=["fitted"])
    assert r.status is Status.OK, r.message
    v = by_key(r)
    x = np.array([float(t) for t in xs])
    y = np.array([float(t) for t in ys])
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss = float(np.sum((y - design @ coef) ** 2))
    assert float(v["coef:intercept"].decimal) == pytest.approx(coef[0], rel=1e-10)
    assert float(v["coef:x"].decimal) == pytest.approx(coef[1], rel=1e-10)
    assert float(v["rss"].decimal) == pytest.approx(rss, rel=1e-10)
    assert (v["n"].decimal, v["p"].decimal, v["df"].decimal) == ("11", "2", "9")
    assert float(v["sigma2"].decimal) == pytest.approx(rss / 9, rel=1e-10)  # N - p = 9, not N = 11
    assert float(v["sigma2"].decimal) != pytest.approx(rss / 11, rel=1e-3)
    assert v["rss"].rational is True  # an exact fraction of the decimals as given
    assert len([k for k in v if k.startswith("fitted:")]) == 11


def test_two_predictors_exact_and_against_numpy() -> None:
    a = ["0", "1", "0", "1", "2"]
    b = ["0", "0", "1", "1", "1"]
    y = [str(1 + 2 * int(i) + 3 * int(j)) for i, j in zip(a, b, strict=True)]  # y = 1 + 2a + 3b
    r = regress(columns={"a": a, "b": b, "y": y}, response="y", predictors=["a", "b"])
    v = by_key(r)
    assert r.status is Status.OK, r.message
    assert [v[k].exact_latex for k in ("coef:intercept", "coef:a", "coef:b")] == ["1", "2", "3"]
    assert v["rss"].exact_latex == "0" and v["df"].decimal == "2" and v["p"].decimal == "3"
    y2 = [str(float(t) + d) for t, d in zip(y, (0.5, -0.25, 0.1, 0.0, -0.3), strict=True)]
    r2 = regress(columns={"a": a, "b": b, "y": y2}, response="y", predictors=["a", "b"])
    design = np.column_stack([np.ones(5), [float(t) for t in a], [float(t) for t in b]])
    yy = np.array([float(t) for t in y2])
    coef, *_ = np.linalg.lstsq(design, yy, rcond=None)
    v2 = by_key(r2)
    assert float(v2["coef:b"].decimal) == pytest.approx(coef[2], rel=1e-10)
    assert float(v2["sigma2"].decimal) == pytest.approx(
        float(np.sum((yy - design @ coef) ** 2)) / 2
    )


def test_rank_deficient_designs_are_refused_by_name() -> None:
    cols = {"x": ["1", "2", "3", "4"], "z": ["2", "4", "6", "8"], "y": ["1", "2", "2", "5"]}
    r = regress(columns=cols, response="y", predictors=["x", "z"])  # z = 2 x
    assert (r.status, r.reason) == (Status.UNSUPPORTED, "rank_deficient") and r.values == []
    assert "pseudo-inverse" in r.message
    const = {"c": ["3", "3", "3", "3"], "y": ["1", "2", "2", "5"]}
    assert regress(columns=const, response="y", predictors=["c"]).reason == "rank_deficient"
    # the same constant column is a good design without an intercept: slope sum(c y)/sum(c^2) = 30/36
    ok = regress(columns=const, response="y", predictors=["c"], intercept=False)
    assert ok.status is Status.OK and by_key(ok)["coef:c"].exact_latex == r"\frac{5}{6}"


def test_regression_refusals() -> None:
    assert regress(columns=SMALL, response="y", predictors=[]).reason == "nothing_to_compute"
    assert regress(columns=SMALL, response="y", predictors=["w"]).reason == "nothing_to_compute"
    assert regress(columns=SMALL, response="y", predictors=["y"]).reason == "nothing_to_compute"
    uneven = {"x": ["1", "2", "3"], "y": ["2", "3"]}
    assert regress(columns=uneven, response="y", predictors=["x"]).reason == "dimension_mismatch"
    two = {"x": ["1", "2"], "y": ["2", "3"]}  # N = p: sigma^2 would be 0/0
    assert regress(columns=two, response="y", predictors=["x"]).reason == "too_few_data"
    junk = {"x": ["1", "2", "q"], "y": ["2", "3", "4"]}
    assert regress(columns=junk, response="y", predictors=["x"]).reason == "invalid_number"
    with pytest.raises(ValidationError):
        NumericInput(action="regression", columns={"x": ["1"] * 501})
    with pytest.raises(ValidationError):
        NumericInput(action="regression", predictors=[f"x{i}" for i in range(9)])


def test_wrong_twin_slope_off_by_1e9_relative_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = reg._exact_fit

    def slightly_wrong(x, y):
        beta, inverse = real(x, y)
        return [beta[0], beta[1] * (1 + Fraction(1, 10**9))], inverse

    monkeypatch.setattr(reg, "_exact_fit", slightly_wrong)
    r = regress(columns=SMALL, response="y", predictors=["x"])
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


def test_wrong_twin_rss_divided_by_n_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = reg._exact_rss

    def scaled(
        x, y, beta
    ):  # sigma^2 would be RSS / N: here RSS is scaled by (N - p) / N before dividing
        rss, fitted, residuals = real(x, y, beta)
        n, p = len(y), len(beta)
        return rss * Fraction(n - p, n), fitted, residuals

    monkeypatch.setattr(reg, "_exact_rss", scaled)
    r = regress(columns=SMALL, response="y", predictors=["x"])
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


def test_wrong_twin_inverse_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = reg._exact_fit

    def sign_slip(x, y):
        beta, inverse = real(x, y)
        inverse[0][1] = inverse[1][0] = -inverse[0][1]
        return beta, inverse

    monkeypatch.setattr(reg, "_exact_fit", sign_slip)
    r = regress(columns=SMALL, response="y", predictors=["x"], show=["xtx_inverse"])
    assert r.status is Status.NOT_VERIFIED and r.values == []


def test_evaluate_rows_sum_of_squared_residuals_equals_rss() -> None:
    v = by_key(regress(columns=SMALL, response="y", predictors=["x"]))
    r = run(
        action="evaluate_rows",
        expression=r"y - (a + b x)",
        columns=SMALL,
        values={"a": v["coef:intercept"].exact_text, "b": v["coef:x"].exact_text},
        show=["rows", "sum", "sum_of_squares"],
    )
    assert r.status is Status.OK, r.message
    w = by_key(r)
    assert [w[f"row:{i}"].decimal for i in (1, 2, 3, 4)] == ["0.1", "-0.3", "0.3", "-0.1"]
    assert w["sum"].exact_latex == "0"  # residuals of a fit with an intercept sum to zero
    assert w["sum_of_squares"].exact_latex == v["rss"].exact_latex == r"\frac{1}{5}"
    assert r.check is not None and r.check.passed and r.input_latex


def test_evaluate_rows_hand_checked_and_irrational() -> None:
    r = run(
        action="evaluate_rows",
        expression=r"x^2 + c",
        columns={"x": ["1", "2", "3"]},
        values={"c": "1/2"},
        show=["sum", "sum_of_squares"],
    )
    w = by_key(r)  # rows 3/2, 9/2, 19/2; sum 31/2; squares 9/4 + 81/4 + 361/4 = 451/4
    assert w["sum"].exact_latex == r"\frac{31}{2}"
    assert w["sum_of_squares"].exact_latex == r"\frac{451}{4}" and "row:1" not in w
    s = run(action="evaluate_rows", expression=r"\sqrt{x}", columns={"x": ["2", "8"]}, show=["sum"])
    assert by_key(s)["sum"].exact_latex == r"3 \sqrt{2}"


def test_evaluate_rows_refusals() -> None:
    r = run(action="evaluate_rows", expression=r"\frac{1}{x}", columns={"x": ["1", "0", "2"]})
    assert r.status is Status.OK, r.message
    v = by_key(r)
    assert v["row:1"].exact_latex == "1" and v["row:3"].exact_latex == r"\frac{1}{2}"
    assert v["row:2"].undefined and v["row:2"].decimal is None and v["row:2"].exact_latex is None
    assert r.check is not None and r.check.compared == 2
    total = run(
        action="evaluate_rows", expression=r"\frac{1}{x}", columns={"x": ["1", "0"]}, show=["sum"]
    )
    assert by_key(total)["sum"].undefined and by_key(total)["sum"].decimal is None
    none = run(action="evaluate_rows", expression=r"\log x", columns={"x": ["0", "0"]})
    assert none.reason == "undefined_at_values" and none.values == []
    missing = run(action="evaluate_rows", expression="x + y", columns={"x": ["1"]})
    assert missing.reason == "missing_value"
    uneven = run(action="evaluate_rows", expression="x + y", columns={"x": ["1"], "y": ["1", "2"]})
    assert uneven.reason == "dimension_mismatch"
    summed = run(action="evaluate_rows", expression=r"\sum x", columns={"x": ["1"]})
    assert summed.status is Status.PARSE_ERROR
    assert run(action="evaluate_rows", expression="2", columns={"x": ["1"]}).reason == (
        "nothing_to_compute"
    )


def test_wrong_twin_row_value_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real = compute._exact_value
    calls = {"n": 0}

    def wrong_second_row(expr, values):
        calls["n"] += 1
        out = real(expr, values)
        return out * (1 + compute.sp.Rational(1, 10**9)) if calls["n"] == 2 else out

    monkeypatch.setattr(compute, "_exact_value", wrong_second_row)
    r = run(action="evaluate_rows", expression="x^2", columns={"x": ["1", "2", "3"]}, show=["sum"])
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


# ------------------------------------------------------------------------------------- inference
# SMALL: s^2 = 1/10, (X^T X)^-1 = [[3/2, -1/2], [-1/2, 1/5]] (see above). By hand:
#   Var(b0) = 3/20, SE = sqrt(15)/10; Var(b1) = 1/50, SE = sqrt(2)/10; t1 = (7/5)/(sqrt(2)/10) = 7 sqrt(2);
#   t1^2 = 98 = F (one slope); with 2 d.f. P(|T| > t) = 1 - t / sqrt(2 + t^2) = 1 - 7 sqrt(2) / 10;
#   the 95% t quantile with 2 d.f. is 4.302652729749464 (mpmath root of the incomplete-beta tail at 30 digits).


def inferred(**kwargs):
    return regress(
        columns=SMALL, response="y", predictors=["x"], show=["inference"], level="0.95", **kwargs
    )


def test_inference_matches_the_hand_worked_line() -> None:
    r = inferred()
    assert r.status is Status.OK, r.message
    v = by_key(r)
    assert v["se:x"].exact_latex == r"\frac{\sqrt{2}}{10}"
    assert v["se:intercept"].exact_latex == r"\frac{\sqrt{15}}{10}"
    assert v["t:x"].exact_latex == r"7 \sqrt{2}"
    assert v["f"].exact_latex == "98"
    p_hand = 1 - 7 * 2**0.5 / 10
    assert float(v["p:x"].decimal) == pytest.approx(p_hand, rel=1e-10)
    assert float(v["f_p"].decimal) == pytest.approx(p_hand, rel=1e-10)  # F = t^2 for one slope
    assert float(v["tcrit"].decimal) == pytest.approx(4.302652729749464, rel=1e-11)
    half = 4.302652729749464 * 2**0.5 / 10
    assert float(v["ci_low:x"].decimal) == pytest.approx(1.4 - half, rel=1e-10)
    assert float(v["ci_high:x"].decimal) == pytest.approx(1.4 + half, rel=1e-10)
    assert r.check is not None and r.check.passed
    assert any("incomplete beta" in n for n in r.notes)


def test_inference_agrees_with_an_outside_computation() -> None:
    from scipy import stats

    xs = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=float)
    ys = np.array([1.1, 2.3, 2.8, 4.4, 4.9, 6.3, 6.8, 8.4])
    r = regress(
        columns={"x": [str(v) for v in xs], "y": [str(v) for v in ys]},
        response="y",
        predictors=["x"],
        show=["inference"],
        level="0.9",
    )
    assert r.status is Status.OK
    v = by_key(r)
    design = np.column_stack([np.ones_like(xs), xs])
    coef = np.linalg.solve(design.T @ design, design.T @ ys)
    resid = ys - design @ coef
    s2 = float(resid @ resid) / (len(ys) - 2)
    se = np.sqrt(s2 * np.diag(np.linalg.inv(design.T @ design)))
    t = coef / se
    assert float(v["se:x"].decimal) == pytest.approx(se[1], rel=1e-10)
    assert float(v["p:x"].decimal) == pytest.approx(2 * stats.t.sf(abs(t[1]), 6), rel=1e-9)
    q = stats.t.ppf(0.95, 6)
    assert float(v["ci_low:intercept"].decimal) == pytest.approx(coef[0] - q * se[0], rel=1e-9)
    ss = float(np.sum((ys - ys.mean()) ** 2))
    f = ((ss - float(resid @ resid)) / 1) / s2
    assert float(v["f"].decimal) == pytest.approx(f, rel=1e-10)


def test_inference_needs_the_level_and_it_has_no_default() -> None:
    r = regress(columns=SMALL, response="y", predictors=["x"], show=["inference"])
    assert (r.status, r.reason) == (Status.PARSE_ERROR, "nothing_to_compute") and r.values == []
    for bad in ("1", "0", "95", "-0.5"):
        r = regress(columns=SMALL, response="y", predictors=["x"], show=["inference"], level=bad)
        assert r.status is Status.PARSE_ERROR and r.reason == "invalid_number"
    r = regress(columns=SMALL, response="y", predictors=["x"])
    assert "se:x" not in by_key(r) and "f" not in by_key(r)  # inference only when asked


def test_inference_of_an_exact_fit_has_no_t_statistic() -> None:
    r = regress(
        columns={"x": ["1", "2", "3", "4"], "y": ["3", "5", "7", "9"]},
        response="y",
        predictors=["x"],
        show=["inference"],
        level="0.95",
    )
    assert r.status is Status.OK
    v = by_key(r)
    assert v["se:x"].decimal == "0" and v["t:x"].undefined and v["f"].undefined
    assert float(v["ci_low:x"].decimal) == 2.0 == float(v["ci_high:x"].decimal)


def test_inference_without_an_intercept_uses_the_uncentred_f() -> None:
    r = regress(
        columns={"x": ["1", "2", "3", "4"], "y": ["2", "5", "6", "9"]},
        response="y",
        predictors=["x"],
        intercept=False,
        show=["inference"],
        level="0.95",
    )
    assert r.status is Status.OK
    v = by_key(r)
    # b = Sxy / Sxx = 70 / 30 = 7/3; RSS = 146 - 70^2/30 = 146 - 490/3 = -52/3?? computed below by hand
    syy, sxy, sxx = 4 + 25 + 36 + 81, 2 + 10 + 18 + 36, 30
    rss = Fraction(syy) - Fraction(sxy * sxy, sxx)
    s2 = rss / 3
    assert Fraction(v["f"].exact_text) == (Fraction(sxy * sxy, sxx) / 1) / s2


def test_wrong_twin_sigma2_with_n_instead_of_n_minus_p_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(reg, "_exact_sigma2", lambda rss, n, p: rss / n)
    r = inferred()
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


def test_wrong_twin_diagonal_of_xtx_instead_of_its_inverse_is_rejected(monkeypatch) -> None:
    def diag_xtx(x, inverse, sigma2):
        p = len(inverse)
        return [sigma2 * sum((row[i] ** 2 for row in x), Fraction(0)) for i in range(p)]

    monkeypatch.setattr(reg, "_coef_variances", diag_xtx)
    r = inferred()
    assert (r.status, r.reason) == (Status.NOT_VERIFIED, "routes_disagree") and r.values == []


def test_wrong_twin_one_sided_p_value_and_wrong_quantile_are_rejected(monkeypatch) -> None:
    from scipy import stats

    real_sf = stats.t.sf
    monkeypatch.setattr(stats.t, "sf", lambda x, df: real_sf(x, df) / 2)  # one-sided as two-sided
    assert inferred().status is Status.NOT_VERIFIED
    monkeypatch.undo()
    real_isf = stats.t.isf
    monkeypatch.setattr(stats.t, "isf", lambda q, df: real_isf(q, df + 1))  # d.f. off by one
    assert inferred().status is Status.NOT_VERIFIED
    monkeypatch.undo()
    real_fsf = stats.f.sf
    monkeypatch.setattr(stats.f, "sf", lambda x, a, b: real_fsf(x, a + 1, b))
    assert inferred().status is Status.NOT_VERIFIED
