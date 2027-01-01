"""Least squares and row-wise evaluation on data columns the USER gave (operation `numeric`, actions `regression` and
`evaluate_rows`). Everything is exact and shown only if an independent route agrees.

* `regression`: ordinary least squares of a response column on predictor columns, with a constant term unless the
  caller says otherwise (the result states it and the number of fitted parameters p). Exact route: the normal equations
  (X^T X) b = X^T y over the rationals by Gauss-Jordan elimination, which also gives (X^T X)^-1; a zero pivot is a rank
  deficiency and a typed refusal, never a pseudo-inverse. Independent route: a QR factorisation of X in mpmath at
  `compute.DPS` digits (a different algorithm; it never forms X^T X), with the residuals, RSS, sigma^2 = RSS / (N - p)
  and R^2 recomputed from its own coefficients, and (X^T X)^-1 = R^-1 R^-T.
* `evaluate_rows`: one expression evaluated for each row of the given columns (a constant may be a `values` entry), with
  the sum and/or the sum of squares of the row values. Exact route: the rationals put into the parsed tree row by row
  (`compute._exact_value`); independent route: the original expression through mpmath (`compute._independent_value`)
  and an mpmath sum. An undefined row is a refusal naming the row.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import mpmath as mp
import sympy as sp
from scipy import stats

from ..errors import MinervaMathError
from ..latexprint import to_latex
from ..models import ExpressionInput, Limits, Status
from ..ops import parse_expression
from . import compute
from .models import MAX_PREDICTORS, NumericInput, NumericReason, NumericResult, NumericValue

REGRESSION_ROUTE = (
    f"mpmath QR factorisation at {compute.DPS} digits (residuals, RSS, sigma^2, R^2 and (X^T X)^-1 "
    "recomputed from it; X^T X is never formed)"
)
ROWS_ROUTE = (
    f"mpmath at {compute.DPS} digits on the original expression, row by row (no simplification)"
)

Matrix = list[list[Fraction]]


def _refuse(status: Status, reason: NumericReason, message: str) -> compute.NumericRefusal:
    return compute.NumericRefusal(status, reason, message)


def _read_column(data: NumericInput, name: str, what: str) -> list[Fraction]:
    if name not in data.columns:
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            f"{what} {name!r} is not one of the given columns ({', '.join(data.columns) or 'none'})",
        )
    return [compute.read_number(t, f"{name}[{i}]") for i, t in enumerate(data.columns[name], 1)]


# ------------------------------------------------------------------------------------------- exact algebra


def _gauss_jordan_inverse(a: Matrix) -> Matrix | None:
    """The exact inverse of a square rational matrix, or None if a pivot is zero (singular)."""
    n = len(a)
    work = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [x - factor * y for x, y in zip(work[r], work[col], strict=True)]
    return [row[n:] for row in work]


def _exact_fit(x: Matrix, y: Sequence[Fraction]) -> tuple[list[Fraction], Matrix] | None:
    """Coefficients b = (X^T X)^-1 X^T y and (X^T X)^-1, exactly; None for a rank-deficient design."""
    p = len(x[0])
    xtx = [[sum((row[i] * row[j] for row in x), Fraction(0)) for j in range(p)] for i in range(p)]
    inverse = _gauss_jordan_inverse(xtx)
    if inverse is None:
        return None
    xty = [sum((row[i] * yy for row, yy in zip(x, y, strict=True)), Fraction(0)) for i in range(p)]
    beta = [sum((inverse[i][j] * xty[j] for j in range(p)), Fraction(0)) for i in range(p)]
    return beta, inverse


def _exact_rss(
    x: Matrix, y: Sequence[Fraction], beta: Sequence[Fraction]
) -> tuple[Fraction, list[Fraction], list[Fraction]]:
    fitted = [sum((a * b for a, b in zip(row, beta, strict=True)), Fraction(0)) for row in x]
    residuals = [yy - f for yy, f in zip(y, fitted, strict=True)]
    return sum((r * r for r in residuals), Fraction(0)), fitted, residuals


def _exact_tss(y: Sequence[Fraction]) -> Fraction:
    mean = sum(y, Fraction(0)) / len(y)
    return sum(((v - mean) ** 2 for v in y), Fraction(0))


# ------------------------------------------------------------------------------------------- independent route


class _Independent:
    """QR in mpmath: coefficients, residuals, RSS, R^2 parts and (X^T X)^-1, sharing no code with the normal equations."""

    def __init__(self, x: Matrix, y: Sequence[Fraction]) -> None:
        with mp.workdps(compute.DPS):
            a = mp.matrix([[compute._mpf(v) for v in row] for row in x])
            b = mp.matrix([compute._mpf(v) for v in y])
            q, r = mp.qr(a, mode="skinny")
            self.beta = mp.lu_solve(r, q.T * b)
            n = len(y)
            self.fitted = a * self.beta
            self.residuals = [b[i] - self.fitted[i] for i in range(n)]
            self.rss = mp.fsum(e * e for e in self.residuals)
            r_inverse = mp.inverse(r)
            self.inverse = r_inverse * r_inverse.T
            mean = mp.fsum(b[i] for i in range(n)) / n
            self.tss = mp.fsum((b[i] - mean) ** 2 for i in range(n))


# ------------------------------------------------------------------------------------------- inference

TAIL_TOL = 1e-10  # relative agreement of SciPy's tail probabilities and quantiles with mpmath's
SHOWN_DIGITS = 12  # significant digits of a number that comes from SciPy (float64)


def _exact_sigma2(rss: Fraction, n: int, p: int) -> Fraction:
    """s^2 = RSS / (N - p)."""
    return rss / (n - p)


def _coef_variances(x: Matrix, inverse: Matrix, sigma2: Fraction) -> list[Fraction]:
    """Var(b_i) = s^2 [(X^T X)^-1]_ii."""
    return [sigma2 * inverse[i][i] for i in range(len(inverse))]


def _mp_two_sided_t(t2: mp.mpf, df: int) -> mp.mpf:
    """P(|T| > t) for T ~ t_df, from the regularised incomplete beta function I_{df/(df+t^2)}(df/2, 1/2)."""
    return mp.betainc(mp.mpf(df) / 2, mp.mpf(1) / 2, 0, df / (df + t2), regularized=True)


def _mp_upper_f(f: mp.mpf, d1: int, d2: int) -> mp.mpf:
    """P(F > f) for F ~ F(d1, d2): I_{d2/(d2+d1 f)}(d2/2, d1/2)."""
    return mp.betainc(mp.mpf(d2) / 2, mp.mpf(d1) / 2, 0, d2 / (d2 + d1 * f), regularized=True)


def _shown(x: float | mp.mpf) -> str:
    return str(mp.nstr(mp.mpf(x), SHOWN_DIGITS, min_fixed=-6, max_fixed=SHOWN_DIGITS))


def _approx(key: str, label: str, x: float | mp.mpf) -> NumericValue:
    return NumericValue(key=key, label=label, decimal=_shown(x), rational=False)


def _read_level(data: NumericInput) -> Fraction:
    if data.level is None:
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "inference needs the confidence level of the intervals (for example 0.95): it is the "
            "user's choice and has no default; ask for it",
        )
    level = compute.read_number(data.level, "the confidence level")
    if not 0 < level < 1:
        raise _refuse(
            Status.PARSE_ERROR, "invalid_number", "the confidence level must be between 0 and 1"
        )
    return level


def _inference(
    data: NumericInput,
    *,
    level: Fraction,
    labels: list[str],
    x: Matrix,
    y: Sequence[Fraction],
    beta: Sequence[Fraction],
    inverse: Matrix,
    rss: Fraction,
    sigma2: Fraction,
    tss: Fraction,
    ind: _Independent,
    comparison: compute._Comparison,
    values: list[NumericValue],
) -> list[str]:
    """Standard errors, t statistics, two-sided p-values, confidence intervals and the overall F test."""
    n, p = len(y), len(beta)
    df = n - p
    d = data.digits
    rational = compute._rational
    notes: list[str] = []
    shown_level = (data.level or str(level)).strip()
    alpha = 1 - level
    variances = _coef_variances(x, inverse, sigma2)
    # the quantile of the t distribution, checked by the tail probability it leaves, in mpmath
    q = float(stats.t.isf(float(alpha) / 2, df))
    with mp.workdps(compute.DPS):
        tail = _mp_two_sided_t(mp.mpf(q) ** 2, df)
        comparison.same(abs(tail - compute._mpf(alpha)) <= TAIL_TOL * compute._mpf(alpha))
    values.append(
        _approx("tcrit", f"t quantile for a two-sided {shown_level} interval ({df} d.f.)", q)
    )
    exact_fit = rss == 0
    for i, label in enumerate(labels):
        who = "intercept" if data.intercept and i == 0 else label
        var = variances[i]
        se = sp.sqrt(rational(var))
        with mp.workdps(compute.DPS):
            ind_var = ind.rss / df * ind.inverse[i, i]
            ind_se = mp.sqrt(ind_var)
        values.append(compute._value(f"se:{label}", f"standard error of {who}", se, d))
        comparison.mp(se, ind_se)
        if exact_fit:
            values.append(
                NumericValue(
                    key=f"t:{label}",
                    label=f"t statistic of {who}",
                    undefined="the fit is exact (RSS = 0), so the standard error is 0",
                )
            )
            values.append(
                NumericValue(
                    key=f"p:{label}",
                    label=f"two-sided p-value of {who}",
                    undefined="the fit is exact (RSS = 0)",
                )
            )
        else:
            t_exact = rational(beta[i]) / se
            values.append(
                compute._value(f"t:{label}", f"t statistic of {who} (b / SE)", t_exact, d)
            )
            with mp.workdps(compute.DPS):
                ind_t = ind.beta[i] / ind_se
                comparison.mp(t_exact, ind_t)
                p_scipy = 2.0 * float(stats.t.sf(abs(float(t_exact)), df))
                p_mp = _mp_two_sided_t(ind_t**2, df)
                comparison.same(abs(p_mp - p_scipy) <= TAIL_TOL * max(abs(p_mp), mp.mpf("1e-300")))
                values.append(
                    _approx(
                        f"p:{label}", f"two-sided p-value of {who} (H0: coefficient = 0)", p_scipy
                    )
                )
        half = rational(Fraction(q)) * se
        with mp.workdps(compute.DPS):
            half_mp = mp.mpf(q) * ind_se
            lo, hi = ind.beta[i] - half_mp, ind.beta[i] + half_mp
        values.append(
            _approx(f"ci_low:{label}", f"{shown_level} confidence interval of {who}: lower", lo)
        )
        values.append(
            _approx(f"ci_high:{label}", f"{shown_level} confidence interval of {who}: upper", hi)
        )
        comparison.mp(rational(beta[i]) - half, lo, allow_absolute_floor=True)
        comparison.mp(rational(beta[i]) + half, hi, allow_absolute_floor=True)
        # numerically invert the test: the endpoint is the value of H0 that the test just rejects at 1 - level
        if not exact_fit:
            with mp.workdps(compute.DPS):
                for end in (lo, hi):
                    t_end = (ind.beta[i] - end) / ind_se
                    tail_end = _mp_two_sided_t(t_end**2, df)
                    comparison.same(
                        abs(tail_end - compute._mpf(alpha)) <= TAIL_TOL * compute._mpf(alpha)
                    )
    # the overall F test: all slopes zero (with an intercept) or all coefficients zero (without)
    d1 = p - 1 if data.intercept else p
    base = tss if data.intercept else sum((v * v for v in y), Fraction(0))
    if exact_fit or d1 == 0:
        values.append(
            NumericValue(
                key="f",
                label="overall F statistic",
                undefined="the fit is exact (RSS = 0)" if exact_fit else "no slope to test",
            )
        )
    else:
        f_exact = ((base - rss) / d1) / sigma2
        values.append(
            compute._value(
                "f",
                f"overall F statistic = ((SS - RSS) / {d1}) / s^2 with {d1} and {df} d.f.",
                rational(f_exact),
                d,
            )
        )
        with mp.workdps(compute.DPS):
            ind_base = ind.tss if data.intercept else mp.fsum(compute._mpf(v) ** 2 for v in y)
            ind_f = ((ind_base - ind.rss) / d1) / (ind.rss / df)
            comparison.mp(rational(f_exact), ind_f)
            p_scipy = float(stats.f.sf(float(f_exact), d1, df))
            p_mp = _mp_upper_f(ind_f, d1, df)
            comparison.same(abs(p_mp - p_scipy) <= TAIL_TOL * max(abs(p_mp), mp.mpf("1e-300")))
        values.append(_approx("f_p", "p-value of the overall F test", p_scipy))
    kind = (
        "SS = total sum of squares about the mean; tests that every slope is zero"
        if data.intercept
        else "SS = sum of y^2 (no intercept); tests that every coefficient is zero"
    )
    notes.append(
        f"inference at the user's level {shown_level}: s^2 = RSS / (N - p); SE_i = sqrt(s^2 [(X^T X)^-1]_ii); "
        f"t = b_i / SE_i with {df} d.f.; p-values and the t quantile from SciPy, each checked against "
        f"mpmath's regularised incomplete beta function at {compute.DPS} digits (an independent route), and "
        f"each interval end checked by inverting the test; F: {kind}. The usual normal-error assumptions "
        "are the user's; they are not checked"
    )
    return notes


# ------------------------------------------------------------------------------------------- regression


def _value(key: str, label: str, value: Fraction, digits: int) -> NumericValue:
    return compute._value(key, label, compute._rational(value), digits)


def _count(key: str, label: str, number: int) -> NumericValue:
    return NumericValue(
        key=key,
        label=label,
        exact_latex=str(number),
        exact_text=str(number),
        decimal=str(number),
        rational=True,
    )


def regression(data: NumericInput) -> NumericResult:
    if not data.response or not data.predictors:
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "give the response column and at least one predictor column",
        )
    if len(data.predictors) > MAX_PREDICTORS:
        raise _refuse(
            Status.RESOURCE_LIMIT, "resource_limit", f"at most {MAX_PREDICTORS} predictors"
        )
    names = [data.response, *data.predictors]
    if len(set(names)) != len(names):
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "the response and each predictor must be different columns",
        )
    y = _read_column(data, data.response, "the response column")
    predictors = [_read_column(data, name, "the predictor column") for name in data.predictors]
    n = len(y)
    if any(len(c) != n for c in predictors):
        raise _refuse(
            Status.PARSE_ERROR, "dimension_mismatch", "every column needs the same number of rows"
        )
    p = len(predictors) + int(data.intercept)
    if n <= p:
        raise _refuse(
            Status.PARSE_ERROR,
            "too_few_data",
            f"{n} rows cannot give sigma^2 for {p} fitted parameters: need more than {p} rows (N - p > 0)",
        )
    level = _read_level(data) if "inference" in data.show else None
    x: Matrix = [
        ([Fraction(1)] if data.intercept else []) + [col[i] for col in predictors] for i in range(n)
    ]
    labels = (["intercept"] if data.intercept else []) + list(data.predictors)

    fit = _exact_fit(x, y)
    if fit is None:
        raise _refuse(
            Status.UNSUPPORTED,
            "rank_deficient",
            "the design matrix has linearly dependent columns (a constant or repeated predictor, or one "
            "predictor an exact combination of the others), so the least-squares coefficients are not "
            "unique; no fit is given (no pseudo-inverse is substituted)",
        )
    beta, inverse = fit
    rss, fitted, residuals = _exact_rss(x, y, beta)
    df = n - p
    sigma2 = _exact_sigma2(rss, n, p)
    tss = _exact_tss(y)
    r2 = None if (not data.intercept or tss == 0) else 1 - rss / tss

    ind = _Independent(x, y)
    comparison = compute._Comparison(REGRESSION_ROUTE)
    d = data.digits
    rational = compute._rational
    values: list[NumericValue] = [
        _count("n", "N (rows)", n),
        _count(
            "p",
            "p (fitted parameters" + (", including the intercept)" if data.intercept else ")"),
            p,
        ),
        _count("df", "N - p (degrees of freedom)", df),
    ]
    for i, label in enumerate(labels):
        name = "intercept" if data.intercept and i == 0 else f"coefficient of {label}"
        values.append(_value(f"coef:{label}", name, beta[i], d))
        comparison.mp(rational(beta[i]), ind.beta[i])
    values.append(_value("rss", "RSS (residual sum of squares)", rss, d))
    comparison.mp(rational(rss), ind.rss)
    values.append(_value("sigma2", f"sigma^2 = RSS / (N - p) = RSS / {df}", sigma2, d))
    with mp.workdps(compute.DPS):
        comparison.mp(rational(sigma2), ind.rss / df)
    if r2 is None:
        why = (
            "not reported: the model has no intercept, so the usual centred R^2 does not apply"
            if not data.intercept
            else "not defined: the response is constant (total sum of squares is 0)"
        )
        values.append(NumericValue(key="r2", label="R^2 = 1 - RSS / TSS", undefined=why))
        comparison.same(not data.intercept or ind.tss == 0)
    else:
        values.append(_value("r2", "R^2 = 1 - RSS / TSS", r2, d))
        with mp.workdps(compute.DPS):
            comparison.mp(rational(r2), 1 - ind.rss / ind.tss)
    inference_notes: list[str] = []
    if level is not None:
        inference_notes = _inference(
            data,
            level=level,
            labels=labels,
            x=x,
            y=y,
            beta=beta,
            inverse=inverse,
            rss=rss,
            sigma2=sigma2,
            tss=tss,
            ind=ind,
            comparison=comparison,
            values=values,
        )
    if "fitted" in data.show:
        for i in range(n):
            values.append(_value(f"fitted:{i + 1}", f"fitted value {i + 1}", fitted[i], d))
            comparison.mp(rational(fitted[i]), ind.fitted[i])
    if "residuals" in data.show:
        for i in range(n):
            values.append(_value(f"resid:{i + 1}", f"residual {i + 1}", residuals[i], d))
            comparison.mp(rational(residuals[i]), ind.residuals[i])
    if "xtx_inverse" in data.show:
        for i in range(p):
            for j in range(i, p):
                label = f"(X^T X)^-1 [{labels[i]}, {labels[j]}]"
                values.append(_value(f"xtxinv:{i + 1}:{j + 1}", label, inverse[i][j], d))
                comparison.mp(rational(inverse[i][j]), ind.inverse[i, j])
    kind = (
        "with an intercept (the default; say so if you want none)"
        if data.intercept
        else "with NO intercept, as requested"
    )
    notes = [
        f"ordinary least squares {kind}; design columns: {', '.join(labels)}; p = {p} fitted "
        f"parameters, N = {n} rows, sigma^2 divides by N - p = {df}"
    ]
    return compute._finish("regression", values, comparison, d, [*notes, *inference_notes])


# ------------------------------------------------------------------------------------------- evaluate_rows


UNDEFINED_ROW = "undefined at these values (a division by zero, a logarithm of zero or similar)"


def evaluate_rows(data: NumericInput, limits: Limits) -> NumericResult:
    if not data.expression:
        raise _refuse(Status.PARSE_ERROR, "nothing_to_compute", "give the expression to evaluate")
    if not data.columns:
        raise _refuse(Status.PARSE_ERROR, "nothing_to_compute", "give the data columns")
    denominators: list[sp.Expr] = []
    try:
        expr = parse_expression(
            ExpressionInput(
                input=data.expression, format=data.format, assumptions=data.assumptions
            ),
            limits,
            denominators,
        )
    except MinervaMathError as exc:
        raise _refuse(Status.PARSE_ERROR, "parse_error", str(exc)) from exc
    if not isinstance(expr, sp.Expr):
        raise _refuse(
            Status.PARSE_ERROR, "parse_error", "this takes an expression, not an equation"
        )
    free = set(expr.free_symbols)
    for dn in denominators:
        free |= dn.free_symbols
    by_name = {s.name: s for s in free if isinstance(s, sp.Symbol)}
    columns = {compute._clean_name(k): (k, v) for k, v in data.columns.items()}
    constants = {compute._clean_name(k): (k, v) for k, v in data.values.items()}
    both = sorted(set(columns) & set(constants))
    if both:
        raise _refuse(
            Status.PARSE_ERROR,
            "invalid_number",
            f"{', '.join(both)} is given both as a column and as a value",
        )
    missing = sorted(set(by_name) - set(columns) - set(constants))
    if missing:
        raise _refuse(
            Status.PARSE_ERROR,
            "missing_value",
            f"no column or value was given for {', '.join(missing)}; every symbol needs numbers the "
            "user gave",
        )
    lengths = {len(columns[n][1]) for n in by_name if n in columns}
    if not lengths:
        raise _refuse(
            Status.PARSE_ERROR,
            "nothing_to_compute",
            "the expression uses no data column: use the evaluate action for a single value",
        )
    if len(lengths) != 1:
        raise _refuse(
            Status.PARSE_ERROR,
            "dimension_mismatch",
            "the columns the expression uses need the same number of rows",
        )
    rows = lengths.pop()
    if rows == 0:
        raise _refuse(Status.PARSE_ERROR, "nothing_to_compute", "the columns are empty")
    symbols = sorted(by_name.values(), key=lambda s: s.name)
    series: dict[str, list[Fraction]] = {}
    for s in symbols:
        if s.name in columns:
            key, raw = columns[s.name]
            series[s.name] = [compute.read_number(t, f"{key}[{i}]") for i, t in enumerate(raw, 1)]
        else:
            key, single = constants[s.name]
            series[s.name] = [compute.read_number(single, f"the value of {key}")] * rows
    d = data.digits
    show = set(data.show) or {"rows"}
    comparison = compute._Comparison(ROWS_ROUTE)
    exact_rows: list[sp.Expr] = []
    mp_rows: list[mp.mpc] = []
    undefined: list[int] = []  # rows with no number; the others are still shown
    for i in range(rows):
        fractions = [series[s.name][i] for s in symbols]
        subs = {s: compute._rational(f) for s, f in zip(symbols, fractions, strict=True)}
        for s in symbols:
            compute._check_assumptions(s, subs[s], s.name)
        cancelled = compute.vanishing(denominators, subs)
        exact = compute._exact_value(expr, subs)
        independent = compute._independent_value(expr, symbols, fractions)
        no_exact = compute._is_undefined(exact)
        no_value = independent is None or isinstance(independent, compute._Undefined)
        if cancelled or (no_exact and no_value):
            undefined.append(i)
            continue
        if no_exact or independent is None or isinstance(independent, compute._Undefined):
            # one route has a number and the other has none: that is a disagreement, not an undefined row
            comparison.same(False)
        else:
            exact_rows.append(exact)
            mp_rows.append(independent)
    if comparison.check.compared:  # only failures are counted so far
        return compute._finish("evaluate_rows", [], comparison, d, [])
    if not exact_rows:
        raise _refuse(
            Status.UNSUPPORTED,
            "undefined_at_values",
            "the expression is not defined at any row (a division by zero, a logarithm of zero or "
            "similar); there is no number to give",
        )
    values: list[NumericValue] = []
    defined = iter(exact_rows)
    if "rows" in show:
        for i in range(rows):
            key, label = f"row:{i + 1}", f"row {i + 1}"
            if i in undefined:
                values.append(NumericValue(key=key, label=label, undefined=UNDEFINED_ROW))
            else:
                values.append(compute._value(key, label, next(defined), d))
    for e, m in zip(exact_rows, mp_rows, strict=True):
        comparison.mp(e, m)
    named = ", ".join(str(i + 1) for i in undefined)
    if "sum" in show:
        label = f"sum over the {rows} rows"
        if undefined:
            values.append(
                NumericValue(key="sum", label=label, undefined=f"no sum: row {named} is undefined")
            )
        else:
            total = sp.Add(*exact_rows)
            values.append(compute._value("sum", label, total, d))
            with mp.workdps(compute.DPS):
                comparison.mp(total, mp.fsum(mp_rows))
    if "sum_of_squares" in show:
        label = f"sum of squares over the {rows} rows"
        if undefined:
            why = f"no sum of squares: row {named} is undefined"
            values.append(NumericValue(key="sum_of_squares", label=label, undefined=why))
        else:
            squares = sp.Add(*[e * e for e in exact_rows])
            values.append(compute._value("sum_of_squares", label, squares, d))
            with mp.workdps(compute.DPS):
                comparison.mp(squares, mp.fsum(m * m for m in mp_rows))
    listed = "" if "rows" in show else "; row values not listed"
    notes = [f"expression evaluated for each of {rows} rows{listed}"]
    if undefined:
        notes.append(f"row {named}: undefined, no number (never give one)")
    result = compute._finish("evaluate_rows", values, comparison, d, notes)
    result.input_latex = to_latex(expr)
    return result
