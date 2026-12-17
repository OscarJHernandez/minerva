"""Bernoulli likelihood and score for a finite logistic design."""

from __future__ import annotations

from fractions import Fraction

import mpmath as mp
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..latexprint import to_latex, to_text
from ..models import Status
from .finite_numeric import exact_number
from .logistic_regression_models import LogisticRegressionInput, LogisticRegressionResult

_PREMISE = "Given the logistic link, the stated design and real coefficients."
_INDEPENDENCE = "Given independence of the stated Bernoulli observations."


def _rational(value: Fraction) -> sp.Rational:
    return sp.Rational(value.numerator, value.denominator)


def _forms(
    design: list[list[Fraction]],
    outcomes: list[int],
    coefficients: list[sp.Symbol],
) -> tuple[list[sp.Expr], sp.Expr, list[sp.Expr]] | None:
    """Verify each row derivative before summing its score contribution."""
    factors: list[sp.Expr] = []
    terms: list[sp.Expr] = []
    scores: list[list[sp.Expr]] = []
    for row, y in zip(design, outcomes, strict=True):
        eta = sp.Add(*(_rational(a) * b for a, b in zip(row, coefficients, strict=True)))
        sign = 2 * y - 1
        p = 1 / (1 + sp.exp(-eta))
        bernoulli = p**y * (1 - p) ** (1 - y)
        factor = 1 / (1 + sp.exp(-sign * eta))
        log_factor = -sp.log(1 + sp.exp(-sign * eta))
        row_score = [sign * _rational(x) / (1 + sp.exp(sign * eta)) for x in row]
        if sp.cancel(bernoulli - factor) != 0 or any(
            sp.cancel(sp.diff(log_factor, coefficient) - item) != 0
            for coefficient, item in zip(coefficients, row_score, strict=True)
        ):
            return None
        factors.append(factor)
        terms.append(log_factor)
        scores.append(row_score)
    return factors, sp.Add(*terms), [sp.Add(*column) for column in zip(*scores, strict=True)]


def _mp_fraction(value: Fraction) -> mp.mpf:
    return mp.mpf(value.numerator) / value.denominator


def _compare(
    design: list[list[Fraction]],
    outcomes: list[int],
    coefficients: list[sp.Symbol],
    log_likelihood: sp.Expr,
    score: list[sp.Expr],
) -> bool:
    """Compare the symbolic forms to the stable Bernoulli log likelihood and its finite differences."""
    read = sp.lambdify(coefficients, [log_likelihood, *score], "mpmath", dummify=True)
    with mp.workdps(60):
        rows = [[_mp_fraction(x) for x in row] for row in design]
        scales = [max(abs(x) for x in column) or mp.mpf(1) for column in zip(*rows, strict=True)]

        def direct(point: list[mp.mpf]) -> mp.mpf:
            predictors = [mp.fsum(x * b for x, b in zip(row, point, strict=True)) for row in rows]
            return mp.fsum(
                y * z - max(z, 0) - mp.log1p(mp.exp(-abs(z)))
                for y, z in zip(outcomes, predictors, strict=True)
            )

        for trial in range(4):
            point = [mp.mpf((trial * (j + 1) + j) % 7 - 3) / (3 * s) for j, s in enumerate(scales)]
            likelihood, *observed = read(*point)
            expected = direct(point)
            if abs(likelihood - expected) > mp.mpf("1e-24") * max(1, abs(expected)):
                return False
            for j, scale in enumerate(scales):
                h = mp.mpf("1e-14") / scale
                plus, minus = point.copy(), point.copy()
                plus[j] += h
                minus[j] -= h
                derivative = (direct(plus) - direct(minus)) / (2 * h)
                if abs(observed[j] - derivative) > mp.mpf("1e-24") * scale:
                    return False
    return True


def logistic_regression(data: LogisticRegressionInput) -> LogisticRegressionResult:
    if len(data.design) != len(data.outcomes) or any(
        len(row) != len(data.coefficients) for row in data.design
    ):
        return LogisticRegressionResult(
            status=Status.PARSE_ERROR,
            reason="shape_mismatch",
            message="Give one outcome per design row and one coefficient per column.",
        )
    if len(set(data.coefficients)) != len(data.coefficients) or "e" in data.coefficients:
        return LogisticRegressionResult(
            status=Status.PARSE_ERROR,
            reason="parse_error",
            message="Coefficient names must be distinct and cannot be e (Euler's number).",
        )
    if len(data.outcomes) > 1 and data.independent_observations is not True:
        return LogisticRegressionResult(
            status=Status.CONDITIONS_NOT_SATISFIED,
            reason="independence_not_declared",
            message="State that the Bernoulli observations are independent before multiplying their likelihoods.",
        )
    try:
        design = [[exact_number(entry) for entry in row] for row in data.design]
    except ValueError as exc:
        return LogisticRegressionResult(
            status=Status.PARSE_ERROR, reason="parse_error", message=str(exc)
        )
    coefficients = [sp.Symbol(name, real=True) for name in data.coefficients]
    forms = _forms(design, data.outcomes, coefficients)
    exact = FieldToolCheck(
        name="Bernoulli factors and row-by-row differentiation", passed=forms is not None
    )
    if forms is None:
        return LogisticRegressionResult(
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="The symbolic checks did not confirm the requested forms.",
            checks=[exact],
        )
    factors, log_likelihood, score = forms
    numerical = FieldToolCheck(
        name="Stable direct log likelihood and central differences at four coefficient vectors",
        passed=_compare(design, data.outcomes, coefficients, log_likelihood, score),
    )
    if not numerical.passed:
        return LogisticRegressionResult(
            status=Status.NOT_VERIFIED,
            reason="verification_failed",
            message="The numerical checks did not confirm the requested forms.",
            checks=[exact, numerical],
        )
    product = r"\,\cdot\,".join(rf"\left({to_latex(factor)}\right)" for factor in factors)
    log_latex = to_latex(log_likelihood)
    score_latex = [to_latex(value) for value in score]
    rows = [
        FieldToolRow(label="Bernoulli likelihood", latex=rf"L={product}"),
        FieldToolRow(label="Log likelihood", latex=rf"\ell={log_latex}"),
        *[
            FieldToolRow(
                label=f"Score for {name}",
                latex=rf"\frac{{\partial \ell}}{{\partial {to_latex(coefficient)}}}={value}",
            )
            for name, coefficient, value in zip(
                data.coefficients, coefficients, score_latex, strict=True
            )
        ],
    ]
    return LogisticRegressionResult(
        status=Status.OK,
        message="Derived from the Bernoulli factors and numerically checked.",
        conditions=[_PREMISE, *([_INDEPENDENCE] if len(data.outcomes) > 1 else [])],
        rows=rows,
        checks=[exact, numerical],
        coefficients=data.coefficients,
        log_likelihood_text=to_text(log_likelihood),
        log_likelihood_latex=log_latex,
        score_text=[to_text(value) for value in score],
        score_latex=score_latex,
    )
