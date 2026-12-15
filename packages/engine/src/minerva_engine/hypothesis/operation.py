"""Verify finite test calculations under the stated sampling model."""

import math

import numpy as np

from ..field_report import FieldToolCheck, FieldToolRow
from ..notation.models import InputCode, InputDiagnostic
from .common import Calculation, HypothesisInput, HypothesisResult, InvalidCase

# These conditions govern calibration; they cannot be inferred from the sample values.
CONDITIONS = {
    "z_test": "Independent Normal observations with a known population standard deviation.",
    "student_t": "Independent Normal observations. For two independent groups the population variances are equal.",
    "welch_t": "Independent samples from Normal populations, with independence within each group.",
    "paired_t": "Independent complete pairs whose within-pair differences are Normal.",
    "f_test": "Independent samples from two Normal populations; observations are independent within groups.",
    "chi_squared": "Independent categorical observations in mutually exclusive categories with fixed hypothesized probabilities or an independence null.",
    "anova": "Independent Normal errors with equal variance across the groups.",
    "ancova": "Independent homoscedastic Normal errors conditional on fixed covariates, with a linear common slope across groups.",
    "mann_whitney": "The two independent samples are exchangeable under the equal-distributions null.",
    "wilcoxon": "Independent paired differences have a symmetric distribution about the specified null shift.",
    "kruskal_wallis": "Independent observations with group labels exchangeable under the common-distribution null.",
    "friedman": "Independent complete blocks with exchangeable treatment labels within each block under the null.",
    "fisher_exact": "Independent observations generating a two-by-two table; inference conditions on both margins.",
    "mcnemar": "Independent matched pairs of binary outcomes with equal discordance directions under the null.",
    "binomial": "A fixed number of independent Bernoulli trials with a common, specified null success probability.",
    "shapiro_wilk": "Independent observations from one continuous distribution; the null family is Normal with unknown location and scale.",
    "kolmogorov_smirnov": "Independent observations from a fully specified continuous null CDF with no fitted parameters or rounding ties.",
    "anderson_darling": "Independent observations from a fully specified continuous null CDF with no fitted parameters or rounding ties.",
    "levene": "Independent samples with independent observations within each group; population spreads are equal under the null.",
    "bartlett": "Independent observations in independent Normal samples, with equal variances under the null.",
    "pearson": "Independent, aligned pairs from a bivariate Normal population under the zero-correlation null.",
    "spearman": "Independent, aligned pairs with exchangeable pairing under the null of independence.",
    "likelihood_ratio": "Independent Bernoulli trials with a common interior null probability; large-sample likelihood-ratio calibration.",
    "wald": "Independent Bernoulli trials with a common interior null probability and a regular interior estimate; large-sample Wald calibration.",
    "permutation": "Independent observations with group labels exchangeable under the null, preserving the two group sizes.",
    "breusch_pagan": "Residuals from a correctly specified OLS mean regression with an intercept and independent Gaussian homoscedastic errors under the null; fixed variance predictors.",
    "ljung_box": "Ordered observations or model residuals with white-noise innovations under the null and a suitable large-sample portmanteau approximation.",
}

_EXTRA = {
    "z_test": {"null_value", "known_sd"},
    "student_t": {"null_value"},
    "welch_t": {"null_value"},
    "paired_t": {"null_value"},
    "f_test": {"null_value"},
    "wilcoxon": {"null_value"},
    "ancova": {"covariates"},
    "chi_squared": {"table", "probabilities"},
    "fisher_exact": {"table"},
    "mcnemar": {"table"},
    "binomial": {"successes", "trials", "null_value"},
    "likelihood_ratio": {"successes", "trials", "null_value"},
    "wald": {"successes", "trials", "null_value"},
    "kolmogorov_smirnov": {"null_distribution"},
    "anderson_darling": {"null_distribution"},
    "breusch_pagan": {"covariates"},
    "ljung_box": {"lags", "fitted_parameters"},
}
_NO_SAMPLES = {"binomial", "likelihood_ratio", "wald", "fisher_exact", "mcnemar"}


def _calculate(q: HypothesisInput) -> Calculation:
    if q.test in {
        "z_test",
        "student_t",
        "welch_t",
        "paired_t",
        "f_test",
        "anova",
        "ancova",
        "levene",
        "bartlett",
    }:
        from . import parametric

        return parametric.run(q)
    if q.test in {
        "mann_whitney",
        "wilcoxon",
        "kruskal_wallis",
        "friedman",
        "fisher_exact",
        "mcnemar",
        "binomial",
        "spearman",
        "permutation",
    }:
        from . import rank_exact

        return rank_exact.run(q)
    if q.test in {
        "shapiro_wilk",
        "kolmogorov_smirnov",
        "anderson_darling",
        "chi_squared",
        "pearson",
    }:
        from . import fit

        return fit.run(q)
    from . import diagnostics

    return diagnostics.run(q)


def _number_latex(value: float) -> str:
    mantissa, marker, exponent = f"{value:.10g}".partition("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}" if marker else mantissa


def hypothesis_test(q: HypothesisInput) -> HypothesisResult:
    if q.action != "test" or q.test is None:
        if q.assumptions_confirmed is not True:
            return HypothesisResult(
                action=q.action,
                status="conditions_not_satisfied",
                reason="assumptions_missing",
                message="Confirm the sampling premises of this procedure (the user's own statement) "
                "before using it.",
                diagnostic=InputDiagnostic(
                    code=InputCode.HYPOTHESIS_PREMISES,
                    field="assumptions_confirmed",
                    recoverable=True,
                ),
            )
        from . import procedures

        return procedures.run(q)
    conditions = [CONDITIONS[q.test]]
    if q.assumptions_confirmed is not True:
        return HypothesisResult(
            test=q.test,
            status="conditions_not_satisfied",
            reason="assumptions_missing",
            conditions=conditions,
            message="Confirm the listed sampling premises before using this calibration.",
            diagnostic=InputDiagnostic(
                code=InputCode.HYPOTHESIS_PREMISES, field="assumptions_confirmed", recoverable=True
            ),
        )
    allowed = _EXTRA.get(q.test, set()) | {"test", "action", "assumptions_confirmed"}
    if q.test not in _NO_SAMPLES:
        allowed = allowed | {"samples"}
    try:
        extra = [
            key
            for key, value in q.model_dump().items()
            if key not in allowed and value is not None and value != []
        ]
        if extra:
            raise InvalidCase("This test does not use " + ", ".join(sorted(extra)) + ".")
        if sum(map(len, q.samples)) + sum(map(len, q.covariates)) > 1024:
            raise InvalidCase(
                "The finite example exceeds the total limit of 1024 sample and covariate entries."
            )
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            calc = _calculate(q)
    except InvalidCase as exc:
        return HypothesisResult(
            test=q.test,
            status="conditions_not_satisfied",
            reason="invalid_test_input",
            message=str(exc),
            conditions=conditions,
            diagnostic=InputDiagnostic(code=InputCode.HYPOTHESIS_INPUT, recoverable=True),
        )
    except (ArithmeticError, np.linalg.LinAlgError, ValueError):
        return HypothesisResult(
            test=q.test,
            status="not_verified",
            reason="numerical_failure",
            conditions=conditions,
            message="The numerical calculation could not establish a finite result.",
        )
    statistic_ok = math.isfinite(calc.statistic) and math.isclose(
        calc.statistic, calc.reference_statistic, rel_tol=1e-7, abs_tol=1e-10
    )
    p, ref = calc.p_value, calc.reference_p_value
    tail_ok = (p is None and ref is None and calc.calibration == "statistic_only") or (
        p is not None
        and ref is not None
        and 0 <= p <= 1
        and 0 <= ref <= 1
        and math.isclose(p, ref, rel_tol=1e-6, abs_tol=0)
    )
    if not statistic_ok or not tail_ok:
        return HypothesisResult(
            test=q.test,
            status="not_verified",
            reason="verification_failed",
            message="The independent reference did not confirm the requested test.",
            conditions=conditions,
        )
    # Floating-point survival functions can underflow to zero in both implementations.
    # An impossible event in a degenerate Bernoulli model has an actual zero mass.
    zero_mass = q.test == "binomial" and q.null_value in (0, 1)
    if p == 0 and not zero_mass:
        calc.calibration = "statistic_only"
        calc.law += " Both numerical tail calculations returned zero at machine precision. A tail probability is withheld."
        p = None
        rows: list[FieldToolRow] = []
    else:
        rows = [FieldToolRow(label=label, latex=formula) for label, formula in calc.derivation]
    rows.append(
        FieldToolRow(
            label="Test statistic", latex=rf"T_{{\rm obs}}={_number_latex(calc.statistic)}"
        )
    )
    if p is not None:
        rows.append(FieldToolRow(label="Null tail probability", latex=rf"p={_number_latex(p)}"))
    return HypothesisResult(
        test=q.test,
        status="ok",
        statistic=calc.statistic,
        p_value=p,
        law=calc.law,
        calibration=calc.calibration,
        degrees_of_freedom=calc.degrees_of_freedom,
        rows=rows,
        conditions=conditions,
        checks=[
            FieldToolCheck(name="Agreement with the independent reference calculation", passed=True)
        ],
        message=calc.law,
    )
