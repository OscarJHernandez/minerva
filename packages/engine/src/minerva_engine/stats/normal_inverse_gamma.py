"""Finite Normal inference with a jointly declared Normal and inverse-gamma prior."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mpmath as mp
import sympy as sp

from ..errors import ParseError
from ..latexprint import to_latex, to_text
from ..models import Limits, Status
from . import likelihood
from .families import POSTERIOR_FAMILIES
from .finite_numeric import exact_number
from .models import (
    PosteriorMarginal,
    PosteriorOut,
    StatCheck,
    StatModelInput,
    StatModelResult,
    StatStep,
)
from .statmodel_types import Reading, Refusal

_NAMES = {"m0", "kappa0", "alpha", "beta"}
_TOL = mp.mpf("1e-8")


@dataclass(frozen=True)
class _Parameters:
    m: sp.Rational
    kappa: sp.Rational
    alpha: sp.Rational
    beta: sp.Rational

    def mapping(self) -> dict[str, sp.Expr]:
        return {"m": self.m, "kappa": self.kappa, "alpha": self.alpha, "beta": self.beta}


def _prior(data: StatModelInput) -> _Parameters:
    spec = data.prior
    if (
        spec is None
        or spec.parametrization not in (None, "default")
        or set(spec.parameters) != _NAMES
    ):
        raise ParseError("A normal_inverse_gamma prior takes exactly m0, kappa0, alpha and beta.")
    params: dict[str, sp.Rational] = {}
    for name, text in spec.parameters.items():
        try:
            if len(text) > 64:
                raise ValueError
            q = exact_number(text)
        except ValueError as exc:
            raise ParseError(
                "Give each prior hyperparameter as an integer, decimal or fraction."
            ) from exc
        params[name] = sp.Rational(q.numerator, q.denominator)
    out = _Parameters(params["m0"], params["kappa0"], params["alpha"], params["beta"])
    if any(v <= 0 for v in (out.kappa, out.alpha, out.beta)):
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "parameter_invalid",
            "The prior kappa0, alpha and beta must be positive.",
        )
    return out


def _update(prior: _Parameters, values: list[sp.Rational]) -> _Parameters:
    count = len(values)
    kappa = prior.kappa + count
    mean = (prior.kappa * prior.m + sum(values)) / kappa
    sum_squares = sum((x - mean) ** 2 for x in values) + prior.kappa * (prior.m - mean) ** 2
    return _Parameters(
        mean, kappa, prior.alpha + sp.Rational(count, 2), prior.beta + sum_squares / 2
    )


def _display(mapping: dict[str, sp.Expr]) -> tuple[dict[str, str], dict[str, str]]:
    return (
        {k: to_text(v) for k, v in mapping.items()},
        {k: to_latex(v) for k, v in mapping.items()},
    )


def _densities(updated: _Parameters) -> tuple[list[PosteriorMarginal], tuple[sp.Expr, ...]]:
    mu = sp.Symbol("mu", real=True)
    v = sp.Symbol("v", positive=True)
    sigma = sp.Symbol("sigma", positive=True)
    df = 2 * updated.alpha
    scale = sp.sqrt(updated.beta / (updated.alpha * updated.kappa))
    centered = (mu - updated.m) / scale
    student = (
        sp.gamma((df + 1) / 2)
        / (sp.sqrt(df * sp.pi) * scale * sp.gamma(df / 2))
        * (1 + centered**2 / df) ** (-(df + 1) / 2)
    )
    shapes = {"alpha": updated.alpha, "beta": updated.beta}
    variance = POSTERIOR_FAMILIES["inverse_gamma"].density(shapes, v)
    sd = POSTERIOR_FAMILIES["sqrt_inverse_gamma"].density(shapes, sigma)
    members = (
        (
            "mu",
            "student_t",
            {"df": df, "loc": updated.m, "scale": scale},
            student,
            r"\mu\in\mathbb{R}",
        ),
        ("v", "inverse_gamma", shapes, variance, "v > 0"),
        ("sigma", "sqrt_inverse_gamma", shapes, sd, r"\sigma > 0"),
    )
    result: list[PosteriorMarginal] = []
    for parameter, family, params, density, support in members:
        text, latex = _display(params)
        result.append(
            PosteriorMarginal(
                parameter=parameter,
                family=family,
                parameters=text,
                parameters_latex=latex,
                density_text=to_text(density),
                density_latex=to_latex(density),
                support_latex=support,
            )
        )
    return result, (student, variance, sd)


def _mp(q: sp.Rational) -> mp.mpf:
    numerator, denominator = q.as_numer_denom()
    return mp.mpf(int(numerator)) / int(denominator)


def _log_normal(x: mp.mpf, mean: mp.mpf, variance: mp.mpf) -> mp.mpf:
    return -(mp.log(2 * mp.pi * variance) + (x - mean) ** 2 / variance) / 2


def _verify(
    prior: _Parameters,
    posterior: _Parameters,
    values: list[sp.Rational],
    densities: tuple[sp.Expr, ...],
) -> list[StatCheck]:
    """Reuse the original independent sampling model for a numerical oracle.

    For evidence and the v marginal, use the direct marginal of the data mean
    and the sum of squares around that mean. For the mu marginal, integrate
    the original prior times all likelihood terms over v.
    """
    with mp.workdps(40):
        m0, k0, a0, b0 = map(_mp, (prior.m, prior.kappa, prior.alpha, prior.beta))
        m, k, a, b = map(_mp, (posterior.m, posterior.kappa, posterior.alpha, posterior.beta))
        sample = [_mp(x) for x in values]
        n = len(sample)
        average = mp.fsum(sample) / n
        centered = mp.fsum((x - average) ** 2 for x in sample)
        log_prior_constant = a0 * mp.log(b0) - mp.loggamma(a0)

        def log_variance_prior(v: mp.mpf) -> mp.mpf:
            return log_prior_constant - (a0 + 1) * mp.log(v) - b0 / v

        def log_joint(mu: mp.mpf, v: mp.mpf) -> mp.mpf:
            return (
                log_variance_prior(v)
                + _log_normal(mu, m0, v / k0)
                + mp.fsum(_log_normal(x, mu, v) for x in sample)
            )

        def log_marginal_variance(v: mp.mpf) -> mp.mpf:
            return (
                log_variance_prior(v)
                - mp.log(n) / 2
                - (n - 1) * mp.log(2 * mp.pi * v) / 2
                - centered / (2 * v)
                + _log_normal(average, m0, v * (1 / mp.mpf(n) + 1 / k0))
            )

        breaks = [0, a / 2, a, 2 * a, mp.inf]
        reference_shift = log_marginal_variance(b / (a + 1))

        def variance_integral(function: Callable[[mp.mpf], mp.mpf]) -> tuple[mp.mpf, mp.mpf]:
            integral, error = mp.quad(lambda u: function(b / u) * b / u**2, breaks, error=True)
            return integral, error

        evidence, error = variance_integral(
            lambda v: mp.exp(log_marginal_variance(v) - reference_shift)
        )
        if not (mp.isfinite(evidence) and evidence > 0 and abs(error) <= _TOL * evidence):
            return [
                StatCheck(
                    kind="posterior", method="normalize original prior times sample likelihood"
                )
            ]

        mu_pdf, var_pdf, sigma_pdf = (
            sp.lambdify(next(iter(expr.free_symbols)), expr, "mpmath") for expr in densities
        )
        t_scale = mp.sqrt(b / (a * k))

        def reference_v(v: mp.mpf) -> mp.mpf:
            return mp.exp(log_marginal_variance(v) - reference_shift) / evidence

        def reference_mu(mu: mp.mpf) -> mp.mpf:
            integral, err = variance_integral(lambda v: mp.exp(log_joint(mu, v) - reference_shift))
            if integral <= 0 or abs(err) > _TOL * integral:
                return mp.nan
            return integral / evidence

        def agrees(actual: mp.mpf, expected: mp.mpf) -> bool:
            return bool(
                0 < actual < mp.inf
                and 0 < expected < mp.inf
                and abs(actual - expected) <= _TOL * expected
            )

        mu_points = [m - t_scale, m, m + t_scale]
        var_points = [b / (2 * a), b / a, 2 * b / a]
        checks = [
            (
                "mu marginal against direct integration of prior times likelihood",
                [agrees(mu_pdf(x), reference_mu(x)) for x in mu_points],
            ),
            (
                "v marginal against the data-mean likelihood integrated over the prior mean",
                [agrees(var_pdf(v), reference_v(v)) for v in var_points],
            ),
            (
                "sigma marginal against the variance marginal with Jacobian 2 sigma",
                [
                    agrees(sigma_pdf(mp.sqrt(v)), 2 * mp.sqrt(v) * reference_v(v))
                    for v in var_points
                ],
            ),
            (
                "joint posterior against normalized prior times likelihood",
                [
                    agrees(
                        var_pdf(v) * mp.exp(_log_normal(mu, m, v / k)),
                        mp.exp(log_joint(mu, v) - reference_shift) / evidence,
                    )
                    for mu, v in zip(mu_points, var_points, strict=True)
                ],
            ),
        ]
        masses = [
            mp.quad(
                lambda z: mu_pdf(m + t_scale * z) * t_scale, [-mp.inf, -1, 0, 1, mp.inf], error=True
            ),
            variance_integral(var_pdf),
            mp.quad(
                lambda u: sigma_pdf(mp.sqrt(b / u)) * mp.sqrt(b) / (2 * u ** mp.mpf("1.5")),
                breaks,
                error=True,
            ),
        ]
        checks.append(
            (
                "all three marginal densities integrate to one",
                [bool(abs(mass - 1) <= _TOL and abs(err) <= _TOL) for mass, err in masses],
            )
        )
        return [
            StatCheck(
                kind="posterior",
                method=method,
                points_checked=len(matches),
                points_agreed=sum(matches),
                passed=all(matches),
            )
            for method, matches in checks
        ]


def run(
    data: StatModelInput,
    reading: Reading,
    limits: Limits,
) -> StatModelResult:
    if (
        data.family != "normal"
        or data.parametrization != "variance"
        or sorted(data.estimate) != ["mu", "v"]
    ):
        raise ParseError(
            "The normal_inverse_gamma prior requires a Normal variance model with estimate [mu, v]."
        )
    if data.candidate is not None:
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_form",
            "The joint posterior derives parameters directly.",
        )
    lk = likelihood.build(data, reading, limits)
    if lk.obs.values is None:
        raise Refusal(
            Status.CONDITIONS_NOT_SATISFIED,
            "no_observations",
            "Give the finite numeric observations for the joint posterior.",
        )
    if any(not value.is_Rational for value in lk.obs.values):
        raise Refusal(
            Status.UNSUPPORTED,
            "unsupported_form",
            "The joint posterior requires rational observations, such as integers, decimals or fractions.",
        )
    prior = _prior(data)
    updated = _update(prior, lk.obs.values)
    mu = sp.Symbol("mu", real=True)
    quadratic = prior.kappa * (mu - prior.m) ** 2 + sum((x - mu) ** 2 for x in lk.obs.values)
    completed = updated.kappa * (mu - updated.m) ** 2 + 2 * (updated.beta - prior.beta)
    completed_square = sp.expand(quadratic - completed) == 0
    square = StatCheck(
        kind="posterior",
        method="exact completion of the square in the joint kernel",
        points_checked=1,
        points_agreed=int(completed_square),
        passed=completed_square,
    )
    marginals, densities = _densities(updated)
    try:
        checks = _verify(prior, updated, lk.obs.values, densities)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        checks = [
            StatCheck(
                kind="posterior", method="independent numerical normalization and marginal checks"
            )
        ]
    checks.insert(0, square)
    if not all(check.passed for check in checks):
        return StatModelResult(
            status=Status.NOT_VERIFIED,
            action="posterior",
            reason="verification_failed",
            message="Independent numerical normalization and marginal checks did not confirm the joint posterior.",
            checks=checks,
            premises=lk.premises,
        )
    text, latex = _display(updated.mapping())
    return StatModelResult(
        status=Status.OK,
        action="posterior",
        steps=[
            StatStep(
                title="Complete the square in the prior and likelihood quadratic",
                after_latex=to_latex(sp.Eq(quadratic, completed, evaluate=False)),
                evidence="conditional",
            ),
            StatStep(
                title="Updated joint normal and inverse-gamma parameters",
                after_latex=", ".join(f"{name} = {value}" for name, value in latex.items()),
                evidence="conditional",
            ),
        ],
        posterior=PosteriorOut(
            family="normal_inverse_gamma",
            parameter="mu, v",
            parameters=text,
            parameters_latex=latex,
            marginals=marginals,
        ),
        checks=checks,
        evidence="conditional",
        conditions=reading.conditions,
        premises=[*lk.premises, "the joint normal and inverse-gamma prior is given"],
        message="The joint posterior and all three marginal densities match independent numerical checks.",
    )
