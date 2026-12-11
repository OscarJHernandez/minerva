"""Independent checks of the stated unknown-Gaussian posterior derivations."""

from __future__ import annotations

import math

import numpy as np
import pytest
from minerva_knowledge import KnowledgeBase
from scipy import integrate, stats


def _entry(kb: KnowledgeBase, entry_id: str):
    entry = kb.get(entry_id)
    assert entry is not None and entry.statement_latex
    assert entry.verification == "stated"
    assert entry.rule is None
    return entry


def _normal_inverse_gamma_marginal(
    mu: float,
    *,
    mean: float,
    kappa: float,
    shape: float,
    scale: float,
) -> float:
    """Integrate N(mu | m, v/kappa) against IG(v | shape, scale)."""

    def integrand(v: float) -> float:
        return stats.norm.pdf(mu, loc=mean, scale=math.sqrt(v / kappa)) * stats.invgamma.pdf(
            v, a=shape, scale=scale
        )

    value, error = integrate.quad(integrand, 0, np.inf, epsabs=1e-11, epsrel=1e-10, limit=200)
    assert error < 1e-9
    return value


def test_niw_joint_density_matches_iid_likelihood_times_proper_prior(kb: KnowledgeBase) -> None:
    entry = _entry(kb, "prob.normal_inverse_wishart_joint_posterior")
    statement = entry.statement_latex
    for term in (
        r"\kappa_n=\kappa_0+n",
        r"\nu_n=\nu_0+n",
        r"\mu_n=\frac{\kappa_0\mu_0+n\bar{x}}{\kappa_n}",
        r"\Psi_n=\Psi_0+W+\frac{\kappa_0 n}{\kappa_n}(\bar{x}-\mu_0)(\bar{x}-\mu_0)^\mathsf{T}",
        r"\operatorname{IW}_d(\Psi_n,\nu_n)",
        r"t_{d,\nu_n-d+1}",
        r"\frac{\Psi_n}{\kappa_n(\nu_n-d+1)}",
    ):
        assert term in statement
    assert "nu_0>d-1" in entry.validity and "kappa_0>0" in entry.validity
    assert "|Sigma|^(-(nu+d+1)/2)" in entry.validity
    assert "normalized conditional Gaussian" in entry.notes
    assert "(kappa_n/kappa_0)^(d/2)" in entry.notes
    assert "extra half-power" in entry.notes

    # Non-diagonal d=2 data and prior exercise the between-mean correction,
    # scatter orientation, and determinant power. Log-density differences
    # eliminate the unknown evidence normalizer.
    observations = np.array([[0.2, -1.1], [1.4, 0.3], [-0.5, 1.7], [2.1, 0.8]])
    n = len(observations)
    xbar = observations.mean(axis=0)
    residuals = observations - xbar
    scatter = residuals.T @ residuals
    prior_mean = np.array([-0.7, 0.4])
    prior_kappa, prior_nu = 1.6, 4.5
    prior_psi = np.array([[2.4, 0.55], [0.55, 1.7]])
    kappa_n = prior_kappa + n
    nu_n = prior_nu + n
    posterior_mean = (prior_kappa * prior_mean + n * xbar) / kappa_n
    delta = xbar - prior_mean
    posterior_psi = prior_psi + scatter + prior_kappa * n / kappa_n * np.outer(delta, delta)
    wrong_psi = prior_psi + scatter  # omitted between-mean correction

    sigmas = [
        np.array([[1.7, 0.35], [0.35, 1.2]]),
        np.array([[0.9, -0.18], [-0.18, 2.1]]),
    ]
    means = [np.array([0.3, -0.6]), np.array([-0.4, 1.0])]

    def prior_and_likelihood_log(mu: np.ndarray, sigma: np.ndarray) -> float:
        return float(
            stats.invwishart.logpdf(sigma, df=prior_nu, scale=prior_psi)
            + stats.multivariate_normal.logpdf(mu, mean=prior_mean, cov=sigma / prior_kappa)
            + sum(stats.multivariate_normal.logpdf(row, mean=mu, cov=sigma) for row in observations)
        )

    def posterior_log(mu: np.ndarray, sigma: np.ndarray, psi: np.ndarray = posterior_psi) -> float:
        return float(
            stats.invwishart.logpdf(sigma, df=nu_n, scale=psi)
            + stats.multivariate_normal.logpdf(mu, mean=posterior_mean, cov=sigma / kappa_n)
        )

    lhs = prior_and_likelihood_log(means[0], sigmas[0]) - prior_and_likelihood_log(
        means[1], sigmas[1]
    )
    rhs = posterior_log(means[0], sigmas[0]) - posterior_log(means[1], sigmas[1])
    assert lhs == pytest.approx(rhs, rel=1e-10, abs=1e-10)
    wrong = posterior_log(means[0], sigmas[0], wrong_psi) - posterior_log(
        means[1], sigmas[1], wrong_psi
    )
    assert abs(lhs - wrong) > 1e-3

    # In d=1, IW_1(Psi,nu) is IG(nu/2, Psi/2). Integrating variance
    # out numerically checks the stated marginal Student scale and df.
    observations1 = np.array([-1.0, 0.2, 1.3, 1.8])
    n1 = len(observations1)
    xbar1 = float(observations1.mean())
    within1 = float(np.sum((observations1 - xbar1) ** 2))
    mu0, kappa0, psi0, nu0 = -0.3, 1.5, 2.5, 4.0
    kappa1 = kappa0 + n1
    nu1 = nu0 + n1
    mu1 = (kappa0 * mu0 + n1 * xbar1) / kappa1
    psi1 = psi0 + within1 + kappa0 * n1 / kappa1 * (xbar1 - mu0) ** 2
    shape1, variance_scale1 = nu1 / 2, psi1 / 2
    df1 = nu1  # nu_n - d + 1 for d=1
    t_scale1 = math.sqrt(psi1 / (kappa1 * df1))
    for mu in (-1.0, mu1, 1.5):
        integrated = _normal_inverse_gamma_marginal(
            mu, mean=mu1, kappa=kappa1, shape=shape1, scale=variance_scale1
        )
        assert integrated == pytest.approx(
            stats.t.pdf(mu, df=df1, loc=mu1, scale=t_scale1), rel=2e-8, abs=1e-10
        )
    wrong_df = df1 - 1  # losing the conditional Gaussian determinant half-power
    wrong_scale = math.sqrt(psi1 / (kappa1 * wrong_df))
    wrong_t = stats.t.pdf(mu1 + 0.8, df=wrong_df, loc=mu1, scale=wrong_scale)
    correct_t = _normal_inverse_gamma_marginal(
        mu1 + 0.8, mean=mu1, kappa=kappa1, shape=shape1, scale=variance_scale1
    )
    assert wrong_t != pytest.approx(correct_t, rel=1e-4)


def test_flat_mean_joint_posterior_matches_reference_laws_and_propriety(kb: KnowledgeBase) -> None:
    entry = _entry(kb, "prob.flat_mean_jeffreys_covariance_joint_posterior")
    statement = entry.statement_latex
    for term in (
        r"p(\mu,\Sigma)\propto|\Sigma|^{-(d+1)/2}",
        r"|\Sigma|^{-(n+d+1)/2}",
        r"\operatorname{IW}_d(W,n-1)",
        r"t_{d,n-d}",
        r"\frac{W}{n(n-d)}",
    ):
        assert term in statement
    assert "W is positive definite" in entry.validity and "n>d" in entry.validity
    assert "|Sigma|^(-(d+2)/2)" in entry.notes
    assert "IW_d(W,n)," in entry.notes  # distinct full-parameter Jeffreys convention

    # The d=1,n=2 instance has W>0 and n>d. Integrating the
    # variance marginal numerically checks the stated t_{n-d} marginal.
    observations1 = np.array([0.0, 1.0])
    n1, d1 = len(observations1), 1
    xbar1 = float(observations1.mean())
    scatter1 = float(np.sum((observations1 - xbar1) ** 2))
    assert scatter1 > 0 and n1 > d1
    df_covariance1 = n1 - 1
    shape1, variance_scale1 = df_covariance1 / 2, scatter1 / 2
    df_mean1 = n1 - d1
    t_scale1 = math.sqrt(scatter1 / (n1 * df_mean1))
    for mu in (-0.5, xbar1, 1.5):
        integrated = _normal_inverse_gamma_marginal(
            mu,
            mean=xbar1,
            kappa=float(n1),
            shape=shape1,
            scale=variance_scale1,
        )
        assert integrated == pytest.approx(
            stats.t.pdf(mu, df=df_mean1, loc=xbar1, scale=t_scale1), rel=2e-8, abs=1e-10
        )

    # d=3,n=4 is a positive propriety case: the centered scatter is full
    # rank, and the correct covariance df n-1=3 exceeds d-1=2.
    data = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    n, d = data.shape
    xbar = data.mean(axis=0)
    scatter = (data - xbar).T @ (data - xbar)
    assert np.linalg.matrix_rank(scatter) == d
    correct_df = n - 1
    assert correct_df == 3 and correct_df > d - 1
    sigma1 = scatter + np.eye(d)
    sigma2 = scatter + np.diag([0.8, 1.3, 1.7])
    mu1 = xbar + np.array([0.1, -0.2, 0.3])
    mu2 = xbar + np.array([-0.3, 0.2, 0.1])

    def joint_kernel_log(mu: np.ndarray, sigma: np.ndarray, *, prior_power: float) -> float:
        logdet = np.linalg.slogdet(sigma)[1]
        likelihood = sum(stats.multivariate_normal.logpdf(row, mean=mu, cov=sigma) for row in data)
        return float(prior_power * logdet + likelihood)

    def posterior_reference_log(mu: np.ndarray, sigma: np.ndarray, df: int) -> float:
        return float(
            stats.invwishart.logpdf(sigma, df=df, scale=scatter)
            + stats.multivariate_normal.logpdf(mu, mean=xbar, cov=sigma / n)
        )

    lhs = joint_kernel_log(mu1, sigma1, prior_power=-(d + 1) / 2) - joint_kernel_log(
        mu2, sigma2, prior_power=-(d + 1) / 2
    )
    rhs = posterior_reference_log(mu1, sigma1, correct_df) - posterior_reference_log(
        mu2, sigma2, correct_df
    )
    assert lhs == pytest.approx(rhs, rel=1e-10, abs=1e-10)

    # The full-parameter Jeffreys power -(d+2)/2 implies IW df n, not n-1.
    wrong_full_jeffreys = posterior_reference_log(mu1, sigma1, n) - posterior_reference_log(
        mu2, sigma2, n
    )
    assert abs(lhs - wrong_full_jeffreys) > 1e-3

    # The incorrect prior power -d/2 implies df n-2=2, exactly the
    # non-normalizable boundary d-1; the correct power gives df 3.
    wrong_power_df = n - 2
    assert wrong_power_df == d - 1
    with pytest.raises(ValueError):
        stats.invwishart(df=wrong_power_df, scale=scatter)

    # Full rank is essential even when n>d: collinear data give singular W.
    collinear = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    collinear_scatter = (collinear - collinear.mean(axis=0)).T @ (
        collinear - collinear.mean(axis=0)
    )
    assert len(collinear) > d and np.linalg.matrix_rank(collinear_scatter) < d
    with pytest.raises(ValueError):
        stats.invwishart(df=3, scale=collinear_scatter)
