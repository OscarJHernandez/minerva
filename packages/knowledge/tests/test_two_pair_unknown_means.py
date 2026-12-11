"""Cross-check the flat-mean, log-scale two-pair posterior from Gaussian densities."""

import math

import numpy as np
import pytest
import sympy as sp
from minerva_engine.latexparse import parse_latex
from minerva_knowledge import KnowledgeBase
from scipy import integrate, stats


def test_flat_mean_integral_is_difference_density() -> None:
    covariance = np.array([[1.0, -0.5], [-0.5, 2.0]])
    first = np.array([3.0, -1.0])
    second = np.array([2.0, 1.0])
    first_kernel = stats.multivariate_normal(first, covariance)
    second_kernel = stats.multivariate_normal(second, covariance)
    # Integrate the likelihood over both unknown means.
    mass, _ = integrate.dblquad(
        lambda y, x: first_kernel.pdf([x, y]) * second_kernel.pdf([x, y]),
        -np.inf,
        np.inf,
        -np.inf,
        np.inf,
        epsabs=1e-8,
    )
    assert mass == pytest.approx(stats.multivariate_normal.pdf(first - second, cov=2 * covariance))


@pytest.mark.parametrize("dy", [-3.0, 3.0])
def test_unknown_means_correlation_matches_scale_quadrature(kb: KnowledgeBase, dy: float) -> None:
    entry = kb.get("prob.two_pair_unknown_means_correlation")
    assert entry is not None and entry.statement_latex and entry.verification == "stated"
    assert "tie" in entry.validity.lower()
    density = sp.lambdify(
        sp.symbols("rho s"), parse_latex(entry.statement_latex.split("=")[1]), "math"
    )
    dx = 2.0
    sign = math.copysign(1, dx * dy)
    assert integrate.quad(lambda r: density(r, sign), -1, 1)[0] == pytest.approx(1.0)

    # In reciprocal scales a,b the two log-scale measures cancel the a*b from
    # the N(delta | 0, 2 Sigma) prefactor. No closed-form quadrant integral here.
    def raw(rho: float) -> float:
        q = 1 - rho**2

        def integrand(b: float, a: float) -> float:
            quadratic = (dx * a) ** 2 - 2 * rho * dx * a * dy * b + (dy * b) ** 2
            return math.exp(-quadratic / (4 * q)) / (4 * math.pi * math.sqrt(q))

        return float(integrate.dblquad(integrand, 0, np.inf, 0, np.inf)[0])

    baseline = raw(0)
    for rho in (-0.65, 0.4):
        assert density(rho, sign) / density(0, sign) == pytest.approx(raw(rho) / baseline, rel=1e-7)
