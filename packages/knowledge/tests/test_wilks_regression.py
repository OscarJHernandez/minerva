"""Independent checks of the local scaling and Fisher-metric geometry in Wilks' theorem."""

from __future__ import annotations

import numpy as np
import pytest
from minerva_knowledge import KnowledgeBase

KB = KnowledgeBase.load()


def test_wilks_entry_states_lan_scaling_and_the_smooth_null_distance() -> None:
    entry = KB.get("test.likelihood_ratio")
    assert entry is not None
    assert entry.verification == "stated" and entry.statement_latex
    assert entry.reference is not None
    notes = entry.notes.lower()
    for requirement in (
        "u_n(theta0)/sqrt(n)",
        "h/sqrt(n)",
        "fisher metric",
        "tangent space",
        "completing the square",
        "orthogonal projection",
        "g^2=min_{v in t_w}||z-v||^2+o_p(1)",
        "rank r",
        "singular information",
        "boundary",
        "nonnested",
    ):
        assert requirement in notes, requirement
    assert "locally independent smooth restrictions" in entry.validity


def test_normal_location_lan_expansion_uses_the_sqrt_n_local_scale() -> None:
    theta0 = 0.4
    observations = np.array([1.2, -0.3, 0.9, 1.0])
    n = len(observations)
    h = 0.7
    score = observations.sum() - n * theta0
    delta = score / np.sqrt(n)

    def log_likelihood(theta: float) -> float:
        return -0.5 * float(np.square(observations - theta).sum())

    local_increment = log_likelihood(theta0 + h / np.sqrt(n)) - log_likelihood(theta0)
    lan_increment = h * delta - 0.5 * h**2
    assert local_increment == pytest.approx(lan_increment, abs=1e-14)

    # Omitting 1/sqrt(n) from the score gives the wrong linear term.
    unscaled_score_increment = h * score - 0.5 * h**2
    assert abs(local_increment - unscaled_score_increment) > 0.3
    # Keeping an extra n in the quadratic LAN term is also wrong after h/sqrt(n).
    wrong_extra_n_quadratic = h * delta - 0.5 * n * h**2
    assert wrong_extra_n_quadratic != pytest.approx(local_increment)


def _normal_mean_fisher_by_quadrature(covariance: np.ndarray) -> np.ndarray:
    """Compute E[score score^T] by product Gauss-Hermite quadrature, not by the formula."""
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    chol = np.linalg.cholesky(covariance)
    inv = np.linalg.inv(covariance)
    information = np.zeros((2, 2))
    for i, zi in enumerate(nodes):
        for j, zj in enumerate(nodes):
            x = np.sqrt(2) * chol @ np.array([zi, zj])
            score = inv @ x
            information += (weights[i] * weights[j] / np.pi) * np.outer(score, score)
    return information


def test_general_fisher_metric_and_constrained_distance_have_the_right_rank() -> None:
    covariance = np.array([[2.0, 0.6], [0.6, 1.3]])
    fisher = _normal_mean_fisher_by_quadrature(covariance)
    assert np.allclose(fisher, np.linalg.inv(covariance), rtol=1e-13, atol=1e-13)
    assert not np.allclose(fisher, np.eye(2))  # This is not a Euclidean projection problem.

    jacobian = np.array([[1.0, 2.0]])
    delta = np.array([0.8, -0.4])
    fisher_inv = np.linalg.inv(fisher)
    unconstrained = fisher_inv @ delta
    normal = fisher_inv @ jacobian.T
    constrained = unconstrained - normal @ np.linalg.solve(
        jacobian @ normal, jacobian @ unconstrained
    )
    displacement = unconstrained - constrained
    distance_squared = displacement @ fisher @ displacement
    score_form = (
        delta
        @ fisher_inv
        @ jacobian.T
        @ np.linalg.solve(jacobian @ fisher_inv @ jacobian.T, jacobian @ fisher_inv @ delta)
    )
    assert distance_squared == pytest.approx(score_form, rel=1e-13, abs=1e-13)
    assert np.linalg.matrix_rank(jacobian) == 1

    eigenvalues, eigenvectors = np.linalg.eigh(fisher)
    fisher_inv_sqrt = eigenvectors @ np.diag(1 / np.sqrt(eigenvalues)) @ eigenvectors.T
    z = fisher_inv_sqrt @ delta
    whitened_constraints = jacobian @ fisher_inv_sqrt
    projector = whitened_constraints.T @ np.linalg.solve(
        whitened_constraints @ whitened_constraints.T, whitened_constraints
    )
    whitened_distance_squared = z @ projector @ z
    assert whitened_distance_squared == pytest.approx(distance_squared, rel=1e-13, abs=1e-13)
    assert np.linalg.matrix_rank(projector) == 1
    assert distance_squared > 0

    # The tangent contains zero, so min ||v||^2 on it is always zero and is not the LRT.
    min_tangent_norm_squared = 0.0
    assert min_tangent_norm_squared != pytest.approx(distance_squared)

    # A redundant second equation does not add a chi-square degree of freedom.
    redundant_jacobian = np.vstack([jacobian, 2 * jacobian])
    assert redundant_jacobian.shape[0] == 2
    assert np.linalg.matrix_rank(redundant_jacobian) == 1

    # Euclidean projection ignores I and gives a different likelihood improvement here.
    euclidean = unconstrained - jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T, jacobian @ unconstrained
    )
    euclidean_distance_squared = (unconstrained - euclidean) @ fisher @ (unconstrained - euclidean)
    assert abs(distance_squared - euclidean_distance_squared) > 1e-3
