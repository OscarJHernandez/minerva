"""Independent checks of the stated fixed-design Gauss-Markov result."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from minerva_knowledge import KnowledgeBase


def test_entry_is_stated_with_explicit_linear_model_scope(kb: KnowledgeBase) -> None:
    entry = kb.get("prob.gauss_markov_blue")
    assert entry is not None and entry.statement_latex
    assert entry.verification == "stated" and entry.rule is None and entry.check is None
    for phrase in (
        "full column rank",
        "conditional covariance is spherical",
        "No normality",
        "linear unbiased",
    ):
        assert phrase in entry.validity
    assert "CY=C(Xβ+ε)=Cε, a p-vector" in entry.notes
    assert "vᵀ(AY) and vᵀ(BY)" in entry.notes
    assert "direct or iterative algorithm" in entry.validity
    assert r"\sigma^2CC^\top" in entry.statement_latex
    assert (
        r"\operatorname{Var}(v^\top AY\mid X)-\operatorname{Var}(v^\top BY\mid X)"
        in entry.statement_latex
    )


def test_nonsquare_design_and_nonzero_nullspace_perturbation() -> None:
    # This non-square full-rank design and nonzero C are independent of the entry's algebra.
    x = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    b = np.linalg.solve(x.T @ x, x.T)
    q = np.array([1.0, -1.0, -1.0, 1.0])
    c = np.outer(np.array([1.0, -0.5]), q)
    assert x.shape == (4, 2) and np.linalg.matrix_rank(x) == 2
    assert np.linalg.norm(c) > 0 and np.allclose(c @ x, 0.0)
    a = b + c
    assert np.allclose(a @ x, np.eye(2))

    # Enumerate a non-Gaussian Rademacher error with exactly zero mean and covariance sigma^2 I.
    sigma2 = 2.3
    errors = np.array(list(itertools.product([-np.sqrt(sigma2), np.sqrt(sigma2)], repeat=4)))
    centered = errors - errors.mean(axis=0)
    covariance = centered.T @ centered / len(errors)
    assert np.allclose(errors.mean(axis=0), 0.0, atol=1e-14)
    assert np.allclose(covariance, sigma2 * np.eye(4), atol=1e-14)

    beta = np.array([0.7, -1.2])
    y = errors + (x @ beta)[None, :]
    estimates_a = y @ a.T
    estimates_b = y @ b.T
    ea = estimates_a - estimates_a.mean(axis=0)
    eb = estimates_b - estimates_b.mean(axis=0)
    cov_a = ea.T @ ea / len(errors)
    cov_b = eb.T @ eb / len(errors)
    expected = sigma2 * c @ c.T
    difference = cov_a - cov_b
    assert np.allclose(estimates_a.mean(axis=0), beta, atol=1e-14)
    assert np.allclose(difference, expected, atol=1e-13)
    assert np.linalg.eigvalsh(difference).min() >= -1e-12
    assert np.linalg.matrix_rank(expected) == 1

    # Compare scalar estimates of a coefficient contrast, including a direction where the gap is zero.
    strict_contrast = np.array([1.0, -1.0])
    tied_contrast = np.array([0.5, 1.0])
    assert np.linalg.norm(c.T @ strict_contrast) > 0
    assert np.array_equal(c.T @ tied_contrast, np.zeros(4))
    for contrast in (strict_contrast, tied_contrast):
        competitor = estimates_a @ contrast
        ols = estimates_b @ contrast
        assert np.allclose(competitor, y @ (a.T @ contrast))
        assert np.mean(competitor) == pytest.approx(contrast @ beta)
        assert np.var(competitor) - np.var(ols) == pytest.approx(
            sigma2 * np.linalg.norm(c.T @ contrast) ** 2, abs=1e-13
        )

    # Wrong twin: violating AX=I loses unbiasedness.
    a_bad = a.copy()
    a_bad[0] += 0.1 * x[:, 0]
    assert not np.allclose(a_bad @ x, np.eye(2))
    assert not np.allclose((a_bad @ x) @ beta, beta)


def test_scope_edges_rank_deficiency_and_nonspherical_errors() -> None:
    x = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    b = np.linalg.solve(x.T @ x, x.T)
    q = np.array([1.0, -1.0, -1.0, 1.0])
    c = np.outer(np.array([1.0, -0.5]), q)
    a = b + c

    rank_deficient = np.column_stack((x[:, 0], 2 * x[:, 0]))
    assert np.linalg.matrix_rank(rank_deficient) < rank_deficient.shape[1]
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(rank_deficient.T @ rank_deficient, rank_deficient.T)

    # With non-spherical covariance, the stated sigma^2 C C^T need not describe the covariance gap.
    omega = np.diag([1.0, 2.0, 3.0, 4.0])
    actual_gap = a @ omega @ a.T - b @ omega @ b.T
    spherical_formula = c @ c.T  # σ²=1
    assert not np.allclose(actual_gap, spherical_formula)
    assert np.linalg.eigvalsh(actual_gap).min() < 0  # no Loewner claim outside the assumptions


def test_recursive_mean_is_a_linear_unbiased_ols_estimator() -> None:
    # Enumerate all sign patterns of the errors around a nonzero intercept.
    beta = 2.5
    responses = beta + np.array(list(itertools.product([-1.0, 1.0], repeat=4)))
    running = np.zeros(len(responses))
    for count, observation in enumerate(responses.T, start=1):
        running += (observation - running) / count
    weights = np.full(4, 0.25)
    assert np.allclose(running, responses @ weights)
    assert running.mean() == pytest.approx(beta)
