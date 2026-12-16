"""Independent checks of the information-theory handbook entries (all `stated`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from minerva_knowledge import KnowledgeBase, SearchQuery
from scipy import integrate

TOL = 1e-12


def _pmf(rng: np.random.Generator, *shape: int) -> np.ndarray:
    p = rng.random(shape) + 0.05
    return p / p.sum()


def _h(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def _mi(pxy: np.ndarray) -> float:
    px = pxy.sum(1, keepdims=True)
    py = pxy.sum(0, keepdims=True)
    return float((pxy * np.log(pxy / (px * py))).sum())


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    return float((p * np.log(p / q)).sum())


def test_shannon_entropy_basics() -> None:
    assert _h(np.array([0.5, 0.5, 0.0])) == pytest.approx(math.log(2), abs=TOL)
    assert _h(np.array([1.0, 0.0])) == 0.0
    u = np.full(8, 1 / 8)
    assert _h(u) / math.log(2) == pytest.approx(3.0, abs=TOL)
    p = _pmf(np.random.default_rng(0), 6)
    assert 0 <= _h(p) <= math.log(6) + TOL


def test_joint_conditional_chain_rule_and_mi_identities() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        pxy = _pmf(rng, 4, 5)
        px, py = pxy.sum(1), pxy.sum(0)
        h_y_given_x = float(sum(px[i] * _h(pxy[i] / px[i]) for i in range(4)))
        h_x_given_y = float(sum(py[j] * _h(pxy[:, j] / py[j]) for j in range(5)))
        assert _h(pxy) == pytest.approx(_h(px) + h_y_given_x, abs=TOL)
        assert _h(pxy) == pytest.approx(_h(py) + h_x_given_y, abs=TOL)
        assert 0 <= h_y_given_x <= _h(py) + TOL
        i_xy = _mi(pxy)
        assert i_xy == pytest.approx(_h(px) + _h(py) - _h(pxy), abs=TOL)
        assert i_xy == pytest.approx(_h(px) - h_x_given_y, abs=TOL)
        assert i_xy == pytest.approx(_h(py) - h_y_given_x, abs=TOL)
        assert i_xy == pytest.approx(_kl(pxy.ravel(), np.outer(px, py).ravel()), abs=TOL)
        assert i_xy >= 0
        # wrong twin: plus joint entropy is not the mutual information
        assert abs(_h(px) + _h(py) + _h(pxy) - i_xy) > 1e-3


def test_entropy_chain_rule_three_variables() -> None:
    p = _pmf(np.random.default_rng(2), 3, 4, 2)
    pxy = p.sum(2)
    px = pxy.sum(1)
    h_z_given_xy = sum(pxy[i, j] * _h(p[i, j] / pxy[i, j]) for i in range(3) for j in range(4))
    h_y_given_x = sum(px[i] * _h(pxy[i] / px[i]) for i in range(3))
    assert _h(p) == pytest.approx(_h(px) + h_y_given_x + h_z_given_xy, abs=TOL)


def test_kl_gibbs_and_support() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        p, q = _pmf(rng, 7), _pmf(rng, 7)
        assert _kl(p, q) > 0
        assert _kl(p, p) == pytest.approx(0.0, abs=TOL)
    # asymmetry
    p, q = np.array([0.9, 0.1]), np.array([0.5, 0.5])
    assert _kl(p, q) != pytest.approx(_kl(q, p), abs=1e-3)


def test_independence_gives_zero_mutual_information() -> None:
    rng = np.random.default_rng(4)
    pxy = np.outer(_pmf(rng, 4), _pmf(rng, 3))
    assert _mi(pxy) == pytest.approx(0.0, abs=TOL)
    dep = _pmf(rng, 4, 3)
    assert _mi(dep) > 1e-4


def test_mutual_information_chain_rule() -> None:
    rng = np.random.default_rng(5)
    for _ in range(10):
        p = _pmf(rng, 3, 4, 3)  # axes x, y, z
        pxy, pyz, py = p.sum(2), p.sum(0), p.sum((0, 2))
        i_x_yz = _mi(p.reshape(3, 12))
        i_x_y = _mi(pxy)
        cmi = float((p * np.log(p * py[None, :, None] / (pxy[:, :, None] * pyz[None, :, :]))).sum())
        assert cmi >= -TOL
        assert i_x_yz == pytest.approx(i_x_y + cmi, abs=TOL)


def test_data_processing_inequality_markov_chain() -> None:
    rng = np.random.default_rng(6)
    for _ in range(30):
        px = _pmf(rng, 4)
        a = rng.random((4, 5)) + 0.05
        a /= a.sum(1, keepdims=True)
        b = rng.random((5, 3)) + 0.05
        b /= b.sum(1, keepdims=True)
        pxy = px[:, None] * a
        pxz = pxy @ b
        pyz = pxy.sum(0)[:, None] * b
        assert _mi(pxz) <= _mi(pxy) + TOL
        assert _mi(pxz) <= _mi(pyz) + TOL


def _gauss_h_1d(sigma: float) -> float:
    def pdf(x: float) -> float:
        return math.exp(-x * x / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi))

    def integrand(x: float) -> float:
        return -pdf(x) * math.log(pdf(x))

    val, _ = integrate.quad(integrand, -12 * sigma, 12 * sigma)
    return float(val)


def test_gaussian_differential_entropy() -> None:
    for sigma in (0.5, 1.0, 2.3):
        closed = 0.5 * math.log(2 * math.pi * math.e * sigma**2)
        assert _gauss_h_1d(sigma) == pytest.approx(closed, abs=1e-9)
        assert _gauss_h_1d(sigma) != pytest.approx(0.5 * math.log(2 * math.pi * sigma**2), abs=1e-3)
    # scaling h(aX) = h(X) + ln|a|, and negativity for small sigma
    assert _gauss_h_1d(2.0) == pytest.approx(_gauss_h_1d(1.0) + math.log(2), abs=1e-9)
    assert _gauss_h_1d(0.1) < 0


def test_multivariate_gaussian_entropy_matches_product_in_eigenbasis() -> None:
    rng = np.random.default_rng(7)
    m = rng.normal(size=(3, 3))
    sigma = m @ m.T + 0.5 * np.eye(3)
    closed = 0.5 * math.log((2 * math.pi * math.e) ** 3 * np.linalg.det(sigma))
    eig = np.linalg.eigvalsh(sigma)
    assert closed == pytest.approx(sum(_gauss_h_1d(math.sqrt(v)) for v in eig), abs=1e-8)


def _bivariate_mi_quad(rho: float) -> float:
    s = math.sqrt(1 - rho**2)

    def log_ratio_density(y: float, x: float) -> float:
        q = (x * x - 2 * rho * x * y + y * y) / (1 - rho**2)
        joint = math.exp(-q / 2) / (2 * math.pi * s)
        marg = math.exp(-(x * x + y * y) / 2) / (2 * math.pi)
        return joint * math.log(joint / marg)

    val, _ = integrate.dblquad(log_ratio_density, -9, 9, -9, 9, epsabs=1e-11, epsrel=1e-11)
    return float(val)


def test_bivariate_gaussian_mutual_information() -> None:
    rho = 0.6
    numeric = _bivariate_mi_quad(rho)
    assert numeric == pytest.approx(-0.5 * math.log(1 - rho**2), abs=1e-7)
    # wrong twins
    assert numeric != pytest.approx(0.5 * math.log(1 - rho**2), abs=1e-2)
    assert numeric != pytest.approx(-0.5 * math.log(1 - rho), abs=1e-2)


def test_gaussian_vector_mutual_information_and_entropy_combination() -> None:
    rng = np.random.default_rng(8)
    m = rng.normal(size=(5, 5))
    sigma = m @ m.T + 0.5 * np.eye(5)
    sx, sy = sigma[:2, :2], sigma[2:, 2:]
    closed = 0.5 * math.log(np.linalg.det(sx) * np.linalg.det(sy) / np.linalg.det(sigma))

    def h(s: np.ndarray) -> float:
        n = s.shape[0]
        return 0.5 * math.log((2 * math.pi * math.e) ** n * np.linalg.det(s))

    assert closed == pytest.approx(h(sx) + h(sy) - h(sigma), abs=1e-10)
    assert closed > 0
    # canonical-correlation form
    chol = np.linalg.cholesky
    sv = np.linalg.svd(
        np.linalg.inv(chol(sx)) @ sigma[:2, 2:] @ np.linalg.inv(chol(sy)).T, compute_uv=False
    )
    assert closed == pytest.approx(-0.5 * float(np.log(1 - sv**2).sum()), abs=1e-10)
    # reduces to the scalar formula
    rho = 0.6
    s2 = np.array([[1.0, rho], [rho, 1.0]])
    assert 0.5 * math.log(1 / np.linalg.det(s2)) == pytest.approx(-0.5 * math.log(1 - rho**2))


def test_mutual_information_invariant_but_differential_entropy_is_not() -> None:
    rho = 0.6
    # Linear (affine) maps keep both sides exact Gaussian formulas.
    a, b = 3.0, -2.0
    sx = np.array([[1.0, rho], [rho, 1.0]])
    t = np.diag([a, b])
    st = t @ sx @ t.T
    mi_before = 0.5 * math.log(sx[0, 0] * sx[1, 1] / np.linalg.det(sx))
    mi_after = 0.5 * math.log(st[0, 0] * st[1, 1] / np.linalg.det(st))
    assert mi_after == pytest.approx(mi_before, abs=1e-12)
    h_before = 0.5 * math.log((2 * math.pi * math.e) ** 2 * np.linalg.det(sx))
    h_after = 0.5 * math.log((2 * math.pi * math.e) ** 2 * np.linalg.det(st))
    assert h_after == pytest.approx(h_before + math.log(abs(a * b)), abs=1e-12)
    assert abs(h_after - h_before) > 1.0


def test_relabelling_discrete_outcomes_keeps_mi() -> None:
    # A bijection on a discrete alphabet only relabels outcomes: I is unchanged.
    pxy = _pmf(np.random.default_rng(9), 4, 5)
    perm_x, perm_y = np.array([2, 0, 3, 1]), np.array([4, 2, 0, 1, 3])
    assert _mi(pxy[np.ix_(perm_x, perm_y)]) == pytest.approx(_mi(pxy), abs=TOL)


@pytest.mark.parametrize(
    ("query", "entry_id"),
    [
        ("mutual information", "info.mutual_information"),
        ("mutual information gaussian", "info.mutual_information_bivariate_gaussian"),
        ("kl divergence", "info.kl_divergence"),
        ("kullback leibler", "info.kl_divergence"),
        ("data processing inequality", "info.data_processing_inequality"),
        ("shannon entropy", "info.shannon_entropy"),
        ("conditional entropy", "info.joint_conditional_entropy"),
        ("chain rule entropy", "info.entropy_chain_rule"),
    ],
)
def test_retrieval(kb: KnowledgeBase, query: str, entry_id: str) -> None:
    ids = [e.id for e in kb.search(SearchQuery(text=query))]
    assert entry_id in ids


def test_entries_are_stated_and_in_the_chapter(kb: KnowledgeBase) -> None:
    # The entries of information_theory.yaml; joint/conditional entropy, the chain rule and
    # KL divergence live in ml_optim_info.yaml (chapter math.information_theory).
    mine = [e for e in kb.entries if e.id.startswith("info.") and e.chapter == "math.probability"]
    assert len(mine) == 9
    assert all(e.verification == "stated" for e in mine)
    shared = {"info.joint_conditional_entropy", "info.entropy_chain_rule", "info.kl_divergence"}
    assert shared <= {e.id for e in kb.entries}
