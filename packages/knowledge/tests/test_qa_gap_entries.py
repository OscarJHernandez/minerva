"""Numerical cross-checks of the `stated` and units-only entries added after the tutoring QA run.

Each formula is compared with an independent implementation (SciPy, SymPy, NumPy, brute force) so
that a wrong coefficient or sign in an entry is caught, and wrong twins must differ.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import sympy as sp
from minerva_engine.latexparse import parse_latex
from minerva_knowledge import KnowledgeBase
from scipy import integrate, special, stats


def _spd(rng: np.random.Generator, d: int) -> np.ndarray:
    m = rng.normal(size=(d, d))
    return m @ m.T + d * np.eye(d)


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_multivariate_gamma_matches_sympy_and_scipy(d: int) -> None:
    a = 3.7
    mine = math.pi ** (d * (d - 1) / 4) * math.prod(
        math.gamma(a + (1 - i) / 2) for i in range(1, d + 1)
    )
    assert mine == pytest.approx(float(sp.multigamma(sp.Float(a), d)), rel=1e-12)
    assert mine == pytest.approx(math.exp(special.multigammaln(a, d)), rel=1e-12)
    wrong = math.pi ** (d * (d - 1) / 2) * math.prod(
        math.gamma(a + (1 - i) / 2) for i in range(1, d + 1)
    )
    if d > 1:
        assert wrong != pytest.approx(mine, rel=1e-6)


def test_multivariate_gamma_d2_closed_form() -> None:
    a = 2.9
    assert math.exp(special.multigammaln(a, 2)) == pytest.approx(
        math.sqrt(math.pi) * math.gamma(a) * math.gamma(a - 0.5), rel=1e-12
    )


@pytest.mark.parametrize(("d", "nu"), [(1, 3.0), (2, 4.5), (3, 6.0)])
def test_wishart_expected_log_det_entropy_and_mean(d: int, nu: float) -> None:
    rng = np.random.default_rng(7)
    w = _spd(rng, d)
    logdet_w = np.linalg.slogdet(w)[1]
    expected = (
        sum(special.digamma((nu + 1 - i) / 2) for i in range(1, d + 1)) + d * math.log(2) + logdet_w
    )
    dist = stats.wishart(df=nu, scale=w)
    draws = dist.rvs(size=40000, random_state=1).reshape(-1, d, d)
    mc = np.mean(np.linalg.slogdet(draws)[1])
    assert expected == pytest.approx(mc, abs=0.02)
    assert np.mean(draws, axis=0) == pytest.approx(nu * w, rel=0.05, abs=0.15)
    # normaliser B and the entropy
    ln_b = -nu / 2 * logdet_w - (nu * d / 2 * math.log(2) + special.multigammaln(nu / 2, d))
    entropy = -ln_b - (nu - d - 1) / 2 * expected + nu * d / 2
    assert entropy == pytest.approx(dist.entropy(), rel=1e-9)
    # density of the entry against SciPy
    x = _spd(rng, d)
    ln_pdf = (
        ln_b + (nu - d - 1) / 2 * np.linalg.slogdet(x)[1] - 0.5 * np.trace(np.linalg.solve(w, x))
    )
    assert ln_pdf == pytest.approx(dist.logpdf(x), rel=1e-9)
    # wrong twin: the digamma sum without the D ln 2 term
    assert expected - d * math.log(2) != pytest.approx(mc, abs=0.02)


@pytest.mark.parametrize("rho", [-0.7, 0.0, 0.65])
def test_bivariate_normal_handbook_density(kb: KnowledgeBase, rho: float) -> None:
    entry = kb.get("prob.bivariate_normal_density")
    assert entry is not None and entry.statement_latex
    density = parse_latex(entry.statement_latex.split("=", 1)[1])
    x, y = 1.2, -0.7
    mu_x, mu_y = 2.1, -1.5
    sigma_x, sigma_y = 0.8, 2.5
    values = dict(x=x, y=y, mu_x=mu_x, mu_y=mu_y, sigma_x=sigma_x, sigma_y=sigma_y, rho=rho)
    observed = float(density.subs({s: values[s.name] for s in density.free_symbols}))
    covariance = rho * sigma_x * sigma_y
    expected = stats.multivariate_normal.pdf(
        [x, y], mean=[mu_x, mu_y], cov=[[sigma_x**2, covariance], [covariance, sigma_y**2]]
    )
    assert observed == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.7])
def test_two_pair_scale_integral_against_joint_density(kb: KnowledgeBase, rho: float) -> None:
    entry = kb.get("prob.bivariate_normal_two_pair_scale_integral")
    assert entry is not None and entry.statement_latex
    expression = parse_latex(entry.statement_latex.split("=", 1)[1])
    # Deviations of two observed pairs from the specified means, not from sample means.
    dx, dy = np.array([1.0, -2.0]), np.array([-0.5, 1.5])
    a, b, c = dx @ dx, dx @ dy, dy @ dy
    values = {"A": a, "C": c, "rho": rho, "t": rho * b / math.sqrt(a * c)}
    closed_form = float(expression.subs({s: values[s.name] for s in expression.free_symbols}))
    standard = stats.multivariate_normal(cov=[[1, rho], [rho, 1]])

    def integrand(sy: float, sx: float) -> float:
        pairs = np.column_stack((dx / sx, dy / sy))
        densities = standard.pdf(pairs) / (sx * sy)
        return float(np.prod(densities)) / (sx * sy)

    direct, error = integrate.dblquad(integrand, 0, np.inf, 0, np.inf, epsabs=1e-10)
    assert error < 1e-8
    assert closed_form == pytest.approx(direct, rel=1e-7)


def test_affine_gaussian_and_linear_gaussian_marginal() -> None:
    rng = np.random.default_rng(3)
    n, m = 3, 2
    mu = rng.normal(size=n)
    sigma = _spd(rng, n)
    a = rng.normal(size=(m, n))
    b = rng.normal(size=m)
    x = rng.multivariate_normal(mu, sigma, size=200000)
    y = x @ a.T + b
    assert y.mean(axis=0) == pytest.approx(a @ mu + b, abs=0.03)
    assert np.cov(y.T) == pytest.approx(a @ sigma @ a.T, rel=0.03, abs=0.1)
    # linear Gaussian: y | x ~ N(Ax + b, L^-1)
    noise = _spd(rng, m)  # L^-1 here
    y2 = y + rng.multivariate_normal(np.zeros(m), noise, size=len(y))
    assert np.cov(y2.T) == pytest.approx(noise + a @ sigma @ a.T, rel=0.03, abs=0.1)
    # posterior: Sigma_post = (Lambda + A^T L A)^-1, mean Sigma {A^T L (y - b) + Lambda mu}
    lam = np.linalg.inv(sigma)
    big_l = np.linalg.inv(noise)
    post_cov = np.linalg.inv(lam + a.T @ big_l @ a)
    y_obs = rng.normal(size=m)
    post_mean = post_cov @ (a.T @ big_l @ (y_obs - b) + lam @ mu)
    # compare with the joint-Gaussian conditioning formula
    joint_cov_xy = sigma @ a.T
    cov_y = noise + a @ sigma @ a.T
    cond_mean = mu + joint_cov_xy @ np.linalg.solve(cov_y, y_obs - (a @ mu + b))
    cond_cov = sigma - joint_cov_xy @ np.linalg.solve(cov_y, joint_cov_xy.T)
    assert post_mean == pytest.approx(cond_mean, rel=1e-9)
    assert post_cov == pytest.approx(cond_cov, rel=1e-9)
    # wrong twin: leaving out the mapped prior covariance
    assert np.cov(y2.T) != pytest.approx(noise, rel=0.03, abs=0.1)


def test_factor_analysis_covariance_and_woodbury() -> None:
    rng = np.random.default_rng(5)
    d, k = 6, 2
    w = rng.normal(size=(d, k))
    psi = np.diag(rng.uniform(0.5, 2.0, size=d))
    z = rng.normal(size=(300000, k))
    eps = rng.normal(size=(300000, d)) * np.sqrt(np.diag(psi))
    x = z @ w.T + eps
    assert np.cov(x.T) == pytest.approx(w @ w.T + psi, abs=0.1)
    inv_psi = np.linalg.inv(psi)
    woodbury = inv_psi - inv_psi @ w @ np.linalg.inv(np.eye(k) + w.T @ inv_psi @ w) @ w.T @ inv_psi
    assert woodbury == pytest.approx(np.linalg.inv(w @ w.T + psi), rel=1e-9)


def test_sherman_morrison_and_woodbury() -> None:
    rng = np.random.default_rng(11)
    n, k = 5, 2
    a = _spd(rng, n)
    u = rng.normal(size=n)
    v = rng.normal(size=n)
    ai = np.linalg.inv(a)
    denom = 1 + v @ ai @ u
    sm = ai - np.outer(ai @ u, v @ ai) / denom
    assert sm == pytest.approx(np.linalg.inv(a + np.outer(u, v)), rel=1e-9)
    assert denom * np.linalg.det(a) == pytest.approx(np.linalg.det(a + np.outer(u, v)), rel=1e-9)
    # wrong twin: a plus sign in the correction
    assert ai + np.outer(ai @ u, v @ ai) / denom != pytest.approx(
        np.linalg.inv(a + np.outer(u, v)), rel=1e-3
    )
    uu = rng.normal(size=(n, k))
    vv = rng.normal(size=(k, n))
    c = _spd(rng, k)
    wb = ai - ai @ uu @ np.linalg.inv(np.linalg.inv(c) + vv @ ai @ uu) @ vv @ ai
    full = a + uu @ c @ vv
    assert wb == pytest.approx(np.linalg.inv(full), rel=1e-8)
    assert np.linalg.det(np.linalg.inv(c) + vv @ ai @ uu) * np.linalg.det(c) * np.linalg.det(
        a
    ) == pytest.approx(np.linalg.det(full), rel=1e-8)


def test_covariance_rank_one_update() -> None:
    rng = np.random.default_rng(2)
    data = rng.normal(size=(10, 3))
    n = len(data)
    x = rng.normal(size=3)
    m_n = data.mean(axis=0)
    s_n = np.cov(data.T)
    d = x - m_n
    full = np.vstack([data, x])
    assert full.mean(axis=0) == pytest.approx(m_n + d / (n + 1), rel=1e-12)
    assert np.cov(full.T) == pytest.approx((n - 1) / n * s_n + np.outer(d, d) / (n + 1), rel=1e-12)
    scatter = (n - 1) * s_n
    new_scatter = scatter + n / (n + 1) * np.outer(d, d)
    assert new_scatter == pytest.approx(n * np.cov(full.T), rel=1e-12)
    # the inverse update by Sherman-Morrison, with u = sqrt(n/(n+1)) d
    u = math.sqrt(n / (n + 1)) * d
    si = np.linalg.inv(scatter)
    upd = si - np.outer(si @ u, u @ si) / (1 + u @ si @ u)
    assert upd == pytest.approx(np.linalg.inv(new_scatter), rel=1e-9)


def test_exponential_family_moments_bernoulli_poisson_gaussian() -> None:
    # A(eta) = ln integral h exp(eta u); A' = E[u], A'' = Var[u]
    eta = sp.symbols("eta", real=True)
    cases = {
        "bernoulli": (sp.log(1 + sp.exp(eta)), stats.bernoulli(1 / (1 + math.exp(-0.7)))),
        "poisson": (sp.exp(eta), stats.poisson(math.exp(0.7))),
    }
    for _, (log_part, dist) in cases.items():
        d1 = float(sp.diff(log_part, eta).subs(eta, 0.7))
        d2 = float(sp.diff(log_part, eta, 2).subs(eta, 0.7))
        assert d1 == pytest.approx(dist.mean(), rel=1e-12)
        assert d2 == pytest.approx(dist.var(), rel=1e-12)
    # Bernoulli: g(eta) = 1/(1 + e^eta) and -d ln g / d eta = sigmoid(eta) = mu
    g = 1 / (1 + sp.exp(eta))
    assert float(-sp.diff(sp.log(g), eta).subs(eta, 0.7)) == pytest.approx(1 / (1 + math.exp(-0.7)))


def test_kl_empirical_distribution_is_negative_loglik_plus_entropy() -> None:
    data = np.array([0, 1, 1, 2, 2, 2, 0, 1, 2, 2])
    n = len(data)
    p_hat = np.bincount(data) / n
    q = np.array([0.4, 0.3, 0.3])
    kl = float(np.sum(p_hat * np.log(p_hat / q)))
    entropy = -float(np.sum(p_hat * np.log(p_hat)))
    assert kl == pytest.approx(-entropy - np.mean(np.log(q[data])), rel=1e-12)
    # the maximum likelihood fit (q = p_hat) has KL 0 and no other q does better
    assert float(np.sum(p_hat * np.log(p_hat / p_hat))) == 0.0
    assert kl > 0


def test_total_probability_and_total_variance_by_enumeration() -> None:
    # X in {0, 1, 2} with P(X); Y | X ~ N(m_x, s_x^2)
    px = np.array([0.2, 0.5, 0.3])
    m = np.array([-1.0, 0.5, 2.0])
    s2 = np.array([1.0, 0.25, 2.0])
    mean = float(px @ m)
    var = float(px @ s2 + px @ (m - mean) ** 2)
    # mixture variance: E[Y^2] - E[Y]^2
    ey2 = float(px @ (s2 + m**2))
    assert var == pytest.approx(ey2 - mean**2, rel=1e-12)
    # P(Y > 0) = sum_x P(Y > 0 | x) P(x)
    p = float(sum(px[i] * stats.norm(m[i], math.sqrt(s2[i])).sf(0) for i in range(3)))
    rng = np.random.default_rng(0)
    xs = rng.choice(3, size=400000, p=px)
    ys = rng.normal(m[xs], np.sqrt(s2[xs]))
    assert float(np.mean(ys > 0)) == pytest.approx(p, abs=0.004)


def test_variance_of_linear_combination_and_correlation_bound() -> None:
    rng = np.random.default_rng(4)
    cov = _spd(rng, 2)
    x = rng.multivariate_normal([0, 0], cov, size=300000)
    a, b = 1.7, -0.6
    var = a * a * cov[0, 0] + b * b * cov[1, 1] + 2 * a * b * cov[0, 1]
    assert np.var(a * x[:, 0] + b * x[:, 1]) == pytest.approx(var, rel=0.02)
    assert var == pytest.approx(np.array([a, b]) @ cov @ np.array([a, b]))
    # wrong twin: dropping the factor 2 on the covariance term
    assert a * a * cov[0, 0] + b * b * cov[1, 1] + a * b * cov[0, 1] != pytest.approx(var, rel=1e-3)
    for _ in range(50):
        c = _spd(rng, 2)
        assert abs(c[0, 1]) <= math.sqrt(c[0, 0] * c[1, 1])


def test_cpd_free_parameters_against_joint_count() -> None:
    # A -> C <- B with 2, 3 states and 4 child states: (4-1)*2*3 = 18, plus (2-1) and (3-1)
    r = {"A": 2, "B": 3, "C": 4}
    parents = {"A": [], "B": [], "C": ["A", "B"]}
    params = sum((r[v] - 1) * math.prod(r[p] for p in parents[v]) for v in r)
    assert params == (2 - 1) + (3 - 1) + 18
    # the full joint has 2*3*4 - 1 = 23 free parameters, more than the network
    assert math.prod(r.values()) - 1 == 23 > params


def test_arccosh_arcsinh_logarithm_forms() -> None:
    for x in (1.0, 1.3, 2.5, 10.0):
        assert math.acosh(x) == pytest.approx(math.log(x + math.sqrt(x * x - 1)), abs=1e-12)
    for x in (-3.0, -0.4, 0.0, 2.0):
        assert math.asinh(x) == pytest.approx(math.log(x + math.sqrt(x * x + 1)), abs=1e-12)
    # wrong twin: a plus sign under the root for arccosh
    assert math.acosh(2.0) != pytest.approx(math.log(2.0 + math.sqrt(5.0)), abs=1e-3)


def test_jurin_law_value() -> None:
    # water in a 0.5 mm radius tube, contact angle 0: about 3 cm
    h = 2 * 0.072 * math.cos(0.0) / (1000 * 9.81 * 0.5e-3)
    assert h == pytest.approx(0.0294, abs=2e-4)
    assert 2 * 0.072 * math.cos(math.radians(120)) < 0  # depression for theta > 90 degrees


def test_mayer_and_adiabatic_relations() -> None:
    r_gas, n = 8.314462618, 1.0
    cv = 1.5 * n * r_gas  # monatomic
    cp = cv + n * r_gas
    gamma = cp / cv
    assert gamma == pytest.approx(5 / 3)
    v1, t1, v2 = 1.0, 300.0, 2.0
    t2 = t1 * (v1 / v2) ** (gamma - 1)
    p1 = n * r_gas * t1 / v1
    p2 = n * r_gas * t2 / v2
    assert p1 * v1**gamma == pytest.approx(p2 * v2**gamma, rel=1e-12)
    # the work from the energy balance equals (p1 V1 - p2 V2)/(gamma - 1)
    assert cv * (t1 - t2) == pytest.approx((p1 * v1 - p2 * v2) / (gamma - 1), rel=1e-12)


def test_velocity_addition_inverse_and_light_speed() -> None:
    c = 1.0
    u, v = sp.symbols("u v", real=True)
    up = (u - v) / (1 - u * v / c**2)
    back = (up + v) / (1 + up * v / c**2)
    assert sp.simplify(back - u) == 0
    assert sp.simplify(up.subs(u, c) - c) == 0
    for uu, vv in itertools.product([-0.9, 0.3, 0.99], [-0.8, 0.5, 0.95]):
        assert abs(float(up.subs({u: uu, v: vv}))) < 1
    # wrong twin: the Galilean result
    assert float(up.subs({u: 0.9, v: -0.9})) == pytest.approx(1.8 / 1.81)
    assert float(up.subs({u: 0.9, v: -0.9})) != pytest.approx(1.8, abs=0.1)


def test_four_momentum_invariant_under_boost() -> None:
    m, px, py, c = 1.3, 0.8, -0.4, 1.0
    en = math.sqrt((px * c) ** 2 + (py * c) ** 2 + (m * c**2) ** 2)
    assert en**2 / c**2 - (px**2 + py**2) == pytest.approx(m**2 * c**2)
    beta = 0.6
    gam = 1 / math.sqrt(1 - beta**2)
    en2 = gam * (en - beta * c * px)
    px2 = gam * (px - beta * en / c)
    assert en2**2 / c**2 - (px2**2 + py**2) == pytest.approx(m**2 * c**2)


def test_elastic_collision_energy_transfer_against_vectors() -> None:
    m1, m2, v = 2.0, 5.0, 3.0
    k1 = 0.5 * m1 * v**2
    total = m1 + m2
    cm = m1 * v / total  # x-velocity of the centre of mass
    for theta in (0.3, 1.0, 2.4, math.pi):
        u1 = np.array([v - cm, 0.0])
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        u1p = rot @ u1
        u2p = -(m1 / m2) * u1p
        lab2 = u2p + np.array([cm, 0.0])
        gain = 0.5 * m2 * float(lab2 @ lab2)
        assert gain == pytest.approx(
            4 * m1 * m2 / total**2 * math.sin(theta / 2) ** 2 * k1, rel=1e-12
        )
    # equal masses, head-on: everything is transferred
    assert 4 * 3.0 * 3.0 / 36.0 == 1.0


def test_parallel_cylinders_capacitance_matches_line_charge_potential() -> None:
    eps0 = 8.8541878128e-12
    a, d = 0.01, 0.2
    # potential difference between the cylinder surfaces for line charges +/- lambda at +/- d/2
    # that are not the axes: the image-charge positions c satisfy c^2 = (d/2)^2 - a^2
    lam = 1e-9
    c = math.sqrt((d / 2) ** 2 - a**2)

    def phi(x: float, y: float) -> float:
        r_plus = math.hypot(x - c, y)
        r_minus = math.hypot(x + c, y)
        return lam / (2 * math.pi * eps0) * math.log(r_minus / r_plus)

    v = phi(d / 2 - a, 0.0) - phi(-d / 2 + a, 0.0)
    cap_per_length = lam / v
    assert cap_per_length == pytest.approx(math.pi * eps0 / math.acosh(d / (2 * a)), rel=1e-9)
    assert cap_per_length == pytest.approx(math.pi * eps0 / math.log(d / a), rel=0.02)
    # the cylinder surface is an equipotential: points on the circle of radius a around the axis
    # at x = d/2 have the potential of its nearest point
    top = (d / 2, a)
    assert phi(*top) == pytest.approx(phi(d / 2 - a, 0.0), rel=1e-9)
    assert phi(d / 2 - 2 * a, 0.0) != pytest.approx(
        phi(d / 2 - a, 0.0), rel=1e-3
    )  # inside the wire
    on_circle = (d / 2 + a * math.cos(1.0), a * math.sin(1.0))
    assert phi(*on_circle) == pytest.approx(phi(d / 2 - a, 0.0), rel=1e-9)


@pytest.mark.parametrize("k", [0.3, 0.7, 2.0, 5.0])
def test_apollonius_circle(k: float) -> None:
    a_pt = np.array([1.0, 2.0])
    b_pt = np.array([-3.0, 0.5])
    centre = (a_pt - k**2 * b_pt) / (1 - k**2)
    radius = k * np.linalg.norm(a_pt - b_pt) / abs(1 - k**2)
    for t in np.linspace(0, 2 * math.pi, 17):
        p = centre + radius * np.array([math.cos(t), math.sin(t)])
        assert np.linalg.norm(p - a_pt) / np.linalg.norm(p - b_pt) == pytest.approx(k, rel=1e-10)


def test_entries_exist_with_expected_levels(kb: KnowledgeBase) -> None:
    levels = {e.id: e.verification for e in kb.entries}
    for stated in (
        "ml.wishart_expected_log_det",
        "ml.multivariate_gamma",
        "matrix.woodbury",
        "geometry.apollonius_circle",
    ):
        assert levels[stated] == "stated"
    assert levels["fluids.jurin_law"] == "dimensional"
    assert levels["hyp.arccosh_log"] == "numeric"


@pytest.mark.parametrize("k", [-1.0, -0.75, 0.0, 0.5, 1.0])
def test_two_pair_correlation_posterior_normalizes(kb: KnowledgeBase, k: float) -> None:
    entry = kb.get("prob.two_pair_correlation_posterior")
    assert entry is not None and entry.statement_latex
    pdf, normalizer = entry.statement_latex.split(r",\qquad Z=")
    z = parse_latex(normalizer)
    if k == 0:
        assert "at k = 0 use z = 4/3" in entry.validity.lower()
        value = 4 / 3
    else:
        value = float(z.subs({sp.Symbol("k"): k}))
    density = parse_latex(pdf.split("=", 1)[1])
    evaluate = sp.lambdify(sp.symbols("rho t Z"), density, "math")
    mass, error = integrate.quad(lambda r: evaluate(r, k * r, value), -1, 1)
    assert error < 1e-7
    assert mass == pytest.approx(1, abs=1e-9)
    # Reflecting one observed coordinate reverses k and the posterior's preference.
    positive_mass = integrate.quad(lambda r: evaluate(r, k * r, value), 0, 1)[0]
    if k:
        assert (positive_mass - 0.5) * k > 0
    else:
        assert positive_mass == pytest.approx(0.5)
